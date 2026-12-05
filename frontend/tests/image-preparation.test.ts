import { afterEach, expect, test, vi } from "vitest";
import { prepareImage } from "../src/models/image-preparation";

afterEach(() => vi.unstubAllGlobals());

function file(type = "image/png", size = 1000, header = new ArrayBuffer(8)) {
  const data = new Uint8Array(size);
  data.set(new Uint8Array(header));
  return new File([data], "screen.png", { type });
}

function canvas(
  sizes: number[],
  type = "image/webp",
  width = 3000,
  height = 2000,
) {
  vi.stubGlobal(
    "Image",
    class {
      naturalWidth = width;
      naturalHeight = height;
      onload?: () => void;
      onerror?: () => void;
      set src(value: string) {
        if (value) queueMicrotask(() => this.onload?.());
      }
    },
  );
  const revoke = vi.fn();
  vi.stubGlobal("URL", {
    createObjectURL: vi.fn(() => "blob:image"),
    revokeObjectURL: revoke,
  });
  const draw = vi.fn();
  vi.spyOn(HTMLCanvasElement.prototype, "getContext").mockReturnValue({
    drawImage: draw,
  } as unknown as CanvasRenderingContext2D);
  const encode = vi
    .spyOn(HTMLCanvasElement.prototype, "toBlob")
    .mockImplementation((callback) => {
      const size = sizes.length > 1 ? sizes.shift()! : sizes[0];
      callback(new Blob([new Uint8Array(size)], { type }));
    });
  return { draw, encode, revoke };
}

test.each(["image/png", "image/jpeg", "image/webp", "image/gif"])(
  "images within the budget stay byte-for-byte unchanged: %s",
  async (type) => {
    const result = await prepareImage(
      file(type, 100),
      new AbortController().signal,
      100,
    );
    expect(result.optimized).toBe(false);
    expect(result.image).toEqual({
      type: "image",
      mime_type: type,
      data: btoa("\0".repeat(100)),
    });
  },
);

test("oversized screenshots use WebP at original resolution before resizing", async () => {
  const { draw, encode, revoke } = canvas([120, 90]);
  const result = await prepareImage(file(), new AbortController().signal, 100);
  expect(result.optimized).toBe(true);
  expect(result.image.mime_type).toBe("image/webp");
  expect(result.image.data).toBe(btoa("\0".repeat(90)));
  expect(draw).toHaveBeenCalledExactlyOnceWith(
    expect.anything(),
    0,
    0,
    3000,
    2000,
  );
  expect(encode.mock.calls.map((call) => call.slice(1))).toEqual([
    ["image/webp", 0.92],
    ["image/webp", 0.85],
  ]);
  expect(revoke).toHaveBeenCalledOnce();
});

test("resizing follows full-resolution compression and stops when it fits", async () => {
  const { draw, encode } = canvas([200, 200, 200, 80]);
  await prepareImage(file(), new AbortController().signal, 100);
  expect(draw.mock.calls.map((call) => call.slice(3))).toEqual([
    [3000, 2000],
    [2550, 1700],
  ]);
  expect(encode).toHaveBeenCalledTimes(4);
  expect(encode.mock.instances[0]).toHaveProperty("width", 0);
});

test("excessive degradation is rejected with cropping advice", async () => {
  const { draw, encode } = canvas([200]);
  await expect(
    prepareImage(file(), new AbortController().signal, 100),
  ).rejects.toThrow(/Crop it or increase/);
  expect(encode).toHaveBeenCalledTimes(15);
  expect(draw.mock.lastCall?.slice(3)).toEqual([1500, 1000]);
});

test.each(["image/gif", "image/png", "image/webp"])(
  "oversized animation is never flattened: %s",
  async (type) => {
    const header = new ArrayBuffer(32);
    const view = new DataView(header);
    view.setUint32(12, type === "image/png" ? 0x6163544c : 0x414e494d);
    await expect(
      prepareImage(file(type, 1000, header), new AbortController().signal, 100),
    ).rejects.toThrow(/animation is not converted/);
  },
);

test("browsers without WebP encoding resize PNG without repeated quality attempts", async () => {
  const { encode, draw } = canvas([200, 80], "image/png");
  const result = await prepareImage(file(), new AbortController().signal, 100);
  expect(result.image.mime_type).toBe("image/png");
  expect(encode).toHaveBeenCalledTimes(2);
  expect(draw.mock.lastCall?.slice(3)).toEqual([2550, 1700]);
});

test("unsupported canvas encoders and excessive dimensions fail clearly", async () => {
  canvas([80], "image/jpeg");
  await expect(
    prepareImage(file(), new AbortController().signal, 100),
  ).rejects.toThrow(/Image encoding is unavailable/);
  canvas([80], "image/webp", 10000, 10000);
  await expect(
    prepareImage(file(), new AbortController().signal, 100),
  ).rejects.toThrow(/Crop it/);
});

test("source-size guard rejects before decoding", async () => {
  await expect(
    prepareImage(
      file("image/png", 32 * 1024 * 1024 + 1),
      new AbortController().signal,
      100,
    ),
  ).rejects.toThrow(/32 MiB/);
});

test("cancellation during encoding discards the result and releases the canvas", async () => {
  const controller = new AbortController();
  const { encode } = canvas([80]);
  encode.mockImplementation((callback) => {
    controller.abort();
    callback(new Blob(["small"], { type: "image/webp" }));
  });
  await expect(prepareImage(file(), controller.signal, 100)).rejects.toThrow(
    /cancelled/,
  );
  expect(encode.mock.instances[0]).toHaveProperty("width", 0);
});

test("already cancelled preparation never reads or decodes", async () => {
  const controller = new AbortController();
  controller.abort();
  await expect(prepareImage(file(), controller.signal, 100)).rejects.toThrow(
    /cancelled/,
  );
});

test("removing an attachment aborts animation inspection", async () => {
  const controller = new AbortController();
  const abort = vi.spyOn(FileReader.prototype, "abort");
  vi.spyOn(FileReader.prototype, "readAsArrayBuffer").mockImplementation(
    () => {},
  );
  const result = prepareImage(file(), controller.signal, 100);
  controller.abort();
  await expect(result).rejects.toThrow(/cancelled/);
  expect(abort).toHaveBeenCalledOnce();
});
