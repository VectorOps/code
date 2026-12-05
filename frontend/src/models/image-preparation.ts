import { imageTypes, readImage, type ImageInput } from "./chat-input";
import { imageSize } from "./image-limits";

export type PreparedImage = { image: ImageInput; optimized: boolean };

function cancelled(signal: AbortSignal) {
  if (signal.aborted) throw new Error("Image preparation cancelled.");
}

function readBytes(file: File, signal: AbortSignal): Promise<ArrayBuffer> {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    const abort = () => {
      signal.removeEventListener("abort", abort);
      reader.abort();
      reject(new Error("Image preparation cancelled."));
    };
    reader.onloadend = () => signal.removeEventListener("abort", abort);
    reader.onerror = () => reject(new Error("Could not read this image."));
    reader.onload = () => {
      if (reader.result instanceof ArrayBuffer) resolve(reader.result);
      else reject(new Error("Could not read this image."));
    };
    signal.addEventListener("abort", abort, { once: true });
    if (signal.aborted) {
      signal.removeEventListener("abort", abort);
      abort();
    } else reader.readAsArrayBuffer(file);
  });
}

async function animated(file: File, signal: AbortSignal): Promise<boolean> {
  if (file.type === "image/gif") return true;
  if (file.type === "image/jpeg") return false;
  const data = new DataView(await readBytes(file, signal));
  const png = file.type === "image/png";
  let offset = png ? 8 : 12;
  while (offset + 8 <= data.byteLength) {
    const size = data.getUint32(offset + (png ? 0 : 4), !png);
    const kind = data.getUint32(offset + (png ? 4 : 0));
    if (kind === 0x6163544c || kind === 0x414e494d) return true;
    offset += size + (png ? 12 : 8 + (size % 2));
  }
  return false;
}

function loadImage(file: File, signal: AbortSignal): Promise<HTMLImageElement> {
  return new Promise((resolve, reject) => {
    const url = URL.createObjectURL(file);
    const image = new Image();
    const cleanup = () => {
      URL.revokeObjectURL(url);
      signal.removeEventListener("abort", abort);
      image.onload = null;
      image.onerror = null;
    };
    const abort = () => {
      cleanup();
      image.src = "";
      reject(new Error("Image preparation cancelled."));
    };
    image.onload = () => {
      cleanup();
      resolve(image);
    };
    image.onerror = () => {
      cleanup();
      reject(new Error("Could not decode this image. Try another file."));
    };
    signal.addEventListener("abort", abort, { once: true });
    if (signal.aborted) abort();
    else image.src = url;
  });
}

export async function prepareImage(
  file: File,
  signal: AbortSignal,
  maxBytes: number,
): Promise<PreparedImage> {
  cancelled(signal);
  if (file.size <= maxBytes)
    return { image: await readImage(file, signal, maxBytes), optimized: false };
  if (!imageTypes.some((type) => type === file.type))
    throw new Error("Choose a PNG, JPEG, GIF, or WebP image.");
  if (file.size > 32 * 1024 * 1024)
    throw new Error(
      "Images larger than 32 MiB must be cropped before attaching.",
    );
  const isAnimated = await animated(file, signal);
  cancelled(signal);
  if (isAnimated)
    throw new Error(
      `Animated images must fit within ${imageSize(maxBytes)}; animation is not converted.`,
    );
  cancelled(signal);
  const image = await loadImage(file, signal);
  cancelled(signal);
  if (
    !image.naturalWidth ||
    !image.naturalHeight ||
    image.naturalWidth * image.naturalHeight > 40_000_000
  )
    throw new Error(
      "This image is too large to optimize safely. Crop it before attaching.",
    );
  const canvas = document.createElement("canvas");
  try {
    for (const scale of [1, 0.85, 0.7, 0.55, 0.5]) {
      cancelled(signal);
      canvas.width = Math.max(1, Math.round(image.naturalWidth * scale));
      canvas.height = Math.max(1, Math.round(image.naturalHeight * scale));
      const context = canvas.getContext("2d");
      if (!context)
        throw new Error("Image optimization is unavailable in this browser.");
      context.drawImage(image, 0, 0, canvas.width, canvas.height);
      for (const quality of [0.92, 0.85, 0.78]) {
        cancelled(signal);
        const blob = await new Promise<Blob | null>((resolve) =>
          canvas.toBlob(resolve, "image/webp", quality),
        );
        cancelled(signal);
        if (!blob || !["image/webp", "image/png"].includes(blob.type))
          throw new Error(
            "Image encoding is unavailable. Crop the image before attaching.",
          );
        if (blob.size <= maxBytes)
          return {
            image: await readImage(
              new File([blob], file.name, { type: blob.type }),
              signal,
              maxBytes,
            ),
            optimized: true,
          };
        if (blob.type === "image/png") break;
      }
    }
    throw new Error(
      `Cannot fit this image within ${imageSize(maxBytes)} without excessive quality loss. Crop it or increase the image limit in Settings → Conversations.`,
    );
  } finally {
    canvas.width = 0;
    canvas.height = 0;
  }
}
