import { afterEach, expect, test, vi } from "vitest";
import { RunnerConnection } from "../src/communication/websocket";

afterEach(() => vi.unstubAllGlobals());

test("oversized requests fail before sending without disconnecting the socket", async () => {
  let socket!: FakeSocket;
  class FakeSocket {
    static OPEN = 1;
    readyState = 1;
    send = vi.fn();
    close = vi.fn();
    onmessage?: (message: { data: string }) => void;
    constructor() {
      socket = this;
    }
  }
  vi.stubGlobal("WebSocket", FakeSocket);
  const connection = new RunnerConnection("ws://localhost", "test");
  connection.connect();
  socket.onmessage?.({ data: JSON.stringify({ kind: "authenticated" }) });
  await expect(
    connection.request("input.reply", { image: "a".repeat(8 * 1024 * 1024) }),
  ).rejects.toThrow(/8 MiB/);
  await expect(
    connection.request("input.reply", { text: "😀".repeat(3 * 1024 * 1024) }),
  ).rejects.toThrow(/8 MiB/);
  expect(socket.send).not.toHaveBeenCalled();
  expect(socket.close).not.toHaveBeenCalled();
  const next = connection.request("ping");
  const packet = JSON.parse(socket.send.mock.calls[0][0]);
  socket.onmessage?.({
    data: JSON.stringify({ kind: "response", id: packet.id, result: "ok" }),
  });
  await expect(next).resolves.toBe("ok");
  connection.close();
});
