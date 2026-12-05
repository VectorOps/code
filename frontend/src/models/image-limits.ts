import { object, type Json } from "./json";

export const legacyImageBytes = 786432;
export const maximumImageBytes = 3 * 1024 * 1024;
export const defaultImageBytes = 2 * 1024 * 1024;
export const maximumMessageBytes = 7 * 1024 * 1024;

export function requestImageBytes(payload: Json | undefined): number {
  const bytes = object(payload).max_image_bytes;
  return typeof bytes === "number" && Number.isSafeInteger(bytes) && bytes >= 3
    ? Math.min(maximumImageBytes, Math.floor(bytes / 3) * 3)
    : legacyImageBytes;
}

export function imageSize(bytes: number): string {
  return bytes >= 1024 * 1024
    ? `${Number((bytes / (1024 * 1024)).toFixed(2))} MiB`
    : `${Number((bytes / 1024).toFixed(1))} KiB`;
}

export function encodedImageBytes(data: string): number {
  return (
    (data.length / 4) * 3 -
    (data.endsWith("==") ? 2 : data.endsWith("=") ? 1 : 0)
  );
}
