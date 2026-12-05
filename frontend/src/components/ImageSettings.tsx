import { useEffect, useState } from "react";
import { useDesktopSettings } from "./DesktopSettings";
import { maximumImageBytes } from "../models/image-limits";

export function ImageSettings() {
  const { value, ready, save } = useDesktopSettings();
  const [limit, setLimit] = useState(String(value.image_max_bytes / 1024));
  useEffect(
    () => setLimit(String(value.image_max_bytes / 1024)),
    [value.image_max_bytes],
  );
  const bytes = Number(limit) * 1024;
  const valid =
    limit.trim() !== "" &&
    Number.isSafeInteger(bytes) &&
    bytes >= 65536 &&
    bytes <= maximumImageBytes;
  return (
    <section aria-label="Image attachments">
      <h4>Image attachments</h4>
      <label>
        Image limit (KiB)
        <input
          type="number"
          min={64}
          max={maximumImageBytes / 1024}
          step="any"
          value={limit}
          disabled={!ready}
          onChange={(event) => setLimit(event.target.value)}
          aria-invalid={!valid}
        />
      </label>
      <button
        type="button"
        disabled={!ready || !valid || bytes === value.image_max_bytes}
        onClick={() => save({ image_max_bytes: bytes })}
      >
        Save image limit
      </button>
      <p>
        Default: 2048 KiB (2 MiB). Range: 64–3072 KiB. Saved on this host and
        applied to newly attached images. A conversation’s input contract may
        require a lower limit.
      </p>
      <p>
        Oversized still images are converted to WebP, preserving dimensions
        first, then resized only if needed. Animated images are not converted.
        Messages share a 7 MiB encoded budget.
      </p>
    </section>
  );
}
