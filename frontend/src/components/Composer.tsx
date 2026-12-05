import { useLayoutEffect, useRef, useState } from "react";
import type { HistoryItem, Session } from "../models/runner";
import * as chatInput from "../models/chat-input";
import { imageSize, legacyImageBytes } from "../models/image-limits";
import { ImageThumbnail } from "./ImageThumbnail";
import { ComposerUsage } from "./ComposerUsage";
import { PromptTextarea } from "./PromptTextarea";
import type { PromptHistoryApi } from "../communication/prompt-history";
import type { FileSearchApi } from "../communication/file-search";
import { useFocusCoordinator } from "../focus/FocusProvider";

type Activity = "send" | "stop" | "resume" | "review" | "idle";
type WorkflowState = Pick<
  Session,
  "status" | "active" | "pending_inputs" | "usage"
>;

export type ComposerMode = {
  id: string;
  label: string;
  description: string;
  submitLabel: string;
  progressLabel: string;
  allowEmpty?: boolean;
  error: string;
  cancel: () => void;
};

function workflowActivity(
  selected: boolean,
  ready: boolean,
  pendingCount: number,
  session?: WorkflowState,
): Activity {
  if (!selected) return "idle";
  if (session?.status === "stopping") return "stop";
  if (session?.status === "cancelled") return "resume";
  if (session?.status === "completed" || session?.status === "failed")
    return "idle";
  if (session?.active && session.status !== "paused") return "stop";
  if (ready) return "send";
  if (pendingCount > 0) return "review";
  return session?.status === "paused" ? "send" : "idle";
}

const activityLabels: Record<Activity, string> = {
  send: "Send message",
  stop: "Stop workflow",
  resume: "Start workflow",
  review: "Review pending input",
  idle: "No workflow action available",
};

const progressLabels: Record<Activity, string> = {
  send: "Sending message",
  stop: "Stopping workflow",
  resume: "Starting workflow",
  review: "Opening pending input",
  idle: "No workflow action available",
};

function ActivityIcon({ activity }: { activity: Activity }) {
  return (
    <svg
      width="20"
      height="20"
      viewBox="0 0 24 24"
      fill="currentColor"
      aria-hidden="true"
    >
      {activity === "stop" ? (
        <rect x="6" y="6" width="12" height="12" rx="1" />
      ) : (
        <path d="M8 5v14l11-7z" />
      )}
    </svg>
  );
}

export function Composer({
  selected,
  session,
  history = [],
  pendingCount,
  steeringCount = 0,
  reviewSteering,
  ready,
  enabled,
  busy,
  value,
  images = [],
  attach,
  removeImage,
  attachmentError = "",
  messageError = "",
  imageMaxBytes = legacyImageBytes,
  change,
  send,
  stop,
  resume,
  review,
  promptHistory,
  fileSearch,
  executionId,
  scope,
  mode,
}: {
  selected: boolean;
  session?: WorkflowState;
  history?: HistoryItem[];
  pendingCount: number;
  steeringCount?: number;
  reviewSteering?: () => void;
  ready: boolean;
  enabled: boolean;
  busy: boolean;
  value: string;
  images?: readonly chatInput.ImageAttachment[];
  attach?: (files: File[]) => void;
  removeImage?: (id: string) => void;
  attachmentError?: string;
  messageError?: string;
  imageMaxBytes?: number;
  change: (value: string) => void;
  send: () => Promise<void>;
  stop?: () => void | Promise<void>;
  resume?: () => Promise<void>;
  review: () => void;
  promptHistory?: PromptHistoryApi;
  fileSearch?: FileSearchApi;
  executionId?: string;
  scope?: string;
  mode?: ComposerMode;
}) {
  const inFlight = useRef(false);
  const textarea = useRef<HTMLTextAreaElement>(null);
  const form = useRef<HTMLFormElement>(null);
  const picker = useRef<HTMLInputElement>(null);
  const coordinator = useFocusCoordinator();
  const [operating, setOperating] = useState<Activity | null>(null);
  const modeId = mode?.id;
  useLayoutEffect(() => {
    const input = textarea.current;
    if (!modeId || !input) return;
    input.focus({ preventScroll: true });
    input.setSelectionRange(input.value.length, input.value.length);
  }, [modeId]);
  const inputError = messageError || chatInput.messageError(value, images);
  const sendable =
    Boolean(mode?.allowEmpty || value.trim() || images.length) && !inputError;
  const activity = mode
    ? "send"
    : workflowActivity(selected, ready, pendingCount, session);
  const stopping = session?.status === "stopping";
  const acceptsMessage =
    ready && !stopping && (activity === "send" || activity === "stop");
  const callbacks = { send, stop, resume, review, idle: undefined };
  const available = selected && enabled && !busy && !operating && !stopping;
  function canAct(next: Activity) {
    return (
      available &&
      Boolean(callbacks[next]) &&
      (next === "send"
        ? (acceptsMessage || Boolean(mode)) && sendable
        : next === "stop"
          ? Boolean(session?.active)
          : next === activity)
    );
  }
  const displayedActivity = stopping ? "stop" : (operating ?? activity);
  const label = mode
    ? operating
      ? mode.progressLabel
      : mode.submitLabel
    : stopping
      ? progressLabels.stop
      : operating
        ? progressLabels[operating]
        : activityLabels[activity];
  const modeSubmitting = Boolean(mode && operating);

  function cancelMode() {
    if (!mode || inFlight.current) return;
    textarea.current?.focus({ preventScroll: true });
    mode.cancel();
  }

  async function submit(next: Activity = activity) {
    const callback = callbacks[next];
    if (!canAct(next) || !callback || inFlight.current) return;
    const recover =
      next === "send" && form.current
        ? coordinator?.captureComposerRecovery(form.current)
        : undefined;
    inFlight.current = true;
    setOperating(next);
    try {
      await callback();
      recover?.();
    } finally {
      inFlight.current = false;
      setOperating(null);
    }
  }

  return (
    <footer
      className={mode ? "composer-area composer-area--mode" : "composer-area"}
    >
      {!mode && pendingCount > 0 && (
        <button className="pending-banner" onClick={review}>
          {pendingCount} pending {pendingCount === 1 ? "response" : "responses"}{" "}
          / Review
        </button>
      )}
      <form
        ref={form}
        onKeyDown={(event) => {
          if (
            mode &&
            event.key === "Escape" &&
            !event.defaultPrevented &&
            !event.nativeEvent.isComposing &&
            event.nativeEvent.keyCode !== 229
          ) {
            event.preventDefault();
            cancelMode();
          }
        }}
        onSubmit={(event) => {
          event.preventDefault();
          void submit("send");
        }}
      >
        {mode && (
          <div className="composer-mode-header">
            <strong>{mode.label}</strong> {mode.description}
          </div>
        )}
        {images.length > 0 && (
          <ul className="composer-images" aria-label="Attached images">
            {images.map((item) => (
              <li key={item.id}>
                {item.state === "ready" && (
                  <ImageThumbnail
                    src={chatInput.imageSource(item.image)}
                    name={item.name}
                  />
                )}
                {item.state !== "ready" && <span>{item.name}</span>}
                {item.state === "preparing" && (
                  <span role="status">Preparing…</span>
                )}
                {item.state === "failed" && (
                  <span role="alert">{item.error}</span>
                )}
                {item.state === "ready" && item.optimized && (
                  <span>Optimized for upload</span>
                )}
                <button
                  type="button"
                  className="quiet-button composer-image-remove"
                  aria-label={`Remove ${item.name}`}
                  title={`Remove ${item.name}`}
                  disabled={modeSubmitting}
                  onClick={() => removeImage?.(item.id)}
                >
                  <svg
                    width="12"
                    height="12"
                    viewBox="0 0 24 24"
                    fill="none"
                    stroke="currentColor"
                    strokeWidth="2"
                    aria-hidden="true"
                  >
                    <path d="m6 6 12 12M6 18 18 6" />
                  </svg>
                </button>
              </li>
            ))}
          </ul>
        )}
        {(attachmentError || inputError) && (
          <p
            className="composer-image-error"
            role={
              images.some((item) => item.state === "preparing")
                ? "status"
                : "alert"
            }
          >
            {attachmentError || inputError}
          </p>
        )}
        {mode?.error && (
          <p className="composer-image-error" role="alert">
            {mode.error}
          </p>
        )}
        <label htmlFor="message-draft" className="sr-only">
          {mode?.label ?? "Message draft"}
        </label>
        <PromptTextarea
          inputRef={textarea}
          attach={modeSubmitting ? undefined : attach}
          selected={selected}
          readOnly={modeSubmitting}
          editMode={Boolean(mode)}
          value={value}
          change={change}
          historyApi={promptHistory}
          fileSearch={fileSearch}
          executionId={executionId}
          scope={modeId ?? scope}
          submit={() => void submit("send")}
        />
        <div className="composer-actions">
          {attach && (
            <>
              <input
                ref={picker}
                className="hidden"
                type="file"
                multiple
                accept={chatInput.imageAccept}
                aria-label="Choose images"
                disabled={!selected || modeSubmitting}
                onChange={(event) => {
                  const files = Array.from(event.currentTarget.files ?? []);
                  event.currentTarget.value = "";
                  if (files.length) attach(files);
                }}
              />
              <button
                type="button"
                className="quiet-button composer-attach"
                disabled={!selected || modeSubmitting}
                aria-label="Attach images"
                title={`Attach images (PNG, JPEG, GIF, WebP; optimized to ${imageSize(imageMaxBytes)} each)`}
                onClick={() => picker.current?.click()}
              >
                <svg
                  width="20"
                  height="20"
                  viewBox="0 0 24 24"
                  fill="none"
                  stroke="currentColor"
                  strokeWidth="1.7"
                  strokeLinecap="round"
                  strokeLinejoin="round"
                  aria-hidden="true"
                >
                  <path d="m21.44 11.05-9.19 9.19a6 6 0 0 1-8.49-8.49l9.19-9.19a4 4 0 0 1 5.66 5.66l-9.2 9.19a2 2 0 0 1-2.83-2.83l8.49-8.48" />
                </svg>
              </button>
            </>
          )}
          <span
            className="composer-help"
            role={operating ? "status" : undefined}
          >
            {mode
              ? modeSubmitting
                ? label
                : `Enter to save · Modifier+Enter for newline · Esc to cancel${fileSearch ? " · @ for files" : ""}`
              : operating
                ? `${progressLabels[operating]}…`
                : acceptsMessage
                  ? `Enter to send · Modifier+Enter for newline · Ctrl+R for history${fileSearch ? " · @ for files" : ""}`
                  : stopping
                    ? `${progressLabels.stop}…`
                    : activity === "stop"
                      ? "Draft freely while the workflow runs."
                      : activity === "resume"
                        ? "Start the stopped workflow to continue. Your draft will be kept."
                        : activity === "review"
                          ? "Review the pending input to continue."
                          : selected
                            ? "Draft freely. Sending is available when the workflow asks for input."
                            : "One conversation per top-level workflow."}
          </span>
          {!mode && steeringCount > 0 && reviewSteering && (
            <button
              type="button"
              className="steering-queue-button"
              aria-label={`${steeringCount} queued steering messages`}
              onClick={reviewSteering}
            >
              Steering · {steeringCount}
            </button>
          )}
          {!mode && selected && session && (
            <ComposerUsage session={session} history={history} />
          )}
          {mode && (
            <button
              type="button"
              className="quiet-button composer-mode-button"
              disabled={modeSubmitting}
              onClick={cancelMode}
            >
              Cancel
            </button>
          )}
          <button
            className={mode ? "composer-mode-button" : "composer-submit"}
            type={activity === "send" ? "submit" : "button"}
            onClick={activity === "send" ? undefined : () => void submit()}
            disabled={!canAct(activity)}
            aria-label={label}
            title={label}
            aria-busy={Boolean(operating) || busy || stopping}
          >
            {mode ? label : <ActivityIcon activity={displayedActivity} />}
          </button>
        </div>
      </form>
    </footer>
  );
}
