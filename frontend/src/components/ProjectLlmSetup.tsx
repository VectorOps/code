import * as React from "react";
import { createPortal } from "react-dom";
import { LlmSettingsApi } from "../communication/llm-settings-api";
import type { RunnerConnection } from "../communication/websocket";
import { useFocusBlocker } from "../focus/FocusProvider";
import { object, text } from "../models/json";
import "./project-llm-setup.css";

export function ProjectLlmSetup({
  connection,
  connected,
}: {
  connection?: RunnerConnection;
  connected: boolean;
}) {
  const api = React.useMemo(
    () => (connection ? new LlmSettingsApi(connection) : undefined),
    [connection],
  );
  const [prompt, setPrompt] = React.useState<{
    api: LlmSettingsApi;
    open: boolean;
  }>();

  React.useEffect(() => {
    if (!api || !connected || prompt?.api === api) return;
    let current = true;
    void api.get().then(
      (snapshot) => {
        if (!current || typeof snapshot?.exists !== "boolean") return;
        const settings = object(snapshot.value);
        const profiles = object(settings.profiles);
        const hasModel = [
          settings,
          ...Object.values(profiles).map(object),
        ].some((settings) => text(settings.model).trim());
        setPrompt({ api, open: !hasModel });
      },
      () => {},
    );
    return () => {
      current = false;
    };
  }, [api, connected, prompt]);

  if (!api || prompt?.api !== api || !prompt.open) return null;
  return (
    <SetupDialog
      api={api}
      connected={connected}
      dismiss={() => setPrompt({ ...prompt, open: false })}
    />
  );
}

function SetupDialog({
  api,
  connected,
  dismiss,
}: {
  api: LlmSettingsApi;
  connected: boolean;
  dismiss: () => void;
}) {
  const dialog = React.useRef<HTMLDialogElement>(null);
  const active = React.useRef(false);
  const id = React.useId();
  const [model, setModel] = React.useState("");
  const [saving, setSaving] = React.useState(false);
  const [error, setError] = React.useState("");
  useFocusBlocker(true, true);
  React.useLayoutEffect(() => {
    const element = dialog.current;
    active.current = true;
    element?.showModal();
    return () => {
      active.current = false;
      element?.close();
    };
  }, []);

  async function save(event: React.FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (saving || !connected || !model.trim()) return;
    setSaving(true);
    setError("");
    try {
      await api.set(null, "model", model.trim(), true);
      if (active.current) dismiss();
    } catch {
      if (active.current) {
        setError("Could not save the default model. Please try again.");
        setSaving(false);
      }
    }
  }

  return createPortal(
    <dialog
      ref={dialog}
      className="project-llm-setup"
      aria-labelledby={`${id}-title`}
      aria-describedby={`${id}-description`}
      onCancel={(event) => {
        event.preventDefault();
        if (!saving) dismiss();
      }}
      onKeyDown={(event) => event.stopPropagation()}
    >
      <h2 id={`${id}-title`}>Set up default model</h2>
      <p id={`${id}-description`}>
        Enter a default model as <code>provider/model</code>. This choice is
        saved for this project only.
      </p>
      <form onSubmit={save}>
        <fieldset disabled={saving}>
          <legend className="sr-only">Project model</legend>
          <label>
            Default model
            <input
              type="text"
              autoFocus
              required
              placeholder="provider/model"
              value={model}
              onChange={(event) => setModel(event.target.value)}
            />
          </label>
        </fieldset>
        <p>
          Configure strong, medium, and weak later in Settings → LLM profiles.
          Until overridden, they inherit the default model.
        </p>
        <p>
          Set up provider access separately in Settings → LLM authentication.
        </p>
        {!connected && (
          <p role="status">Waiting for the project to reconnect…</p>
        )}
        {error && (
          <p className="error" role="alert">
            {error}
          </p>
        )}
        <div className="project-llm-setup-actions">
          <button
            className="quiet-button"
            type="button"
            disabled={saving}
            onClick={dismiss}
          >
            Not now
          </button>
          <button
            type="submit"
            disabled={saving || !connected || !model.trim()}
          >
            {saving ? "Saving…" : "Save model"}
          </button>
        </div>
      </form>
    </dialog>,
    document.body,
  );
}
