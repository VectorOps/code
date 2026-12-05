import * as React from "react";
import {
  ConfigurationApi,
  type ConfigurationSnapshot,
} from "../communication/configuration-api";
import type { RunnerApi } from "../communication/runner-api";
import { object, type Json } from "../models/json";
import * as controls from "./SettingsControls";
import { SettingsIcon } from "./SettingsIcon";

const fields: controls.SettingDefinition[] = [
  {
    name: "profile",
    label: "Safety LLM profile",
    pattern: "\\S+",
    placeholder: "weak (Runner default)",
    description:
      "Name an existing profile configured in LLM profiles. Configure its provider access in LLM authentication before enabling approval.",
  },
  {
    name: "timeout_seconds",
    label: "Safety timeout (seconds)",
    numeric: true,
    exclusiveMin: 0,
    step: "any",
    placeholder: "5 (Runner default)",
    description:
      "Positive total assessment deadline, including authentication.",
  },
  {
    name: "prompt",
    label: "Safety prompt",
    multiline: true,
    placeholder: "Runner's built-in conservative policy",
    description:
      "Replace the safety instructions with a nonblank policy. The built-in policy approves only clearly understood, non-sensitive, read-only operations. Reset restores startup TOML, or the built-in policy if no prompt is configured there.",
  },
];

function message(reason: unknown) {
  return reason instanceof Error ? reason.message : "Request failed.";
}

export function ToolSafetySettings({ api: runner }: { api: RunnerApi }) {
  const api = React.useMemo(
    () => new ConfigurationApi(runner.connection),
    [runner],
  );
  const [snapshot, setSnapshot] = React.useState<ConfigurationSnapshot>();
  const [busy, setBusy] = React.useState(true);
  const [error, setError] = React.useState("");
  const [notice, setNotice] = React.useState("");
  const generation = React.useRef(0);

  async function load(operation?: () => Promise<unknown>, success = "") {
    const current = ++generation.current;
    let applied = false;
    setBusy(true);
    setError("");
    setNotice("");
    try {
      if (operation) {
        await operation();
        applied = true;
      }
      if (current !== generation.current) return;
      const next = await api.get("tools.safety");
      if (current !== generation.current) return;
      setSnapshot(next);
      setNotice(success);
    } catch (reason) {
      if (current === generation.current) {
        setSnapshot(undefined);
        setError(
          `${applied ? "Change applied, but reloading failed." : operation ? "The change could not be confirmed." : "Unable to load tool safety settings."} Refresh before retrying. ${message(reason)}`,
        );
      }
    } finally {
      if (current === generation.current) setBusy(false);
    }
  }

  React.useEffect(() => {
    setSnapshot(undefined);
    void load();
    return () => {
      generation.current++;
    };
  }, [api]);

  function apply(name: string, label: string, value: Json, permanent: boolean) {
    return load(
      () => api.set(`tools.safety.${name}`, value, permanent),
      `${label} applied as a ${permanent ? "permanent" : "temporary"} override.`,
    );
  }

  function reset(name: string, label: string) {
    return load(
      () => api.reset(`tools.safety.${name}`),
      `${label} reset to startup TOML.`,
    );
  }

  const values = snapshot?.exists ? object(snapshot.value) : {};
  const invalidObject =
    snapshot?.exists &&
    (snapshot.value === null ||
      typeof snapshot.value !== "object" ||
      Array.isArray(snapshot.value));

  return (
    <section aria-label="LLM tool safety approval">
      <div className="settings-toolbar">
        <h4>LLM tool safety approval</h4>
        <button
          className="settings-icon-button"
          title="Refresh tool safety settings"
          aria-label="Refresh tool safety settings"
          disabled={busy}
          onClick={() => void load()}
        >
          <SettingsIcon name="refresh" />
        </button>
      </div>
      <p>
        Disabled by default. Let a model approve individual calls that would
        otherwise require human confirmation. This is not an extra check on
        calls already allowed by rules or global approve all, and cannot
        override mandatory denials. Errors, timeouts, and abstentions leave
        human confirmation required.
      </p>
      <p>
        Tool names, descriptions, and arguments are sent to the selected
        provider, without conversation history or tool results. Runner withholds
        recognizable sensitive input and inputs over 16 KiB, but detection is
        not complete. Model approval is not proof of safety or a sandbox.
      </p>
      <p>
        Settings apply to fresh assessments across this workspace. Recorded
        decisions are reused during recovery, even after disabling approval.
        Existing pending confirmations are not answered automatically.
      </p>
      {error && (
        <p role="alert" className="error">
          {error}
        </p>
      )}
      {notice && <p role="status">{notice}</p>}
      {busy && <p role="status">Loading tool safety settings…</p>}
      {snapshot && (
        <fieldset disabled={busy}>
          <legend>Safety assessment settings</legend>
          {invalidObject ? (
            <>
              <p role="alert">Tool safety settings must be an object.</p>
              <button
                onClick={() =>
                  void load(
                    () => api.reset("tools.safety"),
                    "Tool safety settings reset to startup TOML.",
                  )
                }
              >
                Reset tool safety settings to TOML
              </button>
            </>
          ) : (
            <>
              <EnabledField
                value={values.enabled}
                apply={(value, permanent) =>
                  apply("enabled", "LLM safety approval", value, permanent)
                }
                reset={() => reset("enabled", "LLM safety approval")}
              />
              {fields.map((field) => (
                <controls.SettingField
                  key={field.name}
                  field={field}
                  value={values[field.name]}
                  apply={(value, permanent) =>
                    apply(field.name, field.label, value, permanent)
                  }
                  reset={() => reset(field.name, field.label)}
                />
              ))}
            </>
          )}
        </fieldset>
      )}
    </section>
  );
}

function EnabledField({
  value,
  apply,
  reset,
}: {
  value: Json | undefined;
  apply: (value: boolean, permanent: boolean) => Promise<void>;
  reset: () => Promise<void>;
}) {
  const initial =
    value === undefined
      ? "false"
      : typeof value === "boolean"
        ? String(value)
        : "";
  const [draft, setDraft] = React.useState(initial);
  const [permanent, setPermanent] = React.useState(false);
  React.useEffect(() => setDraft(initial), [initial]);

  return (
    <form
      className="settings-field"
      aria-label="Edit LLM safety approval"
      onSubmit={(event) => {
        event.preventDefault();
        if (draft) void apply(draft === "true", permanent);
      }}
    >
      <label>
        LLM safety approval
        <select
          value={draft}
          onChange={(event) => setDraft(event.target.value)}
        >
          {initial === "" && <option value="">Invalid configured value</option>}
          <option value="false">Disabled</option>
          <option value="true">Enabled</option>
        </select>
      </label>
      <div className="settings-field-value">
        <small>
          Configured:{" "}
          {value === undefined
            ? "Not configured (disabled by default)"
            : JSON.stringify(value)}
        </small>
        <controls.SettingActions
          label="LLM safety approval"
          valid={Boolean(draft)}
          permanent={permanent}
          changeLifetime={setPermanent}
          reset={reset}
        />
      </div>
    </form>
  );
}
