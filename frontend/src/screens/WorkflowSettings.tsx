import { DebugOnly } from "../components/Diagnostics";
import * as React from "react";
import { ConfigurationApi } from "../communication/configuration-api";
import type { ConfigurationSnapshot } from "../communication/configuration-api";
import type { RunnerApi } from "../communication/runner-api";
import * as controls from "../components/SettingsControls";
import { WorkflowSelect } from "../components/WorkflowSelect";
import { SettingsIcon } from "../components/SettingsIcon";
import { object } from "../models/json";
import type { Json } from "../models/json";
import type { Workflow } from "../models/runner";

const prompts: controls.SettingDefinition[] = [
  {
    name: "system_prompt",
    label: "System prompt",
    multiline: true,
    allowEmpty: true,
    description:
      "Replace the built-in base prompt. Reset to use the built-in prompt.",
  },
  {
    name: "system_append",
    label: "Additional instructions",
    multiline: true,
    allowEmpty: true,
    description: "Append instructions to the base prompt.",
  },
];
const groups: {
  name: string;
  label: string;
  fields: controls.SettingDefinition[];
}[] = [
  {
    name: "agent",
    label: "Agent",
    fields: [
      {
        name: "tool_collection",
        label: "Agent tool collection",
        pattern: "[A-Za-z_][A-Za-z0-9_-]*",
        placeholder: "agent",
      },
      ...prompts,
    ],
  },
  {
    name: "helper",
    label: "Helper",
    fields: [
      {
        name: "thinking_level",
        label: "Helper thinking level",
        placeholder: "Inherit shared defaults",
      },
      {
        name: "temperature",
        label: "Helper temperature",
        numeric: true,
        min: 0,
        max: 2,
        step: "any",
      },
      {
        name: "max_rounds",
        label: "Maximum rounds",
        numeric: true,
        min: 1,
        step: 1,
        placeholder: "30",
      },
      {
        name: "tool_collection",
        label: "Helper tool collection",
        pattern: "[A-Za-z_][A-Za-z0-9_-]*",
        placeholder: "helper",
      },
      ...prompts,
    ],
  },
];

const workflowSettings = "components.workflows";
const coordinatorSettings = "components.tools.collections.coordinator.config";
const oneShotReferences = `${coordinatorSettings}.run_agent.references`;
const persistentReferences = `${coordinatorSettings}.start_agent.references`;
const defaultOneShot = ["builtin:helper"];
const defaultPersistent = ["builtin:subagent"];
const coordinatorLists = [
  {
    name: oneShotReferences,
    persistent: false,
    label: "One-shot workflows",
    help: "Workflows the coordinator can run once. An empty list disables one-shot delegation.",
    unsetNote: "Not configured. Inherits Allowed agents.",
  },
  {
    name: persistentReferences,
    persistent: true,
    label: "Persistent subagents",
    help: "Workers the coordinator can keep across tasks. An empty list disables persistent delegation.",
    unsetNote: "Not configured. The built-in default is builtin:subagent.",
  },
];

function isPersistent(descriptor: Workflow["descriptor"]): boolean {
  return descriptor.agent_task_schema != null;
}

function message(reason: unknown) {
  return reason instanceof Error ? reason.message : "Request failed.";
}

export function WorkflowSettings({ api: runner }: { api: RunnerApi }) {
  const api = React.useMemo(
    () => new ConfigurationApi(runner.connection),
    [runner],
  );
  const [snapshot, setSnapshot] = React.useState<ConfigurationSnapshot>();
  const [coordinator, setCoordinator] = React.useState<
    Record<string, ConfigurationSnapshot>
  >({});
  const [workflows, setWorkflows] = React.useState<Workflow[]>([]);
  const [discoveryError, setDiscoveryError] = React.useState("");
  const [discovering, setDiscovering] = React.useState(false);
  const [busy, setBusy] = React.useState(true);
  const [error, setError] = React.useState("");
  const [notice, setNotice] = React.useState("");
  const generation = React.useRef(0);
  const discoveryGeneration = React.useRef(0);

  async function discover() {
    const current = ++discoveryGeneration.current;
    setDiscovering(true);
    setDiscoveryError("");
    try {
      const next = await runner.workflows(
        () => current === discoveryGeneration.current,
      );
      if (current === discoveryGeneration.current) setWorkflows(next);
    } catch (reason) {
      if (current === discoveryGeneration.current)
        setDiscoveryError(
          `Workflow discovery unavailable. Existing selections are preserved. ${message(reason)}`,
        );
    } finally {
      if (current === discoveryGeneration.current) setDiscovering(false);
    }
  }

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
      const [next, ...delegation] = await Promise.all([
        api.get(workflowSettings),
        ...coordinatorLists.map(({ name }) => api.get(name)),
      ]);
      if (current !== generation.current) return;
      setSnapshot(next);
      setCoordinator(
        Object.fromEntries(
          coordinatorLists.map(({ name }, index) => [name, delegation[index]]),
        ),
      );
      setNotice(success);
    } catch (reason) {
      if (current === generation.current)
        setError(
          `${applied ? "Change applied, but reloading failed." : operation ? "The change could not be confirmed." : "Unable to load workflow settings."} Refresh before retrying. ${message(reason)}`,
        );
    } finally {
      if (current === generation.current) setBusy(false);
    }
  }

  React.useEffect(() => {
    setSnapshot(undefined);
    setCoordinator({});
    setWorkflows([]);
    void load();
    void discover();
    return () => {
      generation.current++;
      discoveryGeneration.current++;
    };
  }, [api, runner]);

  function apply(name: string, label: string, value: Json, permanent: boolean) {
    return load(
      () => api.set(name, value, permanent),
      `${label} applied as a ${permanent ? "permanent" : "temporary"} override.`,
    );
  }

  function reset(name: string, label: string) {
    return load(() => api.reset(name), `${label} reset to startup TOML.`);
  }

  function applyDelegation(
    setting: (typeof coordinatorLists)[number],
    previous: string[],
    value: string[],
    permanent: boolean,
  ) {
    return load(
      async () => {
        for (const reference of value) {
          if (previous.includes(reference)) continue;
          const descriptor =
            workflows.find(
              (workflow) => workflow.descriptor.reference === reference,
            )?.descriptor ?? (await runner.describeWorkflow(reference));
          if (isPersistent(descriptor) !== setting.persistent)
            throw new Error(
              `${reference} does not match ${setting.label.toLowerCase()}.`,
            );
        }
        await api.set(setting.name, value, permanent);
      },
      `${setting.label} applied as a ${permanent ? "permanent" : "temporary"} override.`,
    );
  }

  const values = object(snapshot?.value);
  const allowedAgents = object(values.agent).agents;
  return (
    <>
      <div className="settings-toolbar">
        <p>Defaults for new workflow runs.</p>
        <button
          className="settings-icon-button"
          title="Refresh settings and workflows"
          aria-label="Refresh settings"
          disabled={busy || discovering}
          onClick={() => {
            void load();
            void discover();
          }}
        >
          <SettingsIcon name="refresh" />
        </button>
      </div>
      {error && (
        <div className="error" role="alert">
          {error}
        </div>
      )}
      {notice && <p role="status">{notice}</p>}
      {busy && <p role="status">Loading workflow settings…</p>}
      {snapshot && (
        <>
          {snapshot.exists &&
            (snapshot.value === null ||
              typeof snapshot.value !== "object" ||
              Array.isArray(snapshot.value)) && (
              <div className="error" role="alert">
                Invalid workflow settings object. Inspect the configuration JSON
                below.
              </div>
            )}
          {groups.map((group) => (
            <fieldset key={group.name} disabled={busy}>
              <legend>{group.label}</legend>
              {group.name === "agent" && (
                <>
                  {discovering && <p role="status">Discovering workflows…</p>}
                  {discoveryError && <p role="alert">{discoveryError}</p>}
                  <AgentSelection
                    label="Allowed agents"
                    value={allowedAgents}
                    fallback={defaultOneShot}
                    unsetNote="Not configured. The built-in default is builtin:helper."
                    workflows={workflows}
                    apply={(value, permanent) =>
                      apply(
                        `${workflowSettings}.agent.agents`,
                        "Allowed agents",
                        value,
                        permanent,
                      )
                    }
                    reset={() =>
                      reset(
                        `${workflowSettings}.agent.agents`,
                        "Allowed agents",
                      )
                    }
                  />
                </>
              )}
              {group.fields.map((field) => (
                <controls.SettingField
                  key={field.name}
                  field={field}
                  value={object(values[group.name])[field.name]}
                  suggest={(prefix) =>
                    api.suggest(
                      `${workflowSettings}.${group.name}.${field.name}`,
                      prefix,
                    )
                  }
                  apply={(value, permanent) =>
                    apply(
                      `${workflowSettings}.${group.name}.${field.name}`,
                      field.label,
                      value,
                      permanent,
                    )
                  }
                  reset={() =>
                    reset(
                      `${workflowSettings}.${group.name}.${field.name}`,
                      field.label,
                    )
                  }
                />
              ))}
            </fieldset>
          ))}
          <fieldset disabled={busy}>
            <legend>Coordinator delegation</legend>
            <p>
              Applies to new coordinator runs. Enter a workflow reference to
              include a hidden workflow. The built-in Subagent uses the medium
              profile in LLM profiles.
            </p>
            {coordinatorLists.map((setting) => {
              const stored = coordinator[setting.name];
              const value = stored?.exists ? stored.value : undefined;
              const fallback = setting.persistent
                ? defaultPersistent
                : (workflowReferences(allowedAgents) ?? defaultOneShot);
              return (
                <AgentSelection
                  key={setting.name}
                  label={setting.label}
                  help={setting.help}
                  value={value}
                  fallback={fallback}
                  unsetNote={setting.unsetNote}
                  workflows={workflows.filter(
                    ({ descriptor }) =>
                      isPersistent(descriptor) === setting.persistent,
                  )}
                  allowReference
                  apply={(draft, permanent) =>
                    applyDelegation(
                      setting,
                      workflowReferences(value) ?? fallback,
                      draft,
                      permanent,
                    )
                  }
                  reset={() => reset(setting.name, setting.label)}
                />
              );
            })}
          </fieldset>
          <DebugOnly>
            {() => (
              <details>
                <summary>Configuration JSON</summary>
                <pre>
                  {snapshot.exists
                    ? JSON.stringify(snapshot.value, null, 2)
                    : "Not configured"}
                </pre>
              </details>
            )}
          </DebugOnly>
        </>
      )}
    </>
  );
}

function workflowReferences(value: Json | undefined): string[] | undefined {
  if (
    Array.isArray(value) &&
    value.every((item) => typeof item === "string") &&
    new Set(value).size === value.length
  )
    return value;
}

function AgentSelection({
  label,
  help,
  value,
  fallback,
  unsetNote,
  workflows,
  allowReference,
  apply,
  reset,
}: {
  label: string;
  help?: string;
  value: Json | undefined;
  fallback: string[];
  unsetNote: string;
  workflows: Workflow[];
  allowReference?: boolean;
  apply: (value: string[], permanent: boolean) => Promise<void>;
  reset: () => Promise<void>;
}) {
  const references = workflowReferences(value);
  const stored = value === undefined ? fallback : (references ?? []);
  const serialized = JSON.stringify(stored);
  const valid = value === undefined || references !== undefined;
  const [draft, setDraft] = React.useState<string[]>(stored);
  const [permanent, setPermanent] = React.useState(false);
  React.useEffect(() => {
    setDraft(JSON.parse(serialized) as string[]);
  }, [serialized]);

  return (
    <form
      className="settings-field"
      aria-label={`Edit ${label}`}
      onSubmit={(event) => {
        event.preventDefault();
        if (valid) void apply(draft, permanent);
      }}
    >
      <div className="settings-field-value">
        <WorkflowSelect
          value={draft}
          change={setDraft}
          workflows={workflows}
          label={label}
          help={help}
          allowReference={allowReference}
        />
        {!valid && (
          <p role="alert">
            Configured agents must be a list of unique workflow references.
            Reset to restore startup TOML.
          </p>
        )}
        {value === undefined && <small>{unsetNote}</small>}
      </div>
      <controls.SettingActions
        label={label}
        valid={valid}
        reset={reset}
        permanent={permanent}
        changeLifetime={setPermanent}
      />
    </form>
  );
}
