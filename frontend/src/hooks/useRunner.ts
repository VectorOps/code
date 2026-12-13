import * as React from "react";
import { RunnerApi } from "../communication/runner-api";
import { RunnerConnection } from "../communication/websocket";
import { ExecutionSync } from "../communication/execution-sync";
import { SessionSync, type SessionList } from "../communication/session-sync";
import { object, text } from "../models/json";
import type { Json, Params } from "../models/json";
import type * as models from "../models/runner";
import * as chatInput from "../models/chat-input";
import {
  emptyHistory,
  type HistoryWindow,
} from "../communication/history-sync";
import {
  defaultHistoryLimits,
  type HistoryLimits,
} from "../models/history-limits";

export function useRunner(
  initial: models.ConnectionSettings,
  historyLimits: HistoryLimits = defaultHistoryLimits,
) {
  const [settings, setSettings] = React.useState(initial);
  const [api, setApi] = React.useState<RunnerApi>();
  const [status, setStatus] = React.useState("Disconnected");
  const [error, setError] = React.useState("");
  const [workflows, setWorkflows] = React.useState<models.Workflow[]>([]);
  const [sessionList, setSessionList] = React.useState<SessionList>({
    sessions: [],
    hasMore: false,
    loading: false,
  });
  const sessionSync = React.useMemo(
    () => (api ? new SessionSync(api, setSessionList) : undefined),
    [api],
  );
  const [activitySessions, setActivitySessions] = React.useState<Set<string>>(
    () => new Set(),
  );
  const [selected, setSelected] = React.useState("");
  const [execution, setExecution] = React.useState<models.Execution>();
  const [roster, setRoster] = React.useState<{
    executionId: string;
    value: models.AgentRoster | null | undefined;
  }>();
  const [workflowStates, setWorkflowStates] = React.useState<
    Record<string, models.WorkflowState>
  >({});
  const [branching, setBranching] = React.useState<models.BranchAccepted>();
  const [history, setHistory] = React.useState<HistoryWindow>(emptyHistory);
  const [pending, setPending] = React.useState<models.InputRequest[]>([]);
  const [steering, setSteering] = React.useState<{
    address: models.InboxAddress;
    messages: models.InboxMessage[];
    count: number;
  }>();
  const [busy, setBusy] = React.useState(false);
  const selectedRef = React.useRef(selected);
  selectedRef.current = selected;
  const startKey = React.useRef({ signature: "", key: "" });
  const resumeKey = React.useRef({ execution: "", key: "" });
  const branchKey = React.useRef({ signature: "", key: "" });
  const branchOutcome = React.useRef("");
  const ready = React.useRef(false);
  const executionSync = React.useRef<ExecutionSync>(undefined);
  const refreshSelected = React.useRef(() => {});

  const removeExecution = React.useCallback(
    (executionId: string) => {
      sessionSync?.remove(executionId);
      setActivitySessions((previous) => {
        if (!previous.has(executionId)) return previous;
        const next = new Set(previous);
        next.delete(executionId);
        return next;
      });
      setBranching((previous) =>
        previous?.execution_id === executionId ? undefined : previous,
      );
      if (selectedRef.current === executionId) {
        selectedRef.current = "";
        executionSync.current?.invalidate();
        setSelected("");
        setExecution(undefined);
        setWorkflowStates({});
        setHistory(emptyHistory());
        setPending([]);
        setSteering(undefined);
      }
    },
    [sessionSync],
  );

  function connect(next: models.ConnectionSettings) {
    try {
      const nextApi = new RunnerApi(
        new RunnerConnection(next.endpoint, next.token),
      );
      setSettings(next);
      setApi(nextApi);
      setError("");
    } catch (reason) {
      setError(String(reason));
    }
  }

  React.useEffect(() => {
    if (initial.token) connect(initial);
  }, []);
  React.useEffect(() => {
    if (!api || !sessionSync) return;
    let alive = true;
    let generation = 0;
    const connection = api.connection;
    connection.onStatus = (value) => {
      if (value !== "Connected") {
        generation++;
        sessionSync.invalidate();
        executionSync.current?.invalidate();
        ready.current = false;
        setBranching(undefined);
      }
      if (alive) setStatus(value);
    };
    connection.onReady = () => {
      const currentGeneration = ++generation;
      const current = () => alive && generation === currentGeneration;
      void (async () => {
        if (!(await sessionSync.synchronize(current, selectedRef.current)))
          return;
        ready.current = true;
        refreshSelected.current();
        if (selectedRef.current)
          void sessionSync
            .refresh(selectedRef.current, current)
            .catch((reason) => {
              if (current()) setError(String(reason));
            });
        const list = await api.workflows(current);
        if (current()) {
          setWorkflows(list);
          setError("");
        }
      })().catch((reason) => {
        if (current()) setError(String(reason));
      });
    };
    connection.onEvent = (event) => {
      if (!alive) return;
      if (event.kind === "desktop.sessions.visibility") {
        const snapshot = object(event.visibility);
        if (
          typeof snapshot.revision === "number" &&
          Array.isArray(snapshot.hidden_execution_ids) &&
          snapshot.hidden_execution_ids.every((id) => typeof id === "string")
        )
          sessionSync.visibility(snapshot as models.SessionVisibility);
        return;
      }
      if (
        event.kind === "workflow.updated" ||
        event.kind === "agents.updated"
      ) {
        executionSync.current?.apply(event);
        return;
      }
      const eventExecution = text(event.execution_id);
      if (event.kind === "execution.deleted" && eventExecution) {
        removeExecution(eventExecution);
        return;
      }
      if (eventExecution && eventExecution !== selectedRef.current) {
        setActivitySessions((previous) =>
          previous.has(eventExecution)
            ? previous
            : new Set(previous).add(eventExecution),
        );
      }
      if (event.kind === "execution.updated") {
        sessionSync.apply(event);
      }
      if (
        event.kind === "execution.failed" &&
        event.execution_id === selectedRef.current
      )
        setError(text(event.error) || "Execution failed.");
      if (
        event.kind === "execution.branch_applied" ||
        event.kind === "execution.branch_failed"
      ) {
        const operation = text(event.operation_id);
        branchOutcome.current = JSON.stringify([event.execution_id, operation]);
        setBranching((previous) =>
          previous?.operation_id === operation &&
          previous.execution_id === event.execution_id
            ? undefined
            : previous,
        );
        if (
          event.kind === "execution.branch_failed" &&
          event.execution_id === selectedRef.current
        )
          setError(text(event.error) || "Branch preparation failed.");
      }
      executionSync.current?.apply(event);
    };
    connection.connect();
    return () => {
      alive = false;
      sessionSync.invalidate();
      ready.current = false;
      connection.close();
    };
  }, [api, sessionSync, removeExecution]);

  React.useEffect(() => {
    if (selected)
      setActivitySessions((previous) => {
        if (!previous.has(selected)) return previous;
        const next = new Set(previous);
        next.delete(selected);
        return next;
      });
  }, [selected]);

  React.useEffect(() => {
    setHistory(emptyHistory());
    setPending([]);
    setSteering(undefined);
    setExecution(undefined);
    setRoster(undefined);
    setWorkflowStates({});
    if (!api || !sessionSync || !selected) return;
    const sync = new ExecutionSync(
      api,
      selected,
      (view) => {
        if (!active()) return;
        setExecution(view.execution);
        setRoster((previous) =>
          previous?.executionId === selected &&
          previous.value === view.agentRoster
            ? previous
            : { executionId: selected, value: view.agentRoster },
        );
        setWorkflowStates(view.workflowStates ?? {});
        setHistory(view.history);
        setPending(view.pending);
        setSteering(view.steering);
      },
      historyLimits,
    );
    executionSync.current = sync;
    let alive = true;
    let timer: ReturnType<typeof setTimeout> | undefined;
    const active = () => alive && selectedRef.current === selected;
    async function refresh() {
      if (!active() || !ready.current) return;
      try {
        await sync.synchronize(active);
      } catch (reason) {
        if (active()) setError(String(reason));
      }
    }
    const trigger = () => {
      if (!timer)
        timer = setTimeout(() => {
          timer = undefined;
          void refresh();
        }, 150);
    };
    refreshSelected.current = trigger;
    if (ready.current) trigger();
    return () => {
      alive = false;
      sync.invalidate();
      clearTimeout(timer);
      if (executionSync.current === sync) executionSync.current = undefined;
      if (refreshSelected.current === trigger)
        refreshSelected.current = () => {};
    };
  }, [api, sessionSync, selected]);

  React.useEffect(() => {
    executionSync.current?.configureHistory(historyLimits);
  }, [historyLimits]);

  const followHistory = React.useCallback((following: boolean) => {
    executionSync.current?.followHistory(following);
  }, []);

  const trimHistory = React.useCallback((beforePosition: number) => {
    executionSync.current?.trimHistory(beforePosition);
  }, []);

  const loadOlderHistory = React.useCallback(async () => {
    const sync = executionSync.current;
    if (!sync || !ready.current) return;
    const current = () => ready.current && executionSync.current === sync;
    try {
      await sync.loadOlder(current);
    } catch (reason) {
      if (current()) setError(String(reason));
    }
  }, []);

  const loadWorkflowMetadata = React.useCallback(
    (executionId: string, ids: string[]) => {
      const sync = executionSync.current;
      const current = () =>
        ready.current &&
        executionSync.current === sync &&
        selectedRef.current === executionId;
      if (sync && current())
        void sync.loadWorkflowMetadata(ids, current).catch((reason) => {
          if (current()) setError(String(reason));
        });
    },
    [],
  );

  const loadMoreSessions = React.useCallback(
    async (includeHidden = false) => {
      if (!sessionSync || !ready.current) return false;
      try {
        return await sessionSync.loadMore(() => ready.current, includeHidden);
      } catch (reason) {
        if (ready.current) setError(String(reason));
        return false;
      }
    },
    [sessionSync],
  );

  const action = React.useCallback(
    async function action(
      operation: (api: RunnerApi) => Promise<void>,
    ): Promise<boolean> {
      if (!api) return false;
      setBusy(true);
      setError("");
      try {
        await operation(api);
        return true;
      } catch (reason) {
        setError(String(reason));
        return false;
      } finally {
        setBusy(false);
      }
    },
    [api],
  );
  const reply = React.useCallback(
    (request: models.InputRequest, response: Json, key: string) =>
      action(async (api) => {
        await api.respond(request, response, key);
      }),
    [action],
  );
  const steer = React.useCallback(
    (value: string) => {
      if (!api || !steering || !value.trim()) return Promise.resolve(false);
      return action(async (client) => {
        await client.sendSteering(
          steering.address,
          chatInput.chatMessage(value),
        );
      });
    },
    [action, api, steering],
  );

  const removeSteering = React.useCallback(
    (messageId: string) => {
      if (!steering) return Promise.resolve(false);
      return action(async (client) => {
        await client.removeSteering(steering.address, messageId);
      });
    },
    [action, steering],
  );

  const branch = React.useCallback(
    (stepId: string, branchAction: models.BranchAction) => {
      if (!selected) return Promise.resolve(false);
      return action(async (api) => {
        const signature = JSON.stringify([selected, stepId, branchAction]);
        if (branchKey.current.signature !== signature)
          branchKey.current = { signature, key: crypto.randomUUID() };
        const accepted = await api.branch(
          selected,
          stepId,
          branchAction,
          branchKey.current.key,
        );
        branchKey.current = { signature: "", key: "" };
        if (
          branchOutcome.current !==
          JSON.stringify([accepted.execution_id, accepted.operation_id])
        )
          setBranching(accepted);
      });
    },
    [action, selected],
  );

  function start(reference: string, input: Params, worktreeId?: string) {
    return action(async (api) => {
      const signature = JSON.stringify([reference, input, worktreeId]);
      if (startKey.current.signature !== signature)
        startKey.current = { signature, key: crypto.randomUUID() };
      const result = await api.start(
        reference,
        input,
        startKey.current.key,
        worktreeId,
      );
      setSelected(result.execution_id);
      startKey.current = { signature: "", key: "" };
    });
  }

  function resume() {
    if (!selected) return Promise.resolve(false);
    return action(async (api) => {
      if (resumeKey.current.execution !== selected)
        resumeKey.current = { execution: selected, key: crypto.randomUUID() };
      await api.resume(selected, resumeKey.current.key);
      resumeKey.current = { execution: "", key: "" };
    });
  }

  const deleteExecution = React.useCallback(
    (executionId: string) => {
      if (!executionId || !ready.current || busy) return Promise.resolve(false);
      return action(async (api) => {
        await api.deleteExecution(executionId);
        removeExecution(executionId);
      });
    },
    [action, busy, removeExecution],
  );

  const setSessionHidden = React.useCallback(
    (executionId: string, hidden: boolean) => {
      if (!ready.current || busy) return Promise.resolve(false);
      return action(async (api) => {
        const snapshot = await api.setSessionHidden(executionId, hidden);
        sessionSync?.visibility(snapshot);
      });
    },
    [action, busy, sessionSync],
  );

  return {
    api,
    settings,
    connect,
    status,
    error,
    dismiss: () => setError(""),
    workflows,
    sessions: sessionList.sessions,
    hasMoreSessions: sessionList.hasMore,
    sessionsLoading: sessionList.loading,
    loadMoreSessions,
    activitySessions,
    selected,
    select: setSelected,
    history,
    followHistory,
    trimHistory,
    loadOlderHistory,
    loadWorkflowMetadata,
    execution,
    agentRoster: roster?.executionId === selected ? roster.value : undefined,
    workflowStates,
    branching,
    pending,
    steering,
    busy,
    enabled: status === "Connected" && !busy,
    start,
    resume,
    deleteExecution,
    setSessionHidden,
    stop: () =>
      action(async (api) => {
        await api.stop(selected);
      }),
    reply,
    steer,
    removeSteering,
    branch,
  };
}
