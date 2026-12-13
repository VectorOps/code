import * as React from "react";
import type { Json } from "../models/json";
import * as models from "../models/runner";
import {
  projectedStep,
  workflowProjection,
  type WorkflowNode,
} from "../models/workflow-tree";
import { branchSuccessors, selectedHistory } from "../models/selected-history";
import { workflowMetadataIds } from "../models/workflow-metadata";
import {
  useSubagentHistory,
  type ReadAgentActivity,
  type ReadHistoryReferences,
  type ReadSubagentSpawns,
} from "../hooks/useSubagentHistory";
import {
  defaultHistoryLimits,
  type HistoryLimits,
} from "../models/history-limits";
import { activity, messageText } from "../models/activity";
import { StepFeed } from "../components/StepFeed";
import { DebugSteps } from "../components/DebugSteps";
import { useDebug } from "../components/Diagnostics";
import { defaultStepRegistry } from "../components/steps/defaults";
import type { StepActions, StepRegistry } from "../components/steps/registry";
import { ActivityDetails } from "../components/ActivityDetails";
import { Decision } from "../components/Decision";
import { SessionSidebar } from "../components/SessionSidebar";
import { Composer, type ComposerMode } from "../components/Composer";
import { WorkflowStats } from "../components/WorkflowStats";
import { SubagentsPanel } from "../components/SubagentsPanel";
import { DeleteWorkflow } from "../components/DeleteWorkflow";
import { WorktreeLabel } from "../components/Worktrees";
import { useConversationScroll } from "../hooks/useConversationScroll";
import { useImageAttachments } from "../hooks/useImageAttachments";
import { useDesktopSettings } from "../components/DesktopSettings";
import { requestImageBytes } from "../models/image-limits";
import * as chatInput from "../models/chat-input";
import type { PromptHistoryApi } from "../communication/prompt-history";
import type { FileSearchApi } from "../communication/file-search";
import { defaultToolFormatters } from "../components/tools/defaults";
import type { ToolFormatterFactory } from "../components/tools/factory";
import * as steps from "../models/steps";
import {
  FocusProvider,
  useFocusBlocker,
  useFocusRegion,
} from "../focus/FocusProvider";
type AgentView =
  | { kind: "debug" }
  | { kind: "step"; id: string; debugOnly: boolean; fromDebug: boolean };

type Inspector =
  | { kind: "debug" }
  | { kind: "activity"; id: string }
  | { kind: "decisions" }
  | { kind: "steering" }
  | { kind: "stats" }
  | { kind: "delete" }
  | { kind: "new" }
  | { kind: "settings" }
  | {
      kind: "subagents";
      workflowId?: string;
      entry?: models.LiveAgent;
      fromTree?: true;
      view?: AgentView;
    }
  | { kind: "workflow-permissions" }
  | { kind: "connection" };

type ComposerEdit = Omit<ComposerMode, "id" | "error" | "cancel"> & {
  value: string;
  imageLimit?: number;
  submit: (
    value: string,
    images: readonly chatInput.ImageInput[],
  ) => Promise<void>;
};
type StackedEdit = ComposerEdit & { id: string; scope: string; error: string };

const noActivity = new Set<string>();
const noWorkflows: models.Workflow[] = [];

function AgentActivity({
  node,
  history,
  actions,
  registry,
  active,
  execution,
  head,
  read,
  loadMetadata,
  states,
  context,
  view,
  onInspect,
}: {
  node: WorkflowNode;
  history: models.HistoryItem[];
  actions: StepActions;
  registry: StepRegistry;
  active: boolean;
  execution?: models.Execution;
  head?: string;
  read?: ReadAgentActivity;
  loadMetadata?: (executionId: string, ids: string[]) => void;
  states?: Record<string, models.WorkflowState>;
  context?: Parameters<typeof workflowProjection>[4];
  view?: AgentView;
  onInspect: (id: string, debugOnly: boolean) => void;
}) {
  const [loaded, setLoaded] = React.useState<{
    head: string;
    items: models.HistoryItem[];
  }>();
  const executionId = execution?.id;
  React.useEffect(() => {
    if (!read || !executionId || !head) return;
    let current = true;
    void read(executionId, head).then(
      (page) => {
        if (current) setLoaded({ head, items: page.items });
      },
      () => {
        if (current) setLoaded({ head, items: [] });
      },
    );
    return () => {
      current = false;
    };
  }, [read, executionId, head]);
  const activityHistory = React.useMemo(() => {
    if (!execution || !head || loaded?.head !== head || !loaded.items.length)
      return history;
    const items = [
      ...new Map(
        [...loaded.items, ...history].map((item) => [activity(item).id, item]),
      ).values(),
    ];
    return selectedHistory(items, {
      ...execution,
      root_workflow_id: node.id,
      checkpoint: { heads: { ...execution.checkpoint.heads, [node.id]: head } },
    });
  }, [execution, head, loaded, history, node.id]);
  React.useEffect(() => {
    if (!executionId || !loadMetadata) return;
    loadMetadata(
      executionId,
      workflowMetadataIds(
        activityHistory === history ? [] : activityHistory,
        [],
        node.id,
      ),
    );
  }, [executionId, loadMetadata, activityHistory, history, node.id]);
  const activityNode = React.useMemo(
    () =>
      activityHistory === history
        ? node
        : (workflowProjection(
            activityHistory,
            actions.pending,
            node.id,
            states,
            context,
          ).roots[0] ?? node),
    [activityHistory, history, node, actions.pending, states, context],
  );
  const inspect = React.useCallback(
    (id: string) => {
      const item = activityHistory.find((item) => activity(item).id === id);
      if (item) onInspect(id, activity(item).kind !== "llm.tool");
    },
    [activityHistory, onInspect],
  );
  const agentActions = React.useMemo(
    () => ({
      ...actions,
      inspect,
      branch: undefined,
      editInput: undefined,
      requestScope: "agent-",
    }),
    [actions, inspect],
  );
  if (view?.kind === "step") {
    const item = activityHistory.find((item) => activity(item).id === view.id);
    return (
      <ActivityDetails
        item={item}
        history={activityHistory}
        pending={actions.pending}
        tools={actions.tools}
        agentTarget={projectedStep([activityNode], view.id)?.agentTarget}
      />
    );
  }
  if (view?.kind === "debug") {
    return (
      <DebugSteps
        history={activityHistory.filter(
          (item) => activity(item).workflow === node.id,
        )}
        inspect={inspect}
      />
    );
  }
  return (
    <StepFeed
      root={activityNode}
      history={activityHistory}
      active={active}
      registry={registry}
      actions={agentActions}
    />
  );
}

export function Workspace({
  projectSetup,
  ...props
}: React.ComponentProps<typeof WorkspaceContent> & {
  projectSetup?: React.ReactNode;
}) {
  return (
    <FocusProvider scope={`${props.endpoint}/${props.selected}`}>
      <WorkspaceContent {...props} />
      {projectSetup}
    </FocusProvider>
  );
}

function WorkspaceContent({
  sessions,
  hasMoreSessions = false,
  sessionsLoading = false,
  onLoadMoreSessions,
  onSetSessionHidden,
  activitySessions = noActivity,
  workflows = noWorkflows,
  selected,
  onSelect,
  onCreate,
  history,
  execution,
  workflowStates,
  agentRoster,
  branching = false,
  pending,
  steering,
  status,
  endpoint,
  managedConnection = false,
  enabled,
  busy,
  onStop,
  onResume,
  onDelete,
  loadDiskUsage,
  readSubagentSpawns,
  loadWorkflowMetadata,
  readHistoryReferences,
  readAgentActivity,
  onReply,
  onSteer,
  onRemoveSteering,
  onBranch,
  allowBranchAfter,
  newSession,
  connection,
  settings,
  workflowPermissions,
  error,
  dismiss,
  hasOlder,
  historyLimits = defaultHistoryLimits,
  historyLoading = false,
  onLoadOlder,
  onHistoryFollowing,
  onHistoryTrim,
  stepRegistry = defaultStepRegistry,
  toolFormatters = defaultToolFormatters,
  promptHistory,
  fileSearch,
}: {
  toolFormatters?: ToolFormatterFactory;
  stepRegistry?: StepRegistry;
  sessions: models.Session[];
  hasMoreSessions?: boolean;
  sessionsLoading?: boolean;
  onLoadMoreSessions?: (includeHidden?: boolean) => Promise<boolean>;
  onSetSessionHidden?: (id: string, hidden: boolean) => Promise<boolean>;
  activitySessions?: Set<string>;
  workflows?: models.Workflow[];
  selected: string;
  onSelect: (id: string) => void;
  onCreate?: () => Promise<boolean>;
  history: models.HistoryItem[];
  execution?: models.Execution;
  workflowStates?: Record<string, models.WorkflowState>;
  agentRoster?: models.AgentRoster | null;
  branching?: boolean;
  pending: models.InputRequest[];
  steering?: {
    address: models.InboxAddress;
    messages: models.InboxMessage[];
    count: number;
  };
  status: string;
  endpoint: string;
  managedConnection?: boolean;
  enabled: boolean;
  busy: boolean;
  onStop: () => void | Promise<void>;
  onResume?: () => Promise<void>;
  onDelete?: (executionId: string) => Promise<boolean>;
  loadDiskUsage?: (executionId: string) => Promise<models.WorkflowDiskUsage>;
  readSubagentSpawns?: ReadSubagentSpawns;
  loadWorkflowMetadata?: (executionId: string, ids: string[]) => void;
  readHistoryReferences?: ReadHistoryReferences;
  readAgentActivity?: ReadAgentActivity;
  onReply: (
    request: models.InputRequest,
    response: Json,
    key: string,
  ) => Promise<boolean>;
  onSteer?: (value: string) => Promise<boolean>;
  onRemoveSteering?: (messageId: string) => Promise<boolean>;
  onBranch?: (id: string, action: models.BranchAction) => Promise<boolean>;
  allowBranchAfter?: StepActions["allowBranchAfter"];
  newSession: React.ReactNode;
  connection: React.ReactNode;
  settings?: React.ReactNode;
  workflowPermissions?: React.ReactNode;
  error: string;
  dismiss: () => void;
  hasOlder: boolean;
  historyLimits?: HistoryLimits;
  historyLoading?: boolean;
  onLoadOlder?: () => Promise<void>;
  onHistoryFollowing?: (following: boolean) => void;
  onHistoryTrim?: (beforePosition: number) => void;
  promptHistory?: PromptHistoryApi;
  fileSearch?: FileSearchApi;
}) {
  const [leftOpen, setLeftOpen] = React.useState(true);
  const debug = useDebug();
  const [requestedInspector, setInspector] = React.useState<Inspector | null>(
    null,
  );
  const canConfigure = !managedConnection || debug;
  const inspector =
    requestedInspector &&
    (requestedInspector.kind !== "debug" || debug) &&
    (requestedInspector.kind !== "connection" || canConfigure) &&
    (requestedInspector.kind !== "activity" ||
      debug ||
      history.some(
        (item) =>
          activity(item).id === requestedInspector.id &&
          activity(item).kind === "llm.tool",
      ))
      ? requestedInspector
      : null;
  React.useEffect(() => {
    if (requestedInspector && !inspector) setInspector(null);
  }, [requestedInspector, inspector]);
  const agent = inspector?.kind === "subagents" ? inspector : undefined;
  const activityAgent =
    agent?.entry ??
    agentRoster?.agents.find(
      (entry) => entry.workflow_id === agent?.workflowId,
    );
  const agentView =
    debug || (agent?.view?.kind === "step" && !agent.view.debugOnly)
      ? agent?.view
      : undefined;
  React.useEffect(() => {
    if (agent?.view && !agentView) setInspector({ ...agent, view: undefined });
  }, [agent, agentView]);
  const [drafts, setDrafts] = React.useState<Record<string, string>>({});
  const [edits, setEdits] = React.useState<StackedEdit[]>([]);
  const [historyError, setHistoryError] = React.useState("");
  const inspectorRef = React.useRef<HTMLElement>(null);
  const inspectorContent = React.useRef<HTMLDivElement>(null);
  const agentContent = React.useRef<HTMLDivElement>(null);
  const workspaceRef = useFocusRegion<HTMLElement>("workspace");
  useFocusBlocker(inspector !== null, true);
  const retry = React.useRef({ signature: "", key: "" });
  const current = React.useMemo(
    () => sessions.find((session) => session.execution_id === selected),
    [sessions, selected],
  );
  const currentName = models.workflowDisplayName(
    current?.reference ?? null,
    workflows,
    current?.name,
    current?.description,
  );
  const scope = `${endpoint}/${selected}`;
  const edit = edits.filter((item) => item.scope === scope).at(-1);
  const draft = edit?.value ?? drafts[scope] ?? "";
  const { value: desktopSettings } = useDesktopSettings();
  const agentHistory = useSubagentHistory({
    scope,
    history,
    execution: execution?.id === selected ? execution : undefined,
    hasOlder,
    activityWorkflow: activityAgent ? undefined : agent?.workflowId,
    readSpawns: readSubagentSpawns,
    readReferences: readHistoryReferences,
  });
  const { selected: conversationHistory, references, agents } = agentHistory;
  const liveAgents = React.useMemo(
    () =>
      new Map(agentRoster?.agents.map((entry) => [entry.workflow_id, entry])),
    [agentRoster],
  );
  const agentContext = React.useMemo(
    () => ({ references, subagents: agents, liveAgents }),
    [references, agents, liveAgents],
  );
  const successors = React.useMemo(
    () => branchSuccessors(history, execution),
    [history, execution],
  );
  const projection = React.useMemo(
    () =>
      workflowProjection(
        conversationHistory,
        pending,
        execution?.root_workflow_id ?? current?.root_workflow_id ?? undefined,
        workflowStates,
        agentContext,
      ),
    [
      conversationHistory,
      pending,
      execution?.root_workflow_id,
      current?.root_workflow_id,
      workflowStates,
      agentContext,
    ],
  );
  const activityRoot = React.useMemo(
    () =>
      agent?.workflowId
        ? workflowProjection(
            conversationHistory,
            pending,
            execution?.root_workflow_id ??
              current?.root_workflow_id ??
              undefined,
            workflowStates,
            { ...agentContext, includeCachedChildren: true },
          ).roots[0]
        : undefined,
    [
      agent?.workflowId,
      conversationHistory,
      pending,
      execution?.root_workflow_id,
      current?.root_workflow_id,
      workflowStates,
      agentContext,
    ],
  );
  const { chat: chatRequests, decisions } = projection;
  const feedRevision = React.useMemo(
    () => ({ history, conversationHistory, pending, historyLimits, hasOlder }),
    [history, conversationHistory, pending, historyLimits, hasOlder],
  );
  const feed = useConversationScroll(scope, feedRevision, {
    following: onHistoryFollowing,
    trim: onHistoryTrim,
    protected: inspector !== null,
  });
  const chat = chatRequests.length === 1 ? chatRequests[0] : undefined;
  const imageLimit = edit ? edit.imageLimit : requestImageBytes(chat?.payload);
  const imageMaxBytes = Math.min(
    desktopSettings.image_max_bytes,
    imageLimit ?? Infinity,
  );
  const attachments = useImageAttachments(edit?.id ?? scope, imageMaxBytes);
  const { discard, seed } = attachments;
  React.useEffect(() => {
    const expired = edits.filter((item) => item.scope !== scope);
    if (!expired.length) return;
    for (const item of expired) discard(item.id);
    setEdits((stack) => stack.filter((item) => item.scope === scope));
  }, [scope, edits, discard]);
  const canSteer = chatRequests.length === 0 && Boolean(steering);
  const messageError = chatInput.messageError(
    draft,
    attachments.images,
    edit
      ? edit.imageLimit
        ? "chat.message.v1"
        : "text"
      : chat
        ? (chat.request_type ?? "text")
        : undefined,
    edit ? imageLimit : imageMaxBytes,
  );
  const steeringError =
    !edit && canSteer && attachments.images.length
      ? "Steering messages support text only. Remove the images to send."
      : messageError;
  const inspectedItem = React.useMemo(
    () =>
      inspector?.kind === "activity"
        ? history.find((value) => activity(value).id === inspector.id)
        : undefined,
    [history, inspector],
  );
  const inspectionHistory =
    inspectedItem && conversationHistory.includes(inspectedItem)
      ? conversationHistory
      : history;
  const inspectedStep = inspectedItem
    ? steps.stepView(inspectedItem, inspectionHistory)
    : undefined;
  const inspectedTool =
    inspectedStep?.kind === "llm.tool"
      ? steps.toolDescription(
          inspectedStep,
          steps.approvalFor(inspectedStep, pending),
        )
      : undefined;
  const inspectorWidth =
    inspector?.kind === "settings" ||
    inspector?.kind === "workflow-permissions" ||
    (inspector?.kind === "subagents" && inspector.workflowId)
      ? 850
      : inspectedTool
        ? toolFormatters.resolve(inspectedTool).width
        : 420;

  const open = React.useCallback((next: Inspector) => {
    setInspector(next);
  }, []);
  const inspectAgentStep = React.useCallback(
    (id: string, debugOnly: boolean) => {
      if (!agent) return;
      open({
        ...agent,
        view: {
          kind: "step",
          id,
          debugOnly,
          fromDebug: agentView?.kind === "debug",
        },
      });
    },
    [agent, agentView?.kind, open],
  );
  const collapseSidebar = React.useCallback(
    () => setLeftOpen((value) => !value),
    [],
  );
  const advanced = React.useCallback(() => open({ kind: "new" }), [open]);
  const configure = React.useCallback(
    () => open({ kind: "connection" }),
    [open],
  );
  const inspect = React.useCallback(
    (id: string) => open({ kind: "activity", id }),
    [open],
  );
  const viewAgent = React.useCallback(
    (workflowId: string) => open({ kind: "subagents", workflowId }),
    [open],
  );
  const viewListedAgent = React.useCallback(
    (workflowId: string) =>
      open({
        kind: "subagents",
        workflowId,
        fromTree: true,
        entry: agentRoster?.agents.find(
          (entry) => entry.workflow_id === workflowId,
        ),
      }),
    [agentRoster, open],
  );

  const pushEdit = React.useCallback(
    (request: ComposerEdit, images: chatInput.ImageInput[]) => {
      const id = `composer-edit:${crypto.randomUUID()}`;
      seed(id, images);
      setEdits((stack) => [...stack, { ...request, id, scope, error: "" }]);
    },
    [scope, seed],
  );

  function popEdit(id: string) {
    discard(id);
    setEdits((stack) => stack.filter((item) => item.id !== id));
  }

  function updateEdit(
    id: string,
    changes: Pick<Partial<StackedEdit>, "value" | "error">,
  ) {
    setEdits((stack) =>
      stack.map((item) => (item.id === id ? { ...item, ...changes } : item)),
    );
  }

  const latestBranch = React.useRef(onBranch);
  React.useLayoutEffect(() => {
    latestBranch.current = onBranch;
  }, [onBranch]);

  const editInput = React.useCallback(
    (step: steps.StepView) => {
      const isChat = step.input.request_type === "chat.message.v1";
      pushEdit(
        {
          label: "Edit input",
          description:
            "Save on a new branch and continue automatically. Previous history is kept; external changes are not undone.",
          submitLabel: "Save and branch",
          progressLabel: "Submitting…",
          allowEmpty: !isChat && step.input.response_type !== "json",
          value: steps.inputEditValue(step),
          imageLimit: isChat
            ? requestImageBytes(step.input.payload)
            : undefined,
          submit: async (value, images) => {
            const response = steps.editedInputResponse(step, value, images);
            if (
              !(await latestBranch.current?.(step.id, {
                kind: "insert_input",
                response,
              }))
            ) {
              throw new Error(
                "Branch was not confirmed. Review the workflow error before retrying.",
              );
            }
          },
        },
        isChat ? chatInput.messageImages(step.output) : [],
      );
      setInspector(null);
    },
    [pushEdit],
  );

  const actions = React.useMemo(
    () => ({
      tools: toolFormatters,
      pending: decisions,
      enabled,
      reply: onReply,
      inspect,
      viewAgent,
      rootWorkflowId:
        execution?.root_workflow_id ?? current?.root_workflow_id ?? undefined,
      workflowFailed: (execution?.status ?? current?.status) === "failed",
      worktreeId: execution?.target?.worktree_id ?? undefined,
      branch: onBranch,
      editInput: onBranch ? editInput : undefined,
      allowBranchAfter,
      branchSuccessors: successors,
    }),
    [
      toolFormatters,
      decisions,
      enabled,
      onReply,
      inspect,
      viewAgent,
      onBranch,
      editInput,
      allowBranchAfter,
      successors,
      execution?.root_workflow_id,
      execution?.status,
      execution?.target?.worktree_id,
      current?.root_workflow_id,
      current?.status,
    ],
  );
  function close() {
    setInspector(null);
  }
  const agentStepId = agentView?.kind === "step" ? agentView.id : undefined;
  const returnsToDebug =
    agentView?.kind === "step" && agentView.fromDebug && debug;
  const agentBackLabel = agentView
    ? returnsToDebug
      ? "Back to Debug steps"
      : "Back to Agent activity"
    : agent?.workflowId && agent.fromTree
      ? "Back to Subagents"
      : undefined;
  function backFromAgentView() {
    open(
      agent && agentView
        ? { ...agent, view: returnsToDebug ? { kind: "debug" } : undefined }
        : { kind: "subagents" },
    );
  }
  React.useLayoutEffect(() => {
    const scroller = inspectorContent.current;
    if (!scroller) return;
    if (!agent?.workflowId || agentView) {
      scroller.scrollTop = 0;
      return;
    }
    const follow = () => {
      scroller.scrollTop = scroller.scrollHeight;
    };
    follow();
    if (typeof ResizeObserver === "undefined") return;
    const observer = new ResizeObserver(follow);
    observer.observe(scroller);
    if (agentContent.current) observer.observe(agentContent.current);
    return () => observer.disconnect();
  }, [inspector?.kind, agent?.workflowId, agentView]);
  React.useEffect(() => {
    if (inspector) inspectorRef.current?.focus({ preventScroll: true });
  }, [inspector?.kind, agent?.workflowId, agentView?.kind, agentStepId]);
  React.useEffect(() => {
    setInspector(null);
  }, [scope]);

  const create = React.useCallback(() => {
    if (!enabled) return;
    if (onCreate) {
      setInspector(null);
      void onCreate();
    } else open({ kind: "new" });
  }, [enabled, onCreate, open]);

  React.useEffect(() => {
    const keydown = (event: KeyboardEvent) => {
      if (
        event.defaultPrevented ||
        event.altKey ||
        !(event.metaKey || event.ctrlKey) ||
        event.key.toLowerCase() !== "n" ||
        event.isComposing ||
        event.keyCode === 229
      )
        return;
      event.preventDefault();
      if (event.repeat) return;
      if (event.shiftKey) open({ kind: "new" });
      else create();
    };
    document.addEventListener("keydown", keydown);
    return () => document.removeEventListener("keydown", keydown);
  }, [create, open]);

  async function send() {
    const images = attachments.images.flatMap((item) =>
      item.state === "ready" ? [item.image] : [],
    );
    if (edit) {
      if (!enabled || messageError) return;
      updateEdit(edit.id, { error: "" });
      try {
        await edit.submit(draft, images);
        popEdit(edit.id);
      } catch (reason) {
        updateEdit(edit.id, {
          error: reason instanceof Error ? reason.message : String(reason),
        });
      }
      return;
    }
    if (
      (!chat && !canSteer) ||
      (!draft.trim() && !attachments.images.length) ||
      !enabled ||
      steeringError
    )
      return;
    if (!chat) {
      const historyKey = crypto.randomUUID();
      if (onSteer && (await onSteer(draft))) {
        setDrafts((values) => ({
          ...values,
          [scope]: values[scope] === draft ? "" : values[scope],
        }));
        remember(draft, historyKey);
      }
      return;
    }
    const response = models.inputResponse(chat, draft, images);
    const submittedDraft = draft;
    const signature = JSON.stringify([scope, chat.request_id, response]);
    if (retry.current.signature !== signature)
      retry.current = { signature, key: crypto.randomUUID() };
    const key = retry.current.key;
    if (await onReply(chat, response, key)) {
      attachments.remove(
        attachments.images.map((image) => image.id),
        scope,
      );
      setDrafts((values) => ({
        ...values,
        [scope]: values[scope] === submittedDraft ? "" : values[scope],
      }));
      remember(submittedDraft, key);
    }
  }

  function remember(text: string, key: string) {
    if (!promptHistory || !text.trim()) return;
    void promptHistory.append(text, selected, key).then(
      () => setHistoryError(""),
      () =>
        setHistoryError(
          "Message sent, but prompt history could not be saved on the host.",
        ),
    );
  }

  return (
    <main className="workspace-shell" ref={workspaceRef}>
      <SessionSidebar
        key={endpoint}
        collapsed={!leftOpen}
        sessions={sessions}
        hasMore={hasMoreSessions}
        loading={sessionsLoading}
        loadMore={onLoadMoreSessions}
        activitySessions={activitySessions}
        workflows={workflows}
        selected={selected}
        status={status}
        select={onSelect}
        collapse={collapseSidebar}
        create={create}
        advanced={advanced}
        enabled={enabled}
        configure={canConfigure ? configure : undefined}
      />
      <section className="chat-workspace" aria-label="Conversation">
        <header className="session-header">
          <div>
            <h1>{current ? currentName : "Your workspace"}</h1>
            {execution?.target?.worktree_id && (
              <WorktreeLabel
                id={execution.target.worktree_id}
                path={execution.target.root}
              />
            )}
            {!current && (
              <span className="session-subtitle">
                Start a conversation to begin
              </span>
            )}
          </div>
          <div className="header-actions">
            {current && onSetSessionHidden && (
              <button
                type="button"
                className="quiet-button icon-button"
                aria-label={
                  current.hidden ? "Show in recent" : "Hide from recent"
                }
                title={current.hidden ? "Show in recent" : "Hide from recent"}
                disabled={!enabled || busy}
                onClick={() =>
                  void onSetSessionHidden(current.execution_id, !current.hidden)
                }
              >
                <svg
                  width="18"
                  height="18"
                  viewBox="0 0 24 24"
                  fill="none"
                  stroke="currentColor"
                  strokeWidth="1.7"
                  aria-hidden="true"
                >
                  {current.hidden ? (
                    <>
                      <path d="M2 12s3.5-7 10-7 10 7 10 7-3.5 7-10 7S2 12 2 12Z" />
                      <circle cx="12" cy="12" r="3" />
                    </>
                  ) : (
                    <>
                      <path d="m3 3 18 18M10 5.2A12 12 0 0 1 12 5c6.5 0 10 7 10 7a18 18 0 0 1-3 4M6 6a19 19 0 0 0-4 6s3.5 7 10 7a12 12 0 0 0 5-1" />
                      <path d="M9.9 9.9a3 3 0 0 0 4.2 4.2" />
                    </>
                  )}
                </svg>
              </button>
            )}
            {current && onDelete && (
              <button
                type="button"
                className="quiet-button icon-button"
                aria-label="Delete workflow"
                title="Delete workflow"
                disabled={!enabled || busy}
                onClick={() => open({ kind: "delete" })}
              >
                <svg
                  width="18"
                  height="18"
                  viewBox="0 0 24 24"
                  fill="none"
                  stroke="currentColor"
                  strokeWidth="1.7"
                  aria-hidden="true"
                >
                  <path d="M3 6h18M9 6V3h6v3M5 6l1 15h12l1-15M10 10v7m4-7v7" />
                </svg>
              </button>
            )}
            {current && (
              <button
                className="quiet-button icon-button"
                aria-label="Workflow stats"
                title="Workflow stats"
                onClick={() => open({ kind: "stats" })}
              >
                <svg
                  width="16"
                  height="16"
                  viewBox="0 0 24 24"
                  fill="none"
                  stroke="currentColor"
                  strokeWidth="1.7"
                  aria-hidden="true"
                >
                  <circle cx="12" cy="12" r="9" />
                  <path d="M12 11v6m0-10v1" />
                </svg>
              </button>
            )}
            {selected && decisions.length > 0 && (
              <button
                className="steering-queue-button"
                onClick={() => open({ kind: "decisions" })}
              >
                pending {decisions.length}
              </button>
            )}
            <button
              className="quiet-button icon-button"
              aria-label="Permissions"
              title="Workflow permissions"
              disabled={!selected || !workflowPermissions}
              onClick={() => open({ kind: "workflow-permissions" })}
            >
              <svg
                width="18"
                height="18"
                viewBox="0 0 24 24"
                fill="none"
                stroke="currentColor"
                strokeWidth="1.7"
                aria-hidden="true"
              >
                <path d="m12 3 8 3v5c0 5-8 10-8 10S4 16 4 11V6Z" />
                <path d="m8 11 3 3 5-5" />
              </svg>
            </button>
            <button
              className="quiet-button icon-button"
              aria-label="Settings"
              title="Workflow and app settings"
              onClick={() => open({ kind: "settings" })}
            >
              <svg
                width="18"
                height="18"
                viewBox="0 0 24 24"
                fill="none"
                stroke="currentColor"
                strokeWidth="1.7"
                aria-hidden="true"
              >
                <path d="m9 3-.5 2-2 1-2-.5-2 3 1.5 1.5v3L2.5 15l2 3 2-.5 2 1 .5 2h4l.5-2 2-1 2 .5 2-3-1.5-2v-3L20 8.5l-2-3-2 .5-2-1-.5-2Z" />
                <circle cx="11.5" cy="12" r="3" />
              </svg>
            </button>
            <button
              type="button"
              className="quiet-button icon-button"
              aria-label="Subagents"
              title="Subagents"
              disabled={!selected}
              onClick={() => open({ kind: "subagents" })}
            >
              <svg
                width="18"
                height="18"
                viewBox="0 0 24 24"
                fill="none"
                stroke="currentColor"
                strokeWidth="1.7"
                strokeLinecap="round"
                strokeLinejoin="round"
                aria-hidden="true"
              >
                <rect x="9" y="3" width="6" height="5" rx="1" />
                <path d="M12 8v5m-6 4v-4h12v4" />
                <rect x="3" y="17" width="6" height="4" rx="1" />
                <rect x="15" y="17" width="6" height="4" rx="1" />
              </svg>
            </button>
          </div>
        </header>
        {error && (
          <div role="alert" className="workspace-error">
            <span>{error}</span>
            <button className="quiet-button" onClick={dismiss}>
              Dismiss
            </button>
          </div>
        )}
        <div className="feed-controls">
          <span>{selected ? "Conversation and activity" : "Welcome"}</span>
          {selected && debug && (
            <button
              className="quiet-button"
              onClick={() => open({ kind: "debug" })}
            >
              Debug steps
            </button>
          )}
        </div>
        <div
          className="conversation-feed"
          ref={feed.viewport}
          role="region"
          aria-label="Conversation history"
        >
          {!selected ? (
            <div className="welcome-state" ref={feed.content}>
              <h2>What would you like to work on?</h2>
              <p>
                Start with your default workflow, or return to a conversation in
                the sidebar.
              </p>
              <button disabled={!enabled} onClick={create}>
                New conversation
              </button>
              <button
                className="quiet-button"
                onClick={() => open({ kind: "new" })}
              >
                Advanced
              </button>
            </div>
          ) : (
            <div className="feed-content" ref={feed.content}>
              {hasOlder && (
                <div className="history-boundary" ref={feed.boundary}>
                  <p>
                    Earlier steps are not loaded. Some loaded steps may be
                    hidden from chat.
                  </p>
                  {onLoadOlder && (
                    <button
                      className="quiet-button"
                      disabled={historyLoading || status !== "Connected"}
                      onClick={() => {
                        feed.pauseFollowing();
                        void onLoadOlder();
                      }}
                    >
                      {historyLoading
                        ? "Loading earlier steps…"
                        : `Load ${historyLimits.older} earlier steps`}
                    </button>
                  )}
                </div>
              )}
              <StepFeed
                key={scope}
                history={history}
                active={Boolean(current?.active)}
                registry={stepRegistry}
                actions={actions}
                projection={projection}
                onReview={feed.pauseFollowing}
              />
              {branching && (
                <p role="status">
                  Branch accepted. The workflow will continue automatically.
                </p>
              )}
              {current?.active && current.status === "running" && (
                <p className="running-indicator" role="status">
                  Running...
                </p>
              )}
            </div>
          )}
        </div>
        {feed.newActivity && (
          <button className="new-activity" onClick={feed.jumpToLatest}>
            New activity / Jump to latest
          </button>
        )}
        <Composer
          selected={Boolean(selected)}
          promptHistory={promptHistory}
          fileSearch={fileSearch}
          executionId={selected}
          scope={scope}
          session={current}
          history={history}
          pendingCount={decisions.length}
          steeringCount={steering?.count ?? 0}
          reviewSteering={() => open({ kind: "steering" })}
          ready={Boolean(chat || canSteer)}
          enabled={enabled}
          busy={busy}
          mode={edit && { ...edit, cancel: () => popEdit(edit.id) }}
          value={draft}
          images={attachments.images}
          attach={!edit || edit.imageLimit ? attachments.add : undefined}
          removeImage={(id) => attachments.remove([id])}
          attachmentError={attachments.error}
          messageError={steeringError}
          imageMaxBytes={imageMaxBytes}
          change={(value) => {
            if (edit) updateEdit(edit.id, { value, error: "" });
            else setDrafts((values) => ({ ...values, [scope]: value }));
          }}
          send={send}
          stop={onStop}
          resume={onResume}
          review={() => open({ kind: "decisions" })}
        />
        {historyError && (
          <p role="alert" className="prompt-history-error">
            {historyError}
          </p>
        )}
      </section>
      {inspector && (
        <button
          className="fixed inset-0 z-[19] cursor-default rounded-none border-0 p-0"
          style={{ background: "transparent" }}
          aria-label="Dismiss inspector"
          tabIndex={-1}
          onPointerDown={(event) => event.preventDefault()}
          onClick={(event) => {
            event.stopPropagation();
            close();
          }}
        />
      )}
      {inspector && (
        <aside
          className="work-inspector"
          style={{ width: `min(${inspectorWidth}px, 100vw)` }}
          ref={inspectorRef}
          tabIndex={-1}
          aria-label="Work inspector"
          onKeyDown={(event) => {
            if (event.key === "Escape") {
              event.stopPropagation();
              close();
            }
          }}
        >
          <div className="inspector-heading">
            <div className="inspector-title">
              {agent && agentBackLabel && (
                <button
                  type="button"
                  className="quiet-button icon-button"
                  aria-label={agentBackLabel}
                  title={agentBackLabel}
                  onClick={backFromAgentView}
                >
                  <svg
                    width="18"
                    height="18"
                    viewBox="0 0 24 24"
                    fill="none"
                    stroke="currentColor"
                    strokeWidth="1.7"
                    strokeLinecap="round"
                    strokeLinejoin="round"
                    aria-hidden="true"
                  >
                    <path d="m12 5-7 7 7 7M5 12h14" />
                  </svg>
                </button>
              )}
              <h2>
                {
                  {
                    activity: "Activity details",
                    debug: "Debug steps",
                    decisions: "Pending decisions",
                    steering: "Queued steering messages",
                    stats: "Workflow stats",
                    delete: "Delete workflow",
                    new: "Advanced new conversation",
                    connection: "Connection settings",
                    settings: "Settings",
                    subagents:
                      agentView?.kind === "step"
                        ? "Activity details"
                        : agentView?.kind === "debug"
                          ? "Debug steps"
                          : agent?.workflowId
                            ? "Agent activity"
                            : "Subagents",
                    "workflow-permissions": "Workflow permissions",
                  }[inspector.kind]
                }
              </h2>
            </div>
            <div className="inspector-actions">
              {debug && agent?.workflowId && !agentView && (
                <button
                  type="button"
                  className="quiet-button"
                  onClick={() => open({ ...agent, view: { kind: "debug" } })}
                >
                  Debug steps
                </button>
              )}
              <button
                type="button"
                className="quiet-button icon-button"
                onClick={close}
                aria-label="Close inspector"
                title="Close inspector"
              >
                <svg
                  width="18"
                  height="18"
                  viewBox="0 0 24 24"
                  fill="none"
                  stroke="currentColor"
                  strokeWidth="1.7"
                  strokeLinecap="round"
                  aria-hidden="true"
                >
                  <path d="m6 6 12 12M6 18 18 6" />
                </svg>
              </button>
            </div>
          </div>
          <div
            className={`inspector-content${agent?.workflowId && !agentView ? " agent-history-scroll" : ""}`}
            ref={inspectorContent}
          >
            {inspector.kind === "debug" && (
              <DebugSteps history={history} actions={actions} />
            )}
            {inspector.kind === "new" && newSession}
            {inspector.kind === "connection" && (
              <>
                <p role="status">{status}</p>
                {connection}
              </>
            )}
            {inspector.kind === "settings" && settings}
            {inspector.kind === "subagents" && (
              <div className="agent-history-content" ref={agentContent}>
                <SubagentsPanel
                  key={scope}
                  execution={execution?.id === selected ? execution : undefined}
                  session={current}
                  fallbackName={models.workflowDisplayName(
                    current?.reference ?? null,
                    workflows,
                  )}
                  root={
                    !execution || execution.id === selected
                      ? activityRoot
                      : undefined
                  }
                  states={workflowStates}
                  history={conversationHistory}
                  pending={pending}
                  loading={Boolean(
                    inspector.workflowId && !agentView && agentHistory.loading,
                  )}
                  failed={Boolean(
                    inspector.workflowId && !agentView && agentHistory.failed,
                  )}
                  workflowId={inspector.workflowId}
                  roster={agentRoster}
                  activityAgent={activityAgent}
                  open={(entry) => viewListedAgent(entry.workflow_id)}
                  renderActivity={(node, selectedHistory) => (
                    <AgentActivity
                      key={node.id}
                      node={node}
                      history={selectedHistory}
                      active={Boolean(current?.active)}
                      registry={stepRegistry}
                      execution={
                        execution?.id === selected ? execution : undefined
                      }
                      head={execution?.checkpoint.heads[node.id]}
                      read={readAgentActivity}
                      loadMetadata={loadWorkflowMetadata}
                      states={workflowStates}
                      context={agentContext}
                      view={agentView}
                      onInspect={inspectAgentStep}
                      actions={
                        inspector.fromTree
                          ? { ...actions, viewAgent: viewListedAgent }
                          : actions
                      }
                    />
                  )}
                />
              </div>
            )}
            {inspector.kind === "workflow-permissions" && workflowPermissions}
            {inspector.kind === "stats" && current && (
              <WorkflowStats
                key={scope}
                session={current}
                loadDiskUsage={loadDiskUsage}
                workflowId={
                  execution?.root_workflow_id ?? current.root_workflow_id
                }
              />
            )}
            {inspector.kind === "delete" && current && onDelete && (
              <DeleteWorkflow
                key={scope}
                executionId={current.execution_id}
                name={currentName}
                enabled={enabled && !busy}
                blocked={
                  branching ||
                  ["running", "starting", "stopping"].includes(current.status)
                }
                remove={onDelete}
                cancel={close}
              />
            )}
            {inspector.kind === "activity" && (
              <ActivityDetails
                item={inspectedItem}
                history={inspectionHistory}
                pending={pending}
                tools={toolFormatters}
                agentTarget={
                  steps.isAgentTargetTool(inspectedTool?.name) && inspectedStep
                    ? projectedStep(projection.roots, inspectedStep.id)
                        ?.agentTarget
                    : undefined
                }
              />
            )}
            {inspector.kind === "decisions" &&
              (decisions.length ? (
                decisions.map((request) => (
                  <Decision
                    key={`${endpoint}/${request.execution_id}/${request.request_id}`}
                    request={request}
                    disabled={!enabled}
                    value={drafts[`${scope}/${request.request_id}`] || ""}
                    change={(value) =>
                      setDrafts((values) => ({
                        ...values,
                        [`${scope}/${request.request_id}`]: value,
                      }))
                    }
                    reply={(response, key) => onReply(request, response, key)}
                  />
                ))
              ) : (
                <p>
                  No pending decisions. This view updates as the workflow runs.
                </p>
              ))}
            {inspector.kind === "steering" &&
              (steering?.messages.length ? (
                steering.messages.map((message) => (
                  <article className="steering-message" key={message.id}>
                    <p>{messageText(message.payload)}</p>
                    <small>{message.created_at}</small>
                    {onRemoveSteering && (
                      <button
                        type="button"
                        className="quiet-button"
                        disabled={!enabled || busy}
                        onClick={() => void onRemoveSteering(message.id)}
                      >
                        Remove
                      </button>
                    )}
                  </article>
                ))
              ) : (
                <p>No queued steering messages.</p>
              ))}
          </div>
        </aside>
      )}
    </main>
  );
}
