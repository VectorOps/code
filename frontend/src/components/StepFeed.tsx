import * as React from "react";
import type { HistoryItem, InputRequest } from "../models/runner";
import { object, text } from "../models/json";
import * as workflows from "../models/workflow-tree";
import type { WorkflowNode } from "../models/workflow-tree";
import {
  groupTools,
  defaultToolGrouping,
  type ToolGrouping,
} from "../models/tool-groups";
import { ToolGroup } from "./ToolGroup";
import { Decision } from "./Decision";
import type { StepActions, StepRegistry } from "./steps/registry";
import "./workflow.css";
import * as feedState from "./FeedState";
import { FocusRegion } from "../focus/FocusProvider";
import { StepBranchControls } from "./StepBranchControls";
import { WorktreeLabel } from "./Worktrees";
import { StatusIcon } from "./StatusIcon";
import * as presentation from "../models/workflow-display";
import { toolDescription, type StepView } from "../models/steps";
import { useDebug } from "./Diagnostics";
import { MarkdownDisclosure } from "./MarkdownDisclosure";
import { DebugSteps } from "./DebugSteps";

function displayStyle(
  display: presentation.WorkflowDisplay,
): React.CSSProperties | undefined {
  return display.bgcolor
    ? {
        backgroundColor: `color-mix(in srgb, ${display.bgcolor} 15%, var(--color-white))`,
      }
    : undefined;
}

function requestId(request: InputRequest, scope = "") {
  return `decision-${scope}${request.execution_id}-${request.request_id}`;
}

function InlineDecision({
  request,
  actions,
}: {
  request: InputRequest;
  actions: StepActions;
}) {
  const [value, setValue] = feedState.useDecisionDraft(request);
  return (
    <FocusRegion
      mode="protected"
      id={requestId(request, actions.requestScope)}
      tabIndex={-1}
      aria-label={`Input required: ${request.channel}`}
    >
      <Decision
        request={request}
        disabled={!actions.enabled}
        value={value}
        change={setValue}
        reply={(response, key) => actions.reply(request, response, key)}
      />
    </FocusRegion>
  );
}

function workflowFailureMessages(node: WorkflowNode): string[] {
  return node.entries.flatMap((entry) => {
    if ("entries" in entry) return workflowFailureMessages(entry);
    if (presentation.displayKind(entry) !== "status") return [];
    return [
      text(object(entry.outcome.error).message) || `${node.label} failed.`,
    ];
  });
}

function WorkflowBranch({
  node,
  registry,
  actions,
  active,
  grouping,
  display,
  launch,
}: {
  node: WorkflowNode;
  registry: StepRegistry;
  actions: StepActions;
  active: boolean;
  grouping: ToolGrouping;
  display: presentation.WorkflowDisplay;
  launch?: StepView;
}) {
  const requests = React.useMemo(
    () => workflows.workflowRequests(node),
    [node],
  );
  const [expanded, setExpanded] = feedState.useFeedExpansion(
    node.id,
    !display.hidden && requests.length > 0,
  );
  const signature = requests.map((request) => request.request_id).join("/");
  React.useEffect(() => {
    if (!display.hidden && signature) setExpanded(true);
  }, [display.hidden, signature, setExpanded]);
  const status = workflows.workflowStatus(
    node,
    active,
    requests.length,
    launch && toolDescription(launch).failed,
  );
  const worktreeId = workflows.workflowWorktree(node, actions.worktreeId);
  const attributes = {
    className: "workflow-branch feed-item",
    "data-history-position": node.spawn?.item.position,
    "data-history-key": `workflow:${node.id}`,
  };
  const failures = display.hidden ? workflowFailureMessages(node) : [];
  const Header = display.hidden ? "div" : "summary";
  const header = (
    <Header className="workflow-branch-header" style={displayStyle(display)}>
      <span>
        {node.label}
        {worktreeId && <WorktreeLabel id={worktreeId} />}
      </span>
      {status.status !== "completed" && (
        <span className="workflow-status">
          <StatusIcon {...status} label="Child workflow status" />
        </span>
      )}
      {failures.length > 0 && (
        <span className="workflow-branch-failure">{failures.join(" · ")}</span>
      )}
      {launch && (
        <button
          type="button"
          className="step-details-button workflow-launch-details"
          aria-label="View launch details"
          title="View launch details"
          onClick={(event) => {
            event.preventDefault();
            actions.inspect(launch.id);
          }}
        >
          <svg
            width="14"
            height="14"
            viewBox="0 0 24 24"
            fill="none"
            stroke="currentColor"
            strokeWidth="2"
            strokeLinecap="round"
            aria-hidden="true"
          >
            <circle cx="12" cy="12" r="9" />
            <path d="M12 11v5m0-8h.01" />
          </svg>
        </button>
      )}
    </Header>
  );
  if (display.hidden) return <div {...attributes}>{header}</div>;
  return (
    <details
      {...attributes}
      open={expanded}
      onToggle={(event) => setExpanded(event.currentTarget.open)}
    >
      {header}
      {expanded && (
        <>
          {node.spawn && (
            <StepBranchControls step={node.spawn} actions={actions} />
          )}
          <WorkflowContents
            node={node}
            registry={registry}
            actions={actions}
            active={active}
            grouping={grouping}
            display={display}
          />
        </>
      )}
    </details>
  );
}

function SubagentCard({
  node,
  actions,
  active,
  debugSteps,
}: {
  node: WorkflowNode;
  actions: StepActions;
  active: boolean;
  debugSteps?: React.ReactNode;
}) {
  const status = workflows.workflowStatus(
    node,
    active,
    workflows.workflowRequests(node).length,
  );
  const name = node.workflow?.name || "Subagent";
  return (
    <section
      className="tool-group agent-card feed-item"
      data-history-position={node.spawn?.item.position}
      data-history-key={`workflow:${node.id}`}
    >
      <MarkdownDisclosure
        message={
          node.agent?.initialTask ||
          "Initial task is not available in the loaded history."
        }
        label="task"
        heading={
          <>
            <strong>{node.label}</strong>
            {node.label !== name && <span>{name}</span>}
            <StatusIcon {...status} label="Child workflow status" />
            {actions.viewAgent && (
              <button
                type="button"
                className="quiet-button agent-text-toggle"
                onClick={() => actions.viewAgent?.(node.id)}
              >
                View activity
              </button>
            )}
          </>
        }
      >
        {debugSteps}
      </MarkdownDisclosure>
    </section>
  );
}

function WorkflowContents({
  node,
  registry,
  actions,
  active,
  grouping,
  display,
}: {
  node: WorkflowNode;
  registry: StepRegistry;
  actions: StepActions;
  active: boolean;
  grouping: ToolGrouping;
  display: presentation.WorkflowDisplay;
}) {
  const debug = useDebug();
  const inline = new Set<string>();
  const entries = React.useMemo(() => {
    const launches = new Set(
      node.entries.flatMap((entry) =>
        "entries" in entry && entry.launch ? [entry.launch.id] : [],
      ),
    );
    return node.entries.filter(
      (entry) =>
        "entries" in entry ||
        (!launches.has(entry.id) &&
          presentation.showsStep(display, entry) &&
          (entry.kind === "llm.tool" || registry.resolve(entry))) ||
        (!entry.agentInput &&
          node.requests.some((request) => request.request_id === entry.id)),
    );
  }, [node, registry, display]);
  const grouped = React.useMemo(
    () => groupTools(entries, actions.pending, grouping),
    [entries, actions.pending, grouping],
  );
  const failuresRecovered = React.useMemo(
    () => workflows.workflowFailuresRecovered(node),
    [node],
  );
  if (
    node.parent &&
    !display.hidden &&
    !entries.length &&
    !node.requests.length
  )
    return (
      <p className="workflow-empty">No steps to show in the loaded history.</p>
    );
  return (
    <>
      {grouped.map((entry) => {
        if ("steps" in entry)
          return (
            <div key={entry.id} style={displayStyle(display)}>
              <ToolGroup
                group={entry}
                registry={registry}
                actions={actions}
                failuresRecovered={failuresRecovered}
              />
            </div>
          );
        if ("entries" in entry) {
          if (entry.agent)
            return (
              <SubagentCard
                key={entry.id}
                node={entry}
                actions={actions}
                active={active}
                debugSteps={
                  debug ? (
                    <DebugSteps history={workflows.workflowRecords(entry)} />
                  ) : undefined
                }
              />
            );
          return (
            <WorkflowBranch
              key={entry.id}
              node={entry}
              registry={registry}
              actions={actions}
              active={active}
              grouping={grouping}
              launch={
                entry.launch && presentation.showsStep(display, entry.launch)
                  ? entry.launch
                  : undefined
              }
              display={presentation.resolveDisplay(
                entry.workflow,
                entry.label,
                display,
                entry.label,
                debug,
              )}
            />
          );
        }
        const request = entry.agentInput
          ? undefined
          : node.requests.find((value) => value.request_id === entry.id);
        if (
          request &&
          !(
            entry.kind === "llm.tool" &&
            request.request_type === "tool.approval.v1"
          )
        ) {
          inline.add(request.request_id);
          return (
            <React.Fragment key={`request:${entry.id}`}>
              <InlineDecision request={request} actions={actions} />
              <StepBranchControls step={entry} actions={actions} />
            </React.Fragment>
          );
        }
        const Component = registry.resolve(entry);
        if (Component) {
          if (request) inline.add(request.request_id);
          const entryActions =
            entry.input.steering === true
              ? {
                  ...actions,
                  branch: undefined,
                  inspect: () =>
                    actions.inspect(String(entry.input.source_step_id)),
                }
              : actions;
          return (
            <FocusRegion
              mode={request ? "protected" : undefined}
              className={`feed-item${display.bgcolor ? " workflow-colored" : ""}`}
              style={displayStyle(display)}
              data-history-position={
                entry.agentInput?.position ?? entry.item.position
              }
              data-history-key={entry.id}
              key={entry.id}
              id={
                request ? requestId(request, actions.requestScope) : undefined
              }
              tabIndex={request ? -1 : undefined}
            >
              {presentation.displayKind(entry) === "message" &&
                (!entry.agentInput || entry.agentInput.kind === "user") &&
                display.options.has("prefix_messages") && (
                  <div className="workflow-message-prefix">{display.label}</div>
                )}
              <Component
                debug={debug}
                step={entry}
                actions={entryActions}
                failuresRecovered={failuresRecovered}
              />
            </FocusRegion>
          );
        }
        return null;
      })}
      {node.requests
        .filter((request) => !inline.has(request.request_id))
        .map((request) => (
          <InlineDecision
            key={request.request_id}
            request={request}
            actions={actions}
          />
        ))}
    </>
  );
}

type FeedProps = {
  history: HistoryItem[];
  registry: StepRegistry;
  actions: StepActions;
  active: boolean;
  grouping?: ToolGrouping;
  projection?: workflows.WorkflowProjection;
  root?: WorkflowNode;
  onReview?: () => void;
};

export const StepFeed = React.memo(function StepFeed(props: FeedProps) {
  return (
    <feedState.FeedStateProvider
      requests={props.actions.pending}
      history={props.history}
    >
      <FeedContents {...props} />
    </feedState.FeedStateProvider>
  );
});

function FeedContents({
  history,
  registry,
  actions,
  active,
  grouping = defaultToolGrouping,
  projection,
  root,
  onReview,
}: FeedProps) {
  const debug = useDebug();
  const roots = React.useMemo(
    () =>
      root
        ? [root]
        : (projection?.roots ??
          workflows.workflowTree(history, actions.pending)),
    [root, history, actions.pending, projection],
  );
  const requests = React.useMemo(() => {
    const requests: {
      request: InputRequest;
      path: string;
      node: WorkflowNode;
      hidden: boolean;
    }[] = [];
    function collect(
      node: WorkflowNode,
      parent?: presentation.WorkflowDisplay,
      insideAgentCard = false,
    ) {
      const display = presentation.resolveDisplay(
        node.workflow,
        node.label,
        parent,
        node.label,
        debug,
      );
      requests.push(
        ...node.requests.map((request) => ({
          request,
          path: workflows.workflowPath(node),
          node,
          hidden: display.hidden || insideAgentCard,
        })),
      );
      node.entries.forEach((entry) => {
        if ("entries" in entry)
          collect(entry, display, insideAgentCard || Boolean(entry.agent));
      });
    }
    roots.forEach((root) => collect(root));
    return requests;
  }, [roots, debug]);
  const expand = feedState.useExpandWorkflows();
  const [reviewing, setReviewing] = React.useState<InputRequest | null>(null);
  const [hiddenReview, setHiddenReview] = React.useState<string | null>(null);
  React.useLayoutEffect(() => {
    if (!reviewing) return;
    const target = document.getElementById(
      requestId(reviewing, actions.requestScope),
    );
    if (!target) return;
    target.focus({ preventScroll: true });
    target.scrollIntoView?.({ block: "center", behavior: "smooth" });
    setReviewing(null);
  }, [reviewing, actions.requestScope]);
  function review(request: InputRequest, node: WorkflowNode, hidden: boolean) {
    onReview?.();
    if (hidden) {
      const id = requestId(request, actions.requestScope);
      setHiddenReview(id === hiddenReview ? null : id);
      if (id !== hiddenReview) setReviewing(request);
      return;
    }
    setHiddenReview(null);
    let ancestor: WorkflowNode | undefined = node;
    while (ancestor) {
      expand?.(ancestor.id, true);
      ancestor = ancestor.parent;
    }
    setReviewing(request);
  }
  return (
    <>
      {requests.length > 0 && (
        <aside
          className="workflow-attention"
          aria-label="Pending workflow decisions"
        >
          <strong role="status">Needs your input ({requests.length})</strong>
          {requests.map(({ request, path, node, hidden }) => {
            const open =
              hidden &&
              hiddenReview === requestId(request, actions.requestScope);
            return (
              <React.Fragment key={requestId(request, actions.requestScope)}>
                <div>
                  <span>
                    {request.channel}
                    <small>{path}</small>
                  </span>
                  <button
                    aria-expanded={hidden ? open : undefined}
                    onClick={() => review(request, node, hidden)}
                  >
                    {open ? "Close review" : "Review"}
                  </button>
                </div>
                {open && (
                  <section>
                    <InlineDecision request={request} actions={actions} />
                  </section>
                )}
              </React.Fragment>
            );
          })}
        </aside>
      )}
      {roots.map((node) => (
        <WorkflowContents
          key={node.id}
          node={node}
          registry={registry}
          actions={actions}
          active={active}
          grouping={grouping}
          display={presentation.resolveDisplay(
            node.workflow,
            node.label,
            undefined,
            node.label,
            debug,
          )}
        />
      ))}
      {!roots.length && (
        <p className="empty">
          No messages yet. Internal workflow activity is available in Debug
          steps.
        </p>
      )}
      {root && debug && (
        <DebugSteps
          history={history.filter(
            (item) => object(item.step).workflow_id === root.id,
          )}
        />
      )}
    </>
  );
}
