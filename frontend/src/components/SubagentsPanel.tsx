import type { ReactNode } from "react";
import type * as runner from "../models/runner";
import * as tree from "../models/workflow-tree";
import { StatusIcon } from "./StatusIcon";

function AgentRow({
  name,
  description,
  status,
  open,
}: {
  name: string;
  description?: string | null;
  status: ReturnType<typeof tree.workflowStatus>;
  open?: () => void;
}) {
  const contents = (
    <>
      <StatusIcon {...status} label="Workflow status" />
      <span className="subagent-row-copy">
        <strong>{name}</strong>
        {description && description !== name && <span>{description}</span>}
      </span>
    </>
  );
  return open ? (
    <button type="button" className="quiet-button subagent-row" onClick={open}>
      {contents}
    </button>
  ) : (
    <div className="subagent-row">{contents}</div>
  );
}

function ActiveChildren({
  parent,
  agents,
  pending,
  open,
}: {
  parent: string;
  agents: runner.LiveAgent[];
  pending: runner.InputRequest[];
  open: (agent: runner.LiveAgent) => void;
}) {
  const children = agents.filter(
    (entry) => entry.parent_workflow_id === parent,
  );
  if (!children.length) return null;
  return (
    <ul>
      {children.map((child) => (
        <li key={child.workflow_id}>
          <AgentRow
            name={child.name || child.reference}
            description={child.description}
            status={{
              status: pending.some(
                (request) => request.workflow_id === child.workflow_id,
              )
                ? "needs input"
                : child.status === "waiting"
                  ? "waiting for task"
                  : child.status,
            }}
            open={() => open(child)}
          />
          <ActiveChildren
            parent={child.workflow_id}
            agents={agents}
            pending={pending}
            open={open}
          />
        </li>
      ))}
    </ul>
  );
}

export function SubagentsPanel({
  execution,
  session,
  fallbackName,
  root,
  states,
  history,
  pending,
  loading,
  failed,
  workflowId,
  activityAgent,
  roster,
  open,
  renderActivity,
}: {
  execution?: runner.Execution;
  session?: runner.Session;
  fallbackName: string;
  root?: tree.WorkflowNode;
  states?: Record<string, runner.WorkflowState>;
  history: runner.HistoryItem[];
  pending: runner.InputRequest[];
  loading: boolean;
  failed: boolean;
  workflowId?: string;
  activityAgent?: runner.LiveAgent;
  roster?: runner.AgentRoster | null;
  open: (agent: runner.LiveAgent) => void;
  renderActivity?: (
    node: tree.WorkflowNode,
    history: runner.HistoryItem[],
  ) => ReactNode;
}) {
  const status = session?.status ?? execution?.status ?? "unknown";
  const rootId = execution?.root_workflow_id ?? session?.root_workflow_id;
  const workflow = root?.workflow ?? (rootId ? states?.[rootId] : undefined);
  const requestCount = pending.filter(
    (request) => request.workflow_id === rootId,
  ).length;
  const worker = workflowId
    ? (tree.workflowNode(root, workflowId) ??
      (activityAgent && {
        id: workflowId,
        label:
          activityAgent.description ||
          activityAgent.name ||
          activityAgent.reference,
        workflow: states?.[workflowId],
        entries: [],
        requests: [],
        status: "Unfinished",
      }))
    : undefined;

  return (
    <>
      {workflowId ? (
        <>
          {worker ? (
            <>
              <h3>{worker.label}</h3>
              {renderActivity?.(worker, history)}
            </>
          ) : (
            !loading && (
              <p>Agent activity is not available in the selected history.</p>
            )
          )}
        </>
      ) : (
        <ul className="subagent-tree" aria-label="Workflow tree">
          <li>
            <AgentRow
              name={workflow?.name || session?.name || fallbackName}
              description={workflow?.description ?? session?.description}
              status={
                requestCount
                  ? {
                      status: "needs input",
                      description: `Input required (${requestCount})`,
                    }
                  : { status }
              }
            />
            {rootId && roster && (
              <ActiveChildren
                parent={rootId}
                agents={roster.agents}
                pending={pending}
                open={open}
              />
            )}
            {rootId && roster === undefined && (
              <p role="status">Loading live subagents…</p>
            )}
            {rootId && roster === null && (
              <p role="status">
                Live subagents are unavailable from this Runner.
              </p>
            )}
            {rootId && roster?.agents.length === 0 && <p>No live subagents.</p>}
          </li>
        </ul>
      )}
      {loading && (
        <p role="status">Finding subagents in saved workflow history…</p>
      )}
      {failed && (
        <p role="status">Could not find subagents in saved workflow history.</p>
      )}
    </>
  );
}
