import type { ReactNode } from "react";
import { text } from "../models/json";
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
  node,
  active,
  open,
}: {
  node: tree.WorkflowNode;
  active: boolean;
  open?: (id: string) => void;
}) {
  const children = node.entries.filter(
    (entry): entry is tree.WorkflowNode =>
      "entries" in entry &&
      entry.status !== "Completed" &&
      entry.status !== "Failed" &&
      entry.status !== "Cancelled",
  );
  if (!children.length) return null;
  return (
    <ul>
      {children.map((child) => (
        <li key={child.id}>
          <AgentRow
            name={
              child.workflow?.name ||
              child.workflow?.definition_ref ||
              child.label
            }
            description={
              text(child.spawn?.operation.description).trim() ||
              child.subagent?.description ||
              child.workflow?.description
            }
            status={tree.workflowStatus(child, active, child.requests.length)}
            open={open ? () => open(child.id) : undefined}
          />
          <ActiveChildren node={child} active={active} open={open} />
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
  open?: (id: string) => void;
  renderActivity?: (
    node: tree.WorkflowNode,
    history: runner.HistoryItem[],
  ) => ReactNode;
}) {
  const active = session?.active === true;
  const status = session?.status ?? execution?.status ?? "unknown";
  const showChildren =
    status === "paused" ||
    (active && !["completed", "failed", "cancelled"].includes(status));
  const rootId = execution?.root_workflow_id ?? session?.root_workflow_id;
  const workflow = root?.workflow ?? (rootId ? states?.[rootId] : undefined);
  const requestCount = pending.filter(
    (request) => request.workflow_id === rootId,
  ).length;
  const worker = workflowId ? tree.workflowNode(root, workflowId) : undefined;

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
            {showChildren && root && (
              <ActiveChildren node={root} active={active} open={open} />
            )}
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
