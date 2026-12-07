import { useEffect, useMemo, useState, type ReactNode } from "react";
import { object, text } from "../models/json";
import type * as runner from "../models/runner";
import { selectedHistory } from "../models/selected-history";
import * as tree from "../models/workflow-tree";
import { StatusIcon } from "./StatusIcon";

export type ReadSubagentHistory = (
  executionId: string,
  beforeStepId: string,
  cursor?: string,
) => Promise<runner.HistoryPage>;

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
  hasOlder,
  readHistory,
  workflowId,
  open,
  back,
  renderActivity,
}: {
  execution?: runner.Execution;
  session?: runner.Session;
  fallbackName: string;
  root?: tree.WorkflowNode;
  states?: Record<string, runner.WorkflowState>;
  history: runner.HistoryItem[];
  pending: runner.InputRequest[];
  hasOlder: boolean;
  readHistory?: ReadSubagentHistory;
  workflowId?: string;
  open?: (id: string) => void;
  back?: () => void;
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
  const executionId = execution?.id;
  const before =
    (showChildren || workflowId) && hasOlder
      ? text(object(history[0]?.step).id)
      : "";
  const [older, setOlder] = useState<{
    before: string;
    items: runner.HistoryItem[];
    failed?: boolean;
  }>();
  useEffect(() => {
    if (!readHistory || !executionId || !before) return;
    let current = true;
    async function load(read: ReadSubagentHistory, id: string) {
      const items: runner.HistoryItem[] = [];
      let cursor: string | undefined;
      try {
        do {
          const page = await read(id, before, cursor);
          if (!current) return;
          items.push(...page.items);
          cursor = page.next_cursor ?? undefined;
        } while (cursor);
        setOlder({ before, items });
      } catch {
        if (current) setOlder({ before, items: [], failed: true });
      }
    }
    void load(readHistory, executionId);
    return () => {
      current = false;
    };
  }, [readHistory, executionId, before]);

  const selected = useMemo(() => {
    if (
      !execution ||
      !before ||
      older?.before !== before ||
      !older.items.length
    )
      return execution ? selectedHistory(history, execution) : history;
    return selectedHistory([...older.items, ...history], execution);
  }, [execution, before, older, history]);
  const fullRoot = useMemo(() => {
    if (
      !execution ||
      !before ||
      older?.before !== before ||
      !older.items.length
    )
      return root;
    return tree.workflowProjection(
      selected,
      pending,
      execution.root_workflow_id,
      states,
    ).roots[0];
  }, [execution, before, older, selected, pending, states, root]);
  const rootId = execution?.root_workflow_id ?? session?.root_workflow_id;
  const workflow =
    fullRoot?.workflow ?? (rootId ? states?.[rootId] : undefined);
  const requestCount = pending.filter(
    (request) => request.workflow_id === rootId,
  ).length;
  const worker = workflowId
    ? tree.workflowNode(fullRoot, workflowId)
    : undefined;
  const loading = Boolean(
    before && readHistory && executionId && older?.before !== before,
  );

  return (
    <>
      {workflowId ? (
        <>
          <button type="button" className="quiet-button" onClick={back}>
            Back to Subagents
          </button>
          {worker ? (
            <>
              <h3>{worker.label}</h3>
              {renderActivity?.(worker, selected)}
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
            {showChildren && fullRoot && (
              <ActiveChildren node={fullRoot} active={active} open={open} />
            )}
          </li>
        </ul>
      )}
      {loading && <p role="status">Loading earlier subagents…</p>}
      {before && older?.before === before && older.failed && (
        <p role="status">Earlier subagents could not be loaded.</p>
      )}
    </>
  );
}
