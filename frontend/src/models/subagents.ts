import { object, text } from "./json";
import type { HistoryItem } from "./runner";

export type Subagent = {
  id: string;
  parentId: string;
  spawnId: string;
  description: string;
  worktreeId: string;
  persistent: boolean;
};

export function subagentSpawn(item: HistoryItem): Subagent | undefined {
  const step = object(item.step);
  const operation = object(step.operation);
  const id = text(operation.child_workflow_id);
  const parentId = text(step.workflow_id);
  const spawnId = text(step.id);
  if (operation.kind !== "workflow.spawn" || !id || !parentId || !spawnId)
    return;
  return {
    id,
    parentId,
    spawnId,
    description: text(operation.description).trim(),
    worktreeId: text(operation.worktree_id),
    persistent: operation.persistent_agent === true,
  };
}

export function subagentStatus(item: HistoryItem): string | undefined {
  const step = object(item.step);
  const operation = object(step.operation);
  const outcome = object(step.outcome).kind;
  if (operation.kind === "workflow.complete")
    return outcome === "failed"
      ? "Failed"
      : outcome === "cancelled"
        ? "Cancelled"
        : "Completed";
  if (
    operation.kind === "agent.receive" &&
    object(operation.input).slot === "tasks" &&
    outcome === "pending"
  )
    return "Waiting for task";
}
