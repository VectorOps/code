import { object, text } from "./json";
import type { HistoryItem, InputRequest } from "./runner";
import { referencedAgentWorkflows, stepView } from "./steps";

export function workflowMetadataIds(
  history: HistoryItem[],
  pending: InputRequest[],
  root: string,
): string[] {
  const ids = new Set<string>();
  for (let index = history.length - 1; index >= 0; index--) {
    const item = history[index];
    const step = object(item.step);
    const operation = object(step.operation);
    if (operation.kind === "workflow.spawn")
      ids.add(text(operation.child_workflow_id));
    ids.add(text(step.workflow_id));
    for (const id of referencedAgentWorkflows(stepView(item))) ids.add(id);
  }
  for (let index = pending.length - 1; index >= 0; index--)
    ids.add(pending[index].workflow_id ?? "");
  ids.add(root);
  ids.delete("");
  return [...ids];
}
