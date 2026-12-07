import { object, text, type Json } from "./json";
import { messageText } from "./activity";
import type { HistoryItem, InputRequest, WorkflowState } from "./runner";
import { resolveDisplay } from "./workflow-display";
import { isChatRequest } from "./runner";
import type { Subagent } from "./subagents";
import {
  agentTaskText,
  isAgentReceiver,
  isAgentTargetTool,
  receivedAgentInput,
  stepView,
  toolDescription,
  toolPayload,
  type StepView,
} from "./steps";

export type WorkflowNode = {
  id: string;
  label: string;
  workflow?: WorkflowState;
  parent?: WorkflowNode;
  spawn?: StepView;
  subagent?: Subagent;
  launch?: StepView;
  agent?: { initialTask: string };
  entries: (StepView | WorkflowNode)[];
  requests: InputRequest[];
  status: string;
};

type WorkflowInputs = { chat: InputRequest[]; decisions: InputRequest[] };
type WorkflowContext = {
  references?: HistoryItem[];
  subagents?: Record<string, Subagent>;
  agentStatuses?: Record<string, string>;
  includeCachedChildren?: boolean;
};
const inputViews = new WeakMap<InputRequest[], WorkflowInputs>();

type Launch = {
  step: StepView;
  reference: string;
  description: string;
  worktree: string;
  input: Json;
  failed: boolean;
};

function canonicalInput(input: Json) {
  return JSON.stringify(input, (_key, value: Json) =>
    value && typeof value === "object" && !Array.isArray(value)
      ? Object.fromEntries(
          Object.keys(value)
            .sort()
            .map((key) => [key, value[key]]),
        )
      : value,
  );
}

function matchingLaunch(
  calls: Launch[],
  spawn: StepView,
  child?: WorkflowState,
) {
  const description = text(spawn.operation.description).trim();
  if (!description && !child?.definition_ref) return undefined;
  const worktree = text(spawn.operation.worktree_id);
  const spawnedAt = Date.parse(text(object(spawn.item.step).created_at));
  const matches = calls.filter((call) => {
    if (
      call.description !== description ||
      call.worktree !== worktree ||
      (child?.definition_ref && call.reference !== child.definition_ref)
    )
      return false;
    const endedAt = Date.parse(text(object(call.step.item.step).completed_at));
    if (endedAt < spawnedAt || (call.failed && !(endedAt > spawnedAt)))
      return false;
    return (
      child?.input === undefined ||
      canonicalInput(call.input) === canonicalInput(child.input)
    );
  });
  return matches.length === 1 ? matches[0] : undefined;
}

export function workflowTree(
  history: HistoryItem[],
  pending: InputRequest[],
  states: Record<string, WorkflowState> = {},
  context: WorkflowContext = {},
) {
  const nodes = new Map<string, WorkflowNode>();
  const calls = new Map<string, Launch[]>();
  const byId = new Map<string, StepView>();
  for (const item of context.references ?? []) {
    const step = stepView(item);
    byId.set(step.id, step);
  }
  const sentTasks = new Map<string, string>();
  const firstTasks = new Map<string, StepView>();
  const confirmedStarts = new Map<string, { step: StepView; turn: string }>();
  const receivedTasks = new Map<string, string>();
  const pendingSteps = new Set(pending.map((request) => request.request_id));
  function node(id: string): WorkflowNode {
    let value = nodes.get(id);
    if (!value) {
      value = {
        id,
        workflow: states[id],
        subagent: context.subagents?.[id],
        label: "Workflow",
        entries: [],
        requests: [],
        status: context.agentStatuses?.[id] ?? "Unfinished",
      };
      nodes.set(id, value);
    }
    return value;
  }
  for (const item of [...history].sort((a, b) => a.position - b.position)) {
    const step = stepView(item, history);
    byId.set(step.id, step);
    const owner = node(step.workflow);
    if (step.state === "completed") {
      if (step.kind === "agent.send") {
        const recipient = text(step.input.agent_id);
        sentTasks.set(recipient, step.id);
        if (!firstTasks.has(recipient)) firstTasks.set(recipient, step);
      }
      if (step.kind === "agent.receive" && typeof step.output === "string")
        receivedTasks.set(step.workflow, step.output);
    }
    if (step.kind === "mailbox.drain" && step.state === "completed") {
      const messages = step.outcome.result;
      if (Array.isArray(messages))
        messages.forEach((message, index) => {
          const payload = object(message).content
            ? message
            : object(message).payload;
          if (!object(payload).content) return;
          owner.entries.push({
            ...step,
            id: `${step.id}:steering:${index}`,
            kind: "mailbox.input",
            name: "request_input",
            output: payload as Json,
            message: messageText(payload as Json),
            input: {
              request_type: "chat.message.v1",
              channel: "user.message",
              response_type: "text",
              steering: true,
              source_step_id: step.id,
            },
          });
        });
    }
    if (step.kind === "llm.tool" && !pendingSteps.has(step.id)) {
      const tool = toolDescription(step);
      if (
        tool.name === "start_agent" &&
        step.state === "completed" &&
        !tool.failed
      ) {
        const result = object(toolPayload(tool.output));
        const id = text(result.agent_id);
        const turn = text(result.turn_id);
        if (id && turn) confirmedStarts.set(id, { step, turn });
      }
      if (["run_agent", "subworkflow"].includes(tool.name)) {
        const args = object(tool.arguments);
        const reference = text(args.reference).trim();
        if (reference) {
          const pendingCalls = calls.get(owner.id) ?? [];
          pendingCalls.push({
            step,
            reference,
            description: text(args.description).trim(),
            worktree: text(args.worktree_id),
            input: args.input ?? {},
            failed: tool.failed || step.state === "cancelled",
          });
          calls.set(owner.id, pendingCalls);
        }
      }
    }
    const childId = text(step.operation.child_workflow_id);
    if (step.kind === "workflow.spawn" && childId) {
      const child = node(childId);
      let ancestor: WorkflowNode | undefined = owner;
      while (ancestor && ancestor !== child) ancestor = ancestor.parent;
      if (!ancestor && !child.parent) {
        const description = text(step.operation.description).trim();
        const pendingCalls = calls.get(owner.id) ?? [];
        const call = matchingLaunch(pendingCalls, step, child.workflow);
        child.label = `Agent: ${description || call?.reference || "Unnamed"}`;
        if (call)
          calls.set(
            owner.id,
            pendingCalls.filter((candidate) => candidate !== call),
          );
        child.parent = owner;
        child.spawn = step;
        child.launch = call?.step;
        owner.entries.push(child);
        continue;
      }
    }
    owner.entries.push(step);
    if (step.kind === "workflow.complete")
      owner.status =
        step.state === "failed"
          ? "Failed"
          : step.state === "cancelled"
            ? "Cancelled"
            : "Completed";
  }
  if (context.includeCachedChildren) {
    for (const agent of Object.values(context.subagents ?? {})) {
      const child = node(agent.id);
      if (child.parent) continue;
      const parent = node(agent.parentId);
      child.parent = parent;
      parent.entries.push(child);
    }
  }
  for (const request of pending)
    node(request.workflow_id || "").requests.push(request);
  for (const value of nodes.values()) {
    const description =
      text(value.spawn?.operation.description).trim() ||
      value.subagent?.description;
    const start = confirmedStarts.get(value.id);
    const launch =
      start?.step.workflow === value.parent?.id ? start?.step : undefined;
    if (
      value.spawn?.operation.persistent_agent === true ||
      value.subagent?.persistent ||
      (value.spawn && launch)
    ) {
      if (launch) value.launch = launch;
      const send =
        launch && start
          ? byId.get(start.turn)
          : value.spawn
            ? firstTasks.get(value.id)
            : undefined;
      const task =
        send?.kind === "agent.send" &&
        send.state === "completed" &&
        send.workflow === value.parent?.id &&
        send.input.agent_id === value.id
          ? send.input.input
          : launch && object(toolDescription(launch).arguments).input;
      value.agent = { initialTask: agentTaskText(task || undefined) };
      value.label =
        description ||
        value.workflow?.presentation?.short_name ||
        value.workflow?.name ||
        "Subagent";
    } else if (value.workflow || (!value.spawn && value.subagent))
      value.label = resolveDisplay(
        value.workflow,
        value.label,
        undefined,
        description,
      ).label;
  }
  const label = (id: string) =>
    context.subagents?.[id]?.description ||
    nodes.get(id)?.label ||
    resolveDisplay(states[id], "Worker").label;
  for (const value of nodes.values()) {
    const head = value.entries.at(-1);
    const sent = sentTasks.get(value.id);
    if (
      value.status === "Unfinished" &&
      head &&
      !("entries" in head) &&
      head.kind === "agent.receive" &&
      head.input.slot === "tasks" &&
      head.state === "pending" &&
      (!sent || receivedTasks.get(value.id) === sent)
    )
      value.status = "Waiting for task";
    const delivered = new Set<string>();
    value.entries = value.entries.flatMap((entry) => {
      if (!("entries" in entry) && entry.kind === "llm.tool") {
        const tool = toolDescription(entry);
        if (isAgentTargetTool(tool.name)) {
          const result = object(toolPayload(tool.output));
          const acknowledged =
            !tool.failed &&
            (tool.name === "stop_agent"
              ? result.status === "closed"
              : Boolean(text(result.turn_id)));
          const id =
            tool.name === "start_agent"
              ? acknowledged
                ? text(result.agent_id)
                : ""
              : text(object(tool.arguments).agent_id) || text(result.agent_id);
          const child = nodes.get(id);
          const selectedChild = child?.parent === value ? child : undefined;
          const cachedChild = context.subagents?.[id];
          const workflow =
            selectedChild?.workflow ??
            (child?.parent ? undefined : states[id]) ??
            (id && result.agent_id === id && acknowledged
              ? states[id]
              : undefined);
          const description =
            text(selectedChild?.spawn?.operation.description).trim() ||
            (cachedChild?.parentId === value.id
              ? cachedChild.description
              : "") ||
            text(workflow?.description).trim();
          const name =
            workflow?.name ||
            workflow?.presentation?.short_name ||
            (tool.name !== "start_agent" && workflow?.definition_ref) ||
            "Subagent";
          if (workflow || description)
            entry = { ...entry, agentTarget: { name, description } };
        }
      }
      if (
        !("entries" in entry) &&
        value.agent &&
        entry.kind === "agent.reply" &&
        entry.state === "completed" &&
        entry.input.result !== undefined
      )
        entry = {
          ...entry,
          agentInput: {
            kind: "reply",
            position: entry.item.position,
            payload: entry.input.result,
          },
        };
      const anchor = "entries" in entry ? entry.spawn : entry;
      if (!anchor || anchor.input.steering === true) return [entry];
      const raw = object(anchor.item.step);
      const deliveries = Array.isArray(raw.deliveries)
        ? [...raw.deliveries]
        : [];
      if (anchor.kind === "workflow.resume")
        deliveries.push(anchor.operation.step_id);
      if (isAgentReceiver(anchor) && raw.deferred_delivery !== true)
        deliveries.unshift(anchor.id);
      const messages: StepView[] = [];
      for (const id of deliveries) {
        if (typeof id !== "string" || delivered.has(id)) continue;
        const step = byId.get(id);
        if (!step || step.workflow !== value.id || !isAgentReceiver(step))
          continue;
        const message = receivedAgentInput(
          step,
          anchor.item.position,
          byId,
          label,
        );
        if (message) {
          delivered.add(id);
          messages.push(message);
        }
      }
      return anchor.kind === "mailbox.drain" ? messages : [entry, ...messages];
    });
  }
  return [...nodes.values()].filter((value) => !value.parent);
}

export function workflowInputs(
  history: HistoryItem[],
  pending: InputRequest[],
) {
  const { chat, decisions } = workflowProjection(history, pending);
  return { chat, decisions };
}

export function workflowProjection(
  history: HistoryItem[],
  pending: InputRequest[],
  rootWorkflowId?: string,
  states?: Record<string, WorkflowState>,
  context?: WorkflowContext,
) {
  const tree = workflowTree(history, pending, states, context);
  const roots = rootWorkflowId
    ? tree.filter((root) => root.id === rootWorkflowId)
    : tree;
  const chat = rootWorkflowId
    ? pending.filter(
        (request) =>
          request.workflow_id === rootWorkflowId && isChatRequest(request),
      )
    : roots.flatMap((root) => root.requests.filter(isChatRequest));
  const composerRequests = new Set(chat);
  for (const root of roots)
    root.requests = root.requests.filter(
      (request) => !composerRequests.has(request),
    );
  const decisions = pending.filter((request) => !composerRequests.has(request));
  const previous = inputViews.get(pending);
  const inputs = {
    chat: previous && sameRequests(previous.chat, chat) ? previous.chat : chat,
    decisions:
      previous && sameRequests(previous.decisions, decisions)
        ? previous.decisions
        : decisions,
  };
  inputViews.set(pending, inputs);
  return {
    roots,
    ...inputs,
  };
}

function sameRequests(previous: InputRequest[], next: InputRequest[]) {
  return (
    previous.length === next.length &&
    previous.every((request, index) => request === next[index])
  );
}

export type WorkflowProjection = ReturnType<typeof workflowProjection>;

export function workflowNode(
  root: WorkflowNode | undefined,
  id: string,
): WorkflowNode | undefined {
  if (root?.id === id) return root;
  for (const entry of root?.entries ?? []) {
    if ("entries" in entry) {
      const found = workflowNode(entry, id);
      if (found) return found;
    }
  }
}

export function workflowRecords(node: WorkflowNode): HistoryItem[] {
  return [
    ...new Set([
      ...[node.spawn, node.launch].flatMap((step) => (step ? [step.item] : [])),
      ...node.entries.flatMap((entry) =>
        "entries" in entry ? [] : [entry.item],
      ),
    ]),
  ];
}

export function projectedStep(
  nodes: WorkflowNode[],
  id: string,
): StepView | undefined {
  for (const node of nodes) {
    for (const entry of node.entries) {
      if ("entries" in entry) {
        const found = projectedStep([entry], id);
        if (found) return found;
      } else if (entry.id === id) return entry;
    }
  }
}

export function workflowRequests(node: WorkflowNode): InputRequest[] {
  return [
    ...node.requests,
    ...node.entries.flatMap((entry) =>
      "entries" in entry ? workflowRequests(entry) : [],
    ),
  ];
}

export function workflowStatus(
  node: WorkflowNode,
  active: boolean,
  requestCount: number,
  launchFailed = false,
) {
  if (requestCount)
    return {
      status: "needs input",
      description: `Input required (${requestCount})`,
    };
  if (launchFailed) return { status: "failed" };
  if (node.status === "Waiting for task")
    return { status: "waiting for task", description: node.status };
  if (node.status !== "Unfinished")
    return { status: node.status.toLowerCase() };
  return active
    ? { status: "running" }
    : { status: "unknown", description: "No completion recorded" };
}

export function workflowPath(node: WorkflowNode): string {
  const label = node.label;
  return node.parent ? `${workflowPath(node.parent)} / ${label}` : label;
}

export function workflowWorktree(
  node: WorkflowNode,
  rootWorktreeId?: string,
): string | undefined {
  return (
    text(node.spawn?.operation.worktree_id) ||
    node.subagent?.worktreeId ||
    (node.parent
      ? workflowWorktree(node.parent, rootWorktreeId)
      : rootWorktreeId)
  );
}

export function workflowFailuresRecovered(node: WorkflowNode): boolean {
  return node.status === "Completed" && workflowRequests(node).length === 0;
}
