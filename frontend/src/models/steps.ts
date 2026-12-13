import { activity, messageText } from "./activity";
import { object, text, type Json } from "./json";
import type { HistoryItem, InputRequest } from "./runner";
import { inputResponse } from "./runner";
import type { ImageInput } from "./chat-input";

export type StepView = ReturnType<typeof activity> & {
  item: HistoryItem;
  output: Json | undefined;
  message: string;
  input: Record<string, Json>;
  toolCall?: Json;
  processCommand?: Json;
  agentInput?: AgentInput & { position: number };
  agentTarget?: { name: string; description?: string };
};

type AgentInput =
  | { kind: "user" }
  | { kind: "task"; label: string; payload?: Json }
  | { kind: "reply"; payload: Json }
  | { kind: "results"; results: WorkerResult[] };

type WorkerResult = {
  label: string;
  agentId: string;
  status: "Succeeded" | "Failed" | "Cancelled" | "Unavailable";
  summary?: string;
  payload?: Json;
};

export function agentTaskText(input: Json | undefined): string {
  return (text(object(input).task) || messageText(input)).trim();
}

export function agentResultText(payload: Json | undefined): string {
  return (
    messageText(payload) ||
    text(object(payload).text) ||
    text(object(payload).summary)
  );
}

export function isAgentReceiver(step: StepView): boolean {
  return ["agent.input", "agent.drain", "agent.receive"].includes(step.kind);
}

function resultReferences(step: StepView): (Json | undefined)[] {
  const result = object(step.output);
  if (step.kind === "agent.drain" && Array.isArray(step.output))
    return step.output;
  if (step.kind === "agent.input" && result.kind === "agent")
    return [result.event];
  return [];
}

export function agentReferences(
  step: StepView,
): { id: string; workflow: string }[] {
  if (step.state !== "completed") return [];
  if (step.kind === "agent.receive" && typeof step.output === "string")
    return [{ id: step.output, workflow: "" }];
  return resultReferences(step).flatMap((value) => {
    const ref = object(value);
    const id = text(ref.completion_step_id);
    const workflow = text(ref.agent_id);
    return id && workflow ? [{ id, workflow }] : [];
  });
}

export function receivedAgentInput(
  step: StepView,
  position: number,
  byId: ReadonlyMap<string, StepView>,
  label: (id: string) => string,
): StepView | undefined {
  if (step.state !== "completed") return;
  const result = object(step.output);
  if (step.kind === "agent.input" && result.kind === "user") {
    const message = result.message;
    if (!Array.isArray(object(message).content)) return;
    return {
      ...step,
      output: message,
      message: messageText(message),
      input: { ...object(step.input.human), request_type: "chat.message.v1" },
      agentInput: { kind: "user", position },
    };
  }
  if (step.kind === "agent.receive" && typeof step.output === "string") {
    const send = byId.get(step.output);
    return {
      ...step,
      agentInput: {
        kind: "task",
        position,
        label: label(step.workflow),
        payload:
          send?.kind === "agent.send" && send.input.agent_id === step.workflow
            ? send.input.input
            : undefined,
      },
    };
  }
  const refs = resultReferences(step);
  if (refs.length)
    return {
      ...step,
      agentInput: {
        kind: "results",
        position,
        results: refs.map((ref) => workerResult(ref, byId, label)),
      },
    };
}

function workerResult(
  value: Json | undefined,
  byId: ReadonlyMap<string, StepView>,
  workerLabel: (id: string) => string,
): WorkerResult {
  const ref = object(value);
  const agentId = text(ref.agent_id);
  const label = workerLabel(agentId);
  const completion = byId.get(text(ref.completion_step_id));
  if (agentId && completion?.workflow === agentId) {
    if (
      completion.kind === "agent.reply" &&
      completion.state === "completed" &&
      completion.input.result !== undefined
    )
      return {
        label,
        agentId,
        status: "Succeeded",
        payload: completion.input.result,
      };
    if (completion.kind === "workflow.complete") {
      if (completion.state === "cancelled")
        return {
          label,
          agentId,
          status: "Cancelled",
          summary: "Worker stopped.",
        };
      if (completion.state === "failed")
        return {
          label,
          agentId,
          status: "Failed",
          summary:
            ref.turn_id === null
              ? "Worker failed."
              : "Worker failed before replying.",
        };
      if (completion.state === "completed")
        return {
          label,
          agentId,
          status: "Failed",
          summary: "Worker exited without replying.",
        };
    }
  }
  return {
    label,
    agentId,
    status: "Unavailable",
    summary: "Worker result is not available in this history.",
  };
}

type HistoryIndex = {
  calls: Map<HistoryItem, Json>;
  commands: Map<HistoryItem, Json>;
};

const historyIndexes = new WeakMap<HistoryItem[], HistoryIndex>();
const views = new WeakMap<HistoryItem, StepView>();
const descriptions = new WeakMap<
  StepView,
  ReturnType<typeof createToolDescription>
>();
const payloads = new WeakMap<object, Json>();

function historyIndex(history: HistoryItem[]): HistoryIndex {
  const cached = historyIndexes.get(history);
  if (cached) return cached;
  const result: HistoryIndex = { calls: new Map(), commands: new Map() };
  const latest = new Map<string, Json>();
  const processes = new Map<string, Json>();
  for (const item of [...history].sort((a, b) => a.position - b.position)) {
    const entry = activity(item);
    if (entry.kind === "llm.generate") {
      const generation = object(entry.outcome.result);
      const response = object(
        generation.response ?? generation.message ?? generation,
      );
      const seen = new Set<string>();
      for (const block of Array.isArray(response.content)
        ? response.content
        : []) {
        const call = object(block);
        if (call.type !== "tool_call") continue;
        const key = JSON.stringify([entry.workflow, call.id, call.name]);
        if (!seen.has(key)) latest.set(key, block);
        seen.add(key);
      }
    } else if (entry.kind === "llm.tool") {
      const output = object(
        entry.state === "streaming"
          ? entry.outcome.state
          : entry.outcome.result,
      );
      const call = latest.get(
        JSON.stringify([entry.workflow, output.tool_call_id, output.tool_name]),
      );
      if (call !== undefined) result.calls.set(item, call);
      const tool = toolDescription(createStepView(item, call));
      const args = object(tool.arguments);
      if (tool.name === "exec") {
        const processId = text(object(toolPayload(tool.output)).process_id);
        if (processId && args.command !== undefined)
          processes.set(
            JSON.stringify([entry.workflow, processId]),
            args.command,
          );
      } else if (
        ["poll_process", "write_stdin", "kill_process"].includes(tool.name)
      ) {
        const command = processes.get(
          JSON.stringify([entry.workflow, text(args.process_id)]),
        );
        if (command !== undefined) result.commands.set(item, command);
      }
    }
  }
  historyIndexes.set(history, result);
  return result;
}

function createStepView(
  item: HistoryItem,
  toolCall?: Json,
  processCommand?: Json,
): StepView {
  const entry = activity(item);
  const output =
    entry.state === "streaming" ? entry.outcome.state : entry.outcome.result;
  return {
    ...entry,
    item,
    output,
    message: messageText(output),
    input: object(entry.operation.input),
    toolCall,
    processCommand,
  };
}

export function stepView(
  item: HistoryItem,
  history: HistoryItem[] = [],
): StepView {
  const index = historyIndex(history);
  const toolCall = index.calls.get(item);
  const processCommand = index.commands.get(item);
  const cached = views.get(item);
  if (
    cached &&
    cached.toolCall === toolCall &&
    cached.processCommand === processCommand
  )
    return cached;
  const view = createStepView(item, toolCall, processCommand);
  views.set(item, view);
  return view;
}

export function toolPayload(output: Json | undefined): Json | undefined {
  if (output !== null && typeof output === "object") {
    const cached = payloads.get(output);
    if (cached !== undefined) return cached;
    const payload = parseToolPayload(output);
    if (payload !== undefined) payloads.set(output, payload);
    return payload;
  }
  return parseToolPayload(output);
}

function parseToolPayload(output: Json | undefined): Json | undefined {
  const content = object(output).content;
  const first = text(
    object(Array.isArray(content) ? content[0] : undefined).text,
  );
  if (!first) return output;
  try {
    return JSON.parse(first) as Json;
  } catch {
    return first;
  }
}

export function isUserResponse(step: StepView): boolean {
  return (
    step.agentInput?.kind === "user" ||
    (step.kind === "mailbox.input" &&
      step.state === "completed" &&
      (step.input.request_type === "chat.message.v1" ||
        step.input.channel === "user.message"))
  );
}

export function inputEditValue(step: StepView): string {
  if (step.input.request_type === "chat.message.v1") return step.message;
  return step.input.response_type === "json"
    ? JSON.stringify(step.output, null, 2)
    : step.message;
}

export function editedInputResponse(
  step: StepView,
  value: string,
  images: readonly ImageInput[],
): Json {
  return inputResponse(
    {
      request_type: text(step.input.request_type) || undefined,
      response_type: step.input.response_type === "json" ? "json" : "text",
    },
    value,
    images,
  );
}

export function approvalFor(
  step: StepView,
  pending: InputRequest[],
): InputRequest | undefined {
  return pending.find(
    (request) =>
      request.request_type === "tool.approval.v1" &&
      request.request_id === step.id &&
      request.workflow_id === step.workflow,
  );
}

export function toolDescription(step: StepView, approval?: InputRequest) {
  if (approval) return createToolDescription(step, approval);
  const cached = descriptions.get(step);
  if (cached) return cached;
  const description = createToolDescription(step);
  descriptions.set(step, description);
  return description;
}

export function isAgentTargetTool(name: string | undefined): boolean {
  return (
    name === "start_agent" || name === "send_agent" || name === "stop_agent"
  );
}

export function referencedAgentWorkflows(step: StepView): string[] {
  const ids = agentReferences(step).map(({ workflow }) => workflow);
  if (step.kind === "llm.tool") {
    const tool = toolDescription(step);
    if (isAgentTargetTool(tool.name))
      ids.push(
        text(object(tool.arguments).agent_id) ||
          text(object(toolPayload(tool.output)).agent_id),
      );
  }
  return ids.filter(Boolean);
}

export function approvalToolDescription(request: InputRequest) {
  const call = object(object(request.payload).call);
  return {
    name: text(call.name) || "Tool call",
    arguments: call.arguments,
    processCommand: undefined,
    failed: false,
    output: undefined,
    state: "pending",
    error: "",
  };
}

function createToolDescription(step: StepView, approval?: InputRequest) {
  const presentation = object(object(step.item.step).presentation);
  const call = object(
    object(approval?.payload).call ??
      presentation.call ??
      step.input.call ??
      step.toolCall,
  );
  const output = presentation.result ?? step.output;
  const result = object(output);
  const authorizationRuleId = text(
    object(step.item.step).authorization_rule_id,
  );
  return {
    name:
      text(call.name) ||
      text(result.tool_name) ||
      text(step.input.tool_name) ||
      "Tool call",
    arguments: call.arguments,
    processCommand: step.processCommand,
    ...(step.agentTarget ? { agentTarget: step.agentTarget } : {}),
    failed: step.state === "failed" || result.is_error === true,
    output,
    ...(authorizationRuleId ? { authorizationRuleId } : {}),
    state:
      step.input.gate_only === true &&
      presentation.result === undefined &&
      result.is_error !== true
        ? "Authorized"
        : step.state,
    error: text(object(step.outcome.error).message),
  };
}

export function toolFailureMessage(
  tool: ReturnType<typeof toolDescription>,
): string {
  const result = toolPayload(tool.output);
  const data = object(result);
  return (
    tool.error ||
    text(data.error) ||
    text(object(data.error).message) ||
    (data.timed_out === true
      ? "The process exceeded its execution timeout."
      : typeof data.returncode === "number" && data.returncode !== 0
        ? `Process exited with code ${data.returncode}.`
        : typeof result === "string"
          ? result
          : "The tool reported an unsuccessful result. Review the details for more information.")
  );
}
