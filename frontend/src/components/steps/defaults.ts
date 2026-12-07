import { isUserResponse, toolDescription } from "../../models/steps";
import { AgentCallStep, AgentInputStep } from "./AgentInputStep";
import { AssistantStep } from "./AssistantStep";
import { EchoStep } from "./EchoStep";
import { ToolStep } from "./ToolStep";
import { UserStep } from "./UserStep";
import { StepRegistry } from "./registry";

export const defaultStepRegistry = new StepRegistry([
  {
    id: "echo",
    matches: (step) => step.kind === "echo",
    component: EchoStep,
  },
  {
    id: "assistant",
    matches: (step) =>
      step.kind === "llm.generate" ||
      (step.kind === "workflow.complete" && step.state === "failed"),
    visible: (step) =>
      step.message.trim().length > 0 || step.state === "failed",
    component: AssistantStep,
  },
  {
    id: "agent-call",
    matches: (step) =>
      step.kind === "llm.tool" &&
      ["start_agent", "send_agent"].includes(toolDescription(step).name),
    component: AgentCallStep,
  },
  {
    id: "tool",
    matches: (step) => step.kind === "llm.tool",
    component: ToolStep,
  },
  { id: "user", matches: isUserResponse, component: UserStep },
  {
    id: "agent-input",
    matches: (step) =>
      Boolean(step.agentInput && step.agentInput.kind !== "user"),
    component: AgentInputStep,
  },
]);
