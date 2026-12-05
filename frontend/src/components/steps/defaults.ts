import { isUserResponse } from "../../models/steps";
import { AgentInputStep } from "./AgentInputStep";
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
    id: "tool",
    matches: (step) => step.kind === "llm.tool",
    component: ToolStep,
  },
  { id: "user", matches: isUserResponse, component: UserStep },
  {
    id: "agent-input",
    matches: (step) =>
      step.agentInput?.kind === "task" || step.agentInput?.kind === "results",
    component: AgentInputStep,
  },
]);
