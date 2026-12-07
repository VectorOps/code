import { memo } from "react";
import {
  agentResultText,
  agentTaskText,
  approvalFor,
  toolDescription,
} from "../../models/steps";
import { object, text } from "../../models/json";
import { MarkdownDisclosure } from "../MarkdownDisclosure";
import { useStepBranchControls } from "../StepBranchControls";
import { StepCard } from "./StepCard";
import { ToolStep } from "./ToolStep";
import type { StepProps } from "./registry";

function AgentMessage({
  label,
  message,
  disclosure,
  status,
  viewActivity,
}: {
  label: string;
  message: string;
  disclosure: "task" | "result";
  status?: string;
  viewActivity?: () => void;
}) {
  return (
    <div className="agent-message">
      <div className="agent-message-heading">
        <strong>{label}</strong>
        {status && <span className="agent-result-status">{status}</span>}
        {viewActivity && (
          <button
            type="button"
            className="quiet-button agent-text-toggle"
            onClick={viewActivity}
          >
            View activity
          </button>
        )}
      </div>
      <MarkdownDisclosure
        message={message}
        label={disclosure}
        lines={disclosure === "result" ? 3 : 2}
      />
    </div>
  );
}

export const AgentInputStep = memo(function AgentInputStep({
  step,
  actions,
}: StepProps) {
  const branch = useStepBranchControls(step, actions);
  const input = step.agentInput;
  if (!input || input.kind === "user") return null;
  return (
    <StepCard className="tool-group" inspect={() => actions.inspect(step.id)}>
      <div className="agent-input-layout">
        <div className="agent-input-rows">
          {input.kind === "task" ? (
            <AgentMessage
              label={`Delegated task · ${input.label}`}
              disclosure="task"
              message={
                input.payload === undefined
                  ? "Task details are not available in this history."
                  : agentTaskText(input.payload) ||
                    "This task has no message text."
              }
            />
          ) : input.kind === "reply" ? (
            <AgentMessage
              label="Reply to parent"
              disclosure="result"
              message={
                agentResultText(input.payload) ||
                "This reply has no message text."
              }
            />
          ) : (
            input.results.map((result, index) => (
              <AgentMessage
                key={index}
                label={`Result from ${result.label}`}
                disclosure="result"
                status={result.status}
                viewActivity={
                  result.agentId && actions.viewAgent
                    ? () => actions.viewAgent?.(result.agentId)
                    : undefined
                }
                message={
                  result.summary ||
                  agentResultText(result.payload) ||
                  "This result has no message text."
                }
              />
            ))
          )}
        </div>
        {branch.icons}
      </div>
      {branch.editor}
    </StepCard>
  );
});

export function AgentCallStep({ step, actions }: StepProps) {
  const branch = useStepBranchControls(step, actions);
  if (approvalFor(step, actions.pending))
    return <ToolStep step={step} actions={actions} />;
  const tool = toolDescription(step);
  const args = object(tool.arguments);
  const worker =
    tool.agentTarget?.description ||
    text(args.label) ||
    tool.agentTarget?.name ||
    "subagent";
  const start = tool.name === "start_agent";
  const status = start
    ? tool.failed
      ? "Failed to start"
      : tool.state === "cancelled"
        ? "Launch cancelled"
        : ["pending", "streaming"].includes(tool.state)
          ? "Starting"
          : undefined
    : tool.failed
      ? "Send failed"
      : tool.state === "cancelled"
        ? "Send cancelled"
        : undefined;
  return (
    <StepCard
      className="tool-group"
      diagnostic={false}
      inspect={() => actions.inspect(step.id)}
    >
      <div className="agent-input-layout">
        <div className="agent-input-rows">
          <AgentMessage
            label={
              start
                ? worker === "subagent"
                  ? "Subagent"
                  : worker
                : `Task for ${worker}`
            }
            disclosure="task"
            status={status}
            message={agentTaskText(args.input) || "No task text recorded."}
          />
        </div>
        {branch.icons}
      </div>
      {branch.editor}
    </StepCard>
  );
}
