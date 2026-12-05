import { memo } from "react";
import { messageText } from "../../models/activity";
import { object, text } from "../../models/json";
import { LazyDetails } from "../LazyDetails";
import { MarkdownBody } from "../MarkdownBody";
import { useStepBranchControls } from "../StepBranchControls";
import { StepCard } from "./StepCard";
import type { StepProps } from "./registry";

function AgentMessage({
  label,
  message,
  markdown = false,
  status,
}: {
  label: string;
  message: string;
  markdown?: boolean;
  status?: string;
}) {
  const firstLine = message.trimStart().split("\n", 1)[0].trimEnd();
  const preview =
    firstLine.length > 96 ? `${firstLine.slice(0, 96)}…` : firstLine;
  return (
    <LazyDetails
      summary={
        <span className="agent-input-heading">
          <span className="agent-input-label">{label}</span>
          {status && <span className="agent-result-status">{status}</span>}
          <span className="agent-input-preview">{preview}</span>
        </span>
      }
    >
      {() => (
        <div className="agent-input-payload">
          {markdown ? (
            <MarkdownBody message={message} />
          ) : (
            <div className="whitespace-pre-wrap">{message}</div>
          )}
        </div>
      )}
    </LazyDetails>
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
    <StepCard
      className="agent-input-step"
      inspect={() => actions.inspect(step.id)}
    >
      <div className="agent-input-layout">
        <div className="agent-input-rows">
          {input.kind === "task" ? (
            <AgentMessage
              label={`Delegated task · ${input.label}`}
              message={
                input.payload === undefined
                  ? "Task details are not available in this history."
                  : text(object(input.payload).task) ||
                    messageText(input.payload) ||
                    "This task has no message text."
              }
            />
          ) : (
            input.results.map((result, index) => (
              <AgentMessage
                key={index}
                label={`Worker result · ${result.label}`}
                markdown
                status={result.status}
                message={
                  result.summary ||
                  messageText(result.payload) ||
                  text(object(result.payload).text) ||
                  text(object(result.payload).summary) ||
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
