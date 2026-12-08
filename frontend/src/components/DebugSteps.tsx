import type { HistoryItem } from "../models/runner";
import { activity } from "../models/activity";
import { LazyDetails } from "./LazyDetails";
import { memo } from "react";
import { stepView } from "../models/steps";
import type { StepActions } from "./steps/registry";
import { StepBranchControls } from "./StepBranchControls";
import { useDebug } from "./Diagnostics";

export const DebugSteps = memo(function DebugSteps({
  history,
  actions,
  inspect,
}: {
  history: HistoryItem[];
  actions?: StepActions;
  inspect?: (id: string) => void;
}) {
  if (!useDebug()) return null;
  return (
    <>
      <p>
        Raw steps in the loaded history window, including those hidden from
        chat.
      </p>
      {[...history]
        .sort((a, b) => b.position - a.position)
        .map((item) => {
          const step = activity(item);
          const label = `${item.position}. ${step.kind} / ${step.state}`;
          if (inspect) {
            return (
              <button
                key={step.id}
                type="button"
                className="quiet-button debug-step-link"
                onClick={() => inspect(step.id)}
              >
                {label}
              </button>
            );
          }
          return (
            <LazyDetails key={step.id} summary={label}>
              {() => (
                <>
                  {actions && (
                    <StepBranchControls
                      step={stepView(item, history)}
                      actions={actions}
                    />
                  )}
                  <pre>{JSON.stringify(item.step, null, 2)}</pre>
                </>
              )}
            </LazyDetails>
          );
        })}
    </>
  );
});
