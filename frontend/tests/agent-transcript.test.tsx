import { fireEvent, render, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { expect, test, vi } from "vitest";
import { DebugProvider } from "../src/components/Diagnostics";
import { StepFeed } from "../src/components/StepFeed";
import { defaultStepRegistry } from "../src/components/steps/defaults";
import type { Json, Params } from "../src/models/json";
import type {
  Execution,
  HistoryItem,
  WorkflowState,
} from "../src/models/runner";
import { selectedHistory } from "../src/models/selected-history";
import { workflowProjection } from "../src/models/workflow-tree";

function step(
  position: number,
  workflow_id: string,
  id: string,
  operation: Params,
  result: Json = null,
  fields: Params = {},
): HistoryItem {
  return {
    position,
    step: {
      id,
      workflow_id,
      operation,
      outcome: { kind: "completed", result },
      ...fields,
    },
  };
}

const worker: WorkflowState = {
  id: "worker",
  definition_ref: "builtin:coding_worker",
  name: "Coding worker",
};
const spawn = step(1, "root", "spawn", {
  kind: "workflow.spawn",
  child_workflow_id: "worker",
});

function ref(completion: string, turn: string | null = "send") {
  return { agent_id: "worker", turn_id: turn, completion_step_id: completion };
}

function Feed({
  history,
  execution,
  hide,
  debug = false,
  active = true,
  inspect = vi.fn(),
}: {
  history: HistoryItem[];
  execution?: Execution;
  hide?: boolean;
  debug?: boolean;
  active?: boolean;
  inspect?: (id: string) => void;
}) {
  const selected = execution ? selectedHistory(history, execution) : history;
  const projection = workflowProjection(selected, [], "root", {
    root: {
      id: "root",
      definition_ref: "builtin:coordinator",
      presentation: {
        options: hide ? ["llm_only", "hide_subworkflows"] : ["llm_only"],
      },
    },
    worker,
  });
  return (
    <DebugProvider value={debug}>
      <StepFeed
        history={selected}
        active={active}
        registry={defaultStepRegistry}
        projection={projection}
        actions={{
          pending: [],
          enabled: true,
          inspect,
          reply: async () => true,
        }}
      />
    </DebugProvider>
  );
}

test("a hidden worker waiting on the selected task receive has an inbox icon", () => {
  const waiting = step(
    2,
    "worker",
    "wait",
    { kind: "agent.receive", input: { slot: "tasks" } },
    null,
    { outcome: { kind: "pending" } },
  );
  const send = step(
    3,
    "root",
    "send",
    {
      kind: "agent.send",
      input: { agent_id: "worker", input: { task: "Review the changes" } },
    },
    { turn_id: "send" },
    { previous_step_id: "spawn" },
  );
  const received = step(
    4,
    "worker",
    "received",
    { kind: "agent.receive", input: { slot: "tasks" } },
    "send",
  );
  const reply = step(
    5,
    "worker",
    "reply",
    { kind: "agent.reply", input: { turn_id: "send", result: "Done" } },
    null,
    { previous_step_id: "received" },
  );
  const parkedAgain = step(
    6,
    "worker",
    "parked",
    { kind: "agent.receive", input: { slot: "tasks" } },
    null,
    { previous_step_id: "reply", outcome: { kind: "pending" } },
  );
  const history = [spawn, waiting, send, received, reply, parkedAgain];
  function execution(root: string, worker: string): Execution {
    return {
      id: "execution",
      root_workflow_id: "root",
      status: "paused",
      checkpoint: { heads: { root, worker } },
    };
  }
  const view = render(
    <Feed
      hide
      active={false}
      history={history}
      execution={execution("spawn", "wait")}
    />,
  );
  const name = "Child workflow status: Waiting for task";
  expect(view.getByRole("img", { name }).getAttribute("data-status")).toBe(
    "waiting for task",
  );
  expect(view.queryByText("Waiting for task")).toBeNull();
  view.rerender(
    <Feed hide history={history} execution={execution("send", "wait")} />,
  );
  expect(view.queryByRole("img", { name })).toBeNull();
  view.rerender(
    <Feed hide history={history} execution={execution("send", "received")} />,
  );
  expect(view.queryByRole("img", { name })).toBeNull();
  view.rerender(
    <Feed
      hide
      active={false}
      history={history}
      execution={execution("send", "parked")}
    />,
  );
  expect(view.getByRole("img", { name }).getAttribute("title")).toBe(name);
});

test("agent.input unwraps human text and images at delivery, with the real receiving ID", () => {
  const input = step(
    1,
    "root",
    "input",
    { kind: "agent.input" },
    {
      kind: "user",
      message: {
        content: [
          { type: "text", text: "Look at this" },
          { type: "image", mime_type: "image/png", data: "cG5n" },
        ],
      },
    },
    { deferred_delivery: true },
  );
  const delivery = step(2, "root", "resume", {
    kind: "workflow.resume",
    step_id: "input",
  });
  const inspect = vi.fn();
  const view = render(<Feed debug history={[input]} inspect={inspect} />);
  expect(view.queryByText("Look at this")).toBeNull();
  view.rerender(<Feed debug history={[input, delivery]} inspect={inspect} />);
  const chat = view.getByText("Look at this");
  expect(chat.closest(".user-step")).not.toBeNull();
  expect(view.getByAltText("Attached image 1").getAttribute("src")).toBe(
    "data:image/png;base64,cG5n",
  );
  expect(
    chat.closest(".feed-item")?.getAttribute("data-history-position"),
  ).toBe("2");
  fireEvent.click(chat);
  expect(inspect).toHaveBeenCalledExactlyOnceWith("input");
});

test("a drain shows its batch once, in recorded order, only at delivery", () => {
  const reply = step(
    2,
    "worker",
    "reply",
    { kind: "agent.reply", input: { result: "Worker payload" } },
    "Not the reply payload",
  );
  const normalExit = step(
    3,
    "worker",
    "exit",
    { kind: "workflow.complete" },
    "Not a successful reply",
  );
  const fail = step(4, "worker", "fail", { kind: "workflow.complete" }, null, {
    outcome: { kind: "failed" },
  });
  const stop = step(5, "worker", "stop", { kind: "workflow.complete" }, null, {
    outcome: { kind: "cancelled" },
  });
  const empty = step(6, "root", "empty", { kind: "agent.drain" }, [], {
    deferred_delivery: true,
    deliveries: ["empty"],
  });
  const pending = step(7, "root", "pending", { kind: "agent.drain" }, null, {
    deferred_delivery: true,
    outcome: { kind: "pending" },
  });
  const drain = step(
    8,
    "root",
    "drain",
    { kind: "agent.drain" },
    [
      ref("reply"),
      ref("stop"),
      ref("exit"),
      ref("fail", null),
      ref("missing"),
      { ...ref("reply"), agent_id: "wrong-worker" },
    ],
    { deferred_delivery: true },
  );
  const history = [spawn, reply, normalExit, fail, stop, empty, pending, drain];
  const view = render(<Feed history={history} />);
  expect(view.queryByText(/Result from/)).toBeNull();
  const delivery = step(
    9,
    "root",
    "delivery",
    { kind: "llm.generate" },
    "Intervening message",
    { deliveries: ["drain"] },
  );
  const duplicate = step(10, "root", "resume", {
    kind: "workflow.resume",
    step_id: "drain",
  });
  view.rerender(<Feed history={[...history, delivery, duplicate]} />);
  expect(
    [...view.container.querySelectorAll(".agent-result-status")].map(
      (item) => item.textContent,
    ),
  ).toEqual([
    "Succeeded",
    "Cancelled",
    "Failed",
    "Failed",
    "Unavailable",
    "Unavailable",
  ]);
  const payload = view.getByText("Worker payload");
  expect(
    payload.closest(".feed-item")?.getAttribute("data-history-position"),
  ).toBe("9");
  expect(
    payload.closest(".feed-item")?.previousElementSibling?.textContent,
  ).toContain("Intervening message");
  expect(view.getByText("Worker stopped.")).toBeTruthy();
  expect(view.getByText("Worker exited without replying.")).toBeTruthy();
  expect(view.getByText("Worker failed.")).toBeTruthy();
  expect(view.queryByText("Not the reply payload")).toBeNull();
  expect(view.queryByText("Not a successful reply")).toBeNull();
});

test("worker messages expand when visible, and hidden workers show only a header", async () => {
  const history = [
    spawn,
    step(2, "root", "send", {
      kind: "agent.send",
      input: {
        agent_id: "worker",
        input: {
          task: "Do this task\nFull task instructions",
          chat_id: "private-chat",
        },
      },
    }),
    step(3, "worker", "receive", { kind: "agent.receive" }, "send", {
      deferred_delivery: true,
      deliveries: ["receive"],
    }),
    step(4, "worker", "helper-spawn", {
      kind: "workflow.spawn",
      child_workflow_id: "helper",
      description: "Research helper",
    }),
    step(5, "helper", "helper-reply", {
      kind: "agent.reply",
      input: { result: "Nested result" },
    }),
    step(
      6,
      "worker",
      "worker-input",
      { kind: "agent.input" },
      { kind: "agent", event: { ...ref("helper-reply"), agent_id: "helper" } },
      { deferred_delivery: true, deliveries: ["worker-input"] },
    ),
    step(7, "worker", "wrong-task", { kind: "agent.receive" }, "wrong-send"),
    step(8, "root", "wrong-send", {
      kind: "agent.send",
      input: { agent_id: "helper", input: { task: "Another worker's task" } },
    }),
    step(9, "worker", "reply", {
      kind: "agent.reply",
      input: {
        turn_id: "private-turn",
        result: {
          content: [
            {
              type: "text",
              text: "Parent result\n\n### Full result details\n\n1. **Reviewed** [`steps.ts`](./steps.ts).\n\n| Check | Outcome |\n| --- | --- |\n| Typecheck | Passed |",
            },
          ],
          request_id: "private-request",
        },
      },
    }),
    step(
      10,
      "root",
      "input",
      { kind: "agent.input" },
      { kind: "agent", event: ref("reply"), ticket: "open-ticket" },
      { deferred_delivery: true, deliveries: ["input"] },
    ),
    step(
      11,
      "worker",
      "worker-message",
      { kind: "llm.generate" },
      "Worker progress",
    ),
    step(
      12,
      "helper",
      "helper-message",
      { kind: "llm.generate" },
      "Helper progress",
    ),
  ];
  const view = render(<Feed history={history} />);
  const branch = view.container.querySelector<HTMLDetailsElement>(
    "details.workflow-branch",
  )!;
  branch.open = true;
  fireEvent(branch, new Event("toggle"));
  expect(view.getAllByText("Delegated task · Coding worker")).toHaveLength(2);
  expect(view.getByText(/Do this task/).closest(".user-step")).toBeNull();
  expect(branch.contains(view.getByText("Nested result"))).toBe(true);
  expect(
    view.getByText("Task details are not available in this history."),
  ).toBeTruthy();
  expect(view.queryByText("Another worker's task")).toBeNull();
  expect(branch.contains(view.getByText("Parent result"))).toBe(false);
  const user = userEvent.setup();
  const task = view.getByText(/Do this task/).closest(".agent-message")!;
  const result = view.getByText("Parent result").closest(".agent-message")!;
  expect(
    task.querySelector(".agent-markdown")?.getAttribute("data-preview"),
  ).toBe("2");
  expect(
    result.querySelector(".agent-markdown")?.getAttribute("data-preview"),
  ).toBe("2");
  const expandResult = within(result as HTMLElement).getByRole("button", {
    name: "Expand result",
  });
  expect(expandResult.textContent).toBe("");
  expect(expandResult.querySelector("svg")).toBeTruthy();
  expect(result.querySelector(".agent-message-heading")?.lastElementChild).toBe(
    expandResult,
  );
  await user.click(
    within(task as HTMLElement).getByRole("button", { name: "Expand task" }),
  );
  await user.click(expandResult);
  expect(await view.findByText(/Full task instructions/)).toBeTruthy();
  expect(
    await view.findByRole("heading", { name: "Full result details", level: 3 }),
  ).toBeTruthy();
  expect(view.getByRole("listitem").querySelector("strong")?.textContent).toBe(
    "Reviewed",
  );
  expect(
    view.getByRole("link", { name: "steps.ts" }).querySelector("code"),
  ).toBeTruthy();
  expect(view.getByRole("cell", { name: "Passed" })).toBeTruthy();
  expect(
    view.queryByText(/open-ticket|private-chat|private-turn|private-request/),
  ).toBeNull();
  await user.click(
    within(result as HTMLElement).getByRole("button", {
      name: "Collapse result",
    }),
  );
  await waitFor(() =>
    expect(
      view.queryByRole("heading", { name: "Full result details" }),
    ).toBeNull(),
  );
  view.rerender(<Feed history={history} hide />);
  expect(view.queryByText(/Do this task/)).toBeNull();
  expect(view.queryByText("Nested result")).toBeNull();
  expect(view.getByText("Parent result")).toBeTruthy();
  expect(view.queryByText("Worker progress")).toBeNull();
  const header = view.container.querySelector<HTMLElement>(
    '[data-history-key="workflow:worker"]',
  )!;
  expect(header.tagName).toBe("DIV");
  expect(header.querySelector("summary")).toBeNull();
  await user.click(within(header).getByText("Coding worker"));
  expect(view.queryByText(/Do this task/)).toBeNull();
  expect(view.queryByText("Research helper")).toBeNull();
  expect(view.queryByText("Helper progress")).toBeNull();
  expect(view.queryByRole("button", { name: "Show hidden steps" })).toBeNull();
});

test("debug reveals workflow branches and steps hidden by presentation options", () => {
  const history = [
    spawn,
    step(2, "worker", "helper-spawn", {
      kind: "workflow.spawn",
      child_workflow_id: "helper",
      description: "Research helper",
    }),
    step(
      3,
      "helper",
      "helper-message",
      { kind: "llm.generate" },
      "Found the answer",
    ),
    step(4, "helper", "helper-tool", {
      kind: "llm.tool",
      input: { call: { name: "exec", arguments: { command: "pwd" } } },
    }),
  ];
  const view = render(<Feed history={history} hide />);
  expect(view.container.querySelector("details.workflow-branch")).toBeNull();
  expect(view.queryByText("Research helper")).toBeNull();
  view.rerender(<Feed history={history} hide debug />);
  function expand(id: string) {
    const branch = view.container.querySelector<HTMLDetailsElement>(
      `details[data-history-key="workflow:${id}"]`,
    )!;
    branch.open = true;
    fireEvent(branch, new Event("toggle"));
  }
  expand("worker");
  expand("helper");
  expect(view.getByText("Found the answer")).toBeTruthy();
  expect(view.getByText("pwd")).toBeTruthy();
  view.rerender(<Feed history={history} hide />);
  expect(view.getByText("Coding worker")).toBeTruthy();
  expect(view.container.querySelector("details.workflow-branch")).toBeNull();
  expect(view.queryByText("Found the answer")).toBeNull();
  expect(view.queryByText("pwd")).toBeNull();
});

test("reloading and switching checkpoints only use references and deliveries on selected paths", () => {
  const history = [
    spawn,
    step(2, "worker", "reply", {
      kind: "agent.reply",
      input: { result: "Old result" },
    }),
    step(3, "worker", "new-reply", {
      kind: "agent.reply",
      input: { result: "Unreferenced reply" },
    }),
    step(
      4,
      "root",
      "input",
      { kind: "agent.input" },
      { kind: "agent", event: ref("reply") },
      { deferred_delivery: true, previous_step_id: "spawn" },
    ),
    step(
      5,
      "root",
      "old",
      { kind: "workflow.resume", step_id: "input" },
      null,
      { previous_step_id: "input" },
    ),
    step(6, "root", "new", { kind: "llm.generate" }, "New branch", {
      previous_step_id: "input",
    }),
  ];
  const execution: Execution = {
    id: "execution",
    root_workflow_id: "root",
    status: "paused",
    checkpoint: { heads: { root: "old", worker: "reply" } },
  };
  const first = render(<Feed history={history} execution={execution} />);
  expect(first.getByText("Old result")).toBeTruthy();
  first.unmount();
  const view = render(<Feed history={history} execution={execution} />);
  expect(view.getByText("Old result")).toBeTruthy();
  view.rerender(
    <Feed
      history={history}
      execution={{
        ...execution,
        checkpoint: { heads: { root: "old", worker: "new-reply" } },
      }}
    />,
  );
  expect(view.queryByText("Old result")).toBeNull();
  expect(
    view.getByText("Worker result is not available in this history."),
  ).toBeTruthy();
  view.rerender(
    <Feed
      history={history}
      execution={{
        ...execution,
        checkpoint: { heads: { root: "new", worker: "reply" } },
      }}
    />,
  );
  expect(view.queryByText(/Result from/)).toBeNull();
  expect(view.getByText("New branch")).toBeTruthy();
});
