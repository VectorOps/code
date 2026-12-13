import { DebugProvider } from "../src/components/Diagnostics";
import { StrictMode, useState, type ComponentProps } from "react";
import { act, render, waitFor, within } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import * as vitest from "vitest";
import { Workspace } from "../src/screens/Workspace";
import type {
  AgentRoster,
  Execution,
  HistoryItem,
  InputRequest,
} from "../src/models/runner";
import { createPortal } from "react-dom";
import { useFocusBlocker, useFocusRegion } from "../src/focus/FocusProvider";
import { defaultStepRegistry } from "../src/components/steps/defaults";
import { PromptHistoryApi } from "../src/communication/prompt-history";
import { RunnerConnection } from "../src/communication/websocket";
import * as preparation from "../src/models/image-preparation";
import { settingsHost, SettingsHarness } from "./desktop-settings-fixture";

vitest.beforeEach(() => {
  vitest.vi.stubGlobal(
    "ResizeObserver",
    class implements ResizeObserver {
      observe() {}
      unobserve() {}
      disconnect() {}
    },
  );
});

vitest.afterEach(() => vitest.vi.unstubAllGlobals());

const reviewerRoster: AgentRoster = {
  revision: 1,
  agents: [
    {
      workflow_id: "worker",
      parent_workflow_id: "root",
      reference: "builtin:subagent",
      name: "Review worker",
      description: "Code reviewer",
      status: "waiting",
    },
  ],
};

vitest.test(
  "trimmed launches and replies still resolve in the transcript and Subagents pane",
  async () => {
    const props = workspaceProps();
    const spawn: HistoryItem = {
      position: 1,
      step: {
        id: "worker-spawn",
        workflow_id: "root",
        operation: {
          kind: "workflow.spawn",
          child_workflow_id: "worker",
          description: "Code reviewer",
          persistent_agent: true,
        },
        outcome: { kind: "completed" },
      },
    };
    const reply: HistoryItem = {
      position: 2,
      step: {
        id: "reply",
        workflow_id: "worker",
        operation: {
          kind: "agent.reply",
          input: { result: "The changes pass review." },
        },
        outcome: { kind: "completed" },
      },
    };
    const waiting: HistoryItem = {
      position: 3,
      step: {
        id: "worker-wait",
        previous_step_id: "reply",
        workflow_id: "worker",
        operation: { kind: "agent.receive", input: { slot: "tasks" } },
        outcome: { kind: "pending" },
      },
    };
    const receive: HistoryItem = {
      position: 4,
      step: {
        id: "receipt",
        previous_step_id: "worker-spawn",
        workflow_id: "root",
        operation: { kind: "agent.input" },
        outcome: {
          kind: "completed",
          result: {
            kind: "agent",
            event: {
              agent_id: "worker",
              turn_id: "turn",
              completion_step_id: "reply",
            },
          },
        },
        deferred_delivery: true,
        deliveries: ["receipt"],
      },
    };
    const send: HistoryItem = {
      position: 5,
      step: {
        id: "send",
        previous_step_id: "receipt",
        workflow_id: "root",
        operation: {
          kind: "llm.tool",
          input: {
            call: {
              name: "send_agent",
              arguments: {
                agent_id: "worker",
                input: { task: "Check the next patch" },
              },
            },
          },
        },
        outcome: { kind: "pending" },
      },
    };
    const execution: Execution = {
      id: props.selected,
      root_workflow_id: "root",
      status: "running",
      checkpoint: { heads: { root: "send", worker: "worker-wait" } },
    };
    const session = {
      execution_id: props.selected,
      root_workflow_id: "root",
      reference: "builtin:coordinator",
      status: "running",
      active: true,
      pending_inputs: 0,
    };
    const workflowStates = {
      worker: {
        id: "worker",
        definition_ref: "builtin:subagent",
        name: "Review worker",
      },
    };
    let resolveOlder: (value: {
      items: HistoryItem[];
      next_cursor: null;
    }) => void = () => {};
    const older = new Promise<{ items: HistoryItem[]; next_cursor: null }>(
      (resolve) => {
        resolveOlder = resolve;
      },
    );
    const readSubagentSpawns = vitest.vi.fn().mockReturnValueOnce(older);
    const readHistoryReferences = vitest.vi.fn(
      async (_executionId: string, head: string, ids: string[]) => ({
        items: (head === "send"
          ? [spawn, receive]
          : head === "worker-wait"
            ? [reply, waiting]
            : []
        ).filter((item) =>
          ids.includes(String((item.step as { id: string }).id)),
        ),
        next_cursor: null,
      }),
    );
    const readAgentActivity = vitest.vi
      .fn()
      .mockResolvedValue({ items: [reply, waiting], next_cursor: null });
    const renderProps = {
      ...props,
      sessions: [session],
      execution,
      workflowStates,
      hasOlder: true,
      pending: [],
      readSubagentSpawns,
      readHistoryReferences,
      readAgentActivity,
    };
    const view = render(
      <Workspace {...renderProps} history={[receive, send]} />,
    );
    const feed = within(
      view.getByRole("region", { name: "Conversation history" }),
    );
    vitest
      .expect(await feed.findByText("The changes pass review."))
      .toBeTruthy();
    vitest.expect(feed.getByText("Result from Review worker")).toBeTruthy();
    vitest.expect(feed.getByText("Task for Review worker")).toBeTruthy();
    vitest
      .expect(readHistoryReferences)
      .toHaveBeenCalledWith(
        props.selected,
        "worker-wait",
        ["reply"],
        undefined,
      );
    await act(async () => resolveOlder({ items: [spawn], next_cursor: null }));
    vitest
      .expect(await feed.findByText("Result from Code reviewer"))
      .toBeTruthy();
    vitest.expect(feed.getByText("Task for Code reviewer")).toBeTruthy();
    vitest.expect(feed.queryByText("Reply to parent")).toBeNull();
    vitest.expect(feed.queryByText("Code reviewer")).toBeNull();

    view.rerender(
      <Workspace
        {...renderProps}
        history={[receive, send]}
        agentRoster={reviewerRoster}
      />,
    );
    await userEvent
      .setup()
      .click(view.getByRole("button", { name: "Subagents" }));
    const pane = within(view.getByLabelText("Work inspector"));
    vitest.expect(pane.getByText("Code reviewer")).toBeTruthy();
    vitest
      .expect(readSubagentSpawns)
      .toHaveBeenCalledExactlyOnceWith(props.selected, ["worker"], undefined);
    vitest
      .expect(readHistoryReferences)
      .toHaveBeenCalledWith(
        props.selected,
        "send",
        ["worker-spawn"],
        undefined,
      );
    vitest.expect(readAgentActivity).not.toHaveBeenCalled();
    view.rerender(
      <Workspace
        {...renderProps}
        history={[send]}
        agentRoster={reviewerRoster}
      />,
    );
    vitest.expect(pane.getByText("Code reviewer")).toBeTruthy();
    vitest.expect(feed.getByText("Task for Code reviewer")).toBeTruthy();
    vitest.expect(feed.queryByText("The changes pass review.")).toBeNull();
    await userEvent
      .setup()
      .click(pane.getByRole("button", { name: /Code reviewer/ }));
    vitest
      .expect(await pane.findByText("The changes pass review."))
      .toBeTruthy();
    vitest
      .expect(readAgentActivity)
      .toHaveBeenCalledExactlyOnceWith(props.selected, "worker-wait");
    vitest.expect(feed.queryByText("The changes pass review.")).toBeNull();
    vitest
      .expect(pane.queryByRole("button", { name: "Debug steps" }))
      .toBeNull();
    await userEvent
      .setup()
      .click(pane.getByRole("button", { name: "Back to Subagents" }));
    const replacement: HistoryItem = {
      position: 6,
      step: {
        id: "replacement",
        workflow_id: "root",
        operation: (
          send.step as { operation: NonNullable<HistoryItem["step"]> }
        ).operation,
        outcome: { kind: "pending" },
      },
    };
    view.rerender(
      <Workspace
        {...renderProps}
        history={[replacement]}
        agentRoster={{ revision: 2, agents: [] }}
        execution={{
          ...execution,
          checkpoint: { heads: { root: "replacement", worker: "worker-wait" } },
        }}
      />,
    );
    vitest.expect(pane.queryByText("Code reviewer")).toBeNull();
    vitest.expect(feed.queryByText("Task for Code reviewer")).toBeNull();
    vitest.expect(feed.getByText("Task for Review worker")).toBeTruthy();
  },
);

vitest.test(
  "agent activity opens separate debug and step details views for older records",
  async () => {
    const props = workspaceProps();
    const spawn: HistoryItem = {
      position: 1,
      step: {
        id: "spawn",
        workflow_id: "root",
        operation: {
          kind: "workflow.spawn",
          child_workflow_id: "worker",
          description: "Reviewer",
        },
        outcome: { kind: "completed" },
      },
    };
    const message: HistoryItem = {
      position: 2,
      step: {
        id: "worker-message",
        workflow_id: "worker",
        operation: { kind: "llm.generate" },
        outcome: { kind: "completed", result: "Review complete" },
      },
    };
    const workerProps = {
      ...props,
      history: [spawn],
      agentRoster: {
        ...reviewerRoster,
        agents: [{ ...reviewerRoster.agents[0], description: "Reviewer" }],
      },
      execution: {
        id: props.selected,
        root_workflow_id: "root",
        status: "running",
        checkpoint: { heads: { root: "spawn", worker: "worker-message" } },
      },
      sessions: [
        {
          execution_id: props.selected,
          root_workflow_id: "root",
          reference: "builtin:coordinator",
          status: "running",
          active: true,
          pending_inputs: 0,
        },
      ],
      readAgentActivity: vitest.vi.fn(async () => ({
        items: [message],
        next_cursor: null,
      })),
    } satisfies ComponentProps<typeof Workspace>;
    const contents = (debug: boolean) => (
      <DebugProvider value={debug}>
        <Workspace {...workerProps} />
      </DebugProvider>
    );
    const view = render(contents(true));
    const user = userEvent.setup();
    await user.click(view.getByRole("button", { name: "Subagents" }));
    const pane = within(view.getByLabelText("Work inspector"));
    await user.click(pane.getByRole("button", { name: /Reviewer/ }));
    const messageBody = await pane.findByText("Review complete");
    vitest.expect(pane.queryByText(/Raw steps/)).toBeNull();

    await user.click(messageBody);
    vitest
      .expect(pane.getByRole("heading", { name: "Activity details" }))
      .toBeTruthy();
    vitest.expect(pane.getByText("worker-message")).toBeTruthy();
    vitest
      .expect(pane.queryByRole("heading", { name: "Agent activity" }))
      .toBeNull();
    await user.click(
      pane.getByRole("button", { name: "Back to Agent activity" }),
    );
    await user.click(pane.getByRole("button", { name: "Debug steps" }));
    vitest
      .expect(pane.getByRole("heading", { name: "Debug steps" }))
      .toBeTruthy();
    vitest.expect(pane.queryByText("Review complete")).toBeNull();
    vitest
      .expect(pane.queryByRole("button", { name: /workflow.spawn/ }))
      .toBeNull();
    await user.click(
      pane.getByRole("button", { name: /llm.generate \/ completed/ }),
    );
    vitest.expect(pane.getByText("worker-message")).toBeTruthy();
    await user.click(pane.getByRole("button", { name: "Back to Debug steps" }));
    vitest
      .expect(pane.getByRole("heading", { name: "Debug steps" }))
      .toBeTruthy();
    vitest.expect(workerProps.readAgentActivity).toHaveBeenCalledTimes(1);

    view.rerender(contents(false));
    vitest
      .expect(pane.getByRole("heading", { name: "Agent activity" }))
      .toBeTruthy();
    vitest
      .expect(pane.queryByRole("button", { name: "Debug steps" }))
      .toBeNull();
    view.rerender(contents(true));
    vitest
      .expect(pane.getByRole("heading", { name: "Agent activity" }))
      .toBeTruthy();
  },
);

vitest.test(
  "Subagents shows the live tree immediately without scanning trimmed history",
  async () => {
    function spawn(
      position: number,
      id: string,
      owner: string,
      child: string,
      previous: string | null,
      description: string,
    ): HistoryItem {
      return {
        position,
        step: {
          id,
          workflow_id: owner,
          previous_step_id: previous,
          operation: {
            kind: "workflow.spawn",
            child_workflow_id: child,
            description,
            persistent_agent: true,
          },
          outcome: { kind: "completed" },
        },
      };
    }
    const early = [
      spawn(1, "worker-spawn", "root", "worker", null, "Review the changes"),
      spawn(2, "helper-spawn", "worker", "helper", null, "Check evidence"),
      spawn(
        3,
        "removed-spawn",
        "root",
        "discarded",
        "worker-spawn",
        "Discarded branch",
      ),
      spawn(
        4,
        "completed-spawn",
        "root",
        "finished",
        "worker-spawn",
        "Completed work",
      ),
    ];
    const history: HistoryItem[] = [
      {
        position: 5,
        step: {
          id: "finished",
          workflow_id: "finished",
          operation: { kind: "workflow.complete" },
          outcome: { kind: "completed" },
        },
      },
      {
        position: 6,
        step: {
          id: "helper-work",
          workflow_id: "helper",
          operation: { kind: "llm.generate" },
          outcome: { kind: "streaming", state: "Checking evidence now" },
        },
      },
      {
        position: 7,
        step: {
          id: "waiting",
          workflow_id: "worker",
          previous_step_id: "helper-spawn",
          operation: { kind: "agent.receive", input: { slot: "tasks" } },
          outcome: { kind: "pending" },
        },
      },
      {
        position: 8,
        step: {
          id: "root-head",
          workflow_id: "root",
          previous_step_id: "completed-spawn",
          operation: { kind: "agent.input" },
          outcome: { kind: "pending" },
        },
      },
    ];
    const session = {
      execution_id: request.execution_id,
      reference: "builtin:coordinator",
      name: "Coordinator",
      description: "Coordinate code reviews",
      root_workflow_id: "root",
      active: true,
      status: "paused",
      pending_inputs: 1,
    };
    const execution: Execution = {
      id: session.execution_id,
      root_workflow_id: "root",
      status: "paused",
      checkpoint: {
        heads: {
          root: "root-head",
          worker: "waiting",
          helper: "helper-work",
          finished: "finished",
        },
      },
    };
    const readSubagentSpawns = vitest.vi.fn();
    const readHistoryReferences = vitest.vi.fn(
      async (_executionId: string, head: string, ids: string[]) => {
        const records =
          head === "root-head"
            ? [early[0], early[3]]
            : head === "waiting"
              ? [early[1], history[2]]
              : head === "finished"
                ? [history[0]]
                : head === "helper-work"
                  ? [history[1]]
                  : [];
        return {
          items: records.filter((item) =>
            ids.includes(String((item.step as { id: string }).id)),
          ),
          next_cursor: null,
        };
      },
    );
    const readAgentActivity = vitest.vi.fn(
      async (_executionId: string, head: string) => ({
        items:
          head === "waiting"
            ? [early[1], history[2]]
            : head === "helper-work"
              ? [history[1]]
              : [],
        next_cursor: null,
      }),
    );
    const props = {
      ...workspaceProps(),
      sessions: [session],
      execution,
      history,
      hasOlder: true,
      readSubagentSpawns,
      readHistoryReferences,
      readAgentActivity,
      agentRoster: {
        revision: 1,
        agents: [
          {
            workflow_id: "worker",
            parent_workflow_id: "root",
            reference: "builtin:coding_worker",
            name: "Coding worker",
            description: "Review the changes",
            status: "waiting",
          },
          {
            workflow_id: "helper",
            parent_workflow_id: "worker",
            reference: "builtin:helper",
            name: "Helper",
            description: "Check evidence",
            status: "running",
          },
        ],
      },
      workflowStates: {
        root: {
          id: "root",
          definition_ref: "builtin:coordinator",
          presentation: { options: ["hide_subworkflows"] },
        },
        worker: {
          id: "worker",
          definition_ref: "builtin:coding_worker",
          name: "Coding worker",
        },
        helper: {
          id: "helper",
          definition_ref: "builtin:helper",
          name: "Helper",
        },
      },
    } satisfies ComponentProps<typeof Workspace>;
    const view = render(<Workspace {...props} />);
    const user = userEvent.setup();
    const opener = view.getByRole("button", { name: "Subagents" });
    vitest
      .expect(opener.previousElementSibling)
      .toBe(view.getByRole("button", { name: "Settings" }));
    vitest.expect(readSubagentSpawns).not.toHaveBeenCalled();
    await user.click(opener);
    const panel = within(view.getByLabelText("Work inspector"));
    vitest
      .expect(panel.getByRole("heading", { name: "Subagents" }))
      .toBeTruthy();
    vitest.expect(panel.getByText("Coordinator")).toBeTruthy();
    vitest.expect(panel.getByText("Coordinate code reviews")).toBeTruthy();
    const worker = panel.getByText("Coding worker").closest("li")!;
    vitest.expect(within(worker).getByText("Review the changes")).toBeTruthy();
    vitest
      .expect(
        within(worker).getByRole("img", {
          name: "Workflow status: waiting for task",
        }),
      )
      .toBeTruthy();
    const helper = within(worker).getByText("Helper").closest("li")!;
    vitest.expect(within(helper).getByText("Check evidence")).toBeTruthy();
    vitest
      .expect(
        within(helper).getByRole("img", {
          name: "Workflow status: running",
        }),
      )
      .toBeTruthy();
    vitest
      .expect(
        panel.getByRole("img", { name: "Workflow status: Input required (1)" }),
      )
      .toBeTruthy();
    vitest.expect(panel.queryByText("Completed work")).toBeNull();
    vitest.expect(panel.queryByText("Discarded branch")).toBeNull();
    await user.click(
      within(helper).getByRole("button", { name: /Helper Check evidence/ }),
    );
    vitest
      .expect(panel.getByRole("heading", { name: "Agent activity" }))
      .toBeTruthy();
    vitest.expect(await panel.findByText("Checking evidence now")).toBeTruthy();
    const back = panel.getByRole("button", { name: "Back to Subagents" });
    vitest.expect(back.textContent).toBe("");
    vitest.expect(back.querySelector("svg")).toBeTruthy();
    await user.click(back);
    vitest
      .expect(panel.getByRole("heading", { name: "Subagents" }))
      .toBeTruthy();
    await user.click(
      panel.getByRole("button", { name: /Coding worker Review the changes/ }),
    );
    const helperCard = panel
      .getByText("Check evidence")
      .closest(".agent-card")!;
    await user.click(
      within(helperCard as HTMLElement).getByRole("button", {
        name: "View activity",
      }),
    );
    vitest.expect(await panel.findByText("Checking evidence now")).toBeTruthy();
    await user.click(panel.getByRole("button", { name: "Back to Subagents" }));
    vitest.expect(readSubagentSpawns).not.toHaveBeenCalled();
    vitest
      .expect(
        within(
          view.getByRole("region", { name: "Conversation history" }),
        ).queryByText("Review the changes"),
      )
      .toBeNull();
    view.rerender(
      <Workspace
        {...props}
        agentRoster={{ revision: 2, agents: [] }}
        pending={[]}
      />,
    );
    vitest.expect(panel.queryByText("Coding worker")).toBeNull();
    vitest.expect(panel.getByText("No live subagents.")).toBeTruthy();
    await user.keyboard("{Escape}");
    vitest.expect(view.queryByLabelText("Work inspector")).toBeNull();
    vitest.expect(document.activeElement).toBe(opener);

    view.rerender(
      <Workspace
        {...props}
        history={[...early, ...history]}
        hasOlder={false}
      />,
    );
    const feed = within(
      view.getByRole("region", { name: "Conversation history" }),
    );
    const workerCard = feed.getByText("Review the changes").closest("section")!;
    await user.click(
      within(workerCard).getByRole("button", { name: "View activity" }),
    );
    const directPanel = within(view.getByLabelText("Work inspector"));
    vitest
      .expect(directPanel.getByRole("heading", { name: "Agent activity" }))
      .toBeTruthy();
    vitest
      .expect(directPanel.queryByRole("button", { name: "Back to Subagents" }))
      .toBeNull();
    await user.click(
      directPanel.getByRole("button", { name: "View activity" }),
    );
    vitest.expect(directPanel.getByText("Checking evidence now")).toBeTruthy();
    vitest
      .expect(directPanel.queryByRole("button", { name: "Back to Subagents" }))
      .toBeNull();
    const close = directPanel.getByRole("button", { name: "Close inspector" });
    vitest.expect(close.textContent).toBe("");
    vitest.expect(close.querySelector("svg")).toBeTruthy();
    await user.click(close);
    vitest.expect(view.queryByLabelText("Work inspector")).toBeNull();
  },
);

vitest.test(
  "a coordinator with a pending chat and a running worker can stop, resume, and send the saved draft",
  async () => {
    const props = workspaceProps();
    const onResume = vitest.vi.fn(async () => {});
    const running = {
      execution_id: "session-a",
      reference: "builtin:coordinator",
      status: "running",
      active: true,
      pending_inputs: 1,
    };
    const view = render(
      <Workspace
        {...props}
        sessions={[running]}
        execution={{
          id: request.execution_id,
          root_workflow_id: "root",
          status: "running",
          checkpoint: {
            heads: { root: request.request_id, worker: "working" },
          },
        }}
        history={[
          {
            position: 1,
            step: {
              id: "spawn",
              workflow_id: "root",
              operation: {
                kind: "workflow.spawn",
                child_workflow_id: "worker",
                description: "Coding worker",
              },
              outcome: { kind: "completed" },
            },
          },
          {
            position: 2,
            step: {
              id: request.request_id,
              previous_step_id: "spawn",
              workflow_id: "root",
              operation: { kind: "agent.input" },
              outcome: { kind: "pending" },
              deferred_delivery: true,
            },
          },
          {
            position: 3,
            step: {
              id: "working",
              workflow_id: "worker",
              operation: { kind: "llm.generate" },
              outcome: { kind: "streaming" },
            },
          },
        ]}
        onResume={onResume}
      />,
    );
    const user = userEvent.setup();
    const draft = view.getByLabelText("Message draft");
    await user.type(draft, "Saved instruction");
    pasteClipboard(draft, "", [
      new File(["png"], "shot.png", { type: "image/png" }),
    ]);
    await waitFor(() =>
      vitest.expect(view.getByAltText("shot.png")).toBeTruthy(),
    );
    const stop = view.getByRole("button", { name: "Stop workflow" });
    vitest.expect(stop.closest(".composer-area")).not.toBeNull();
    vitest.expect(view.getByText("Running...")).toBeTruthy();
    vitest
      .expect(view.queryByRole("button", { name: "Send message" }))
      .toBeNull();
    await user.click(stop);
    vitest.expect(props.onStop).toHaveBeenCalledOnce();
    vitest.expect(props.onReply).not.toHaveBeenCalled();
    vitest
      .expect(view.getByLabelText("Message draft"))
      .toHaveProperty("value", "Saved instruction");
    view.rerender(
      <Workspace
        {...props}
        sessions={[
          { ...running, status: "cancelled", active: false, pending_inputs: 0 },
        ]}
        pending={[]}
        onResume={onResume}
      />,
    );
    await user.click(view.getByRole("button", { name: "Start workflow" }));
    vitest.expect(onResume).toHaveBeenCalledOnce();
    vitest.expect(props.onReply).not.toHaveBeenCalled();
    vitest.expect(view.getByAltText("shot.png")).toBeTruthy();
    vitest
      .expect(view.getByLabelText("Message draft"))
      .toHaveProperty("value", "Saved instruction");
    const resumedRequest = { ...request, request_id: "resumed-chat" };
    view.rerender(
      <Workspace
        {...props}
        sessions={[
          { ...running, status: "paused", active: false, pending_inputs: 1 },
        ]}
        pending={[resumedRequest]}
        onResume={onResume}
      />,
    );
    await user.click(view.getByRole("button", { name: "Send message" }));
    vitest.expect(props.onReply).toHaveBeenCalledWith(
      resumedRequest,
      {
        content: [
          { type: "text", text: "Saved instruction" },
          { type: "image", mime_type: "image/png", data: "cG5n" },
        ],
      },
      vitest.expect.any(String),
    );
    vitest
      .expect(view.getByLabelText("Message draft"))
      .toHaveProperty("value", "");
  },
);

vitest.test(
  "queued steering messages can be removed individually",
  async () => {
    const onRemoveSteering = vitest.vi.fn(async () => false);
    const messages = [
      { id: "first", created_at: "2026-01-01", payload: "First instruction" },
      { id: "second", created_at: "2026-01-01", payload: "Second instruction" },
    ];
    const props = {
      ...workspaceProps(),
      onRemoveSteering,
      steering: {
        address: {
          execution_id: "session-a",
          workflow_id: "root",
          conversation_id: "steer",
        },
        messages,
        count: 2,
      },
    };
    const view = render(<Workspace {...props} />);
    const user = userEvent.setup();
    await user.click(
      view.getByRole("button", { name: "2 queued steering messages" }),
    );
    for (const disabled of [
      { enabled: false, busy: false },
      { enabled: true, busy: true },
    ]) {
      view.rerender(<Workspace {...props} {...disabled} />);
      const remove = view.getAllByRole("button", { name: "Remove" })[1];
      vitest.expect(remove).toHaveProperty("disabled", true);
      await user.click(remove);
      vitest.expect(onRemoveSteering).not.toHaveBeenCalled();
    }
    view.rerender(<Workspace {...props} />);
    await user.click(view.getAllByRole("button", { name: "Remove" })[1]);
    vitest.expect(onRemoveSteering).toHaveBeenCalledExactlyOnceWith("second");
    vitest.expect(view.getByText("Second instruction")).toBeTruthy();
    view.rerender(
      <Workspace
        {...props}
        steering={{ ...props.steering, messages: [messages[0]], count: 1 }}
      />,
    );
    vitest.expect(view.queryByText("Second instruction")).toBeNull();
    vitest.expect(view.getByText("First instruction")).toBeTruthy();
    vitest
      .expect(view.getByRole("button", { name: "1 queued steering messages" }))
      .toBeTruthy();
    view.rerender(
      <Workspace
        {...props}
        steering={{ ...props.steering, messages: [], count: 0 }}
      />,
    );
    vitest.expect(view.getByText("No queued steering messages.")).toBeTruthy();
    vitest.expect(view.queryByRole("button", { name: "Remove" })).toBeNull();
    vitest
      .expect(view.queryByRole("button", { name: /queued steering messages/ }))
      .toBeNull();
  },
);

vitest.test("workflow permissions open in a contextual slideout", async () => {
  const view = render(
    <Workspace
      {...workspaceProps()}
      workflowPermissions={<p>Root workflow rule editor</p>}
    />,
  );
  const user = userEvent.setup();
  const permissions = view.getByRole("button", { name: "Permissions" });
  vitest.expect(permissions.textContent).toBe("");
  vitest.expect(permissions.querySelector("svg")).not.toBeNull();
  await user.click(permissions);
  vitest.expect(view.getByText("Workflow permissions")).toBeTruthy();
  vitest.expect(view.getByText("Root workflow rule editor")).toBeTruthy();
  vitest.expect(view.getByLabelText("Work inspector")).toBeTruthy();
});

vitest.test(
  "pending pill only counts decisions and opens their inspector",
  async () => {
    const props = workspaceProps();
    const view = render(<Workspace {...props} />);
    const user = userEvent.setup();
    vitest.expect(view.queryByRole("button", { name: /^pending/i })).toBeNull();
    const question: InputRequest = {
      ...request,
      request_id: "question",
      request_type: undefined,
      channel: "agent.question",
    };
    view.rerender(<Workspace {...props} pending={[request, question]} />);
    const pill = view.getByRole("button", { name: "pending 1" });
    vitest.expect(pill.className).toBe("steering-queue-button");
    await user.click(pill);
    vitest
      .expect(view.getByRole("heading", { name: "Pending decisions" }))
      .toBeTruthy();
    await user.keyboard("{Escape}");
    view.rerender(<Workspace {...props} pending={[]} />);
    vitest.expect(view.queryByRole("button", { name: /^pending/i })).toBeNull();
  },
);

vitest.test(
  "info icon exposes stats without a redundant header workflow status indicator",
  async () => {
    const props = workspaceProps();
    props.loadDiskUsage = vitest.vi.fn(async (executionId) => ({
      execution_id: executionId,
      size_bytes: 2048,
    }));
    const session = {
      execution_id: props.selected,
      reference: "chat:workflow",
      status: "paused",
      active: false,
      pending_inputs: 1,
      usage: {
        totals: {
          input_tokens: 1234,
          output_tokens: 56,
          cost_estimate_usd: "0.0123",
          estimated_calls: 2,
          incomplete_calls: 1,
        },
        root_context: null,
      },
    };
    const view = render(<Workspace {...props} sessions={[session]} />);
    const user = userEvent.setup();
    vitest.expect(view.queryByRole("button", { name: "Session" })).toBeNull();
    const statusIcon = view.getByRole("img", { name: /Workflow status:/ });
    vitest.expect(statusIcon.closest(".session-sidebar")).not.toBeNull();
    vitest
      .expect(view.container.querySelector(".session-header .status-icon"))
      .toBeNull();
    const info = view.getByRole("button", { name: "Workflow stats" });
    vitest.expect(props.loadDiskUsage).not.toHaveBeenCalled();
    vitest.expect(info.textContent).toBe("");
    await user.click(info);
    vitest.expect(await view.findByText("2 KiB")).toBeTruthy();
    vitest.expect(props.loadDiskUsage).toHaveBeenCalledWith(props.selected);
    vitest
      .expect(view.getByRole("heading", { name: "Workflow stats" }))
      .toBeTruthy();
    vitest.expect(view.getByText("$0.0123")).toBeTruthy();
    vitest.expect(view.getByText("56")).toBeTruthy();
    vitest.expect(view.getByText(/cost may be understated/)).toBeTruthy();
    vitest.expect(view.queryByText(props.endpoint)).toBeNull();
    view.rerender(
      <Workspace {...props} sessions={[{ ...session, usage: undefined }]} />,
    );
    vitest.expect(view.getByText("No usage reported yet.")).toBeTruthy();
    await user.keyboard("{Escape}");
    view.rerender(<Workspace {...props} selected="" />);
    vitest
      .expect(view.queryByRole("button", { name: "Workflow stats" }))
      .toBeNull();
  },
);

vitest.test(
  "connection settings retain configuration and full connection status",
  async () => {
    const status = "Disconnected; reconnecting (check endpoint and token)";
    const view = render(
      <Workspace
        {...workspaceProps()}
        status={status}
        connection={<input aria-label="WebSocket endpoint" />}
      />,
    );
    const user = userEvent.setup();
    await user.click(view.getByRole("button", { name: "Connection settings" }));
    vitest
      .expect(view.getByRole("heading", { name: "Connection settings" }))
      .toBeTruthy();
    vitest.expect(view.getByRole("status").textContent).toBe(status);
    vitest.expect(view.getByLabelText("WebSocket endpoint")).toBeTruthy();
  },
);

const request: InputRequest = {
  request_id: "message-request",
  execution_id: "session-a",
  workflow_id: "root",
  request_type: "chat.message.v1",
  channel: "user.message",
  response_type: "text",
  payload: {},
};

vitest.test(
  "workflow deletion is a header action requiring explicit confirmation",
  async () => {
    const onDelete = vitest.vi.fn(async () => false);
    const session = {
      execution_id: "session-a",
      reference: "chat:workflow",
      name: "My conversation",
      status: "completed",
      active: false,
      pending_inputs: 0,
    };
    const props = {
      ...workspaceProps(),
      sessions: [session],
      pending: [],
      onDelete,
    };
    const view = render(<Workspace {...props} />);
    const user = userEvent.setup();
    const icon = view.getByRole("button", { name: "Delete workflow" });
    vitest.expect(icon.closest(".session-header")).not.toBeNull();
    await user.click(icon);
    vitest.expect(onDelete).not.toHaveBeenCalled();
    vitest.expect(view.getByText("Delete “My conversation”?")).toBeTruthy();
    vitest.expect(view.getByText(/This cannot be undone/)).toBeTruthy();
    await user.click(view.getByRole("button", { name: "Cancel" }));
    vitest.expect(onDelete).not.toHaveBeenCalled();
    vitest
      .expect(view.queryByRole("group", { name: "Confirm workflow deletion" }))
      .toBeNull();
    await user.click(icon);
    await user.keyboard("{Escape}");
    vitest.expect(onDelete).not.toHaveBeenCalled();
    await user.click(icon);
    await user.click(
      view.getByRole("button", { name: "Permanently delete workflow" }),
    );
    vitest.expect(onDelete).toHaveBeenCalledExactlyOnceWith("session-a");
    vitest
      .expect(view.getByRole("alert").textContent)
      .toContain("Workflow was not deleted");
    onDelete.mockResolvedValue(true);
    await user.click(
      view.getByRole("button", { name: "Permanently delete workflow" }),
    );
    vitest
      .expect(view.queryByRole("group", { name: "Confirm workflow deletion" }))
      .toBeNull();
    await user.click(icon);
    view.rerender(
      <Workspace
        {...props}
        selected="session-b"
        sessions={[session, { ...session, execution_id: "session-b" }]}
      />,
    );
    vitest
      .expect(view.queryByRole("group", { name: "Confirm workflow deletion" }))
      .toBeNull();
    vitest.expect(onDelete).toHaveBeenCalledTimes(2);
  },
);

vitest.test(
  "hide/show is next to delete and keeps the selected conversation open",
  async () => {
    const props = workspaceProps();
    const session = {
      execution_id: "session-a",
      reference: "chat:workflow",
      name: "My conversation",
      status: "running",
      active: true,
      pending_inputs: 1,
    };
    const onDelete = vitest.vi.fn(async () => true);
    const onSetSessionHidden = vitest.vi.fn(async () => true);
    const view = render(
      <Workspace
        {...props}
        sessions={[session]}
        onDelete={onDelete}
        onSetSessionHidden={onSetSessionHidden}
      />,
    );
    const user = userEvent.setup();
    const hide = view.getByRole("button", { name: "Hide from recent" });
    vitest.expect(hide.closest(".session-header")).not.toBeNull();
    vitest
      .expect(hide.nextElementSibling)
      .toBe(view.getByRole("button", { name: "Delete workflow" }));
    vitest.expect(hide.title).toBe("Hide from recent");
    await user.click(hide);
    vitest
      .expect(onSetSessionHidden)
      .toHaveBeenCalledExactlyOnceWith("session-a", true);
    view.rerender(
      <Workspace
        {...props}
        sessions={[{ ...session, hidden: true }]}
        onDelete={onDelete}
        onSetSessionHidden={onSetSessionHidden}
      />,
    );
    vitest
      .expect(view.getByRole("heading", { name: "My conversation" }))
      .toBeTruthy();
    vitest
      .expect(
        view
          .getByRole("navigation", { name: "Conversations" })
          .querySelector("button"),
      )
      .toBeNull();
    const show = view.getByRole("button", { name: "Show in recent" });
    vitest.expect(show.title).toBe("Show in recent");
    await user.click(show);
    vitest
      .expect(onSetSessionHidden)
      .toHaveBeenLastCalledWith("session-a", false);
    vitest.expect(props.onSelect).not.toHaveBeenCalled();
    vitest.expect(props.onStop).not.toHaveBeenCalled();
    vitest.expect(onDelete).not.toHaveBeenCalled();
  },
);

vitest.test(
  "hide/show requires a selected conversation and is disabled while unavailable",
  async () => {
    const props = {
      ...workspaceProps(),
      sessions: [
        {
          execution_id: "session-a",
          reference: null,
          status: "completed",
          active: false,
          pending_inputs: 0,
        },
      ],
      onSetSessionHidden: vitest.vi.fn(async () => true),
    };
    const view = render(<Workspace {...props} selected="" />);
    vitest
      .expect(view.queryByRole("button", { name: "Hide from recent" }))
      .toBeNull();
    const user = userEvent.setup();
    for (const state of [
      { enabled: false, busy: false },
      { enabled: true, busy: true },
    ]) {
      view.rerender(<Workspace {...props} {...state} />);
      const hide = view.getByRole("button", { name: "Hide from recent" });
      vitest.expect(hide).toHaveProperty("disabled", true);
      await user.click(hide);
    }
    vitest.expect(props.onSetSessionHidden).not.toHaveBeenCalled();
  },
);

vitest.test(
  "workflow deletion is unavailable without a selection or connection and blocks active runs",
  async () => {
    const props = {
      ...workspaceProps(),
      pending: [],
      onDelete: vitest.vi.fn(async () => true),
    };
    const view = render(<Workspace {...props} selected="" />);
    const user = userEvent.setup();
    vitest
      .expect(view.queryByRole("button", { name: "Delete workflow" }))
      .toBeNull();
    const session = {
      execution_id: "session-a",
      reference: null,
      status: "running",
      active: true,
      pending_inputs: 0,
    };
    view.rerender(
      <Workspace {...props} sessions={[session]} enabled={false} />,
    );
    vitest
      .expect(view.getByRole("button", { name: "Delete workflow" }))
      .toHaveProperty("disabled", true);
    view.rerender(<Workspace {...props} sessions={[session]} />);
    await user.click(view.getByRole("button", { name: "Delete workflow" }));
    for (const status of ["running", "starting", "stopping"]) {
      view.rerender(
        <Workspace {...props} sessions={[{ ...session, status }]} />,
      );
      vitest
        .expect(
          view.getByRole("button", { name: "Permanently delete workflow" }),
        )
        .toHaveProperty("disabled", true);
    }
    vitest.expect(view.getByText(/Stop the workflow and wait/)).toBeTruthy();
    view.rerender(
      <Workspace {...props} sessions={[{ ...session, status: "paused" }]} />,
    );
    vitest
      .expect(view.getByRole("button", { name: "Permanently delete workflow" }))
      .toHaveProperty("disabled", false);
    vitest.expect(props.onDelete).not.toHaveBeenCalled();
  },
);

function workspaceProps(): ComponentProps<typeof Workspace> {
  return {
    sessions: [],
    selected: "session-a",
    onSelect: vitest.vi.fn(),
    history: [],
    pending: [request],
    status: "Connected",
    endpoint: "ws://localhost",
    enabled: true,
    busy: false,
    onStop: vitest.vi.fn(),
    onReply: vitest.vi.fn(async () => true),
    newSession: null,
    connection: null,
    error: "",
    dismiss: vitest.vi.fn(),
    hasOlder: false,
  };
}

vitest.test.each(["ctrlKey", "metaKey"])(
  "%s+R opens prompt history from conversation focus and blocks refresh elsewhere",
  async (modifier) => {
    const props = workspaceProps();
    const history = new PromptHistoryApi(
      new RunnerConnection("ws://localhost", "test"),
    );
    vitest.vi
      .spyOn(history, "list")
      .mockResolvedValue({ entries: [], next_before: null });
    const view = render(
      <Workspace
        {...props}
        promptHistory={history}
        settings={<input aria-label="Setting value" />}
      />,
    );
    const user = userEvent.setup();
    await user.click(
      view.getByRole("region", { name: "Conversation history" }),
    );
    const event = new KeyboardEvent("keydown", {
      key: "r",
      [modifier]: true,
      bubbles: true,
      cancelable: true,
    });
    act(() => {
      document.activeElement!.dispatchEvent(event);
    });
    vitest.expect(event.defaultPrevented).toBe(true);
    vitest
      .expect(view.getByRole("dialog", { name: "Prompt history" }))
      .toBeDefined();
    vitest
      .expect(document.activeElement)
      .toBe(view.getByLabelText("Search submitted prompts"));
    vitest
      .expect((view.getByLabelText("History scope") as HTMLSelectElement).value)
      .toBe(modifier === "metaKey" ? "global" : "session");
    const cancel = view.getByRole("button", { name: "Cancel" });
    act(() => cancel.focus());
    const repeated = new KeyboardEvent("keydown", {
      key: "r",
      [modifier]: true,
      repeat: true,
      bubbles: true,
      cancelable: true,
    });
    act(() => {
      cancel.dispatchEvent(repeated);
    });
    vitest.expect(repeated.defaultPrevented).toBe(true);
    vitest
      .expect(view.getAllByRole("dialog", { name: "Prompt history" }))
      .toHaveLength(1);
    await user.keyboard("{Escape}");
    const filter = view.getByLabelText("Find a session");
    await user.click(filter);
    const native = new KeyboardEvent("keydown", {
      key: "r",
      [modifier]: true,
      bubbles: true,
      cancelable: true,
    });
    act(() => {
      filter.dispatchEvent(native);
    });
    vitest.expect(native.defaultPrevented).toBe(true);
    vitest
      .expect(view.queryByRole("dialog", { name: "Prompt history" }))
      .toBeNull();
    vitest.expect(document.activeElement).toBe(filter);
    await user.click(view.getByRole("button", { name: "Settings" }));
    const blocked = new KeyboardEvent("keydown", {
      key: "r",
      [modifier]: true,
      bubbles: true,
      cancelable: true,
    });
    act(() => {
      document.activeElement!.dispatchEvent(blocked);
    });
    vitest.expect(blocked.defaultPrevented).toBe(true);
    vitest
      .expect(view.queryByRole("dialog", { name: "Prompt history" }))
      .toBeNull();
    vitest.expect(props.onReply).not.toHaveBeenCalled();
  },
);

vitest.test(
  "unfocused paste appends once without replacing a stale selection, while focused paste stays native",
  async () => {
    const props = workspaceProps();
    const view = render(
      <StrictMode>
        <Workspace {...props} />
      </StrictMode>,
    );
    const user = userEvent.setup();
    const draft = view.getByLabelText("Message draft") as HTMLTextAreaElement;
    const viewport = view.getByRole("region", { name: "Conversation history" });
    await user.type(draft, "Saved");
    draft.setSelectionRange(0, 5);
    await user.click(
      view.getByRole("region", { name: "Conversation history" }),
    );
    viewport.scrollTop = 37;
    const focus = vitest.vi.spyOn(draft, "focus");
    await user.paste("one\r\ntwo");
    vitest.expect(draft.value).toBe("Savedone\ntwo");
    vitest.expect(document.activeElement).toBe(draft);
    vitest.expect(draft.selectionStart).toBe(draft.value.length);
    vitest.expect(focus).toHaveBeenCalledWith({ preventScroll: true });
    vitest.expect(viewport.scrollTop).toBe(37);
    draft.setSelectionRange(0, 5);
    await user.paste("New");
    vitest.expect(draft.value).toBe("Newone\ntwo");
    vitest.expect(props.onReply).not.toHaveBeenCalled();
  },
);

function pasteClipboard(target: EventTarget, text: string, files: File[] = []) {
  const event = new Event("paste", {
    bubbles: true,
    cancelable: true,
    composed: true,
  });
  Object.defineProperty(event, "clipboardData", {
    value: {
      files,
      items: [],
      getData: (type: string) => (type === "text/plain" ? text : ""),
    },
  });
  act(() => {
    target.dispatchEvent(event);
  });
  return event;
}

vitest.test.each(["", "Pasted caption"])(
  "pasting images outside the composer attaches once and retains mixed text %j",
  async (text) => {
    const props = workspaceProps();
    const view = render(<Workspace {...props} />);
    const user = userEvent.setup();
    const draft = view.getByLabelText("Message draft");
    await user.type(draft, "Saved draft");
    await user.click(
      view.getByRole("region", { name: "Conversation history" }),
    );
    const event = pasteClipboard(document.activeElement!, text, [
      new File(["png"], "shot.png", { type: "image/png" }),
    ]);
    vitest.expect(event.defaultPrevented).toBe(true);
    await waitFor(() =>
      vitest.expect(view.getAllByAltText("shot.png")).toHaveLength(1),
    );
    vitest.expect(draft).toHaveProperty("value", "Saved draft" + text);
    vitest.expect(document.activeElement).toBe(draft);
    vitest.expect(props.onReply).not.toHaveBeenCalled();
  },
);

vitest.test(
  "paste stays in other editors and does not enter the composer through a popup",
  async () => {
    const props = workspaceProps();
    const view = render(
      <Workspace {...props} settings={<input aria-label="Setting value" />} />,
    );
    const user = userEvent.setup();
    const filter = view.getByLabelText("Find a session");
    await user.click(filter);
    await user.paste("Filter text");
    vitest.expect(filter).toHaveProperty("value", "Filter text");
    const draft = view.getByLabelText("Message draft");
    vitest.expect(draft).toHaveProperty("value", "");
    await user.click(view.getByRole("button", { name: "Settings" }));
    const setting = view.getByLabelText("Setting value");
    await user.click(setting);
    await user.paste("Setting text");
    vitest.expect(setting).toHaveProperty("value", "Setting text");
    const blocked = pasteClipboard(document.body, "Blocked caption", [
      new File(["png"], "blocked.png", { type: "image/png" }),
    ]);
    vitest.expect(blocked.defaultPrevented).toBe(false);
    vitest.expect(draft).toHaveProperty("value", "");
    vitest.expect(view.queryByAltText("blocked.png")).toBeNull();
  },
);

vitest.test(
  "only accepted messages are recorded on the host, with stable retry keys",
  async () => {
    const props = workspaceProps();
    const history = new PromptHistoryApi(
      new RunnerConnection("ws://localhost", "test"),
    );
    const append = vitest.vi.spyOn(history, "append").mockResolvedValue({
      id: 1,
      project_id: "host-project",
      execution_id: "session-a",
      timestamp: "2026-01-01T00:00:00Z",
      text: "Saved prompt",
    });
    vitest.vi
      .mocked(props.onReply)
      .mockResolvedValueOnce(false)
      .mockResolvedValueOnce(true);
    const view = render(<Workspace {...props} promptHistory={history} />);
    const user = userEvent.setup();
    await user.type(view.getByLabelText("Message draft"), "Saved prompt");
    await user.keyboard("{Enter}");
    vitest.expect(append).not.toHaveBeenCalled();
    vitest
      .expect(view.getByLabelText("Message draft"))
      .toHaveProperty("value", "Saved prompt");
    await user.keyboard("{Enter}");
    await waitFor(() => vitest.expect(append).toHaveBeenCalledOnce());
    const key = vitest.vi.mocked(props.onReply).mock.calls[0][2];
    vitest
      .expect(append)
      .toHaveBeenCalledWith("Saved prompt", "session-a", key);
    vitest.expect(vitest.vi.mocked(props.onReply).mock.calls[1][2]).toBe(key);
    vitest
      .expect(view.getByLabelText("Message draft"))
      .toHaveProperty("value", "");
  },
);

vitest.test(
  "history storage failure does not retry an accepted message or retain its draft",
  async () => {
    const props = workspaceProps();
    const history = new PromptHistoryApi(
      new RunnerConnection("ws://localhost", "test"),
    );
    vitest.vi
      .spyOn(history, "append")
      .mockRejectedValue(new Error("Storage unavailable"));
    const view = render(<Workspace {...props} promptHistory={history} />);
    const user = userEvent.setup();
    await user.type(view.getByLabelText("Message draft"), "Accepted text");
    await user.keyboard("{Enter}");
    await waitFor(() =>
      vitest
        .expect(view.getByRole("alert").textContent)
        .toContain("Message sent"),
    );
    vitest.expect(props.onReply).toHaveBeenCalledOnce();
    vitest
      .expect(view.getByLabelText("Message draft"))
      .toHaveProperty("value", "");
  },
);

vitest.test.each(["", "Change direction"])(
  "a running workflow keeps Stop while Enter sends steering draft %j",
  async (value) => {
    const props = workspaceProps();
    const onSteer = vitest.vi.fn(async () => true);
    const view = render(
      <Workspace
        {...props}
        sessions={[
          {
            execution_id: "session-a",
            reference: "chat:workflow",
            status: "running",
            active: true,
            pending_inputs: 0,
          },
        ]}
        pending={[]}
        steering={{
          address: {
            execution_id: "session-a",
            workflow_id: "root",
            conversation_id: "steer",
          },
          messages: [],
          count: 0,
        }}
        onSteer={onSteer}
      />,
    );
    const user = userEvent.setup();
    const draft = view.getByLabelText("Message draft");
    if (value) await user.type(draft, value);
    if (value) {
      vitest
        .expect(view.getByRole("button", { name: "Stop workflow" }))
        .toHaveProperty("disabled", false);
      vitest
        .expect(view.queryByRole("button", { name: "Send message" }))
        .toBeNull();
      await user.keyboard("{Enter}");
      vitest.expect(onSteer).toHaveBeenCalledWith(value);
      vitest.expect(draft).toHaveProperty("value", "");
    }
    const stop = view.getByRole("button", { name: "Stop workflow" });
    vitest.expect(stop).toHaveProperty("disabled", false);
    await user.click(stop);
    vitest.expect(props.onStop).toHaveBeenCalledOnce();
    vitest.expect(onSteer).toHaveBeenCalledTimes(value ? 1 : 0);
    vitest.expect(props.onReply).not.toHaveBeenCalled();
    vitest.expect(draft).toHaveProperty("value", "");
  },
);

vitest.test(
  "image-only messages preserve attachments on a failed reply and reuse the retry key",
  async () => {
    const props = workspaceProps();
    const onReply = vitest.vi.fn(async () => true).mockResolvedValueOnce(false);
    const view = render(<Workspace {...props} onReply={onReply} />);
    const user = userEvent.setup();
    await user.upload(
      view.getByLabelText("Choose images"),
      new File(["png"], "shot.png", { type: "image/png" }),
    );
    await waitFor(() =>
      vitest.expect(view.getByAltText("shot.png")).toBeTruthy(),
    );
    await user.click(view.getByRole("button", { name: "Send message" }));
    vitest
      .expect(onReply)
      .toHaveBeenCalledWith(
        request,
        { content: [{ type: "image", mime_type: "image/png", data: "cG5n" }] },
        vitest.expect.any(String),
      );
    vitest.expect(view.getByAltText("shot.png")).toBeTruthy();
    await user.click(view.getByRole("button", { name: "Send message" }));
    vitest.expect(onReply.mock.calls[1]).toEqual(onReply.mock.calls[0]);
    vitest.expect(view.queryByAltText("shot.png")).toBeNull();
  },
);

vitest.test(
  "a successful reply removes only submitted images and preserves additions during send",
  async () => {
    let finish: (result: boolean) => void = () => {};
    const props = workspaceProps();
    const onReply = vitest.vi.fn<ComponentProps<typeof Workspace>["onReply"]>(
      () =>
        new Promise<boolean>((resolve) => {
          finish = resolve;
        }),
    );
    const view = render(<Workspace {...props} onReply={onReply} />);
    const user = userEvent.setup();
    await user.upload(
      view.getByLabelText("Choose images"),
      new File(["png"], "first.png", { type: "image/png" }),
    );
    await waitFor(() =>
      vitest.expect(view.getByAltText("first.png")).toBeTruthy(),
    );
    await user.type(view.getByLabelText("Message draft"), "Look at this");
    await user.click(view.getByRole("button", { name: "Send message" }));
    await user.upload(
      view.getByLabelText("Choose images"),
      new File(["png"], "second.png", { type: "image/png" }),
    );
    await waitFor(() =>
      vitest.expect(view.getByAltText("second.png")).toBeTruthy(),
    );
    await act(async () => finish(true));
    vitest.expect(view.queryByAltText("first.png")).toBeNull();
    vitest.expect(view.getByAltText("second.png")).toBeTruthy();
    vitest.expect(onReply.mock.calls[0][1]).toEqual({
      content: [
        { type: "text", text: "Look at this" },
        { type: "image", mime_type: "image/png", data: "cG5n" },
      ],
    });
  },
);

vitest.test(
  "images are retained per session and text-only workflows cannot send them",
  async () => {
    const props = workspaceProps();
    const view = render(<Workspace {...props} />);
    const user = userEvent.setup();
    await user.upload(
      view.getByLabelText("Choose images"),
      new File(["png"], "shot.png", { type: "image/png" }),
    );
    await waitFor(() =>
      vitest.expect(view.getByAltText("shot.png")).toBeTruthy(),
    );
    view.rerender(<Workspace {...props} selected="session-b" pending={[]} />);
    vitest.expect(view.queryByAltText("shot.png")).toBeNull();
    view.rerender(
      <Workspace
        {...props}
        pending={[{ ...request, request_type: undefined }]}
      />,
    );
    vitest.expect(view.getByAltText("shot.png")).toBeTruthy();
    vitest
      .expect(view.getByRole("button", { name: "Send message" }))
      .toHaveProperty("disabled", true);
    vitest.expect(view.getByText(/accepts text only/)).toBeTruthy();
    vitest.expect(props.onReply).not.toHaveBeenCalled();
    await user.click(view.getByRole("button", { name: "Remove shot.png" }));
    vitest.expect(view.queryByAltText("shot.png")).toBeNull();
  },
);

vitest.test.each([
  [3145728, 1048576, 1048576],
  [786432, 2097152, 786432],
  [undefined, 2097152, 786432],
])(
  "image preparation honors advertised %s and configured %s limits",
  async (advertised, configured, expected) => {
    const host = settingsHost({ image_max_bytes: configured });
    const props = workspaceProps();
    const pending: InputRequest[] = [
      {
        ...request,
        payload:
          advertised === undefined ? {} : { max_image_bytes: advertised },
      },
    ];
    const optimized = {
      type: "image" as const,
      mime_type: "image/webp" as const,
      data: "cG5n",
    };
    const prepare = vitest.vi
      .spyOn(preparation, "prepareImage")
      .mockResolvedValue({ image: optimized, optimized: true });
    const view = render(
      <SettingsHarness connection={host.connection}>
        <Workspace {...props} pending={pending} />
      </SettingsHarness>,
    );
    await waitFor(() =>
      vitest.expect(host.request).toHaveBeenCalledWith("desktop.settings.get"),
    );
    const user = userEvent.setup();
    const file = new File([new Uint8Array(3 * 1024 * 1024)], "screen.png", {
      type: "image/png",
    });
    await user.upload(view.getByLabelText("Choose images"), file);
    await view.findByText("Optimized for upload");
    vitest
      .expect(prepare)
      .toHaveBeenCalledWith(file, vitest.expect.any(AbortSignal), expected);
    vitest
      .expect(view.getByAltText("screen.png").getAttribute("src"))
      .toBe("data:image/webp;base64,cG5n");
    await user.click(view.getByRole("button", { name: "Send message" }));
    vitest
      .expect(props.onReply)
      .toHaveBeenCalledWith(
        pending[0],
        { content: [optimized] },
        vitest.expect.any(String),
      );
  },
);

vitest.test("running status stays last in the feed during streaming", () => {
  const props = workspaceProps();
  const running = {
    execution_id: props.selected,
    reference: "chat:workflow",
    status: "running",
    active: true,
    pending_inputs: 0,
  };
  const view = render(
    <Workspace {...props} sessions={[running]} pending={[]} />,
  );
  const indicator = view.getByText("Running...");
  vitest.expect(indicator.getAttribute("role")).toBe("status");
  vitest.expect(indicator.className).toBe("running-indicator");
  vitest
    .expect(view.container.querySelector(".feed-content")?.lastElementChild)
    .toBe(indicator);

  view.rerender(
    <Workspace
      {...props}
      sessions={[running]}
      enabled={false}
      busy
      pending={[]}
      history={[
        {
          position: 1,
          step: {
            id: "assistant",
            workflow_id: "root",
            operation: { kind: "llm.generate" },
            outcome: { kind: "streaming", state: "Working on it" },
          },
        },
      ]}
    />,
  );
  vitest.expect(view.getByText("Working on it")).toBeTruthy();
  vitest.expect(view.getAllByText("Running...")).toHaveLength(1);
  vitest
    .expect(view.container.querySelector(".feed-content")?.lastElementChild)
    .toBe(indicator);
});

vitest.test(
  "running status follows only the selected active session and disappears when it stops",
  () => {
    const props = workspaceProps();
    const running = {
      execution_id: props.selected,
      reference: "chat:workflow",
      status: "running",
      active: true,
      pending_inputs: 0,
    };
    const view = render(
      <Workspace {...props} sessions={[running]} pending={[]} />,
    );
    vitest.expect(view.getByText("Running...")).toBeTruthy();
    for (const status of ["paused", "cancelled", "completed", "failed"]) {
      view.rerender(
        <Workspace
          {...props}
          sessions={[{ ...running, status, active: false }]}
          pending={[]}
        />,
      );
      vitest.expect(view.queryByText("Running...")).toBeNull();
    }
    view.rerender(<Workspace {...props} sessions={[running]} pending={[]} />);
    vitest.expect(view.getByText("Running...")).toBeTruthy();
    for (const selected of ["session-b", ""]) {
      view.rerender(
        <Workspace
          {...props}
          sessions={[running]}
          selected={selected}
          pending={[]}
        />,
      );
      vitest.expect(view.queryByText("Running...")).toBeNull();
    }
  },
);

vitest.test(
  "running status follows the execution lifecycle, not pending inputs",
  () => {
    const props = workspaceProps();
    const running = {
      execution_id: props.selected,
      reference: "chat:workflow",
      status: "running",
      active: true,
      pending_inputs: 0,
    };
    const view = render(
      <Workspace {...props} sessions={[running]} pending={[]} />,
    );
    vitest.expect(view.getByText("Running...")).toBeTruthy();
    for (const pending of [
      request,
      { ...request, request_type: undefined, channel: "agent.question" },
      {
        ...request,
        workflow_id: "child",
        request_type: "tool.approval.v1",
        channel: "tool.approval",
      },
    ]) {
      view.rerender(
        <Workspace {...props} sessions={[running]} pending={[pending]} />,
      );
      vitest.expect(view.getByText("Running...")).toBeTruthy();
    }
    view.rerender(
      <Workspace
        {...props}
        sessions={[{ ...running, pending_inputs: 1 }]}
        pending={[request]}
      />,
    );
    vitest.expect(view.getByText("Running...")).toBeTruthy();
    vitest
      .expect(view.getByRole("button", { name: "Stop workflow" }))
      .toBeTruthy();
    for (const session of [
      { ...running, active: false },
      { ...running, status: "paused", pending_inputs: 1 },
      { ...running, status: "starting" },
      { ...running, status: "stopping" },
    ]) {
      view.rerender(
        <Workspace {...props} sessions={[session]} pending={[request]} />,
      );
      vitest.expect(view.queryByText("Running...")).toBeNull();
    }
    view.rerender(<Workspace {...props} sessions={[running]} pending={[]} />);
    vitest.expect(view.getByText("Running...")).toBeTruthy();
  },
);

vitest.test(
  "drafting does not send until exactly one root chat request is ready",
  async () => {
    const props = workspaceProps();
    const view = render(<Workspace {...props} pending={[]} />);
    const user = userEvent.setup();
    await user.type(view.getByLabelText("Message draft"), "Hello");
    await user.keyboard("{Enter}");
    vitest.expect(props.onReply).not.toHaveBeenCalled();
    view.rerender(
      <Workspace
        {...props}
        pending={[request, { ...request, request_id: "other" }]}
      />,
    );
    await user.keyboard("{Enter}");
    vitest.expect(props.onReply).not.toHaveBeenCalled();
    view.rerender(<Workspace {...props} />);
    await user.keyboard("{Enter}");
    vitest.expect(props.onReply).toHaveBeenCalledWith(
      request,
      {
        content: [{ type: "text", text: "Hello" }],
      },
      vitest.expect.any(String),
    );
    vitest
      .expect(view.getByLabelText("Message draft"))
      .toHaveProperty("value", "");
  },
);

vitest.test(
  "an unsuccessful reply preserves the draft and its retry key",
  async () => {
    const onReply = vitest.vi.fn(async () => true).mockResolvedValueOnce(false);
    const view = render(<Workspace {...workspaceProps()} onReply={onReply} />);
    const user = userEvent.setup();
    await user.type(view.getByLabelText("Message draft"), "Try again");
    await user.keyboard("{Enter}");
    vitest
      .expect(view.getByLabelText("Message draft"))
      .toHaveProperty("value", "Try again");
    await user.keyboard("{Enter}");
    vitest.expect(onReply).toHaveBeenCalledTimes(2);
    vitest.expect(onReply.mock.calls[1]).toEqual(onReply.mock.calls[0]);
    vitest
      .expect(view.getByLabelText("Message draft"))
      .toHaveProperty("value", "");
  },
);

vitest.test(
  "a worker waking the coordinator keeps its chat ticket, draft, attachment, and retry key",
  async () => {
    const onReply = vitest.vi.fn(async () => true).mockResolvedValueOnce(false);
    const session = {
      execution_id: request.execution_id,
      root_workflow_id: "root",
      reference: "builtin:coordinator",
      status: "paused",
      active: false,
      pending_inputs: 1,
    };
    const execution: Execution = {
      id: session.execution_id,
      root_workflow_id: "root",
      status: "paused",
      checkpoint: { heads: { root: request.request_id } },
    };
    const spawn: HistoryItem = {
      position: 1,
      step: {
        id: "spawn",
        workflow_id: "root",
        operation: {
          kind: "workflow.spawn",
          child_workflow_id: "worker",
          description: "Coding worker",
        },
        outcome: { kind: "completed" },
      },
    };
    const input = {
      id: request.request_id,
      previous_step_id: "spawn",
      workflow_id: "root",
      operation: { kind: "agent.input" },
      deferred_delivery: true,
    };
    const props = { ...workspaceProps(), onReply };
    const view = render(
      <Workspace
        {...props}
        sessions={[session]}
        execution={execution}
        history={[
          spawn,
          { position: 2, step: { ...input, outcome: { kind: "pending" } } },
        ]}
      />,
    );
    const user = userEvent.setup();
    const draft = view.getByLabelText("Message draft");
    await user.type(draft, "Keep this draft");
    pasteClipboard(draft, "", [
      new File(["png"], "shot.png", { type: "image/png" }),
    ]);
    await waitFor(() =>
      vitest.expect(view.getByAltText("shot.png")).toBeTruthy(),
    );
    await user.click(view.getByRole("button", { name: "Send message" }));
    vitest.expect(onReply).toHaveBeenCalledOnce();

    const history: HistoryItem[] = [
      spawn,
      {
        position: 2,
        step: {
          ...input,
          deliveries: [input.id],
          outcome: {
            kind: "completed",
            result: {
              kind: "agent",
              event: {
                agent_id: "worker",
                turn_id: "send",
                completion_step_id: "reply",
              },
              ticket: input.id,
            },
          },
        },
      },
      {
        position: 3,
        step: {
          id: "reply",
          workflow_id: "worker",
          operation: {
            kind: "agent.reply",
            input: { turn_id: "send", result: "Worker finished" },
          },
          outcome: { kind: "completed", result: null },
        },
      },
      {
        position: 4,
        step: {
          ...input,
          id: "next-selection",
          previous_step_id: input.id,
          outcome: { kind: "pending" },
        },
      },
    ];
    view.rerender(
      <Workspace
        {...props}
        sessions={[{ ...session, active: true, status: "running" }]}
        execution={{
          ...execution,
          status: "running",
          checkpoint: { heads: { root: "next-selection", worker: "reply" } },
        }}
        history={history}
        pending={[{ ...request }]}
      />,
    );
    vitest.expect(view.getByText("Worker finished")).toBeTruthy();
    vitest.expect(draft).toHaveProperty("value", "Keep this draft");
    vitest.expect(view.getByAltText("shot.png")).toBeTruthy();
    vitest
      .expect(view.queryByRole("button", { name: "Send message" }))
      .toBeNull();
    vitest
      .expect(view.getByRole("button", { name: "Stop workflow" }))
      .toBeTruthy();
    await user.click(draft);
    await user.keyboard("{Enter}");
    vitest.expect(props.onStop).not.toHaveBeenCalled();
    vitest.expect(onReply).toHaveBeenCalledTimes(2);
    vitest.expect(onReply.mock.calls[1]).toEqual(onReply.mock.calls[0]);
    vitest.expect(onReply).toHaveBeenLastCalledWith(
      request,
      {
        content: [
          { type: "text", text: "Keep this draft" },
          { type: "image", mime_type: "image/png", data: "cG5n" },
        ],
      },
      vitest.expect.any(String),
    );
  },
);

vitest.test(
  "editing a draft during a reply does not lose the new text",
  async () => {
    let finish: (result: boolean) => void = () => {};
    const onReply = vitest.vi.fn(
      () =>
        new Promise<boolean>((resolve) => {
          finish = resolve;
        }),
    );
    const view = render(<Workspace {...workspaceProps()} onReply={onReply} />);
    const user = userEvent.setup();
    const draft = view.getByLabelText("Message draft");
    await user.type(draft, "First");
    await user.keyboard("{Enter}");
    vitest.expect(draft).toHaveProperty("value", "First");
    vitest.expect(view.getByText("Sending message…")).toBeTruthy();
    await user.type(draft, " more");
    await act(async () => finish(true));
    vitest.expect(onReply).toHaveBeenCalledWith(
      request,
      {
        content: [{ type: "text", text: "First" }],
      },
      vitest.expect.any(String),
    );
    vitest.expect(draft).toHaveProperty("value", "First more");
  },
);

vitest.test(
  "an old session reply does not clear the selected session's draft",
  async () => {
    let finish: (result: boolean) => void = () => {};
    const props = workspaceProps();
    const onReply = vitest.vi.fn(
      () =>
        new Promise<boolean>((resolve) => {
          finish = resolve;
        }),
    );
    const view = render(<Workspace {...props} onReply={onReply} />);
    const user = userEvent.setup();
    await user.type(view.getByLabelText("Message draft"), "Session A");
    await user.keyboard("{Enter}");
    view.rerender(
      <Workspace
        {...props}
        selected="session-b"
        onReply={onReply}
        pending={[]}
      />,
    );
    await user.type(view.getByLabelText("Message draft"), "Session B");
    await act(async () => finish(true));
    vitest
      .expect(view.getByLabelText("Message draft"))
      .toHaveProperty("value", "Session B");
    view.rerender(<Workspace {...props} onReply={onReply} />);
    vitest
      .expect(view.getByLabelText("Message draft"))
      .toHaveProperty("value", "");
  },
);

vitest.test(
  "passive typing appends once, preserves the draft, and does not scroll",
  async () => {
    const view = render(
      <StrictMode>
        <Workspace {...workspaceProps()} pending={[]} />
      </StrictMode>,
    );
    const user = userEvent.setup();
    const draft = view.getByLabelText("Message draft") as HTMLTextAreaElement;
    const viewport = view.getByRole("region", { name: "Conversation history" });
    await user.type(draft, "Saved");
    draft.setSelectionRange(0, 5);
    viewport.scrollTop = 37;
    const focus = vitest.vi.spyOn(draft, "focus");
    await user.click(view.getByText(/No messages yet/));
    vitest.expect(document.activeElement).not.toBe(draft);
    await user.keyboard(" Hello");
    vitest.expect(document.activeElement).toBe(draft);
    vitest.expect(draft.value).toBe("Saved Hello");
    vitest.expect(draft.selectionStart).toBe(draft.value.length);
    vitest.expect(focus).toHaveBeenCalledWith({ preventScroll: true });
    vitest.expect(viewport.scrollTop).toBe(37);
  },
);

vitest.test(
  "search keeps typing and closing a slideout immediately allows chat entry",
  async () => {
    const view = render(
      <Workspace
        {...workspaceProps()}
        settings={<input aria-label="Setting value" />}
      />,
    );
    const user = userEvent.setup();
    const draft = view.getByLabelText("Message draft");
    await user.type(view.getByLabelText("Find a session"), "search");
    vitest.expect(draft).toHaveProperty("value", "");
    const opener = view.getByRole("button", { name: "Settings" });
    await user.click(opener);
    await user.keyboard("ignored");
    vitest.expect(draft).toHaveProperty("value", "");
    await user.type(view.getByLabelText("Setting value"), "value");
    await user.keyboard("{Escape}");
    vitest.expect(view.queryByLabelText("Work inspector")).toBeNull();
    vitest.expect(document.activeElement).toBe(opener);
    await user.keyboard("message");
    vitest.expect(draft).toHaveProperty("value", "message");
  },
);

vitest.test(
  "inline Review focus and response input are protected",
  async () => {
    const question: InputRequest = {
      ...request,
      request_id: "question",
      request_type: undefined,
      channel: "agent.question",
    };
    const view = render(
      <Workspace {...workspaceProps()} pending={[question]} />,
    );
    const user = userEvent.setup();
    mockScrollIntoView();
    await user.click(view.getByRole("button", { name: /^Review$/ }));
    const target = view.getByLabelText("Input required: agent.question");
    vitest.expect(document.activeElement).toBe(target);
    await user.keyboard("ignored");
    const draft = view.getByLabelText("Message draft");
    vitest.expect(draft).toHaveProperty("value", "");
    await user.type(view.getByRole("textbox", { name: /Response/ }), "answer");
    vitest.expect(draft).toHaveProperty("value", "");
  },
);

function mockScrollIntoView() {
  const original = Object.getOwnPropertyDescriptor(
    Element.prototype,
    "scrollIntoView",
  );
  Object.defineProperty(Element.prototype, "scrollIntoView", {
    configurable: true,
    value: vitest.vi.fn(),
  });
  vitest.onTestFinished(() => {
    if (original)
      Object.defineProperty(Element.prototype, "scrollIntoView", original);
    else Reflect.deleteProperty(Element.prototype, "scrollIntoView");
  });
}

function PortalBlocker() {
  const [open, setOpen] = useState(true);
  useFocusBlocker(open);
  return open
    ? createPortal(
        <div aria-label="Custom popup">
          <button onClick={() => setOpen(false)}>Close popup</button>
        </div>,
        document.body,
      )
    : null;
}

function ProtectedWidget() {
  const ref = useFocusRegion<HTMLDivElement>("protected");
  return (
    <div ref={ref} tabIndex={0}>
      Custom widget
    </div>
  );
}

vitest.test(
  "custom renderers can protect non-native keyboard surfaces",
  async () => {
    const registry = defaultStepRegistry.extend({
      id: "protected-widget",
      matches: () => true,
      component: ProtectedWidget,
    });
    const view = render(
      <Workspace
        {...workspaceProps()}
        stepRegistry={registry}
        history={[
          {
            position: 1,
            step: {
              id: "step-1",
              workflow_id: "root",
              operation: { kind: "llm.generate" },
              outcome: { kind: "completed", result: "Message" },
            },
          },
        ]}
      />,
    );
    const user = userEvent.setup();
    await user.click(view.getByText("Custom widget"));
    await user.keyboard("ignored");
    vitest
      .expect(view.getByLabelText("Message draft"))
      .toHaveProperty("value", "");
    await user.click(
      view.getByRole("region", { name: "Conversation history" }),
    );
    await user.keyboard("allowed");
    vitest
      .expect(view.getByLabelText("Message draft"))
      .toHaveProperty("value", "allowed");
  },
);

vitest.test(
  "nested portal blockers prevent routing until the last popup closes",
  async () => {
    const props = workspaceProps();
    const view = render(<Workspace {...props} settings={<PortalBlocker />} />);
    const user = userEvent.setup();
    const draft = view.getByLabelText("Message draft");
    await user.click(view.getByRole("button", { name: "Settings" }));
    await user.click(
      view.getByRole("region", { name: "Conversation history" }),
    );
    await user.keyboard("blocked");
    vitest.expect(draft).toHaveProperty("value", "");
    await user.click(view.getByRole("button", { name: "Close popup" }));
    vitest.expect(view.queryByLabelText("Custom popup")).toBeNull();
    await user.keyboard("still blocked");
    vitest.expect(draft).toHaveProperty("value", "");
    await user.click(view.getByRole("button", { name: "Close inspector" }));
    await user.keyboard("allowed");
    vitest.expect(draft).toHaveProperty("value", "allowed");
  },
);

vitest.test(
  "post-send recovery never overrides newer focus or a session switch",
  async () => {
    let finish: (value: boolean) => void = () => {};
    const props = workspaceProps();
    const onReply = vitest.vi.fn(
      () =>
        new Promise<boolean>((resolve) => {
          finish = resolve;
        }),
    );
    const view = render(<Workspace {...props} onReply={onReply} />);
    const user = userEvent.setup();
    const draft = view.getByLabelText("Message draft");
    await user.type(draft, "First");
    await user.click(view.getByRole("button", { name: "Send message" }));
    const search = view.getByLabelText("Find a session");
    await user.click(search);
    await act(async () => finish(true));
    vitest.expect(document.activeElement).toBe(search);
    await user.type(draft, "Second");
    await user.click(view.getByRole("button", { name: "Send message" }));
    view.rerender(
      <Workspace {...props} selected="session-b" onReply={onReply} />,
    );
    await act(async () => finish(true));
    vitest.expect(document.activeElement).not.toBe(draft);
  },
);

vitest.test(
  "sending by mouse returns focus when the interaction has not changed",
  async () => {
    const view = render(<Workspace {...workspaceProps()} />);
    const user = userEvent.setup();
    const draft = view.getByLabelText("Message draft");
    await user.type(draft, "Hello");
    await user.click(view.getByRole("button", { name: "Send message" }));
    vitest.expect(document.activeElement).toBe(draft);
  },
);

vitest.test(
  "outside dismissal of step details allows typing without a transcript click",
  async () => {
    const view = render(
      <DebugProvider value={true}>
        <Workspace
          {...workspaceProps()}
          history={[
            {
              position: 1,
              step: {
                id: "step-1",
                workflow_id: "root",
                operation: { kind: "llm.generate" },
                outcome: { kind: "completed", result: "Message" },
              },
            },
          ]}
        />
      </DebugProvider>,
    );
    const user = userEvent.setup();
    const draft = view.getByLabelText("Message draft");
    const opener = view.getByRole("button", { name: "View details" });
    vitest.expect(opener.tagName).toBe("BUTTON");
    vitest.expect(opener.classList.contains("step-card-details")).toBe(true);
    await user.click(view.getByText("Message"));
    vitest.expect(view.getByLabelText("Work inspector")).toBeTruthy();
    await user.keyboard("blocked");
    vitest.expect(draft).toHaveProperty("value", "");
    await user.click(view.getByRole("button", { name: "Dismiss inspector" }));
    vitest.expect(view.queryByLabelText("Work inspector")).toBeNull();
    vitest.expect(document.activeElement).toBe(opener);
    await user.keyboard("Hello");
    vitest.expect(document.activeElement).toBe(draft);
    vitest.expect(draft).toHaveProperty("value", "Hello");
  },
);

vitest.test(
  "sidebar navigation and its background allow typing while Space still activates buttons",
  async () => {
    const view = render(<Workspace {...workspaceProps()} />);
    const user = userEvent.setup();
    const draft = view.getByLabelText("Message draft");
    await user.click(view.getByRole("button", { name: "Collapse navigation" }));
    await user.keyboard(" ");
    vitest
      .expect(view.getByRole("button", { name: "Collapse navigation" }))
      .toBeTruthy();
    vitest.expect(draft).toHaveProperty("value", "");
    await user.keyboard("Hi");
    vitest.expect(draft).toHaveProperty("value", "Hi");
    await user.click(view.getByLabelText("Session navigation"));
    await user.keyboard(" there");
    vitest.expect(draft).toHaveProperty("value", "Hi there");
  },
);

vitest.test(
  "selecting a session allows immediate typing into that session's retained draft",
  async () => {
    const props = workspaceProps();
    const sessions = ["a", "b"].map((name) => ({
      execution_id: `session-${name}`,
      reference: `chat:${name}`,
      status: "running",
      active: true,
      pending_inputs: 0,
    }));
    const view = render(
      <Workspace {...props} sessions={sessions} pending={[]} />,
    );
    const user = userEvent.setup();
    const draft = view.getByLabelText("Message draft");
    await user.type(draft, "Session A");
    await user.click(view.getByRole("button", { name: /chat:b/ }));
    vitest.expect(props.onSelect).toHaveBeenCalledWith("session-b");
    view.rerender(
      <Workspace
        {...props}
        sessions={sessions}
        selected="session-b"
        pending={[]}
      />,
    );
    await user.keyboard("Session B");
    vitest.expect(draft).toHaveProperty("value", "Session B");
    view.rerender(<Workspace {...props} sessions={sessions} pending={[]} />);
    vitest.expect(draft).toHaveProperty("value", "Session A");
  },
);

vitest.test(
  "registered tool approval targets and their buttons retain keyboard ownership",
  async () => {
    mockScrollIntoView();
    const call = { name: "exec", arguments: { command: "echo hello" } };
    const approval: InputRequest = {
      ...request,
      request_id: "step-1",
      request_type: "tool.approval.v1",
      channel: "tool.approval",
      response_type: "json",
      payload: { call },
    };
    const view = render(
      <Workspace
        {...workspaceProps()}
        pending={[approval]}
        history={[
          {
            position: 1,
            step: {
              id: "step-1",
              workflow_id: "root",
              operation: { kind: "llm.tool", input: { call } },
              outcome: {
                kind: "completed",
                result: { content: [{ type: "text", text: "Result" }] },
              },
            },
          },
        ]}
      />,
    );
    const user = userEvent.setup();
    const draft = view.getByLabelText("Message draft");
    await user.click(view.getByRole("button", { name: /^Review$/ }));
    vitest.expect(document.activeElement?.id).toBe("decision-session-a-step-1");
    await user.keyboard("ignored");
    vitest.expect(draft).toHaveProperty("value", "");
    const approve = view.getByRole("button", { name: "Approve once" });
    act(() => approve.focus());
    await user.keyboard("ignored");
    vitest.expect(document.activeElement).toBe(approve);
    vitest.expect(draft).toHaveProperty("value", "");
  },
);
