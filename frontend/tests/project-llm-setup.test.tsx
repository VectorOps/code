import * as testing from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { beforeEach, expect, onTestFinished, test, vi } from "vitest";
import { RunnerConnection } from "../src/communication/websocket";
import { ProjectLlmSetup } from "../src/components/ProjectLlmSetup";
import type { Json } from "../src/models/json";

function host(value: Json = null) {
  const connection = new RunnerConnection("ws://localhost", "test");
  const request = vi
    .spyOn(connection, "request")
    .mockImplementation(async (method, params) => {
      if (method === "configuration.get")
        return { name: params?.name, exists: value !== null, value };
      if (method === "configuration.set") return null;
      throw new Error(`Unexpected request: ${method}`);
    });
  const writes = () =>
    request.mock.calls.filter(([method]) => method === "configuration.set");
  return { connection, request, writes };
}

const completeModels = {
  model: "example/default",
  profiles: {
    strong: { model: "example/strong" },
    medium: { model: "example/medium" },
    weak: { model: "example/weak" },
  },
};

beforeEach(() => {
  const prototype = HTMLDialogElement.prototype;
  for (const [name, open] of [
    ["showModal", true],
    ["close", false],
  ] as const) {
    const original = Object.getOwnPropertyDescriptor(prototype, name);
    Object.defineProperty(prototype, name, {
      configurable: true,
      value(this: HTMLDialogElement) {
        this.open = open;
      },
    });
    onTestFinished(() => {
      if (original) Object.defineProperty(prototype, name, original);
      else Reflect.deleteProperty(prototype, name);
    });
  }
});

test("prompts on connection for only the default and saves one permanent override", async () => {
  const { connection, request, writes } = host({ temperature: 0.2 });
  const view = testing.render(
    <ProjectLlmSetup connection={connection} connected={false} />,
  );
  expect(request).not.toHaveBeenCalled();
  view.rerender(<ProjectLlmSetup connection={connection} connected />);

  const dialog = testing.within(
    await view.findByRole("dialog", { name: "Set up default model" }),
  );
  expect(request).toHaveBeenCalledExactlyOnceWith("configuration.get", {
    name: "components.llm",
  });
  const user = userEvent.setup();
  const save = dialog.getByRole("button", { name: "Save model" });
  expect(save).toHaveProperty("disabled", true);
  expect(dialog.getAllByRole("textbox")).toHaveLength(1);
  await user.type(
    dialog.getByRole("textbox", { name: "Default model" }),
    "  example/default  ",
  );
  await user.click(save);

  expect(view.queryByRole("dialog")).toBeNull();
  expect(writes()).toEqual([
    [
      "configuration.set",
      {
        name: "components.llm.model",
        value: "example/default",
        permanent: true,
      },
    ],
  ]);
});

test.each([
  completeModels,
  { model: "example/shared" },
  ...["strong", "medium", "weak", "custom"].map((profile) => ({
    profiles: { [profile]: { model: `example/${profile}` } },
  })),
])(
  "does not prompt or write when any model is configured: %j",
  async (value) => {
    const { connection, request, writes } = host(value);
    const view = testing.render(
      <ProjectLlmSetup connection={connection} connected />,
    );
    await testing.act(async () => {});
    expect(request).toHaveBeenCalledOnce();
    expect(view.queryByRole("dialog")).toBeNull();
    expect(writes()).toEqual([]);
  },
);

test.each<Json>([
  null,
  {},
  {
    model: "  ",
    profiles: { strong: {}, medium: { model: "" }, weak: { model: "  " } },
  },
])("prompts when no models are configured: %j", async (value) => {
  const { connection, writes } = host(value);
  const view = testing.render(
    <ProjectLlmSetup connection={connection} connected />,
  );
  await view.findByRole("dialog");
  expect(view.getByRole("textbox", { name: "Default model" })).toHaveProperty(
    "value",
    "",
  );
  expect(writes()).toEqual([]);
});

test("ignores a stale settings response from another project", async () => {
  const previous = host();
  const current = host(completeModels);
  let resolve: (value: unknown) => void = () => {};
  previous.request.mockImplementationOnce(
    () =>
      new Promise((done) => {
        resolve = done;
      }),
  );
  const view = testing.render(
    <ProjectLlmSetup connection={previous.connection} connected />,
  );
  view.rerender(<ProjectLlmSetup connection={current.connection} connected />);
  await testing.act(async () => {
    resolve({ name: "components.llm", exists: false, value: null });
  });
  expect(view.queryByRole("dialog")).toBeNull();
});

test("Not now does not write or re-open on reconnect, but a different project is checked", async () => {
  const previous = host();
  const next = host();
  const view = testing.render(
    <ProjectLlmSetup connection={previous.connection} connected />,
  );
  await view.findByRole("dialog");
  await userEvent.setup().click(view.getByRole("button", { name: "Not now" }));
  view.rerender(
    <ProjectLlmSetup connection={previous.connection} connected={false} />,
  );
  view.rerender(<ProjectLlmSetup connection={previous.connection} connected />);
  await testing.act(async () => {});
  expect(view.queryByRole("dialog")).toBeNull();
  expect(previous.request).toHaveBeenCalledOnce();
  expect(previous.writes()).toEqual([]);

  view.rerender(<ProjectLlmSetup connection={next.connection} connected />);
  await view.findByRole("dialog");
});

test("keeps the draft open and lets the user retry a failed save", async () => {
  const { connection, request, writes } = host();
  const view = testing.render(
    <ProjectLlmSetup connection={connection} connected />,
  );
  await view.findByRole("dialog");
  request.mockRejectedValueOnce(new Error("Failed to persist"));
  const user = userEvent.setup();
  const model = view.getByRole("textbox", { name: "Default model" });
  await user.type(model, "example/default");
  await user.click(view.getByRole("button", { name: "Save model" }));
  await view.findByRole("alert");
  expect(model).toHaveProperty("value", "example/default");
  await user.click(view.getByRole("button", { name: "Save model" }));
  expect(view.queryByRole("dialog")).toBeNull();
  expect(writes()).toHaveLength(2);
});

test("does not assume missing configuration when the check fails", async () => {
  const { connection, request } = host();
  request.mockRejectedValueOnce(new Error("Connection lost"));
  const view = testing.render(
    <ProjectLlmSetup connection={connection} connected />,
  );
  await testing.act(async () => {});
  expect(view.queryByRole("dialog")).toBeNull();
});
