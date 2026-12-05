import * as testing from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import * as vitest from "vitest";
import { RunnerApi } from "../src/communication/runner-api";
import { RunnerConnection } from "../src/communication/websocket";
import type { ConfigurationSnapshot } from "../src/communication/configuration-api";
import { ToolSafetySettings } from "../src/components/ToolSafetySettings";
import { object, type Json, type Params } from "../src/models/json";
import { Settings } from "../src/screens/Settings";

class Connection extends RunnerConnection {
  value: Json = {};
  exists = false;
  calls: { method: string; params: Params }[] = [];
  read = vitest.vi.fn(async (): Promise<ConfigurationSnapshot> => ({
    name: "tools.safety",
    exists: this.exists,
    value: structuredClone(this.value),
  }));
  write = vitest.vi.fn(async (params: Params) => {
    this.value = {
      ...object(this.value),
      [String(params.name).split(".")[2]]: params.value,
    };
    this.exists = true;
    return null;
  });
  reset = vitest.vi.fn(async (_params: Params) => null);

  constructor() {
    super("ws://localhost", "test");
  }

  override async request<T>(method: string, params: Params = {}): Promise<T> {
    this.calls.push({ method, params });
    if (method === "tools.rules.list") return { rules: [] } as T;
    if (method === "configuration.get") {
      if (params.name === "tools.approval.approve_all")
        return { exists: true, value: false } as T;
      return (await this.read()) as T;
    }
    if (method === "configuration.set") return (await this.write(params)) as T;
    if (method === "configuration.reset")
      return (await this.reset(params)) as T;
    throw new Error(`Unexpected method: ${method}`);
  }
}

async function open(connection = new Connection()) {
  const user = userEvent.setup();
  const view = testing.render(
    <ToolSafetySettings api={new RunnerApi(connection)} />,
  );
  await view.findByLabelText("LLM safety approval");
  return { connection, view, user };
}

vitest.test(
  "tool safety settings are reachable only when connected",
  async () => {
    const connection = new Connection();
    const user = userEvent.setup();
    const props = {
      api: new RunnerApi(connection),
      connection: { endpoint: "ws://localhost", token: "test" },
    };
    const view = testing.render(<Settings {...props} connected={false} />);
    await user.click(view.getByRole("button", { name: "Tool permissions" }));
    vitest.expect(view.getByText("Runner disconnected.")).toBeTruthy();
    vitest.expect(connection.calls).toEqual([]);
    view.rerender(<Settings {...props} connected />);
    await view.findByLabelText("LLM safety approval");
    vitest.expect(connection.calls).toContainEqual({
      method: "configuration.get",
      params: { name: "tools.safety" },
    });
  },
);

vitest.test(
  "missing settings describe Runner defaults without persisting them",
  async () => {
    const { connection, view } = await open();
    vitest
      .expect(view.getByLabelText("LLM safety approval"))
      .toHaveProperty("value", "false");
    vitest
      .expect(view.getByLabelText("Safety LLM profile"))
      .toHaveProperty("placeholder", "weak (Runner default)");
    vitest
      .expect(view.getByLabelText("Safety timeout (seconds)"))
      .toHaveProperty("placeholder", "5 (Runner default)");
    vitest
      .expect(view.getByLabelText("Safety prompt"))
      .toHaveProperty("value", "");
    vitest.expect(view.getByText(/not an extra check/)).toBeTruthy();
    vitest.expect(view.getByText(/detection is not complete/)).toBeTruthy();
    vitest.expect(view.getByText(/Recorded decisions are reused/)).toBeTruthy();
    vitest.expect(connection.write).not.toHaveBeenCalled();
    vitest.expect(connection.reset).not.toHaveBeenCalled();
  },
);

vitest.test(
  "loads configured values and writes boolean overrides only on Apply",
  async () => {
    const connection = new Connection();
    connection.exists = true;
    connection.value = {
      enabled: true,
      profile: "custom",
      timeout_seconds: 2.5,
      prompt: "Read public docs only.",
    };
    const { view, user } = await open(connection);
    vitest
      .expect(view.getByLabelText("LLM safety approval"))
      .toHaveProperty("value", "true");
    vitest
      .expect(view.getByLabelText("Safety LLM profile"))
      .toHaveProperty("value", "custom");
    vitest
      .expect(view.getByLabelText("Safety timeout (seconds)"))
      .toHaveProperty("value", "2.5");
    vitest
      .expect(view.getByLabelText("Safety prompt"))
      .toHaveProperty("value", "Read public docs only.");
    await user.selectOptions(
      view.getByLabelText("LLM safety approval"),
      "false",
    );
    vitest.expect(connection.write).not.toHaveBeenCalled();
    await user.click(
      view.getByRole("button", { name: "Apply llm safety approval" }),
    );
    await view.findByText(
      "LLM safety approval applied as a temporary override.",
    );
    vitest.expect(connection.write).toHaveBeenLastCalledWith({
      name: "tools.safety.enabled",
      value: false,
      permanent: false,
    });
    await user.selectOptions(
      view.getByLabelText("LLM safety approval"),
      "true",
    );
    await user.click(
      testing
        .within(
          view.getByRole("group", {
            name: "LLM safety approval override lifetime",
          }),
        )
        .getByRole("radio", { name: "Workspace" }),
    );
    await user.click(
      view.getByRole("button", { name: "Apply llm safety approval" }),
    );
    await view.findByText(
      "LLM safety approval applied as a permanent override.",
    );
    vitest.expect(connection.write).toHaveBeenLastCalledWith({
      name: "tools.safety.enabled",
      value: true,
      permanent: true,
    });
    vitest.expect(object(connection.value).profile).toBe("custom");
  },
);

vitest.test.each([
  {
    label: "Safety LLM profile",
    field: "profile",
    input: "reviewer",
    expected: "reviewer",
  },
  {
    label: "Safety timeout (seconds)",
    field: "timeout_seconds",
    input: "0.25",
    expected: 0.25,
  },
  {
    label: "Safety prompt",
    field: "prompt",
    input: "Only public documentation.\nAbstain on ambiguity.",
    expected: "Only public documentation.\nAbstain on ambiguity.",
  },
])(
  "saves and resets $field through Runner configuration",
  async ({ label, field, input, expected }) => {
    const { connection, view, user } = await open();
    await user.type(view.getByLabelText(label), input);
    await user.click(
      testing
        .within(view.getByRole("group", { name: `${label} override lifetime` }))
        .getByRole("radio", { name: "Workspace" }),
    );
    await user.click(
      view.getByRole("button", { name: `Apply ${label.toLowerCase()}` }),
    );
    await view.findByText(`${label} applied as a permanent override.`);
    vitest.expect(connection.write).toHaveBeenCalledExactlyOnceWith({
      name: `tools.safety.${field}`,
      value: expected,
      permanent: true,
    });
    vitest
      .expect(
        testing
          .within(
            view.getByRole("group", {
              name: "LLM safety approval override lifetime",
            }),
          )
          .getByRole("radio", { name: "Temporary" }),
      )
      .toHaveProperty("checked", true);
    await user.click(
      view.getByRole("button", {
        name: `Reset ${label.toLowerCase()} to TOML`,
      }),
    );
    await view.findByText(`${label} reset to startup TOML.`);
    vitest
      .expect(connection.reset)
      .toHaveBeenCalledExactlyOnceWith({ name: `tools.safety.${field}` });
  },
);

vitest.test.each([
  { label: "Safety LLM profile", input: "bad profile" },
  { label: "Safety LLM profile", input: " " },
  { label: "Safety timeout (seconds)", input: "0" },
  { label: "Safety timeout (seconds)", input: "-1" },
  { label: "Safety timeout (seconds)", input: "1e309" },
  { label: "Safety prompt", input: "   " },
])("does not save invalid $label: '$input'", async ({ label, input }) => {
  const { connection, view, user } = await open();
  await user.type(view.getByLabelText(label), input);
  await user.click(
    view.getByRole("button", { name: `Apply ${label.toLowerCase()}` }),
  );
  vitest.expect(connection.write).not.toHaveBeenCalled();
});

vitest.test(
  "reset reloads startup values rather than assuming disabled defaults",
  async () => {
    const { connection, view, user } = await open();
    connection.reset.mockImplementationOnce(async () => {
      connection.exists = true;
      connection.value = { enabled: true };
      return null;
    });
    await user.click(
      view.getByRole("button", { name: "Reset llm safety approval to TOML" }),
    );
    await view.findByText("LLM safety approval reset to startup TOML.");
    vitest
      .expect(connection.reset)
      .toHaveBeenCalledExactlyOnceWith({ name: "tools.safety.enabled" });
    vitest
      .expect(view.getByLabelText("LLM safety approval"))
      .toHaveProperty("value", "true");
  },
);

vitest.test(
  "load, write, and reload failures require refresh without claiming success",
  async () => {
    const connection = new Connection();
    connection.read.mockRejectedValueOnce(new Error("offline"));
    const user = userEvent.setup();
    const view = testing.render(
      <ToolSafetySettings api={new RunnerApi(connection)} />,
    );
    vitest
      .expect((await view.findByRole("alert")).textContent)
      .toContain("Unable to load tool safety settings.");
    vitest.expect(view.queryByRole("form")).toBeNull();
    const refresh = () =>
      user.click(
        view.getByRole("button", { name: "Refresh tool safety settings" }),
      );
    await refresh();
    await view.findByLabelText("LLM safety approval");
    connection.write.mockRejectedValueOnce(new Error("read only"));
    await user.click(
      view.getByRole("button", { name: "Apply llm safety approval" }),
    );
    vitest
      .expect((await view.findByRole("alert")).textContent)
      .toContain("The change could not be confirmed.");
    await refresh();
    await view.findByLabelText("LLM safety approval");
    connection.read.mockRejectedValueOnce(new Error("offline"));
    await user.click(
      view.getByRole("button", { name: "Apply llm safety approval" }),
    );
    vitest
      .expect((await view.findByRole("alert")).textContent)
      .toContain("Change applied, but reloading failed.");
    vitest.expect(view.queryByRole("form")).toBeNull();
  },
);

vitest.test("ignores stale reads after switching runners", async () => {
  const previous = new Connection();
  let resolve!: (value: ConfigurationSnapshot) => void;
  previous.read.mockImplementationOnce(
    () =>
      new Promise((done) => {
        resolve = done;
      }),
  );
  const view = testing.render(
    <ToolSafetySettings api={new RunnerApi(previous)} />,
  );
  const current = new Connection();
  view.rerender(<ToolSafetySettings api={new RunnerApi(current)} />);
  await view.findByLabelText("LLM safety approval");
  await testing.act(async () =>
    resolve({ name: "tools.safety", exists: true, value: { enabled: true } }),
  );
  vitest
    .expect(view.getByLabelText("LLM safety approval"))
    .toHaveProperty("value", "false");
});

vitest.test(
  "invalid configuration is not presented as disabled and can be reset",
  async () => {
    const connection = new Connection();
    connection.exists = true;
    connection.value = { enabled: "yes" };
    const { view, user } = await open(connection);
    vitest
      .expect(view.getByLabelText("LLM safety approval"))
      .toHaveProperty("value", "");
    vitest
      .expect(view.getByRole("button", { name: "Apply llm safety approval" }))
      .toHaveProperty("disabled", true);
    connection.value = null;
    await user.click(
      view.getByRole("button", { name: "Refresh tool safety settings" }),
    );
    await view.findByText("Tool safety settings must be an object.");
    await user.click(
      view.getByRole("button", { name: "Reset tool safety settings to TOML" }),
    );
    await view.findByText("Tool safety settings reset to startup TOML.");
    vitest
      .expect(connection.reset)
      .toHaveBeenCalledExactlyOnceWith({ name: "tools.safety" });
  },
);
