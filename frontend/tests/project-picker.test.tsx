import * as testing from "@testing-library/react";
import * as vitest from "vitest";
import type {
  PickerHost,
  RecentProject,
} from "../src/communication/launcher-host";
import { ProjectPicker } from "../src/screens/ProjectPicker";

function installHost(projects: RecentProject[] = []) {
  const host = {
    authenticate: vitest.vi.fn(),
    list_projects: vitest.vi
      .fn<PickerHost["list_projects"]>()
      .mockResolvedValue({ projects }),
    open_current_directory: vitest.vi
      .fn<PickerHost["open_current_directory"]>()
      .mockResolvedValue({}),
    open_folder: vitest.vi
      .fn<PickerHost["open_folder"]>()
      .mockResolvedValue({}),
    open_project: vitest.vi
      .fn<PickerHost["open_project"]>()
      .mockResolvedValue({}),
    forget_project: vitest.vi
      .fn<PickerHost["forget_project"]>()
      .mockResolvedValue({}),
  };
  window.pywebview = { api: host };
  return host;
}

vitest.afterEach(() => {
  testing.cleanup();
  delete window.pywebview;
  vitest.vi.restoreAllMocks();
});

vitest.test(
  "waits for the native bridge and offers folders on a fresh install",
  async () => {
    const view = testing.render(<ProjectPicker />);
    const host = installHost();
    testing.fireEvent(window, new Event("pywebviewready"));
    await view.findByText("No recent projects yet.");
    testing.fireEvent.click(
      view.getByRole("button", { name: "Open Current Directory" }),
    );
    await testing.waitFor(() =>
      vitest.expect(host.open_current_directory).toHaveBeenCalledOnce(),
    );
  },
);

vitest.test("offers to locate or forget a missing folder", async () => {
  const host = installHost([
    { id: 1, kind: "local", label: null, path: "/old" },
  ]);
  host.open_project.mockResolvedValue({ missing: true, error: "Folder moved" });
  const view = testing.render(<ProjectPicker />);
  testing.fireEvent.click(await view.findByRole("button", { name: "/old" }));
  testing.fireEvent.click(
    await view.findByRole("button", { name: "Locate Folder…" }),
  );
  await testing.waitFor(() =>
    vitest.expect(host.open_folder).toHaveBeenCalledWith(1),
  );
  await testing.waitFor(() =>
    vitest.expect(view.queryByRole("status")).toBeNull(),
  );
  testing.fireEvent.click(view.getByRole("button", { name: "Forget /old" }));
  await view.findByText("No recent projects yet.");
});

vitest.test(
  "prompts for a missing remote token and confirms workspace changes",
  async () => {
    const host = installHost([
      {
        id: 2,
        kind: "remote",
        label: null,
        workspace: "/remote",
        endpoint: "wss://example.com",
      },
    ]);
    host.open_project
      .mockResolvedValueOnce({ needs_token: true })
      .mockResolvedValueOnce({ workspace: "/moved" });
    const confirm = vitest.vi.spyOn(window, "confirm").mockReturnValue(true);
    const view = testing.render(<ProjectPicker />);
    testing.fireEvent.click(
      await view.findByRole("button", { name: /^\/remote Remote:/ }),
    );
    testing.fireEvent.change(await view.findByLabelText("Worker token"), {
      target: { value: "test-token" },
    });
    testing.fireEvent.click(
      view.getByRole("button", { name: "Connect and Save Token" }),
    );
    await testing.waitFor(() =>
      vitest
        .expect(host.open_project)
        .toHaveBeenLastCalledWith(2, "test-token", "/moved"),
    );
    vitest.expect(confirm).toHaveBeenCalledOnce();
  },
);
