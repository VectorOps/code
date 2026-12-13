import { useEffect, useRef } from "react";
import type { RunnerApi } from "../communication/runner-api";

export function useWorkspaceTitle(
  api: RunnerApi | undefined,
  connected: boolean,
  endpoint?: string,
) {
  const reported = useRef<{ endpoint: string; workspace: string }>(undefined);
  useEffect(() => {
    document.title = "VectorOps Code";
    if (!api || !connected) return;
    let active = true;
    let workspace = "";
    async function reportWorkspace() {
      const host = window.pywebview?.api;
      if (
        !active ||
        !workspace ||
        !host?.remember_workspace ||
        !endpoint ||
        (reported.current?.endpoint === endpoint &&
          reported.current.workspace === workspace)
      )
        return;
      reported.current = { endpoint, workspace };
      try {
        const saved = await host.remember_workspace(endpoint, workspace);
        if (
          active &&
          saved &&
          window.confirm(
            `This Runner now reports ${workspace} instead of ${saved}. Update the saved project?`,
          )
        ) {
          await host.remember_workspace(endpoint, workspace, saved);
        }
      } catch {
        return;
      }
    }
    const ready = () => void reportWorkspace();
    window.addEventListener("pywebviewready", ready);
    void api.workspace().then(
      (path) => {
        if (!active || !path) return;
        document.title = `VectorOps Code - ${path}`;
        workspace = path;
        ready();
      },
      () => {},
    );
    return () => {
      active = false;
      window.removeEventListener("pywebviewready", ready);
      document.title = "VectorOps Code";
    };
  }, [api, connected, endpoint]);
}
