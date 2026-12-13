import { useEffect, useState } from "react";
import {
  pickerHost,
  type PickerResult,
  type RecentProject,
} from "../communication/launcher-host";

export function ProjectPicker() {
  const [host, setHost] = useState(pickerHost);
  const [projects, setProjects] = useState<RecentProject[]>([]);
  const [loading, setLoading] = useState(true);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");
  const [missing, setMissing] = useState<number>();
  const [prompt, setPrompt] = useState<number>();
  const [token, setToken] = useState("");

  useEffect(() => {
    document.title = "VectorOps Code - Open Project";
    function ready() {
      setHost(pickerHost());
    }
    window.addEventListener("pywebviewready", ready);
    ready();
    return () => window.removeEventListener("pywebviewready", ready);
  }, []);

  useEffect(() => {
    if (!host) return;
    let active = true;
    void host.list_projects().then(
      (result) => {
        if (!active) return;
        setProjects(result.projects ?? []);
        setError(result.error ?? "");
        setLoading(false);
      },
      () => {
        if (!active) return;
        setError("Could not read recent projects.");
        setLoading(false);
      },
    );
    return () => {
      active = false;
    };
  }, [host]);

  async function run(action: () => Promise<PickerResult>) {
    setBusy(true);
    setError("");
    try {
      const result = await action();
      if (result.url) {
        location.replace(result.url);
        return;
      }
      setError(result.error ?? "");
    } catch {
      setError("Could not complete the project action. Try again.");
    } finally {
      setBusy(false);
    }
  }

  async function open(project: RecentProject, secret = "") {
    if (!host) return;
    setPrompt(undefined);
    setToken("");
    setMissing(undefined);
    await run(async () => {
      let result = await host.open_project(project.id, secret);
      if (project.kind === "remote" && result.workspace) {
        const workspace = result.workspace;
        if (
          !window.confirm(
            `This Runner now reports ${workspace} instead of ${project.workspace}. Open it and update the saved project?`,
          )
        )
          return {};
        result = await host.open_project(project.id, secret, workspace);
        if (result.workspace)
          return {
            error:
              "The workspace changed again. Try opening the project again.",
          };
      }
      if (result.missing) setMissing(project.id);
      if (result.needs_token) setPrompt(project.id);
      return result;
    });
  }

  return (
    <main className="mx-auto max-w-3xl p-8 sm:p-12">
      <h1>Open Project</h1>
      <div className="flex flex-wrap gap-2">
        <button
          disabled={!host || busy}
          onClick={() => host && void run(() => host.open_folder())}
        >
          Open Folder…
        </button>
        <button
          disabled={!host || busy}
          onClick={() => host && void run(() => host.open_current_directory())}
        >
          Open Current Directory
        </button>
      </div>
      <h2 className="mt-8">Recent Projects</h2>
      {error && <p role="alert">{error}</p>}
      {busy && <p role="status">Working…</p>}
      {loading ? (
        <p>Loading recent projects…</p>
      ) : projects.length === 0 && !error ? (
        <p>No recent projects yet.</p>
      ) : null}
      <ul className="divide-y divide-neutral-200">
        {projects.map((project) => {
          const name =
            project.kind === "local" ? project.path : project.workspace;
          return (
            <li className="py-3" key={project.id}>
              <div className="flex flex-wrap items-center gap-2">
                <button
                  className="min-w-0 grow text-left [overflow-wrap:anywhere]"
                  disabled={busy}
                  onClick={() => void open(project)}
                >
                  {project.label || name}
                  {project.kind === "remote" && (
                    <span className="block text-xs">
                      Remote: {project.endpoint}
                    </span>
                  )}
                </button>
                {missing === project.id && (
                  <button
                    disabled={busy}
                    onClick={() =>
                      host && void run(() => host.open_folder(project.id))
                    }
                  >
                    Locate Folder…
                  </button>
                )}
                <button
                  disabled={busy}
                  aria-label={`Forget ${project.label || name}`}
                  onClick={() =>
                    host &&
                    void run(async () => {
                      const result = await host.forget_project(project.id);
                      if (!result.error)
                        setProjects((items) =>
                          items.filter((item) => item.id !== project.id),
                        );
                      return result;
                    })
                  }
                >
                  Forget
                </button>
              </div>
              {prompt === project.id && (
                <form
                  className="mt-3 flex flex-wrap items-end gap-2"
                  onSubmit={(event) => {
                    event.preventDefault();
                    void open(project, token);
                  }}
                >
                  <label className="grow">
                    Worker token
                    <input
                      type="password"
                      autoComplete="off"
                      required
                      value={token}
                      onChange={(event) => setToken(event.currentTarget.value)}
                    />
                  </label>
                  <button type="submit" disabled={busy}>
                    Connect and Save Token
                  </button>
                  <button
                    type="button"
                    onClick={() => {
                      setPrompt(undefined);
                      setToken("");
                      setError("");
                    }}
                  >
                    Cancel
                  </button>
                </form>
              )}
            </li>
          );
        })}
      </ul>
    </main>
  );
}
