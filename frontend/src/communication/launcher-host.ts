export type RecentProject = { id: number; label: string | null } & (
  | { kind: "local"; path: string }
  | { kind: "remote"; endpoint: string; workspace: string }
);

export type PickerResult = {
  error?: string;
  missing?: boolean;
  needs_token?: boolean;
  workspace?: string;
  url?: string;
};

export interface PickerHost {
  list_projects(): Promise<{ projects?: RecentProject[]; error?: string }>;
  open_folder(relocate?: number): Promise<PickerResult>;
  open_current_directory(): Promise<PickerResult>;
  open_project(
    id: number,
    token?: string,
    confirmed?: string,
  ): Promise<PickerResult>;
  forget_project(id: number): Promise<PickerResult>;
}

export interface LauncherHost extends Partial<PickerHost> {
  remember_workspace?(
    endpoint: string,
    workspace: string,
    replace?: string,
  ): Promise<string | null>;
}

function supportsPicker(host: LauncherHost): host is PickerHost {
  return !!(
    host.list_projects &&
    host.open_folder &&
    host.open_current_directory &&
    host.open_project &&
    host.forget_project
  );
}

export function pickerHost(): PickerHost | undefined {
  const host = window.pywebview?.api;
  return host && supportsPicker(host) ? host : undefined;
}
