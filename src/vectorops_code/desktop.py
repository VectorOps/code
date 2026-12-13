"""Main-thread native shell; all Runner operations use WebSocket."""

import asyncio
from pathlib import Path
import secrets
import sqlite3
import sys
from threading import Event, Lock
from typing import Callable, Optional, TypedDict
from urllib.parse import urlencode, urlsplit

from pydantic import ValidationError
from vectorops.runner.control.auth import validate_token
from vectorops.runner.control.client import RunnerClient
from vectorops.runner.control.protocol import RemoteError
from websockets.asyncio.client import connect
from websockets.exceptions import WebSocketException
from websockets.typing import Origin

from vectorops_code import credentials
from vectorops_code.assets import AssetServer
from vectorops_code.branding import configure_application
from vectorops_code.launcher import Catalog, LocalProject
from vectorops_code.oauth import OAuthBridge
from vectorops_code.server import WebSocketStream
from vectorops_code.worker import Worker


def validate_endpoint(endpoint: str) -> str:
    parsed = urlsplit(endpoint)
    if parsed.scheme not in ("ws", "wss") or not parsed.hostname:
        raise ValueError("endpoint must be a ws:// or wss:// URL")
    if parsed.username is not None or parsed.password is not None or "#" in endpoint:
        raise ValueError("endpoint cannot contain credentials or a fragment")
    if parsed.port == 0:
        raise ValueError("endpoint port must be between 1 and 65535")
    if parsed.scheme == "ws" and parsed.hostname not in (
        "localhost",
        "127.0.0.1",
        "::1",
    ):
        raise ValueError("remote endpoints require WSS or a loopback SSH tunnel")
    return endpoint


def _workspace(path: Path) -> Path:
    path = path.expanduser().resolve()
    if not path.is_dir():
        raise ValueError(f"Project directory does not exist: {path}")
    return path


class _DirectConnection(connect):
    """Send saved credentials only to the chosen endpoint, never to a redirect."""

    def process_redirect(self, exc: Exception) -> Exception:
        return exc


async def _remote_workspace(endpoint: str, token: str, origin: str) -> str:
    async with asyncio.timeout(10):
        async with _DirectConnection(
            endpoint, origin=Origin(origin), close_timeout=1
        ) as socket:
            client = await RunnerClient.connect(WebSocketStream(socket), token)
            try:
                info = await client.info()
                workspace = info.get("workspace") if isinstance(info, dict) else None
                if not isinstance(workspace, str) or not workspace:
                    raise ValueError("Runner did not report a workspace")
                return workspace
            finally:
                await client.aclose()


def _runner_url(origin: str, endpoint: str, token: str, *, managed: bool) -> str:
    fragment = urlencode(
        {"endpoint": endpoint, "token": token, "managed": "1" if managed else "0"}
    )
    return f"{origin}/#{fragment}"


class PickerResult(TypedDict, total=False):
    error: str
    missing: bool
    needs_token: bool
    workspace: str
    url: str


class Desktop:
    def __init__(self, origin: str) -> None:
        from webview import FileDialog, Window

        self._folder_dialog = FileDialog.FOLDER
        self.window: Optional[Window] = None
        self.origin = origin
        self.picker_url = f"{origin}/?mode=picker"
        self.catalog = Catalog()
        self.worker: Optional[Worker] = None
        self.closed = Event()
        self._lock = Lock()
        self._picking = False

    def start_local(self, workspace: Path) -> str:
        token = secrets.token_urlsafe(32)
        worker = Worker(workspace, token, self.origin)
        self.worker = worker
        return _runner_url(self.origin, worker.start(), token, managed=True)

    def remember_local(self, path: Path, relocate: Optional[int] = None) -> None:
        try:
            self.catalog.remember_local(path, relocate=relocate)
        except (OSError, sqlite3.Error):
            print("Could not save the project to recents", file=sys.stderr)

    def remember_remote(
        self, endpoint: str, workspace: str, replace: Optional[str] = None
    ) -> Optional[str]:
        if urlsplit(endpoint).query:
            return None
        try:
            return self.catalog.remember_remote(endpoint, workspace, replace=replace)
        except (OSError, sqlite3.Error):
            print("Could not save the project to recents", file=sys.stderr)
            return None

    def expose_remote(self, endpoint: str) -> None:
        assert self.window is not None

        def remember_workspace(
            connected_endpoint: str, workspace: str, replace: Optional[str] = None
        ) -> Optional[str]:
            if (
                self.closed.is_set()
                or not self.window
                or (self.window.get_current_url() or "").partition("#")[0]
                != f"{self.origin}/"
                or connected_endpoint != endpoint
                or not isinstance(workspace, str)
                or not workspace
            ):
                return None
            return self.remember_remote(endpoint, workspace, replace)

        self.window.expose(remember_workspace)

    def expose_picker(self, cwd: Path) -> None:
        window = self.window
        assert window is not None
        self._picking = True

        def available() -> bool:
            return (
                not self.closed.is_set()
                and self._picking
                and window.get_current_url() == self.picker_url
            )

        def list_projects() -> dict[str, object]:
            if not available():
                return {"error": "Project picker is not active"}
            try:
                return {"projects": [p.model_dump() for p in self.catalog.recent()]}
            except (OSError, sqlite3.Error, ValidationError):
                return {
                    "error": "Could not read recent projects. You can still open a folder."
                }

        def forget_project(project_id: int) -> PickerResult:
            return attempt(lambda: forget(project_id))

        def forget(project_id: int) -> PickerResult:
            self.catalog.forget(project_id)
            return {}

        def attempt(action: Callable[[], PickerResult]) -> PickerResult:
            with self._lock:
                if not available():
                    return {"error": "Project picker is not active"}
                try:
                    return action()
                except (sqlite3.Error, ValidationError):
                    return {"error": "Could not access recent projects"}
                except (OSError, RuntimeError, ValueError) as exc:
                    return {"error": str(exc)}

        def open_local(path: Path, relocate: Optional[int] = None) -> PickerResult:
            path = _workspace(path)
            try:
                url = self.start_local(path)
            except Exception:
                self.stop_worker(raise_failure=False)
                raise
            if self.closed.is_set():
                return {}
            self._picking = False
            self.remember_local(path, relocate)
            return {"url": url}

        def choose_folder(relocate: Optional[int]) -> PickerResult:
            if relocate is not None and not isinstance(
                self.catalog.project(relocate), LocalProject
            ):
                return {"error": "The saved folder no longer exists in recents"}
            selected = window.create_file_dialog(self._folder_dialog)
            if not selected or self.closed.is_set():
                return {}
            return open_local(Path(selected[0]), relocate)

        def open_folder(relocate: Optional[int] = None) -> PickerResult:
            return attempt(lambda: choose_folder(relocate))

        def open_current_directory() -> PickerResult:
            return attempt(lambda: open_local(cwd))

        def open_recent(
            project_id: int, token: str = "", confirmed: str = ""
        ) -> PickerResult:
            project = self.catalog.project(project_id)
            if project is None:
                return {"error": "This project is no longer in recents"}
            if isinstance(project, LocalProject):
                path = Path(project.path)
                if not path.is_dir() or path.resolve() != path:
                    return {
                        "error": "The saved project folder is missing or has moved",
                        "missing": True,
                    }
                return open_local(path)

            endpoint = validate_endpoint(project.endpoint)
            token_path = credentials.token_path("connections", endpoint)
            try:
                secret = (
                    validate_token(token)
                    if token
                    else credentials.read_token(token_path)
                )
            except FileNotFoundError:
                return {
                    "error": "Enter the worker token to connect",
                    "needs_token": True,
                }
            except (ValueError, OSError) as exc:
                return {"error": str(exc), "needs_token": True}
            try:
                workspace = asyncio.run(
                    _remote_workspace(endpoint, secret, self.origin)
                )
            except RemoteError as exc:
                if exc.code == "authentication_failed":
                    return {
                        "error": "Runner rejected this token. Enter a current worker token.",
                        "needs_token": True,
                    }
                return {"error": "Runner could not report its workspace"}
            except (OSError, WebSocketException, ValueError):
                return {
                    "error": "Could not verify the remote project. Check the worker and try again."
                }
            if self.closed.is_set():
                return {}
            if workspace != project.workspace and workspace != confirmed:
                return {"workspace": workspace}
            conflict = self.remember_remote(endpoint, workspace, project.workspace)
            if conflict is not None:
                return {
                    "error": "The saved workspace changed. Reload recents and try again."
                }
            if token:
                try:
                    credentials.save_token(token_path, secret, replace=True)
                except OSError:
                    print("Could not save the worker token", file=sys.stderr)
            self._picking = False
            return {"url": _runner_url(self.origin, endpoint, secret, managed=False)}

        def open_project(
            project_id: int, token: str = "", confirmed: str = ""
        ) -> PickerResult:
            return attempt(lambda: open_recent(project_id, token, confirmed))

        window.expose(
            list_projects,
            open_folder,
            open_current_directory,
            open_project,
            forget_project,
        )

    def monitor(self) -> None:
        while not self.closed.wait(0.1):
            worker, window = self.worker, self.window
            if (
                not self._picking
                and worker is not None
                and window is not None
                and worker.finished.is_set()
            ):
                if worker.failure is not None:
                    print(f"Runner worker failed: {worker.failure}", file=sys.stderr)
                if not self.closed.is_set():
                    window.load_html(
                        "<h1>Local runner stopped</h1>"
                        "<p>Close this window and reopen the project to reconnect. "
                        "Check the terminal for error details.</p>"
                    )
                return

    def stop_worker(self, *, raise_failure: bool) -> None:
        if self.worker is not None:
            worker, self.worker = self.worker, None
            worker.close(raise_failure=raise_failure)

    def close(self, *, raise_failure: bool) -> None:
        self.closed.set()
        with self._lock:
            self.stop_worker(raise_failure=raise_failure)


def launch(
    workspace: Optional[Path] = None,
    endpoint: Optional[str] = None,
    token: Optional[str] = None,
    asset_port: int = 0,
) -> None:
    try:
        import webview
    except ImportError:
        raise RuntimeError(
            "Desktop support is not installed; install vectorops-code[desktop]"
        ) from None

    if endpoint is not None:
        endpoint = validate_endpoint(endpoint)
        token = validate_token(token or "")
    elif workspace is not None:
        workspace = _workspace(workspace)
    icon = configure_application()
    with AssetServer(port=asset_port) as assets:
        shell = Desktop(assets.origin)
        picker = workspace is None and endpoint is None
        try:
            if endpoint is not None:
                assert token is not None
                url = _runner_url(assets.origin, endpoint, token, managed=False)
                title = endpoint
            elif workspace is not None:
                url = shell.start_local(workspace)
                title = str(workspace)
            else:
                url = shell.picker_url
                title = "Open Project"
            shell.window = webview.create_window(
                f"VectorOps Code - {title}",
                url,
                width=1200,
                height=820,
                text_select=True,
                js_api=OAuthBridge(assets.origin),
            )
            if shell.window is None:
                return
            shell.window.events.closed += shell.closed.set
            if endpoint is not None:
                shell.expose_remote(endpoint)
                webview.start(icon=icon)
            else:
                if picker:
                    shell.expose_picker(Path.cwd())
                elif workspace is not None:
                    shell.remember_local(workspace)
                webview.start(shell.monitor, icon=icon)
        finally:
            shell.close(raise_failure=sys.exc_info()[0] is None)
