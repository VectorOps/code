# Desktop API reference

The desktop worker exposes Runner's control API over WebSocket and adds desktop-specific methods. This page covers the transport, desktop settings, and prompt history. For workflow and tool methods, see [VectorOps Runner](https://github.com/vectorops/runner).

## Transport

Packets are version-2 Runner control packets sent as JSON text messages. Authenticate before sending requests. The [connection guide](../connections.md) describes tokens and allowed origins.

The client subscribes to events before fetching saved state. After reconnecting, it authenticates, subscribes again, and reloads snapshots and history. Event sequence numbers belong to one connection, not a durable replay log. Commands are not automatically replayed after disconnect.

Start and input-response retries reuse their idempotency key when retried with unchanged content in the same mounted interface. If a request loses its response, its outcome can be unknown; do not assume it failed or resend it with a new key without checking state.

## Desktop settings

`desktop.settings.get` takes an empty parameter object. `desktop.settings.update` accepts a patch of writable settings and returns the resulting settings snapshot.

| Field | Values or default | Writable |
| --- | --- | --- |
| `appearance` | `system` (default), `light`, `dark` | Yes |
| `auto_hide_after_days` | Inactivity threshold; default 7, integer from 0 to 36500; 0 disables automatic hiding | Yes |
| `default_workflow` | Workflow reference; default `agent` | Yes |
| `history_limits` | Counts listed below | Yes |
| `debug_mode` | `auto` (default), `on`, `off` | Yes |
| `image_max_bytes` | Per-image preparation budget; default 2097152, integer from 65536 to 3145728 | Yes |
| `development` | Whether this worker was launched in development mode | No |
| `debug_enabled` | Effective debug visibility, resolved by the backend | No |

The `history_limits` object has these fields:

| Field | Default | Meaning |
| --- | --- | --- |
| `initial` | 1000 | Steps loaded when opening history |
| `maximum` | 2000 | Retention ceiling in the client |
| `target` | 1000 | Number of steps to retain after trimming |
| `older` | 200 | Steps per request for earlier history; maximum 500 |

Counts must be positive integers. `initial` and `target` must not exceed `maximum`. Updates merge top-level fields; `history_limits` is replaced as a group, with defaults for omitted members. Unknown fields are rejected.

For example, enable diagnostics:

```json
{
  "kind": "request",
  "id": "debug-setting",
  "method": "desktop.settings.update",
  "params": {"debug_mode": "on"}
}
```

Updates use a filesystem lock and atomic replacement. Invalid values return `invalid_argument`; storage failures return `settings_storage_error`. See [data storage](../usage.md#data-storage) for the settings location.

## Session visibility

`desktop.sessions.list` accepts the same parameters as Runner's `executions.summaries`: `after`, `limit` (default 100, maximum 500), and `active_only` (default false). It delegates execution summaries and their ordering to Runner. The result contains `executions`, `next_after`, and a workspace visibility snapshot:

```json
{
  "revision": 1,
  "hidden_execution_ids": ["execution-id"]
}
```

The visibility snapshot is in the `visibility` field. List pages include hidden executions. The desktop client filters before displaying a page and fetches additional pages when hidden entries leave Recent short of a page.

`desktop.sessions.set_hidden` takes an existing `execution_id` and a boolean `hidden`. It persists the setting without changing execution state or recency, then returns the visibility snapshot. Repeating the same setting leaves the visibility revision unchanged. Setting `hidden` to false also refreshes a durable manual-show timestamp, giving the workflow a full inactivity period before automatic hiding is allowed again. Storage failures return `visibility_storage_error`.

Subscribed clients receive an event with `kind: "desktop.sessions.visibility"` and the same `visibility` snapshot. The revision increases when visibility changes. Clients ignore older revisions so delayed list responses cannot overwrite newer events. Visibility is shared by clients connected to the desktop worker and survives worker restarts. It is not an access-control setting.

The worker schedules background cleanup on startup and after successful `executions.start` requests. It pages executions through Runner's public API and compares their persisted `updated_at` timestamps with `auto_hide_after_days`. Only timestamps strictly older than the cutoff qualify. Automatic hides use the same visibility events; they do not stop, delete, or reorder workflows. Overlapping triggers are coalesced, and shutdown cancels the cleanup task. Cleanup failures are logged without failing foreground requests.

See [organize recent conversations](../usage.md#organize-recent-conversations) for the interface and [data storage](../usage.md#data-storage) for the database location.

## Prompt history

These methods require an authenticated desktop worker. The worker supplies the project identity; clients do not pass a `project_id` parameter.

### List prompts

```json
{
  "kind": "request",
  "id": "recall",
  "method": "prompt_history.list",
  "params": {"scope": "global", "query": "fix tests", "limit": 20}
}
```

| Parameter | Default | Meaning |
| --- | --- | --- |
| `scope` | `global` | `global`, `project`, or `session` |
| `execution_id` | Omitted | Required for `session` scope |
| `query` | Empty string | Case-insensitive literal search text |
| `before` | Omitted | Positive entry ID used as a pagination cursor |
| `limit` | 20 | Page size, from 1 to 20 |

The result contains `entries` and `next_before`. Each entry has `id`, `project_id`, `execution_id`, `timestamp`, and `text`. Pass `next_before` as `before` to request an older page; `null` means there are no more results. Repeated text appears once, at its latest position in the selected scope.

### Append a prompt

`prompt_history.append` requires:

- `text`: nonblank text, at most 65,536 characters.
- `execution_id`: a nonempty execution identifier, at most 128 characters.
- `idempotency_key`: a nonempty key, at most 256 characters. Reuse it only for an unchanged retry of the same entry.

The result is the stored entry. A reused key with different text, execution, or project is rejected. The store retains the latest 1,000 entries across projects for that host account.

See [prompt recall](../usage.md#write-and-recall-messages) for interface behavior and [data storage](../usage.md#data-storage) for privacy details.
