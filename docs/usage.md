# Using VectorOps Code

Open a project with the command in the [README](../README.md#open-a-project). Each conversation represents a workflow running in that project.

## Start a conversation

If no LLM model is configured, **Set up default model** opens when you connect. Enter a default model and select **Save model** to save it as a permanent override for this project only. Choose **Not now** to skip setup. Existing models, including inherited user settings, skip this prompt.

Configure named models later in **Settings > LLM profiles**. The **Profile** selector always offers `strong`, `medium`, and `weak`, even before they have overrides. Select a profile, enter its **Model**, choose **Workspace** to keep the change, and select **Apply**. Unset profile fields inherit **Shared settings**, including the default model. Opening a profile does not create or copy settings.

Configure provider access in **Settings > LLM authentication** and choose a model in **Settings > LLM profiles**. Provider access uses API keys or browser sign-in, depending on the provider.

Select **New conversation** to start the default workflow. Enter a task, then press **Enter** to send it. Use **Advanced** to select another workflow and fill in its input fields. The advanced form also offers **Edit as JSON** for structured inputs.

Tool requests that need permission appear in the conversation. Review the action and its scope before approving it. Manage permission rules in **Settings > Tool permissions**.

Each persistent subagent has one card in the conversation with its name, status, and initial task. Select the chevron on the right to expand or collapse a task or result. Results appear where the parent received them.
Select **View activity** on a subagent card or result to inspect the worker's transcript. Pending approvals are still available through **Review**. With the Debug interface enabled, expanding the task also shows the worker's recorded steps.

Select **Subagents** next to **Settings** to see the current workflow and its active subworkflows, including workers waiting for another task. Select a worker to open its activity, or use the back arrow to return to the tree. When you open activity from the conversation, use the close icon to return to the conversation.

In **Settings > Workflows > Coordinator delegation**, choose **One-shot workflows** for work the coordinator runs once and **Persistent subagents** for workers it can reuse across tasks. Enter a workflow reference to add a hidden workflow. Select **Apply** with an empty list to disable that mode, or **Reset** to restore the startup configuration. Changes apply to new coordinator runs. The built-in Subagent uses `medium` under **LLM profiles**.

Use **Stop workflow** next to the message box while the workflow is running. If it has an open chat request while a worker is still running, press **Enter** in the message box to reply. When the workflow pauses for your reply, the button switches to **Send message**. Select **Start workflow** to continue a stopped workflow without sending your draft. Stopping does not undo actions the workflow has already completed. Closing a locally launched desktop stops its workflows; closing a desktop attached to a [separate worker](connections.md) only disconnects the window.

## Organize recent conversations

The sidebar opens in **Recent**, which excludes conversations you have hidden. Open a conversation and select **Hide from recent** in its top-right controls, next to the trash can, to remove it from that view. Select **All** to include hidden conversations, open one, then use **Show in recent** in the same controls to restore it.

Hiding does not stop a workflow, dismiss input requests, or delete history. The open conversation stays open when hidden. New activity and opening a hidden conversation do not unhide it. Visibility is saved for the workspace and shared by clients connected to its desktop worker.

Workflows with no recorded activity for more than 7 days are hidden automatically. Under **Settings > Conversations > Recent workflows**, change **Hide after inactivity (days)** and select **Save inactivity limit**. Use a whole number from 0 to 36500; 0 disables automatic hiding. This setting is saved on the host and shared across projects.

Cleanup runs in the background at worker startup and after a successful workflow start. It uses Runner's persisted last-update timestamp, not whether a workflow is loaded or waiting for input. Requests do not wait for cleanup, and overlapping cleanup triggers share one task. Changes to the inactivity limit apply to the next cleanup pass; disabling cleanup does not unhide existing entries.

**Show in recent** gives a workflow a fresh grace period of the configured number of days. Cleanup will not immediately undo that choice, even if its last workflow activity is older. The grace period is saved with the workspace visibility metadata without changing workflow recency.

Status indicators still show execution state and pending input, but do not determine which conversations belong in Recent. Existing entries keep their order during updates and hide/unhide actions. A fresh page load uses the latest backend ordering.

Search covers loaded conversations in the selected view. Use **All** to search hidden conversations and **Load older conversations** to extend the search. Recent automatically loads past hidden entries to fill a page when possible.

## Write and recall messages

| Shortcut | Action |
| --- | --- |
| Enter | Send when sending is available |
| Shift, Alt, Ctrl, or Cmd + Enter | Insert a newline |
| Ctrl+J | Insert a newline |
| Up on the first visual line | Recall an older submitted prompt from this chat |
| Down on the last visual line | Recall a newer prompt, then restore the draft |
| Ctrl+R or Cmd+R | Search prompt history from the message box or conversation |
| Ctrl+N or Cmd+N | Start the default workflow |
| Ctrl+Shift+N or Cmd+Shift+N | Open advanced workflow selection |

Enter does not stop or resume a workflow. Multiline paste stays multiline, and confirming text with an input method does not submit it.

The arrow keys only recall prompts from the current chat. To find prompts across projects and conversations on the same host account, open the search dialog and choose **Global**. The dialog also has **This project** and **This chat** filters. Search ignores letter case and treats the query as literal text. Repeated text appears once at its latest position within the selected scope.

Choose a result to restore its text without sending it or importing attachments. Press **Escape** to keep the current draft. Ctrl/Cmd+R opens search rather than refreshing the page; in browser development, Ctrl/Cmd+Shift+R remains available for a hard refresh.

## Settings

| Setting | Where to find it |
| --- | --- |
| Light, dark, or system appearance | Settings > Visual layout |
| Default workflow, image limit, and displayed history limits | Settings > Conversations |
| Model selection | Settings > LLM profiles |
| Provider credentials | Settings > LLM authentication |
| Workflow configuration | Settings > Workflows |
| Tool permission rules and LLM safety approval | Settings > Tool permissions |
| Isolated working copies | Settings > Worktrees |
| Diagnostic details | Settings > Developer tools |

Conversation history settings control how many execution steps the interface loads and keeps in memory, not how much history Runner stores on disk. The defaults load 1,000 steps initially and 300 per request for earlier steps, with a retention ceiling of 3,000 and a trim target of 1,500. Some execution steps are hidden from the conversation view, so these are not message counts. Saved values are kept; choose **Reset history settings** in Settings > Conversations to use the defaults.

### Image attachments

Paste a screenshot or use **Attach images** to select PNG, JPEG, GIF, or WebP files. Under **Settings > Conversations > Image attachments**, set **Image limit (KiB)** and select **Save image limit**. The default is 2048 KiB (2 MiB); the allowed range is 64 to 3072 KiB. Changes apply to newly attached images. Remove and reattach an image to prepare it with a different limit.

Images that fit stay unchanged. Oversized still images are encoded as WebP at their original dimensions first. If necessary, the interface lowers quality and dimensions, stopping at half the original dimensions. Browsers without WebP encoding use PNG resizing instead. The attachment is marked **Optimized for upload**, and its preview shows the processed image. Check that small text is readable before sending. If optimization cannot meet the budget, crop the image or raise the limit.

GIF files and animated PNG or WebP files are not converted. Oversized source files above 32 MiB and images above 40 million pixels cannot be optimized in the interface.

The conversation's input contract can impose a lower limit, including 768 KiB for older Runner versions and existing agent executions. The attachment button's tooltip shows the effective limit. A message can contain four images, or three images with text, within a combined 7 MiB encoded budget. Base64 encoding increases image size by roughly one third. Model providers may impose additional limits.

### LLM tool safety approval

Open **Settings > Tool permissions > LLM tool safety approval** to let a model approve individual tool calls that would otherwise require human confirmation. This is disabled by default and applies across the connected workspace, not just one conversation.

1. Configure a model in **LLM profiles** and its provider access in **LLM authentication**.
2. Set **Safety LLM profile** to that profile's name and select its **Apply** button. Runner uses `weak` when no safety profile is specified.
3. Optionally set **Safety timeout (seconds)**, a positive total deadline including authentication. Runner's default is 5 seconds. **Safety prompt** replaces the built-in conservative, read-only policy and cannot be blank. Select **Apply** for each field you change.
4. Set **LLM safety approval** to **Enabled** and select **Apply**.

Each field has its own **Temporary** or **Workspace** override lifetime. Temporary overrides last until Runner restarts; Workspace overrides persist in this workspace. **Reset** removes overrides and restores startup TOML, which may itself enable approval or specify a custom prompt.

This feature is not an extra check on calls already allowed by rules or global approve all. It cannot override mandatory denials. Model errors, timeouts, and abstentions leave human confirmation required. Existing pending confirmations are not answered automatically. Changes affect fresh assessments; recovery reuses recorded decisions even after the feature is disabled.

The selected provider receives tool names, descriptions, and arguments, without conversation history or tool results. Runner withholds recognizable sensitive input and inputs larger than 16 KiB, but sensitive-data detection is incomplete. Do not enable this feature if call data must not reach that provider. Model approval is not proof of safety and does not sandbox tools. See [Runner's tool approval documentation](https://github.com/vectorops/runner/blob/main/docs/config/tool-approval.md) for the policy and recovery details.

### Diagnostic details

Under **Settings > Developer tools > Debug interface**, choose:

- **Auto**: show diagnostics for a development worker and hide them for a normal worker.
- **On**: always show diagnostics.
- **Off**: hide diagnostics.

With the Debug interface enabled, you can expand worker branches and see activity that the workflow normally hides. Use **Debug steps** for raw records. Diagnostics also include configuration JSON and internal identifiers. Approvals remain available with Debug off. This setting changes the display, not access permissions.

## Data storage

Desktop preferences are saved on the machine running the worker. Settings and prompt history are shared across projects for that account; conversation visibility belongs to each workspace. They are not saved in browser storage. Reconnecting loads that host's preferences.

Recent projects are saved separately on the machine running the desktop. **Forget** in the project picker removes the shortcut without deleting files or credentials. If a local folder has moved, select its entry and then choose **Locate Folder…**. The desktop stores recents in `launcher.sqlite3` under `~/Library/Application Support/VectorOps Code/` on macOS or `~/.local/state/vectorops-code/` on Linux. An absolute `XDG_STATE_HOME` overrides the base directory and uses the `vectorops-code/` subdirectory.

| Data | Default location |
| --- | --- |
| Appearance, default workflow, image and history limits, and debug preference | `~/.config/vops-runner/desktop-settings.json` |
| Submitted prompt text for recall and search | `~/.local/state/vectorops-code/prompt-history.sqlite3` for new installations |
| Hidden conversation IDs and manual-show timestamps | `desktop-sessions.sqlite3` in Runner's workspace data directory, normally `.voc/data/` |

Set `VOPS_RUNNER_CONFIG_DIR` to change the settings directory. Set `XDG_STATE_HOME` to an absolute path to change the prompt-history base directory. Existing databases under `runner-desktop/prompt-history.sqlite3` are reused so previously saved prompts remain available; otherwise the database is created under `vectorops-code/`.

Prompt history keeps the latest 1,000 submitted text prompts in plaintext. It is separate from conversation transcripts and shared across workspaces using the same host account. The database has owner-only file permissions on POSIX systems. Drafts and image payloads are not copied into it. Avoid putting credentials or other secrets in prompts.

Runner manages conversation persistence, provider configuration, and credentials. See the [Runner documentation](https://github.com/vectorops/runner) for those settings.

## Troubleshooting

- **A provider cannot sign in:** check the terminal for details. Browser sign-in uses a provider-specific callback port; another login attempt can occupy that port.
- **A setting does not save:** check the displayed error and filesystem permissions on the settings directory. A failed save does not change the effective settings.
- **The connection drops:** the client reconnects and reloads the conversation state. A disconnected window does not mean the workflow stopped. Check the conversation before retrying an action whose outcome is unknown.

See [connection troubleshooting](connections.md#troubleshooting) for startup and authentication problems.
