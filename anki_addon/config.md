# AnkiOps add-on

Adds file sync buttons (**af** and **fa**) to Anki's top toolbar that run the
`ankiops` CLI (`ankiops af` and `ankiops fa`).

In the note editor, press **Cmd+J** on macOS (**Ctrl+J** elsewhere) to wrap
selected text in `<mark>` tags. During review, press **Cmd+O** on macOS
(**Ctrl+O** elsewhere) to open the current AnkiOps note block in VS Code.

## Setup

1. Install the CLI with [uv](https://docs.astral.sh/uv/getting-started/installation/): `uv tool install ankiops`. If it is already installed, skip this step.
2. Initialize a collection somewhere: `cd /path/to/collection && ankiops init`
3. Set the options below.

The reviewer shortcut uses VS Code's documented `vscode://file` URL handler to
open the note at its Markdown line, so the `code` command does not need to be in
Anki's `PATH`. See the [VS Code URL instructions](https://code.visualstudio.com/docs/configure/command-line#_opening-vs-code-with-urls).
VS Code must be installed with its URL handler registered in the operating
system. If the operating system rejects the request, the shortcut shows an Anki
tooltip instead of trying another launcher.

## Options

- **`collection_dir`** — required. Use one absolute path for a single profile, or a list of absolute paths for multiple profiles. Each path must point to an AnkiOps collection directory containing `.ankiops.db`. For a list, the add-on checks paths in order and uses the first directory whose stored profile name matches Anki's active profile. The CLI also checks the profile before syncing. Directory names themselves do not need to match profile names.
- **`ankiops_path`** — absolute path to the `ankiops` binary. Optional; leave empty to auto-discover from `PATH` and common install locations (`~/.local/bin`, `/opt/homebrew/bin`, `/usr/local/bin`), including the default uv and pipx locations. If Anki cannot find the CLI, set this to the binary's full path.

Examples:

```json
{
  "collection_dir": "/path/to/AnkiOps/Personal",
  "ankiops_path": ""
}
```

```json
{
  "collection_dir": [
    "/path/to/AnkiOps/Personal",
    "/path/to/AnkiOps/Work"
  ],
  "ankiops_path": ""
}
```

Each collection is linked to the profile that was active when it was initialized. If you rename an Anki profile, run `ankiops init` from the corresponding collection directory while the renamed profile is open to update that link.
