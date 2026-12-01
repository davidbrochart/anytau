# Embedding AnyTau

AnyTau keeps Tau's provider and agent layers intact. The coding session accepts
a host `terminal_tool`. It replaces the default Bash tool and also handles
commands entered with `!` and `!!`. The coding session still owns transcript
and conversation history.

A host can call `run_tui_app` with `driver_class`, `capture_output=False`,
and its terminal tool. The driver is used for the main app and the startup
project trust dialog. All interactive widgets import Anytext directly.

Run `uv run anytau --help` to check the standalone entry point.

The optional `file_operations` adapter lets a host supply its path resolution,
file reads, writes, and exact replacements. Tau retains the tool schemas,
read limits, image processing, and edit diffs.
