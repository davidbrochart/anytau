# Inline Tau chat in AnyShell

AnyShell owns the `?` input shortcut and each pane's chat lifetime. AnyTau
registers a chat factory through its existing plugin. A pane creates a Tau
`CodingSession` on its first prompt and stores its transcript in memory. The
session survives ordinary shell commands and closes with the pane.

The inline chat reuses the full Tau pane's file and command tools. Both call
the active AnyShell session with native executable lookup disabled. Provider
selection uses Tau's saved provider settings. Changing providers opens a new
conversation so earlier messages stay with the original provider.

In AnyShell, enter `tau --provider ovh`, ask a question with `?`, run a shell
command, and ask a follow-up. Open another pane to verify it starts with a
fresh conversation. The integration test uses a fake provider to check the
conversation context and command dispatch.
