# Security policy

## Supported versions

Security fixes go into the latest release only. Please check that a problem
still exists in the latest release before you report it.

## Reporting a vulnerability

Please do not open a public issue for a vulnerability. Report it privately
through GitHub instead:
[Report a vulnerability](https://github.com/DrMeosch/diktat/security/advisories/new)
(the "Report a vulnerability" button on the repository's Security tab).

Include the diktat version (`diktat --version`), how diktat was built (CPU,
Vulkan, CUDA or ROCm) and run (terminal or systemd user service), and the
steps or configuration that show the problem. You get an answer in the
advisory; once a fix is released, the advisory is published with credit to
you unless you prefer otherwise.

diktat runs with the rights of the logged-in user, records the microphone
only while a shortcut is held or toggled on, sends transcripts over the
network only to the LLM endpoints you configure, and otherwise only downloads
models. It turns off core dumps of itself, which would hold recordings,
transcripts and API keys. Reports about these boundaries are especially welcome.
