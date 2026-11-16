# Local credential handoff — 2026-11-15

User requested local key setup followed by agent-run formal experiments.
Added opt-in `Connect-OpenAI.ps1 -ForAgent`: Windows SecureString CLIXML
(DPAPI, current Windows user/machine) outside the delivered project directory.
The PowerShell runner loads it only for provider=openai when no environment
credential is already present; clears its own imported environment variable
after the Python subprocess finishes. No secret content is logged.

Validation: both PowerShell files parsed successfully. A dummy, non-API secret
was exported and decrypted in a separate PowerShell process, matched in memory,
and removed. No real credential was entered, no API request was sent.
Actual credential handoff and live model access remain pending user setup.
