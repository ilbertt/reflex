# Use Reflex Personal on a Mac

From the repository root, run `./reflex-live`. A browser opens on loopback. A prepared checkout needs no setup. With no authorized service it opens the personal disk offline. For a guided example run `./reflex-live --replay` and press **Play recording**. Add a new whole number to see the guest compute a new total. Replay always uses a separate synthetic disk.

## Live decisions

1. In a terminal run `./reflex-live gpu start`. This is the only provisioning command. Enter a RunPod API key at the hidden prompt if needed. Confirm the price with `START`. Keep that terminal open and wait for **READY**. Allow several minutes for the weights.
2. In a second terminal run `./reflex-live` or `./reflex-live --workspace notebook`. Select a column header or computation, type a request or hold the microphone, review the transcription, then submit. Confirm a preview to save it. Escape cancels a draft. Undo restores one previous generation. New requests are scored remotely. Record cells stay in the guest and its local display, but prompts, selected references, labels, recent context, expressions and scalar results can reveal personal information.
3. **Disconnect** leaves installed functions running. **Shut down** closes the guest and makes a checked backup. Neither control releases the GPU. Run `./reflex-live gpu stop` and wait for deletion confirmation. Use `./reflex-live gpu status` for the local lease and [RunPod](https://console.runpod.io/pods) for authoritative inventory after a network failure. Delete only your named reflex-personal pod if cleanup cannot confirm deletion.

At the observed A40 price, 65 GB of ephemeral storage and compute cost approximately US$0.60/hour combined. Default 30 minutes from startup including downloads, about $0.30. Use `gpu start --minutes 20` for a shorter lease. The foreground manager asks RunPod to stop at the deadline, deletes after ten minutes without a new model request or when the service exits, and checks inventory. The estimate uses the listed rate, not a provider-enforced dollar cap. No persistent GPU volume. [Storage pricing](https://docs.runpod.io/pods/pricing) · [Official MCP](https://docs.runpod.io/get-started/mcp-servers)

## First setup on a new checkout

Use Python 3.11+, OpenSSH and QEMU. On macOS install missing commands with Homebrew. Run `./reflex-live setup` to restore checksummed guest media and the replay. Optional English speech uses `./reflex-live setup voice` with uv. It creates a private interpreter and downloads the small offline recognizer. Grant browser microphone access only if desired. Audio goes to the loopback recognizer. Use HTTPS-free loopback only on a trusted single-user machine.

Live use needs a prepaid RunPod account, API key with Pod management access, available Secure A40, and the public half of ~/.ssh/runpod_key registered in RunPod. The local launcher cannot inherit ChatGPT's RunPod sign-in. It sends a session-only API key directly to the official MCP endpoint and uses first-use SSH host trust. Never paste secrets into chat. It does not configure other accounts or alter SSH keys. The service uses private ports 8241 and 8424. The launcher's cloud API-key lifecycle was simulated in tests. The engineering session used the connected RunPod MCP and exercised the actual SSH and model bootstrap.

## Personal disks

A new name creates a blank disk and the same name reopens it. Shut down before managing disks. Keep the .raw and .sha256 pair together.

```bash
./reflex-live workspace list
./reflex-live workspace backup notebook
./reflex-live workspace export notebook ~/notebook.raw
./reflex-live workspace import recovered ~/notebook.raw
./reflex-live --workspace recovered
```

`workspace delete notebook` requires typing the name and keeps a backup. Use only trusted backups. Personal disks live in ~/.reflex-personal, with checked copies under backups/. They are private files, unencrypted by Reflex. To use a historical v24 disk run `./reflex-live --v24 --workspace NAME`. There is no automatic conversion.

[Five private requests](PERSONAL_TRIAL.md) · [Recovery](STORAGE_RELIABILITY.md)
