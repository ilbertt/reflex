# Implementation and review ledger

One lead managed provisioning and publication. Each package had a separate linked worktree with versioned hooks. All builds, emulation, evaluation, media encoding and independent verification ran on Boat. RunPod performed pretrained inference. The local checkout held edits, Git operations, orchestration and backups.

| Package | Scope and evidence |
|---|---|
| Kimi | Pi listed kimi-coding k3.1-pro. One authentication check reported invalid. No retries. Its computational audit and implementation passed to the ABI worker. |
| Grok | Pi xai grok-4.7 delivered an alternate two-generation cache protocol and test harness. The systems worker adapted the independent tests in 40eb3d6. The length-lock test failed before a7fbf0a, then passed without changing the assertion. See storage/README.md. |
| ABI worker | Numerical semantics, bounds, typed heap, calls and independent differential tests (caa06d1, 088cb9e, 8cc3fba), held-out jobs, scheduling and context tests (0cff215, 9095b70, 7c8b3b5), matched scoring (f220064). Review identified missing worker-to-table revision checks and pending alarms. Both now guard publication. |
| Systems worker | Build, IDE, recovery, numerical storage actions, forced power cuts and corruption testing (759234f, 7d4205a, a25b4b8, f61bc02). After the twelve-minute initial Pi handoff window it completed the deployed storage implementation independently (9068482, 1a3db37). |
| Model worker | Independent tasks, numerical witnesses and product requests (4583fe7), HF model extraction (3e13d15), restricted AST scorer (e8419a0), graphical workflow (1696624), clean replay comparator (34568e0). |
| Lead | Experiment design and ABI contract, GPU and Boat control, scan compiler, atom fitting, runtime integration, queue and policy changes, context binding, desktop, UEFI disk check, release packaging and independent replay. |

Pi 1.10.0 exposed print mode, provider readiness and model selection. The configured high default was overridden with medium for the one substantial Grok correctness task. Kimi was never invoked for generation. No maximum effort, repeated authentication attempts or open-ended sessions. There was no subscription balance counter in the inspected CLI output. The Pi job received only an interface brief and public snapshot source, with tools, extensions, automatic context and session persistence disabled. Native workers inspected the relevant files in their checkouts. Raw service logs and private billing records remain outside the release.
