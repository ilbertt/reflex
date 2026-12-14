# Reflex development from v18 onward

## One canonical branch

Develop on `main`. Do not create a permanent branch per experiment. Fetch the remote, inspect the current branch and working tree, and preserve local or unrelated work. On a new development checkout enable the versioned size hooks with `git config core.hooksPath .githooks`.

Commit and push meaningful verified changes to `main` regularly. Verify the GitHub tip after each publication and again after the final clean-clone replay. Temporary topic branches and isolated Git worktrees are encouraged for parallel work. Integrate reviewed contributions through ordinary commits or fast-forwards. Once main is published and verified, remove completed temporary branches and clean worktrees only after checking for unique commits, local edits and ignored artifacts. Preserve unrelated work. Never force-push or rewrite published history.

Move stable implementations from experiment directories into coherent production modules under `reflex/` incrementally. Keep existing APIs and historical reproduction commands working. Add compatibility and regression tests to each extraction. Preserve research reports, model provenance and original outputs. Avoid broad reorganizations.

## Milestones and evidence

Use an immutable version tag and an evidence release for each completed milestone. Point the tag at the exact verified commit. Never move, reuse for a different commit, or delete an existing tag. Verify the remote tag and release identity, protect the new tag against updates and deletion, and extend [the milestone index](docs/milestones.md). If a fix changes the verified source, publish a new tagged revision. Keep previous releases accessible.

Record experiment decisions, interfaces, delegation, progress, failure traces, budget and verification scope. Test in an independent public clone. Restore public artifacts by digest, run automated tests, rebuild the boot media, repeat the disconnected demo and check recovery, concurrency and isolation. State clearly which models were regenerated and which archived outputs were rescored. Record failures and retries, including negative findings. Attach the final replay receipt separately so the commit it verifies stays unchanged.

Reject ordinary Git blobs larger than 50 MiB. Keep large rollouts, activation caches, datasets, model weights, adapters, boot images, virtual disks and raw execution logs outside ordinary Git. Track compact reports, manifests, tests and reproducibility scripts. Preserve checksums and durable retrieval instructions. Audit public artifacts and Git history for secrets and private information. Never publish credentials, restricted billing information or private user data.

## Compute and delegation

Use Boat for builds, training that does not require GPU adaptation, data processing, tests, emulation and independent verification. Use RunPod for model inference, GPU-dependent adaptation and live model evaluation. Keep the local computer for editing, lightweight checks, orchestration, Git and artifact transfer. Assign one infrastructure owner. Check current inventory, billing and authorized balances before provisioning. Begin with bounded pilots. Obtain approval for additional spending. Preserve and verify essential artifacts before terminating experiment resources. Leave no idle billable machines.

For substantial experiments, delegate focused independent work to Kimi and Grok through the installed `pi` CLI where available. Inspect actual model IDs, provider authentication and reasoning controls first. Check a failing provider once, then redistribute the work without bypassing restrictions. Use low or medium effort by default and higher effort only for an identified technical need. Monitor available usage, reuse bounded sessions, reserve capacity for review and checkpoint work before limits. Give each worker a separate checkout, relevant paths, contracts, constraints, tests and a stopping condition. Keep detailed records in files and request concise summaries with commit IDs, results and unresolved issues. The lead independently verifies integrated claims.

Run terminal scripts in tmux, then capture the session to monitor progress.

```bash
tmux new-session -d -s <session-name> <script>
tmux capture-pane -t <session-name> -p
```

If tmux is unavailable, fall back to normal bash and suggest installing tmux.

## Safety and research integrity

Maintain the numerical model-to-machine boundary. Keep textual program diagnostics offline. Never replace failed model output with a reference solution. Preserve bounded execution, memory protection, transactional admission, direct-disk integrity and recovery tests. Keep physical hardware, including the HP EliteDesk and its installed system, untouched until separately authorized.
