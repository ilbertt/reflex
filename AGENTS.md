# Experiment compute

Use Boat for builds, training, tests and data processing. Use RunPod for model inference and live guest evaluation. Keep the local computer for editing, orchestration, Git and artifact transfer. Verify available allowances before provisioning and preserve verified artifacts before shutting down experiment machines.

# Running scripts in bash

When running scripts in the terminal, use `tmux` to allow the user to monitor the progress of the script. Attach to the tmux session after launching it to monitor the progress yourself:

```bash
tmux new-session -d -s <session-name> <script>
tmux capture-pane -t <session-name> -p
```

> Note: if `tmux` is not installed, fall back to normal bash and suggest the user to install it

# Publishing experiment milestones

Commit and push meaningful implementation milestones to the active experiment branch. Verify the GitHub branch tip after publishing and after the final clean-checkout replay. Preserve published history and request explicit authorization before any force push. Enable the versioned size hooks with `git config core.hooksPath .githooks` on new development checkouts. The repaired owner checkout already has an equivalent hook installed across branches.

Archive large generated rollouts, datasets, activation caches and downloaded model weights outside ordinary Git blobs. Keep compact reports, manifests, tests and reproducibility scripts tracked. Record artifact checksums and retrieval instructions alongside the experiment.
