# Luca's five objectives

This gate is **pending**. The synthetic panel and videos do not count. Keep the five requests undisclosed until you start.

Start the model with `./reflex-live gpu start`. Wait for READY. In another terminal run `./reflex-live --personal-trial`. A fresh trial uses ~/.reflex-personal/trial.raw. To use an existing workspace add `--workspace NAME`. For a disposable copy export and import under a new name first. [Instructions](QUICKSTART.md)

Think of the goal in your own words. Do not prescribe a graph. Submit the original request before any corrections. Inspect the result, select objects, interrupt, correct or approve as appropriate. Record **Success**, **Partial** or **Failed** after the entire objective, including any follow-ups. Rate only once per objective. The shared remaining count persists across restarts. A useful test includes disconnecting intelligence, adding new data and restarting. The trial target is at least three successes, no unintended persistent loss and an explicit judgment from you that the machine is useful enough to keep trying.

Local request recording starts only if you choose **Allow local recording**. Enable it before the first request if a complete transcript is wanted. It records actions, decisions, state, timings, ratings and feedback in an owner-only trial-*.jsonl file. Recording consent resets on launch. Without opt-in, only the workspace, its backups and number of remaining objectives persist. Feedback entered without logging is not saved. Keep all files outside Git, releases and shared research. Model conditioning still leaves the Mac during live use, including recent requests, field names, expressions and displayed numbers. Avoid sensitive data. No raw microphone audio is sent to RunPod.

If a change goes wrong, cancel before confirmation or undo immediately. For more extensive recovery shut down and import an earlier backup to a new name. Stop the GPU separately with `./reflex-live gpu stop`.
