# What crosses the boundary

Inspected [BIGAI Doppio](https://github.com/bigai-nlco/Doppio/tree/7cf7eaf52c90ff189e0350972435280342584a7c/doppio)
(MIT, Beijing Institute for General Artificial Intelligence, 2026). Design
comparison only; no upstream code or desktop access required.

* `providers/gateway.py` separates reason, decide and select, including a
  bounded optional quick edit that defers on uncertainty. `domain/decisions.py`
  checks the complete probability map, normalization, unique winner and
  threshold. Reflex should score legal primitive alternatives, not let a
  reasoning model supply a list containing only its preferred workflow.
* `services/session.py` separates control epochs from turns. `revoke` retires
  the current job, speech and approval; `check_current` tests ownership even
  after awaits. `services/jobs.py` keeps outstanding cleanup distinct from
  current ownership. `playback.py` checks output ownership per audio block.
  An interrupt therefore need not wait for inference to physically stop.
  For Reflex, separately invalidate the draft and reject stale service replies.
  Speech transcription is input, never admission of a preview.
* `services/observation.py` coalesces stable screen changes while avoiding busy
  periods. A worker completion is not a screen frame; preserve individually
  significant events. Use versions for relevant objects and no model call
  merely because time passed without an armed wake.
* `core/agent.py:plan_steps` checks evidence before dispatch, can inspect
  a changed target before posting, and treats uncertain insertion after
  dispatch differently from a refusal before dispatch. Reflex has stronger
  evidence available: compare the guest revision and transaction receipt.
  Do not repeat an ambiguous write. Limit retries to scoring or observation.

Application-specific shortcuts, synthetic mouse events and accessibility
selectors are not generic machine actuators. The empirical comparison is
within Reflex, not against Doppio's desktop tasks.
