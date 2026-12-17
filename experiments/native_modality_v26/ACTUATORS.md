# Actuator inventory

Status distinguishes guest operations from host roles and simulation. The
live proof in `guest/cycle_check.py` uses **fixture scores**, not inference.

| Family | Implementation | Limits |
|---|---|---|
| Memory | Guest 26 allocate a scalar, 27 write, 28 copy, 29 release. Guest 11 defines one column. 24 appends one typed record; 25 replaces one by negative row handle. Read via 30. | 8 i32 cells, 1 table, 6 fields × 256 records, printable ASCII up to 16, signed i32 and ISO dates. No row deletion or arbitrary addresses. |
| Compute | Guest 31 runs a bounded R16 expression (7–20: arithmetic, comparison, logic, select, abs, negation). 12 opens or replaces a definition, 13 adds a node to that explicit target, 19 edits, 20 invokes, 23 rebinds, 39 names. Node 23 loads another function. | Four functions, 40 nodes including return, depth and checked overflow limits. Direct control uses host-selected *addresses* for free slots, model-selected operands and operators. Immediate values live for one turn unless written. |
| Execution | Guest 32 starts, 33 grants one quantum, 34 suspends, 35 resumes, 36 cancels, 37 observes. Two worker records 201/202. Failure preserves the last good value. | Real cooperative R16 execution on one emulated CPU, not two cores. Each job repeats a selected binary operation up to 4096 times. Worker status is volatile. Load, capacity and human availability at the event interface are host inputs. |
| Time | Guest 15: manual, append, periodic 1–86400 s. Host 86: wall time. Guest 38: register or clear one of four persistent objectives with wake bit mask. Host `Inbox` delivers matching events, bounded to 64. | A neural wake requires a host and inference; installed timers and append functions do not. Inference is not a periodic busy loop. |
| Storage | Begin 1, commit 2, abort 3, immediate undo 4, draft undo 21. Cold boot reads the newest valid generation. Cold snapshot through host disk copy only. | Last ticket witness, not arbitrary event sourcing. Dedicated marked disk, separate workspace. No live disk migration. |
| Presentation | 14 binds visibility, position and size, 18 threshold, 22 focus. Guest framebuffer and returned values. 85 display; 91 notify. | Notification is a host surface. No arbitrary drawing, network message or unbounded program. |
| Control | Reobserve after actions; 84 workspace, 87 record, 90 wait, 92 finish, 93 clarify, 94 answer, 95 handoff, 96 abstain. | Host dispositions are numerical selections. Only typed guest packets mutate guest storage. No language-based device control. |

Every mutating draft opcode is encoded as `opcode + 256 × sequence` followed
by the expected revision, transaction ID and typed arguments. Immediate
operations are separate and do not consume a sequence number. The new
format uses `0x52323601` under the v25 transport envelope. Handle ranges
in the controller: functions 10–99; workers 201–202; cells 301–308;
objectives 401–404; columns 1001–1006. A point or menu label is evidence,
not authority. Operand *roles* are provided, not an arithmetic expression.
