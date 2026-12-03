# Real CPU worker

The worker executes a fixed, compiled interpreter in a fresh unprivileged process for each job. The supervisor accepts bounded numerical instructions and immutable byte input. A successful child returns a binary result. The host CPU performs the byte operations; CPython coordinates the processes. The interpreter executable itself is compiled once from the tracked C file. This backend interprets its instruction stream and does not compile a newly emitted program to guest machine code.

## Numerical interface

Each supervisor grants opaque 62-bit random handles for the children it creates. An active or paused child occupies one slot. The permitted pool size is one to four. A handle is resolved only in the granting supervisor. The input is at most 1 MiB. The program comprises one to 16 instructions. All instructions transform a single byte buffer.

| Instruction | Operation |
|---|---|
| `(1, width, height, stride)` | Sample an unsigned row-major grayscale buffer at rows and columns 0, stride, 2×stride, etc. The input length must equal width × height. |
| `(2, mask)` | XOR each input byte with the supplied byte. |
| `(3, rounds)` | FNV-1a-64 checksum across successive full passes of the input, carrying its accumulator across round boundaries. Output one little-endian 64-bit value. |
| `(4, multiplier, addend)` | Map each byte to `(multiplier × byte + addend) mod 256`. |

`WorkerSupervisor.start(program, payload, Limits(...))` returns the handle. `poll` and `wait` return immutable samples. `pause` waits for the OS stop acknowledgement; `resume` continues that specific child. `cancel` reaps the owned child and discards any partial output. Completed or cancelled handles remain queryable until `forget`. `close` cancels and reaps each remaining child. The parent charges paused wall time and retains CPU usage across resumption. Stop/continue signals implement process-level suspension. They grant no mechanism to change hardware scheduling priority.

## Resource enforcement and observations

The host launches a fixed executable with a minimal environment, two preopened anonymous data descriptors and no inherited application descriptors. When its Linux supervisor runs as root, the launch drops the real and effective UID and GID to 65534 and clears supplementary groups before executing the worker. The worker refuses to compute at UID 0. Linux sets no-new-privileges and applies an architecture-checked system call filter before interpreting the program. The filter permits descriptor output, time/accounting, signal return and process exit. macOS applies Apple's computation-only sandbox profile to the worker before interpretation. These mechanisms, the compiler, the interpreter and the host OS form its trusted base. This study does not execute arbitrary received commands, binary code or user-specified host paths.

The worker uses fixed guest storage, caps aggregate memory passes at 256 MiB and restricts output size. The OS enforces CPU interval and wall timers plus CPU, file-size and core-dump limits. Linux additionally applies an address-space limit; RSS and virtual address space measure different resources. The supervisor also samples the child at approximately 2 ms intervals to enforce observed RSS and elapsed-time ceilings, including while paused. macOS supports this sampled RSS ceiling and the fixed buffer bound; a process-wide hard RSS ceiling was unavailable. Sampling cannot rule out a short transient peak. A completed result is published only on a successful exit, matching response metadata and final resource checks.

Live Linux CPU and RSS readings come from the owned process's `/proc/PID/stat`. Live Darwin readings use `proc_pidinfo(PROC_PIDTASKINFO)` with conversion of Mach ticks to nanoseconds. Elapsed time spans launch to observed completion and includes pause time, startup, data transfer and monitor observation delay. Final CPU and high-water RSS come from `wait4` on this specific child. Completed processes have zero current RSS. Peak RSS is normalized from KiB on Linux and bytes on Darwin. The child's successful binary receipt independently reports its own `getrusage(RUSAGE_SELF)` CPU/peak RSS before final output and exit, and its own elapsed computation interval. Linux visible CPU affinity and readable cgroup quota accompany the proof. Host logical CPU counts are descriptive; they are not measures of reservable CPU capacity. [Darwin task accounting](https://github.com/apple-oss-distributions/xnu/blob/main/osfmk/kern/bsd_kern.c) · [Linux proc stat fields](https://man7.org/linux/man-pages/man5/proc_pid_stat.5.html)

## Single-worker proof and failure cases

From the repository root run `python -m unittest -v experiments.native_modality_v6.test_worker` followed by `python -m experiments.native_modality_v6.worker_verify --out /tmp/worker-proof.json` in a monitored tmux session. Each proof starts by constructing a real thumbnail and a byte transform. It then verifies a 224 MiB checksum scan independently using modular exponentiation, pauses a live calculation, compares CPU/RSS and stopped state against the OS's ps, resumes to completion and compares the independent parent and child accounting channels. Every numeric value and byte digest is in the proof artifact.

The failure interventions include malformed image dimensions, exhausted computation fuel, oversized output, CPU overrun, paused wall-time expiry, a 1 MiB memory ceiling and cancellation. The final successful job verifies recovery after these failures. A context-free Kimi K3.1 Pro review recommended testing terminal retry, same-process CPU/RSS accounting, paused elapsed time, failure cleanup and independent measurement. The installed pi client ran in an empty directory with tools, MCP and project-context discovery disabled.
