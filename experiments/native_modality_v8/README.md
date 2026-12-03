# Reflex v8 — standalone neural terminal

The guest reads a human request from its UART, runs the trained encoder and numerical readout, installs a verified graph and executes its behavior at CPL3. A subsequent request can edit the installed object while a job is waiting. The guest can wake and reevaluate the object without another inference. The standard image contains the v7 compact constructor and graph editor. Additional images reproduce the quantity control, run the selected v8 model, or enable a pretrained TinyStories transformer with a native edit head.

## Boot the released machine

Download the [standalone baseline ELF](https://github.com/ilbertt/reflex/releases/download/native-modality-v8-evidence/reflex-v8.elf). Its SHA-256 is `993337eac4027e7e814eb3ba398275f13822f911ed2efc222a3efac5d4c499de`. The image already contains all parameters. The boot command needs only QEMU. The reference build used QEMU 11.1.1.

```bash
qemu-system-i386 -machine pc -accel tcg -cpu max -smp 1 -m 256M \
  -kernel reflex-v8.elf -nic none -nodefaults -display none \
  -monitor none -no-reboot -serial stdio
```

At `REFLEX8 READY`, type `/echo` once if using direct serial and enter these two lines:

```text
Run interactive jobs immediately and first. Batch remaining jobs for at least 20 ms when interactive work is idle. Override every delay at a maximum age of 5000 ms. Wake on arrivals, timers, completions, resource changes and worker failure.
Set the maximum wait to 173 ms.
```

The first line creates revision 1. The second runs the guest editor and normally emits `[8,1] [9,11,173] [10]`. If part of the original wait has elapsed, the revised object uses the job's current age. Once a job has finished, `/event` presents another arrival. Guest responses include the actual packets, fields, action, revision and inference count. `/inspect` reports protection and footprint measurements. `/new TEXT` explicitly requests complete replacement. An optional standard-library console provides local echo and a `/quit` command:

```bash
python3 -S -m experiments.native_modality_v8.console reflex-v8.elf
```

## Restore, record and reproduce

For full verification use Python 3.12, the v7 pinned research dependencies, Clang with i386 support, lld and QEMU. The reference Mac used Homebrew LLVM/lld 23.1.5. Set `CLANG`, `LD_LLD` and `QEMU` if they are outside PATH.

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r experiments/native_modality_v7/requirements.txt
export REFLEX_V8_PYTHON="$PWD/.venv/bin/python"
v=experiments/native_modality_v8
d=$v/.runs/evidence
bash "$v/reproduce.sh" restore
python3 -S -m experiments.native_modality_v8.demo --image "$d/images/baseline.elf" --out /tmp/reflex8-demo
python3 -S -m experiments.native_modality_v8.transformer.demo --image "$d/images/transformer.elf" --out /tmp/reflex8-transformer
bash "$v/reproduce.sh" all
```

`demo.py` starts one QEMU process, disables socket use in the controller, refuses model-library imports and transmits only ordinary human requests or terminal inspection/event commands. It writes the actual serial conversation as JSON and an asciicast v2 recording. Use `asciinema play /tmp/reflex8-demo/standalone.cast` to watch it. The standalone guest has no network interface or mounted filesystem. [Recorded session](https://github.com/ilbertt/reflex/releases/download/native-modality-v8-evidence/standalone.cast)

| Reproduction mode | Coverage |
|---|---|
| `restore` | Download and verify v7/v8 research inputs and the four ELF images, including offline copies of the new model source files. |
| `demo` | Fresh disconnected conversation, timer callbacks, fault and recovery tests on the released image. |
| `guest` | Rebuild four images, boot them, compare guest activations and numerical outputs, and execute independent language cases. |
| `learning` | Regenerate the intent comparison, diagnosis, crossover and host/native-C parity. |
| `transformer` | Verify causal model outputs and direct numerical edits, including a disconnected live change. |
| `performance` | Rerun seven paired measurements against v7 host inference on the current machine. |
| `refit` | Refit six compact adapters and the separate transformer head and compare their coefficients on the reference numerical stack. |
| `all` | Run both replay and refit, rebuild, boot, fresh timings and final metrics checks. |

Use `REFLEX_V8_STRICT_ELF=1` with the reference compiler for byte-for-byte image comparisons. Set `REFLEX_V8_TIMINGS` to an output directory to retain a fresh timing cohort. Each image boots on its own. Full research reproducibility uses checksummed artifacts outside ordinary Git. The 87-file archive is 53,631,366 bytes with SHA-256 `d25d3508738dde555ed4fa1676a14e4373e70d859eb2057ca185bdba88e13472`. [Evidence release](https://github.com/ilbertt/reflex/releases/tag/native-modality-v8-evidence) · [Per-file manifest](results/artifact-manifest.json) · [Measured results](REPORT.md) · [Architecture and physical-hardware roadmap](MACHINE.md)
