# Reflex milestone archive

[v26 The Neural Control Unit](https://github.com/ilbertt/reflex/releases/tag/native-modality-v26-evidence)
adds the matched A40 comparison and [replayable reactive scorecard](../experiments/native_modality_v26/results/reactive-a40.json).
Qwen alone passed 14/32, escalation 13/32, GS1 10/32, and restatement
9/32. The 24/32 gate was missed. See [the report](../experiments/native_modality_v26/REPORT.md)
for the distinction between simulated effects, verified guest execution,
and the exact earlier commits rebuilt or regraded on Boat.

[v26 same-GPU pilot](https://github.com/ilbertt/reflex/releases/tag/native-modality-v26-gpu-pilot-evidence)
preserves the A40 label-choice measurements, first GS1 loader failure and
partial retry. [Metrics and trace digests](../experiments/native_modality_v26/results/gpu-pilot.json).
It is a provider comparison, not a behavioral evaluation of the hybrid.

[v26 CPU engineering checkpoint](https://github.com/ilbertt/reflex/releases/tag/native-modality-v26-cpu-evidence)
preserves the neural control loop, two guest workers, GS1 CPU decisions,
boot media, failed and scripted demonstrations, and disconnected numerical
graphs. See the [scorecard and research limits](../experiments/native_modality_v26/REPORT.md).
This is not the final GS1–Qwen comparison or private product acceptance.

[v25 Reflex Personal](https://github.com/ilbertt/reflex/releases/tag/native-modality-v25-evidence) adds first-class computations, scoped scheduling and local personal workspaces. Use `native-modality-v25-evidence` with the [quick start](../experiments/native_modality_v25/QUICKSTART.md), [engineering and research results](../experiments/native_modality_v25/REPORT.md) and [independent receipt](https://github.com/ilbertt/reflex/releases/download/native-modality-v25-evidence/clean-checkout-verification.json). The five private objectives remain reserved.

[v24 Reflex Live](https://github.com/ilbertt/reflex/releases/tag/native-modality-v24-evidence) preserves the external numerical controller, standalone guest, application disks, interactive client, human-input recordings and evaluation receipts. Use `native-modality-v24-evidence` with the [launcher guide](../experiments/native_modality_v24/README.md), [results](../experiments/native_modality_v24/REPORT.md) and [independent receipt](https://github.com/ilbertt/reflex/releases/download/native-modality-v24-evidence/clean-checkout-verification.json).

[v23 transcription](https://github.com/ilbertt/reflex/releases/tag/native-modality-v23-evidence) preserves the paired laboratory, translation and migration controls, eight scalar guest trials and model exports. Use `native-modality-v23-evidence` with the [report](../experiments/native_modality_v23/REPORT.md), [replay guide](../experiments/native_modality_v23/README.md) and [independent receipt](https://github.com/ilbertt/reflex/releases/download/native-modality-v23-evidence/clean-checkout-verification.json).

[v22 numerical transfer](https://github.com/ilbertt/reflex/releases/tag/native-modality-v22-evidence) preserves the paired language and structural experiment, host adapters, causal diagnostics and eight direct guest recordings. Use `native-modality-v22-evidence` with the [report](../experiments/native_modality_v22/REPORT.md) and [replay guide](../experiments/native_modality_v22/README.md).

[v21 numerical programming](https://github.com/ilbertt/reflex/releases/tag/native-modality-v21-evidence) preserves the verified experience archive, independent 64-task panel, trained numerical heads and paired guest trials. Use `native-modality-v21-evidence` with the [report](../experiments/native_modality_v21/REPORT.md) and [replay guide](../experiments/native_modality_v21/README.md).

[v20 structural discovery](https://github.com/ilbertt/reflex/releases/tag/native-modality-v20-evidence) preserves the paired guest recordings, host search traces and failure corpus. Use `native-modality-v20-evidence` with the [replay guide](../experiments/native_modality_v20/README.md) and [report](../experiments/native_modality_v20/REPORT.md).

[v19 execution-grounded programming](https://github.com/ilbertt/reflex/releases/tag/native-modality-v19-evidence) preserves the numerical policies, correction experiments and editable guest. Use `native-modality-v19-evidence` with the [replay guide](../experiments/native_modality_v19/README.md). The [report](../experiments/native_modality_v19/REPORT.md) distinguishes research completion from the failed guest gate.

[v18 symbolic native programming](https://github.com/ilbertt/reflex/releases/tag/native-modality-v18.1-evidence) is the first milestone developed directly on main. The [first v18 replay](https://github.com/ilbertt/reflex/releases/tag/native-modality-v18-evidence) hit a flush polling limit. The v18.1 revision preserves that tag. Its [replay guide](../experiments/native_modality_v18/README.md) uses the immutable tag `native-modality-v18.1-evidence`.

Development continues on [main](https://github.com/ilbertt/reflex/tree/main). To reproduce a historical milestone, select its **tag** from the table. The commit links pin the exact former branch heads. The 23 retired names map to 22 distinct commits because two branches shared a tip.

```sh
git fetch origin --tags
git switch --detach native-modality-v17-evidence
# Follow the version's reproduction guide. Return to development with
git switch main
```

A fresh `git clone --branch TAG --single-branch` also accepts these tags. A tag checkout is detached. For old guides that still mention a retired branch, substitute the tag below. An archived GitHub release can identify an earlier build. Use the final tag for the final source and the associated release for its original data.

| Former branch | Final source tag | Commit | Evidence or source |
|---|---|---|---|
| `experiment/5` | [`jepa-rv32i`](https://github.com/ilbertt/reflex/tree/jepa-rv32i) | [`9f0657299457`](https://github.com/ilbertt/reflex/commit/9f0657299457e3d0985efee8c95eff6d125f6e53) | [Source and instructions](https://github.com/ilbertt/reflex/tree/jepa-rv32i) |
| `experiment/6b` | [`cross-representation-distillation`](https://github.com/ilbertt/reflex/tree/cross-representation-distillation) | [`a7579b63909b`](https://github.com/ilbertt/reflex/commit/a7579b63909b506fccbf7a150d15b801ff63c953) | [Source and instructions](https://github.com/ilbertt/reflex/tree/cross-representation-distillation) |
| `experiment/cross-representation-distillation` | [`cross-representation-distillation`](https://github.com/ilbertt/reflex/tree/cross-representation-distillation) | [`a7579b63909b`](https://github.com/ilbertt/reflex/commit/a7579b63909b506fccbf7a150d15b801ff63c953) | [Source and instructions](https://github.com/ilbertt/reflex/tree/cross-representation-distillation) |
| `experiment/native-computational-abi` | [`native-computational-abi`](https://github.com/ilbertt/reflex/tree/native-computational-abi) | [`8d0bf7c5026d`](https://github.com/ilbertt/reflex/commit/8d0bf7c5026db333646f8569d6b78576b5f0dd3c) | [research-artifacts-2026-12-02](https://github.com/ilbertt/reflex/releases/tag/research-artifacts-2026-12-02) |
| `experiment/neural-compute-machine` | [`neural-compute-machine`](https://github.com/ilbertt/reflex/tree/neural-compute-machine) | [`03a4f981102d`](https://github.com/ilbertt/reflex/commit/03a4f981102d51cabfb77d52bc8ba27c6f547bdd) | [Source and instructions](https://github.com/ilbertt/reflex/tree/neural-compute-machine/experiments) |
| `experiment/neural-dataflow-execution` | [`neural-dataflow-execution`](https://github.com/ilbertt/reflex/tree/neural-dataflow-execution) | [`d425aa729f48`](https://github.com/ilbertt/reflex/commit/d425aa729f48a6ef5f030c587a1fefc2c713c09a) | [research-artifacts-2026-12-02](https://github.com/ilbertt/reflex/releases/tag/research-artifacts-2026-12-02) |
| `experiment/native-modality-v1` | [`native-modality-v1`](https://github.com/ilbertt/reflex/tree/native-modality-v1) | [`8fa645422c9f`](https://github.com/ilbertt/reflex/commit/8fa645422c9f6fa118eb5dfaec3608f469b94325) | [research-artifacts-2026-12-02](https://github.com/ilbertt/reflex/releases/tag/research-artifacts-2026-12-02) |
| `experiment/native-modality-v2` | [`native-modality-v2`](https://github.com/ilbertt/reflex/tree/native-modality-v2) | [`abb8db29391b`](https://github.com/ilbertt/reflex/commit/abb8db29391b959b9caa0465a9acc4c4dec62202) | [research-artifacts-2026-12-02](https://github.com/ilbertt/reflex/releases/tag/research-artifacts-2026-12-02) |
| `experiment/native-modality-v3` | [`native-modality-v3`](https://github.com/ilbertt/reflex/tree/native-modality-v3) | [`2244da705baa`](https://github.com/ilbertt/reflex/commit/2244da705baab625114801a935275c3e521a1eea) | [native-modality-v3-evidence](https://github.com/ilbertt/reflex/releases/tag/native-modality-v3-evidence) |
| `experiment/native-modality-v4` | [`native-modality-v4`](https://github.com/ilbertt/reflex/tree/native-modality-v4) | [`6a88212c81f7`](https://github.com/ilbertt/reflex/commit/6a88212c81f7dc2661e35c9324b3625d172385d0) | [native-modality-v4-evidence](https://github.com/ilbertt/reflex/releases/tag/native-modality-v4-evidence) |
| `experiment/native-modality-v5` | [`native-modality-v5`](https://github.com/ilbertt/reflex/tree/native-modality-v5) | [`82f388817f63`](https://github.com/ilbertt/reflex/commit/82f388817f6350baf1a163bf506fb504f639f211) | [native-modality-v5-evidence](https://github.com/ilbertt/reflex/releases/tag/native-modality-v5-evidence) |
| `experiment/native-modality-v6` | [`native-modality-v6`](https://github.com/ilbertt/reflex/tree/native-modality-v6) | [`3adae3b67425`](https://github.com/ilbertt/reflex/commit/3adae3b67425dbca7e1a08e963c469d0ad2b610c) | [native-modality-v6-evidence](https://github.com/ilbertt/reflex/releases/tag/native-modality-v6-evidence) |
| `experiment/native-modality-v7` | [`native-modality-v7-evidence`](https://github.com/ilbertt/reflex/tree/native-modality-v7-evidence) | [`2e6dd283e3e3`](https://github.com/ilbertt/reflex/commit/2e6dd283e3e30a4f0b25af6d3765d88745e9d664) | [native-modality-v7-evidence](https://github.com/ilbertt/reflex/releases/tag/native-modality-v7-evidence) |
| `experiment/native-modality-v8` | [`native-modality-v8-evidence`](https://github.com/ilbertt/reflex/tree/native-modality-v8-evidence) | [`a14e14bf1900`](https://github.com/ilbertt/reflex/commit/a14e14bf190055f20f3772e494896e10435effa1) | [native-modality-v8-evidence](https://github.com/ilbertt/reflex/releases/tag/native-modality-v8-evidence) |
| `experiment/native-modality-v9` | [`native-modality-v9`](https://github.com/ilbertt/reflex/tree/native-modality-v9) | [`223c5fac0c66`](https://github.com/ilbertt/reflex/commit/223c5fac0c6693aa7ff7c798abb356055ad31d2e) | [native-modality-v9-evidence](https://github.com/ilbertt/reflex/releases/tag/native-modality-v9-evidence) |
| `experiment/native-modality-v10` | [`native-modality-v10`](https://github.com/ilbertt/reflex/tree/native-modality-v10) | [`becfd6c4a47c`](https://github.com/ilbertt/reflex/commit/becfd6c4a47cf25a58700e7a478788c50eae1ddd) | [native-modality-v10-evidence](https://github.com/ilbertt/reflex/releases/tag/native-modality-v10-evidence) |
| `experiment/native-modality-v11` | [`native-modality-v11-evidence`](https://github.com/ilbertt/reflex/tree/native-modality-v11-evidence) | [`1ccf6dd07e54`](https://github.com/ilbertt/reflex/commit/1ccf6dd07e54529066b4e25eb3a26f2be6da8bf7) | [native-modality-v11-evidence](https://github.com/ilbertt/reflex/releases/tag/native-modality-v11-evidence) |
| `experiment/native-modality-v12` | [`native-modality-v12-evidence`](https://github.com/ilbertt/reflex/tree/native-modality-v12-evidence) | [`4c9a854c1ef8`](https://github.com/ilbertt/reflex/commit/4c9a854c1ef8378e8f7cf62699a7a70b6ab42892) | [native-modality-v12-evidence](https://github.com/ilbertt/reflex/releases/tag/native-modality-v12-evidence) |
| `experiment/native-modality-v13` | [`native-modality-v13-verified`](https://github.com/ilbertt/reflex/tree/native-modality-v13-verified) | [`e479f49d6c39`](https://github.com/ilbertt/reflex/commit/e479f49d6c3911ddb294fd1a3cd1730ba06c4eac) | [native-modality-v13-verified](https://github.com/ilbertt/reflex/releases/tag/native-modality-v13-verified) |
| `experiment/native-modality-v14` | [`native-modality-v14-evidence`](https://github.com/ilbertt/reflex/tree/native-modality-v14-evidence) | [`517fef13ce84`](https://github.com/ilbertt/reflex/commit/517fef13ce847436dfa778954f92c629f758d0ce) | [native-modality-v14-evidence](https://github.com/ilbertt/reflex/releases/tag/native-modality-v14-evidence) |
| `experiment/native-modality-v15` | [`native-modality-v15-evidence`](https://github.com/ilbertt/reflex/tree/native-modality-v15-evidence) | [`151b2b2b7b52`](https://github.com/ilbertt/reflex/commit/151b2b2b7b52e9d74cdfd5c22bdffdd393ea7f84) | [native-modality-v15-evidence](https://github.com/ilbertt/reflex/releases/tag/native-modality-v15-evidence) |
| `experiment/native-modality-v16` | [`native-modality-v16-evidence`](https://github.com/ilbertt/reflex/tree/native-modality-v16-evidence) | [`85a45cd0abf5`](https://github.com/ilbertt/reflex/commit/85a45cd0abf5bac115a402196993a7d9b1dc0bec) | [native-modality-v16-evidence](https://github.com/ilbertt/reflex/releases/tag/native-modality-v16-evidence) |
| `experiment/native-modality-v17` | [`native-modality-v17-evidence`](https://github.com/ilbertt/reflex/tree/native-modality-v17-evidence) | [`b4d54574ddd8`](https://github.com/ilbertt/reflex/commit/b4d54574ddd8cfafe187d46dc59131530ade8029) | [native-modality-v17-evidence](https://github.com/ilbertt/reflex/releases/tag/native-modality-v17-evidence) |

## Reading the history

* The early numeric names were aliases. `experiment/5` pointed at the original main tip. Both `experiment/6b` and the cross-representation branch pointed at the same distillation work. The separate [dataflow experiment](../experiments/neural_dataflow_execution/README.md) is the research report labeled 6B.
* The [neural compute machine archive](https://github.com/ilbertt/reflex/tree/neural-compute-machine) preserves a side commit outside main's ancestry. It includes the [three weight-space studies](https://github.com/ilbertt/reflex/tree/neural-compute-machine/experiments/weight_space), [JEV inference](https://github.com/ilbertt/reflex/blob/neural-compute-machine/reflex/jev_inference.py) and the original dependencies. Use this tag for that complete checkout.
* The v3, v4, v5, v6, v9 and v10 final tips include changes after their evidence tags. Both identities remain available. V13 has both an [initial evidence release](https://github.com/ilbertt/reflex/releases/tag/native-modality-v13-evidence) and the verified release listed above. The earlier [CHIP-8 tag](https://github.com/ilbertt/reflex/tree/chip-8) is also unchanged.
* The [original JEPA guide](jepa-rv32i.md), [history-repair mapping](../research-archive/README.md) and [artifact manifest](../research-archive/manifest.json) retain the earlier workflows. The repair-era branch URLs in historical records describe the repository at the time.
* The [v17 verification receipt](https://github.com/ilbertt/reflex/releases/download/native-modality-v17-evidence/clean-checkout-verification.json) records an I/O failure during rollback, recovery of the last committed generation and a successful repeat. Its comparison uses archived GPU outputs. It does not claim a new training run.

[Machine-readable branch, tag and commit map](milestones.tsv)
