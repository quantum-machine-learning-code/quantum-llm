# Documentation & Decision Ledger — `quantum-llm`

Single entry point for all binding user-approved scientific anchors and active documentation in `quantum-llm`. Read this ledger before proposing architecture changes, modifying benchmark protocols, editing statistical helpers, or citing conclusions.

## User-Approved Anchors (`Authority: user-approved`)

Binding owner-approved scope and scientific invariants. Never override silently; surface tradeoffs and obtain explicit approval before altering any row.

| Domain | Binding Decision / Anchor | Scope | Date | Canonical Doc |
| --- | --- | --- | --- | --- |
| Scope & Voice | **Not** a conversational LLM; preserve falsification-first, anti-hype framing and reject unqualified "quantum advantage" claims. | Entire repo & reports | 2026-11-21 | [ARCHITECTURE_PROPOSAL.md](ARCHITECTURE_PROPOSAL.md) |
| Matched Controls | Assert spec equality (excl. `transform_type`), aligned initial output scales, and `device_validity.valid=true` before comparing quantum vs classical arms. | Regime II (`experiments/`) | 2026-11-21 | [reports/01_regime2_l0_vqc_confound_report.md](reports/01_regime2_l0_vqc_confound_report.md) |
| Statistical Rigor | Single-source `qml_lab/stats.py` (aligned with `quantum-mnist`); never emit `p = 0.0` at `se == 0`; report exact sign-flip floor (`0.0625` 2-sided / `0.03125` 1-sided at `n = 5`) and Holm-Bonferroni corrections. | All experiments & tests | 2026-11-21 | [reports/03_regime3_born_and_unitary_ssm_report.md](reports/03_regime3_born_and_unitary_ssm_report.md) |
| Observables & POVM | Canonical 30-Pauli / **3 QWC groups** readout (`z+x+y+zzall+xxall+yyall`); QR-whitened POVM completeness (`\|\|\sum M_c - I\|\|_\max < 10^{-6}`); `set_seed(seed)` immediately before model construction. | `qml_lab/` & contracts | 2026-11-21 | [reports/01_regime2_l0_vqc_confound_report.md](reports/01_regime2_l0_vqc_confound_report.md) |
| Honest Physics | State MPS Born conditionals as $v_{t-1}^\top A^{(s)} R_t (A^{(s)})^\dagger v_{t-1}^*$; qualify Perron-Frobenius separation at fixed $\chi \le 3$; document Quixer static `PREPARE` gating, lookup params, and FTQC/QRAM bounds. | Regime III reports | 2026-11-21 | [reports/04_quantum_attention_benchmark_report.md](reports/04_quantum_attention_benchmark_report.md) |
| Compute & Hygiene | Run CPU scripts with `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1` and `--workers <= 4`; `--quick` writes only to `results/`; zero host paths; never `git push` unless instructed. | Repo ops & CI | 2026-11-21 | [DEV_NOTES.md](DEV_NOTES.md) |

## Active Docs Routing Table

Every tracked Markdown document under `docs/` is indexed below with a concrete read trigger (mechanically enforced by `scripts/check_docs_architecture.py`).

| Document | Status | Authority | When to Read (Trigger) |
| --- | --- | --- | --- |
| [ARCHITECTURE_PROPOSAL.md](ARCHITECTURE_PROPOSAL.md) | `active` | `mixed (Part I user-approved; Part II ai-derived)` | Before altering L0/L1/L2 architecture boundaries, P1–P4 autoregressive eligibility criteria, or sequence-state propagation design. |
| [DEV_NOTES.md](DEV_NOTES.md) | `active` | `ai-derived` | Before creating a local CPU venv, troubleshooting PyTorch wheel installs, or running offline test and reproduction commands. |
| [REVIEW.md](REVIEW.md) | `active (archival audit log)` | `ai-derived` | **Archival chronological audit log (not standalone spec).** Consult only to trace historical v1–v4 confound diagnostics or retired baselines; rely on `reports/01..04` for canonical truth. |
| [reports/01_regime2_l0_vqc_confound_report.md](reports/01_regime2_l0_vqc_confound_report.md) | `active` | `user-approved` | Before citing or modifying Regime II L0 VQC confound results, Task 1 `matched_v4`, or the 12-param `ClassicalTrigBilinearLayer` baseline. |
| [reports/02_l1_bloch_channel_probe_report.md](reports/02_l1_bloch_channel_probe_report.md) | `active` | `user-approved` | Before editing `qml_lab/recurrent.py` readout/feedback axes (`RZ+Y` / `RY+Z`) or citing L1 Bloch-sphere dead-channel proofs. |
| [reports/03_regime3_born_and_unitary_ssm_report.md](reports/03_regime3_born_and_unitary_ssm_report.md) | `active` | `user-approved` | Before editing `qml_lab/born_machine.py`, `qml_lab/quantum_ssm.py`, QR POVM whitening, or citing Periodic-4 / Dyck-1 / $S_3$ / Delayed-Recall benchmarks. |
| [reports/04_quantum_attention_benchmark_report.md](reports/04_quantum_attention_benchmark_report.md) | `active` | `user-approved` | Before editing `qml_lab/quantum_attention.py`, SWAP-Test finite-shot scaling, LCU+QSVT Quixer `PREPARE` gating, or citing KV-recall bounds. |
