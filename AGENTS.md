# AGENTS.md — quantum-llm

> **What this repo is**: Controlled CPU statevector / tensor-network benchmark separating **Regime II** (tiny VQC bottlenecks / SWAP-Test hybrids inside classical backbones) from **Regime III** (quantum-native MPS Born Machines, true L2 `QuantumUnitarySSM`, and coherent LCU+QSVT `QuantumQuixerAttention`). **Not** a conversational LLM; preserve the falsification-first, anti-hype scientific voice.

## Pointers (Follow On Demand)

- `docs/reports/01..04_*.md` — Formal IMRaD reports with mathematical propositions, assumptions, and QML reproducibility checklists.
- `qml_lab/stats.py` — Single source of truth for `paired_ci`, `exact_sign_flip_test`, `holm_bonferroni`, and `mean_std`.
- `qml_lab/quantum_ssm.py` — `orthonormal_povm_kraus()` (QR-whitened POVM completeness) and L2 `QuantumUnitarySSM`.
- `CONTRIBUTING.md` & `docs/DEV_NOTES.md` — Controlled-comparison rules, CPU threading caps, and offline environment notes.

## Hard Invariants

1. **No duplicated stats glue**: Every experiment script must import paired CI, exact sign-flip permutation, and Holm-Bonferroni helpers from `qml_lab/stats.py`. Never hardcode `p_value = 0.0` or `p_holm = 0.0` at `se == 0`; at `n = 5`, the exact two-sided sign-flip floor is `1/16 = 0.0625` (`1/32` one-sided).
2. **Mathematical rigor**: Explicitly separate **Definitions**, **Assumptions**, **Propositions**, and **Empirical Observations** in docs. Never claim 4q entangled VQC lies in a 2nd-order Fourier span (`U_ring^† (Y0 Y2) U_ring = +1 * Y0 X1 X2 Y3`, spanning up to `3^4 = 81` terms); write MPS Born conditionals as `v_{t-1}^T A^(s) R_t (A^(s))^† v_{t-1}^*`; qualify Perron-Frobenius separation explicitly for fixed `chi <= 3`.
3. **POVM completeness & initialization control**: All POVMs use `orthonormal_povm_kraus()` (`||sum M_c - I||_max < 1e-6` without post-hoc probability renormalization masks). Always call `set_seed(seed)` immediately before model construction; preserve `RichQuantumLM.__init__` module construction order.
4. **Canonical observables & worker caps**: Default readout is `"z+x+y+zzall+xxall+yyall"` (30-Pauli / **3 QWC groups** on 4q). Run CPU benchmarks with `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1` and `--workers <= 4` to avoid multi-process OOM.
5. **Repo hygiene**: Zero host-specific absolute paths (user home directories, Windows drive/UNC paths, or machine-local kernel strings) in tracked files. `--quick` runs write only to `results/` (or `--out` temp dirs), never `docs/`. Never `git push` unless explicitly instructed.

## Verification Commands

```bash
ruff check .
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python -m pytest -v
OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 .venv/bin/python tests/smoke_test.py
```
