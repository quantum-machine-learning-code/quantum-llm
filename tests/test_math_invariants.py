"""Fast deterministic mathematical, statistical, and hygiene invariant tests for quantum-llm."""
from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pennylane as qml
import torch

from qml_lab.born_machine import QuantumMPSBornMachine
from qml_lab.quantum_attention import QuantumQuixerAttention
from qml_lab.quantum_ssm import ClassicalOrthogonalSSM, QuantumUnitarySSM, orthonormal_povm_kraus
from qml_lab.recurrent import QuantumRecurrentLM
from qml_lab.stats import (
    exact_sign_flip_test,
    holm_bonferroni,
    holm_reject,
    mean_std,
    paired_ci,
    paired_test_pt,
    summary_stats,
)
from qml_lab.utils import count_parameters, set_seed


def _kron4(a: np.ndarray, b: np.ndarray, c: np.ndarray, d: np.ndarray) -> np.ndarray:
    return np.kron(np.kron(np.kron(a, b), c), d)


def _cnot_4q(ctrl: int, targ: int) -> np.ndarray:
    mat = np.zeros((16, 16), dtype=np.complex128)
    for idx in range(16):
        bits = [(idx >> (3 - q)) & 1 for q in range(4)]
        out = bits.copy()
        if bits[ctrl] == 1:
            out[targ] ^= 1
        j = sum(bit << (3 - q) for q, bit in enumerate(out))
        mat[j, idx] = 1.0
    return mat


def test_cnot_ring_pauli_pullback_weight4() -> None:
    """Verify 16x16 matrix & PennyLane pullback U_ring^dag (Y0 Y2) U_ring == +1 * Y0 X1 X2 Y3."""
    eye2 = np.eye(2, dtype=np.complex128)
    pauli_x = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=np.complex128)
    pauli_y = np.array([[0.0, -1.0j], [1.0j, 0.0]], dtype=np.complex128)

    u_ring = _cnot_4q(3, 0) @ _cnot_4q(2, 3) @ _cnot_4q(1, 2) @ _cnot_4q(0, 1)
    y0_y2 = _kron4(pauli_y, eye2, pauli_y, eye2)
    pullback = u_ring.conj().T @ y0_y2 @ u_ring
    expected = _kron4(pauli_y, pauli_x, pauli_x, pauli_y)
    assert np.allclose(pullback, expected, atol=1e-12), "4-CNOT ring pullback of Y0 Y2 must equal +1 * Y0 X1 X2 Y3"
    assert np.allclose(pullback, pullback.conj().T, atol=1e-12), "Pullback observable must remain Hermitian"

    # Cross-check against PennyLane StronglyEntanglingLayers(weights=0)
    dev = qml.device("default.qubit", wires=4)

    @qml.qnode(dev)
    def pl_sel_zero(psi: np.ndarray):
        qml.StatePrep(psi, wires=range(4))
        qml.StronglyEntanglingLayers(np.zeros((1, 4, 3)), wires=range(4))
        return qml.expval(qml.PauliY(0) @ qml.PauliY(2))

    @qml.qnode(dev)
    def pl_weight4(psi: np.ndarray):
        qml.StatePrep(psi, wires=range(4))
        return qml.expval(qml.PauliY(0) @ qml.PauliX(1) @ qml.PauliX(2) @ qml.PauliY(3))

    rng = np.random.default_rng(42)
    psi = rng.normal(size=16) + 1j * rng.normal(size=16)
    psi /= np.linalg.norm(psi)
    assert abs(float(pl_sel_zero(psi)) - float(pl_weight4(psi))) < 1e-12

    # Confirm strictly nonzero 4th-order sin(h0)*sin(h1)*sin(h2)*sin(h3) Fourier coefficient
    @qml.qnode(dev)
    def pl_full(h: np.ndarray, w: np.ndarray):
        qml.AngleEmbedding(h, wires=range(4), rotation="Y")
        qml.StronglyEntanglingLayers(w, wires=range(4))
        return qml.expval(qml.PauliY(0) @ qml.PauliY(2))

    w_test = rng.uniform(-1.0, 1.0, size=(1, 4, 3))
    coeff_4 = 0.0
    for mask in range(16):
        signs = [1.0 if ((mask >> q) & 1) else -1.0 for q in range(4)]
        h_vec = np.array([s * np.pi / 2.0 for s in signs])
        coeff_4 += float(np.prod(signs)) * float(pl_full(h_vec, w_test))
    coeff_4 /= 16.0
    assert abs(coeff_4) > 1e-3, f"Expected nonzero weight-4 Fourier term, got {coeff_4}"


def test_mps_complex_conjugate_counterexample() -> None:
    """Verify MPS complex conditional uses v^T A R A^dag v* (4.0), NOT v^dag A R A^dag v (0.0)."""
    v = np.array([1.0, 1.0j], dtype=np.complex128)
    r_mat = np.array([[1.0, 1.0j], [-1.0j, 1.0]], dtype=np.complex128)
    # R is Hermitian PSD (eigenvalues 0 and 2)
    assert np.allclose(r_mat, r_mat.conj().T)
    assert np.min(np.linalg.eigvalsh(r_mat)) >= -1e-12

    correct_val = float((v @ r_mat @ v.conj()).real)
    wrong_val = float((v.conj() @ r_mat @ v).real)
    assert abs(correct_val - 4.0) < 1e-12
    assert abs(wrong_val - 0.0) < 1e-12

    # Verify QuantumMPSBornMachine(complex_amplitudes=True) matches exact v^T A^(s) R_1 (A^(s))^dag v*
    mps = QuantumMPSBornMachine(vocab_size=2, bond_dim=2, complex_amplitudes=True)
    with torch.no_grad():
        mps.left_real.copy_(torch.tensor([1.0, 0.0]))
        mps.left_imag.copy_(torch.tensor([0.0, 1.0]))
        # right = [1, -i] => R_1 = right outer right* = [[1, i], [-i, 1]] (before trace norm /2)
        mps.right_real.copy_(torch.tensor([1.0, 0.0]))
        mps.right_imag.copy_(torch.tensor([0.0, -1.0]))
        # Symbol 0: A^(0) = I_2 (v^T A R A^dag v* = 4/2 = 2); Symbol 1: A^(1) = diag(1, -1) (=> 0)
        mps.A_real.zero_()
        mps.A_imag.zero_()
        mps.A_real[0] = torch.eye(2)
        mps.A_real[1] = torch.diag(torch.tensor([1.0, -1.0]))

        logp = mps.autoregressive_log_probs(torch.tensor([[0], [1]], dtype=torch.long))
        probs = torch.exp(logp[0, 0])
    # Under correct formula: P(0) = 1.0, P(1) = 0.0; under wrong formula v^dag R v they would be inverted!
    assert float(probs[0]) > 0.999999, f"Expected P(0)~1 under v^T A R A^dag v*, got {probs.tolist()}"
    assert float(probs[1]) < 1e-6


def test_povm_completeness_qr_machine_precision() -> None:
    """Verify QR POVM whitening enforces sum M_c = I (<1e-6) even under tiny weights & degeneracy."""
    set_seed(0)
    qssm = QuantumUnitarySSM(vocab_size=3, n_classes=6, n_qubits=3, povm_rank=2)
    quixer = QuantumQuixerAttention(vocab_size=10, n_classes=4, n_qubits=3, povm_rank=2)
    ossm = ClassicalOrthogonalSSM(vocab_size=3, n_classes=6, state_dim=9, readout_rank=2)

    # Stress-test under aggressive weight shrinkage (1e-5 scale where eps*I whitening fails badly)
    with torch.no_grad():
        qssm.povm_real.mul_(1e-5)
        qssm.povm_imag.mul_(1e-5)
        quixer.povm_real.mul_(1e-5)
        quixer.povm_imag.mul_(1e-5)
        ossm.readout_raw.mul_(1e-5)

        e_ssm = qssm.povm_kraus()
        m_ssm = torch.einsum("cri,crj->ij", e_ssm.conj(), e_ssm)
        err_ssm = float((m_ssm - torch.eye(8, dtype=m_ssm.dtype)).abs().max().item())
        assert err_ssm < 1e-6, f"QuantumUnitarySSM POVM completeness err={err_ssm}"

        m_qxr = quixer.povm_effects().sum(dim=0)
        err_qxr = float((m_qxr - torch.eye(8, dtype=m_qxr.dtype)).abs().max().item())
        assert err_qxr < 1e-6, f"QuantumQuixerAttention POVM completeness err={err_qxr}"

        e_orth = ossm.readout_ops()
        m_orth = torch.einsum("cri,crj->ij", e_orth, e_orth)
        err_orth = float((m_orth - torch.eye(9, dtype=m_orth.dtype)).abs().max().item())
        assert err_orth < 1e-6, f"ClassicalOrthogonalSSM readout completeness err={err_orth}"

    # Verify finite gradients at degenerate identity singular values (where SVD/eigh backward produces NaN)
    raw_deg = torch.eye(8, dtype=torch.complex128).reshape(4, 2, 8).detach().requires_grad_(True)
    e_deg = orthonormal_povm_kraus(raw_deg)
    psi0 = torch.zeros(8, dtype=torch.complex128)
    psi0[0] = 1.0
    p0 = (e_deg[0] @ psi0).abs().pow(2).sum()
    p0.backward()
    assert raw_deg.grad is not None and bool(torch.isfinite(raw_deg.grad).all())


def test_exact_sign_flip_floor_n5_never_zero() -> None:
    """Verify exact sign-flip permutation floor at n=5 (0.0625 two-sided / 0.03125 one-sided), never 0.0."""
    a = [1.0, 1.0, 1.0, 1.0, 1.0]
    b = [0.25, 0.25, 0.25, 0.25, 0.25]

    perm = exact_sign_flip_test([x - y for x, y in zip(a, b)])
    assert abs(float(perm["p_perm_two_sided"]) - 0.0625) < 1e-12
    assert abs(float(perm["p_perm_one_sided"]) - 0.03125) < 1e-12
    assert abs(float(perm["p_perm_floor_two_sided"]) - 0.0625) < 1e-12
    assert abs(float(perm["p_perm_floor_one_sided"]) - 0.03125) < 1e-12

    res = paired_ci(a, b)
    assert res["degenerate_zero_variance"] is True
    assert res["p_value_method"] == "exact_sign_flip_permutation"
    assert res["p_t"] is None
    assert abs(res["p_value"] - 0.0625) < 1e-12
    assert res["p_value"] > 0.0, "p_value must never be hardcoded to 0.0"

    tests = {
        "deg": res,
        "tie": paired_ci(a, a),
    }
    out = holm_bonferroni(tests, ["deg", "tie"])
    assert out is tests
    assert tests["deg"]["p_holm"] >= 0.0625
    assert tests["deg"]["p_holm"] > 0.0
    assert tests["tie"]["p_value"] == 1.0

    # Verify cross-repo aligned paired_test_pt, summary_stats, mean_std, and holm_reject APIs
    pt = paired_test_pt(a, b)
    assert pt["n"] == 5 and pt["mean_pt"] == 75.0
    assert pt["degenerate_zero_variance"] is True
    assert abs(pt["p_value"] - 0.0625) < 1e-6
    st = summary_stats(a, digits=4)
    assert st["mean"] == 1.0 and st["n"] == 5 and "min" in st
    ms = mean_std(a)
    assert ms["mean"] == 1.0 and ms["std"] == 0.0
    assert holm_reject({"a": 0.01, "b": 0.2}) == {"a": True, "b": False}


def test_s3_l1_no_dead_embedding_params() -> None:
    """Verify QuantumRecurrentLM accepts separate vocab_size=3 and n_classes=6 with zero dead rows."""
    m_clean = QuantumRecurrentLM(
        vocab_size=3, n_classes=6, n_qubits=4, n_layers=1, embed_dim=8, hidden=16,
        state_feedback="rz", readout_basis="y", init_std=1.0,
    )
    m_legacy = QuantumRecurrentLM(
        vocab_size=6, n_qubits=4, n_layers=1, embed_dim=8, hidden=16,
        state_feedback="rz", readout_basis="y", init_std=1.0,
    )
    assert m_clean.embed.num_embeddings == 3
    assert count_parameters(m_legacy) - count_parameters(m_clean) == 24
    x = torch.randint(0, 3, (2, 6))
    logits = m_clean(x)
    assert tuple(logits.shape) == (2, 6, 6)


def test_zero_host_paths_in_tracked_files() -> None:
    """Guard against machine-local paths or WSL kernel strings leaking into tracked repository files."""
    proc = subprocess.run(
        ["git", "ls-files"], cwd=str(ROOT), capture_output=True, text=True, check=True
    )
    # Build tokens dynamically so this guard file does not self-match literal host-path patterns.
    forbidden = re.compile(
        "|".join(
            [
                "/" + "home/",
                "/" + "Users/",
                r"C:\\" + "Users" + r"\\",
                "C:/" + "Users/",
                "/" + "mnt/c/",
                "//" + r"wsl\$",
                "WSL" + "2",
                "microsoft-" + "standard",
                "Work" + "Buddy",
                "ALLFile" + "Dir",
            ]
        )
    )
    text_exts = {".py", ".md", ".yml", ".yaml", ".toml", ".txt", ".json", ".sh", ".cfg"}
    hits: list[str] = []
    for rel in proc.stdout.splitlines():
        path = ROOT / rel
        if path.suffix.lower() not in text_exts or not path.is_file():
            continue
        content = path.read_text(encoding="utf-8", errors="ignore")
        for lineno, line in enumerate(content.splitlines(), start=1):
            if forbidden.search(line):
                hits.append(f"{rel}:{lineno}: {line.strip()[:120]}")
    assert not hits, "Host-specific path or kernel leak detected:\n" + "\n".join(hits)
