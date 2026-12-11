"""Simulador statevector NumPy puro de QFM_NC_2L para execução pública mesmo sem scikit-learn/scipy."""
from __future__ import annotations

import numpy as np


def _pure_numpy_qfm_noncommuting(
    angles: np.ndarray,
    n_qubits: int,
    entangle: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Reproduz exatamente `src/stage03.py::numpy_qfm_noncommuting` usando apenas NumPy."""
    x = np.atleast_2d(np.asarray(angles, dtype=np.float64))
    if x.shape[1] != n_qubits:
        raise ValueError(f"Esperado {n_qubits} ângulos, recebido {x.shape}.")
    batch = x.shape[0]
    psi = np.zeros((batch,) + (2,) * n_qubits, dtype=np.complex128)
    psi[(slice(None),) + (0,) * n_qubits] = 1.0 + 0.0j
    ones_shape = (batch,) + (1,) * (n_qubits - 1)

    def _ry(th: np.ndarray, wire: int) -> None:
        c = np.cos(0.5 * th).reshape(ones_shape)
        s = np.sin(0.5 * th).reshape(ones_shape)
        i0, i1 = [slice(None)] * (n_qubits + 1), [slice(None)] * (n_qubits + 1)
        i0[wire + 1], i1[wire + 1] = 0, 1
        p0, p1 = psi[tuple(i0)].copy(), psi[tuple(i1)].copy()
        psi[tuple(i0)] = c * p0 - s * p1
        psi[tuple(i1)] = s * p0 + c * p1

    def _rx(th: np.ndarray, wire: int) -> None:
        c = np.cos(0.5 * th).reshape(ones_shape)
        is_ = (-1j * np.sin(0.5 * th)).reshape(ones_shape)
        i0, i1 = [slice(None)] * (n_qubits + 1), [slice(None)] * (n_qubits + 1)
        i0[wire + 1], i1[wire + 1] = 0, 1
        p0, p1 = psi[tuple(i0)].copy(), psi[tuple(i1)].copy()
        psi[tuple(i0)] = c * p0 + is_ * p1
        psi[tuple(i1)] = is_ * p0 + c * p1

    def _rz(th: np.ndarray, wire: int) -> None:
        e0 = np.exp(-0.5j * th).reshape(ones_shape)
        e1 = np.exp(0.5j * th).reshape(ones_shape)
        i0, i1 = [slice(None)] * (n_qubits + 1), [slice(None)] * (n_qubits + 1)
        i0[wire + 1], i1[wire + 1] = 0, 1
        psi[tuple(i0)] *= e0
        psi[tuple(i1)] *= e1

    def _cnot(ctrl: int, targ: int) -> None:
        ic0, ic1 = [slice(None)] * (n_qubits + 1), [slice(None)] * (n_qubits + 1)
        ic0[ctrl + 1], ic0[targ + 1] = 1, 0
        ic1[ctrl + 1], ic1[targ + 1] = 1, 1
        tmp = psi[tuple(ic0)].copy()
        psi[tuple(ic0)] = psi[tuple(ic1)]
        psi[tuple(ic1)] = tmp

    bias = np.pi / 4.0
    for w in range(n_qubits):
        _ry(x[:, w] + bias, w)
    if entangle:
        for w in range(n_qubits):
            _cnot(w, (w + 1) % n_qubits)
    for w in range(n_qubits):
        _rz(x[:, (w + 1) % n_qubits], w)
    for w in range(n_qubits):
        _rx(x[:, w], w)
    if entangle:
        for w in range(n_qubits):
            _cnot((w + 1) % n_qubits, (w + 2) % n_qubits)

    probs = psi.real**2 + psi.imag**2
    all_axes = set(range(1, n_qubits + 1))
    expvals: list[np.ndarray] = []
    for w in range(n_qubits):
        marg = probs.sum(axis=tuple(sorted(all_axes - {w + 1})))
        expvals.append(marg[:, 0] - marg[:, 1])
    for w in range(n_qubits - 1):
        joint = probs.sum(axis=tuple(sorted(all_axes - {w + 1, w + 2})))
        expvals.append((joint[:, 0, 0] + joint[:, 1, 1]) - (joint[:, 0, 1] + joint[:, 1, 0]))

    return np.stack(expvals, axis=-1), psi.reshape(batch, 2**n_qubits)


def simulate_qfm_noncommuting(
    angles: np.ndarray,
    n_qubits: int,
    entangle: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Delega a `stage03.numpy_qfm_noncommuting` quando sklearn está presente ou executa em NumPy puro."""
    try:
        from stage03 import numpy_qfm_noncommuting

        return numpy_qfm_noncommuting(angles, n_qubits, entangle=entangle)
    except ImportError:
        return _pure_numpy_qfm_noncommuting(angles, n_qubits, entangle=entangle)
