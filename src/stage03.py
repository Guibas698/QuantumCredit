"""QuantumCredit — Módulo científico e experimental da Etapa 03.

Implementa os componentes consolidados do protocolo experimental:
1. Prova numérica e controle clássico trigonométrico exato do circuito de 1 camada (Tarefa 03.2):
     E[Z_i] = prod_{j=0}^{i} cos(theta_j),   E[Z_i Z_{i+1}] = cos(theta_{i+1}).
2. Arquitetura quântica não comutativa (`QFM_NC_2L`) sem fases `RZ` invisíveis + ablação sem
   emaranhamento (`QFM_NC_Prod`) e verificação formal de sensibilidade por componente (Tarefa 03.2).
3. Codificação angular adaptativa sem vazamento futuro (`E0` estática, `E1` histórica plena,
   `E2` histórica suavizada e limitada em região de confiança, `E3` transdutiva rotulada separadamente)
   e diagnósticos de saturação de `arctan` (Tarefa 03.1).
4. Pipelines `scikit-learn` estritamente livres de vazamento entre folds (imputação, codificação,
   padronização, PCA e codificação angular ajustados apenas dentro de cada fold de treino — Tarefa 03.4).
5. Métricas probabilísticas e inferência estatística pareada: `Average Precision`, `Brier Score`,
   `Brier Skill Score`, `Calibration Intercept`, `Calibration Slope`, correção analítica de *prior*
   de Bayes/Elkan, indicadores de mudança distribucional (`PSI`, `Wasserstein-1`, `KS`) e
   *bootstrap* pareado estratificado / por blocos temporais (Tarefa 03.6).
6. Benchmark computacional real de escala em `25.000` e `50.000` contratos de `TRAIN` no Google Colab,
   sem consultar métricas preditivas de `OOS`, `OOT` ou `OOU` (Tarefa 03.7).
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.decomposition import PCA

import stage02

STAGE03_SEED = 202603


def load_protocol_config(config_path: str | Path | None = None) -> dict[str, Any]:
    candidates = []
    if config_path:
        candidates.append(Path(config_path))
    candidates.extend([
        Path(__file__).resolve().parent.parent / "configs" / "stage03_experimental_protocol.json",
        Path.cwd() / "configs" / "stage03_experimental_protocol.json",
    ])
    for cand in candidates:
        if cand.exists():
            return json.loads(cand.read_text(encoding="utf-8"))
    return {"protocol_id": "quantumcredit-stage03-protocol-v1", "seeds": {"primary_seed": STAGE03_SEED}}


# =============================================================================
# 03.1 — Codificação Angular Estática vs. Adaptativa (Causal / Suavizada / Limitada)
# =============================================================================

class AdaptiveAngularEncoder(BaseEstimator, TransformerMixin):
    """Transformador PCA + Codificação Angular com suporte a adaptação histórica sem vazamento.

    Modos suportados:
      - 'static' (E0): usa exclusivamente média (0) e desvio-padrão do subespaço PCA de treino.
      - 'causal_full' (E1): usa média e desvio-padrão empíricos de um lote histórico de referência
        (passado via `update_reference_covariates`), sem consultar rótulos.
      - 'causal_damped' (E2 — principal): interpola suavemente média (aritmética limitada por
        `clip_mean_sigma`) e escala (geométrica limitada por `clip_std_ratio`) com fator `alpha` in [0, 1],
        preservando `(1 - alpha)` do nível financeiro absoluto e evitando saturação de `arctan`.
      - 'transductive_batch' (E3 — sensibilidade): estima estatísticas no próprio lote de entrada
        (deve ser explicitamente caracterizado como transdutivo, jamais como predição online individual).
    """

    def __init__(
        self,
        n_components: int = 6,
        mode: str = "static",
        alpha: float = 0.5,
        clip_mean_sigma: float = 1.5,
        clip_std_ratio: float = 1.5,
        arctan_scale: float = 1.0,
        random_state: int = STAGE03_SEED,
    ) -> None:
        self.n_components = n_components
        self.mode = mode
        self.alpha = alpha
        self.clip_mean_sigma = clip_mean_sigma
        self.clip_std_ratio = clip_std_ratio
        self.arctan_scale = arctan_scale
        self.random_state = random_state

    def fit(self, X: np.ndarray, y: Any = None) -> "AdaptiveAngularEncoder":
        arr = np.asarray(X, dtype=np.float64)
        self.pca_ = PCA(n_components=self.n_components, svd_solver="full", random_state=self.random_state)
        z0 = self.pca_.fit_transform(arr)
        self.mu0_ = np.mean(z0, axis=0)
        self.sigma0_ = np.maximum(np.std(z0, axis=0, ddof=0), 1e-8)
        self.ref_mu_ = self.mu0_.copy()
        self.ref_sigma_ = self.sigma0_.copy()
        self.explained_variance_ratio_sum_ = float(np.sum(self.pca_.explained_variance_ratio_))
        return self

    def update_reference_covariates(self, X_hist: np.ndarray) -> "AdaptiveAngularEncoder":
        """Atualiza estatísticas de referência usando APENAS covariáveis históricas anteriores ao período avaliado."""
        z_hist = self.pca_.transform(np.asarray(X_hist, dtype=np.float64))
        self.ref_mu_ = np.mean(z_hist, axis=0)
        self.ref_sigma_ = np.maximum(np.std(z_hist, axis=0, ddof=0), 1e-8)
        return self

    def _effective_moments(self, z_proj: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if self.mode == "static":
            return self.mu0_, self.sigma0_

        if self.mode == "transductive_batch":
            target_mu = np.mean(z_proj, axis=0)
            target_sigma = np.maximum(np.std(z_proj, axis=0, ddof=0), 1e-8)
            eff_alpha = self.alpha
        elif self.mode == "causal_full":
            target_mu = self.ref_mu_
            target_sigma = self.ref_sigma_
            eff_alpha = 1.0
        elif self.mode == "causal_damped":
            target_mu = self.ref_mu_
            target_sigma = self.ref_sigma_
            eff_alpha = float(np.clip(self.alpha, 0.0, 1.0))
        else:
            raise ValueError(f"Modo de codificação desconhecido: {self.mode!r}")

        if self.mode == "causal_full":
            return target_mu, target_sigma

        delta_norm = np.clip((target_mu - self.mu0_) / self.sigma0_, -self.clip_mean_sigma, self.clip_mean_sigma)
        mu_eff = self.mu0_ + eff_alpha * self.sigma0_ * delta_norm

        ratio = np.clip(target_sigma / self.sigma0_, 1.0 / self.clip_std_ratio, self.clip_std_ratio)
        sigma_eff = self.sigma0_ * np.exp(eff_alpha * np.log(ratio))
        return mu_eff, np.maximum(sigma_eff, 1e-8)

    def transform_standardized(self, X: np.ndarray) -> np.ndarray:
        z_proj = self.pca_.transform(np.asarray(X, dtype=np.float64))
        mu_eff, sigma_eff = self._effective_moments(z_proj)
        return (z_proj - mu_eff) / sigma_eff

    def transform(self, X: np.ndarray) -> np.ndarray:
        z_std = self.transform_standardized(X)
        return 2.0 * np.arctan(z_std / max(self.arctan_scale, 1e-8))

    def diagnose_saturation(self, X: np.ndarray) -> dict[str, float]:
        """Mede saturação angular de theta = 2*arctan(z/s) e sensibilidade média d(theta)/dz."""
        z_std = self.transform_standardized(X) / max(self.arctan_scale, 1e-8)
        theta = 2.0 * np.arctan(z_std)
        jacobian = (2.0 / max(self.arctan_scale, 1e-8)) / (1.0 + z_std**2)
        return {
            "frac_abs_theta_gt_2rad": round(float(np.mean(np.abs(theta) > 2.0)), 6),
            "frac_abs_z_gt_2sigma": round(float(np.mean(np.abs(z_std) > 2.0)), 6),
            "gradiente_angular_medio": round(float(np.mean(jacobian)), 6),
            "theta_abs_p95": round(float(np.quantile(np.abs(theta), 0.95)), 6),
        }


# =============================================================================
# 03.2 — Controles Matemáticos Exatos e Arquitetura Não Comutativa (`QFM_NC_2L`)
# =============================================================================

def exact_one_layer_classical_trig(angles: np.ndarray) -> np.ndarray:
    """Controle trigonométrico clássico EXATAMENTE equivalente ao circuito de 1 camada da Etapa 02:
      E[Z_i]       = prod_{j=0}^{i} cos(theta_j),   para i = 0 .. n-1
      E[Z_i Z_{i+1}] = cos(theta_{i+1}),            para i = 0 .. n-2
    """
    th = np.atleast_2d(np.asarray(angles, dtype=np.float64))
    ez = np.cumprod(np.cos(th), axis=1)
    ezz = np.cos(th[:, 1:])
    return np.hstack([ez, ezz])


def numpy_qfm_noncommuting(
    angles: np.ndarray,
    n_qubits: int,
    entangle: bool = True,
    use_bias: bool = True,
    use_rz: bool = True,
    use_rx: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Simulador analítico statevector em NumPy puro para `QFM_NC_2L` e `QFM_NC_Prod`.

    Estrutura por exemplo theta in R^n:
      1. RY(theta_i + pi/4) em cada fio i (quebra paridade par de cos(theta), preservando sinal financeiro)
      2. Anel CNOT: i -> (i+1) mod n  [omitido em `QFM_NC_Prod` quando entangle=False]
      3. Fase cruzada RZ(theta_{(i+1) mod n}) em cada fio i
      4. Rotação não comutativa RX(theta_i) em cada fio i (converte fases relativas Y/X em eixo Z observável!)
      5. Segundo anel CNOT deslocado: (i+1) mod n -> (i+2) mod n  [omitido quando entangle=False]
      6. Medição comutativa em base Z: [<Z_0>..<Z_{n-1}>, <Z_0 Z_1>..<Z_{n-2} Z_{n-1}>] (dim = 2n - 1).
    """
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

    bias = (np.pi / 4.0) if use_bias else 0.0
    for w in range(n_qubits):
        _ry(x[:, w] + bias, w)
    if entangle:
        for w in range(n_qubits):
            _cnot(w, (w + 1) % n_qubits)
    if use_rz:
        for w in range(n_qubits):
            _rz(x[:, (w + 1) % n_qubits], w)
    if use_rx:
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


def build_stage03_quantum_circuit(
    n_qubits: int = 6,
    architecture: str = "QFM_NC_2L",
    force_numpy: bool = False,
) -> dict[str, Any]:
    """Constrói circuito quântico da Etapa 03 em PennyLane (prioritário no Colab) ou NumPy analítico."""
    if architecture == "QFM_1L_Legacy":
        return stage02.build_quantum_feature_map(n_qubits=n_qubits, layers=1, force_numpy=force_numpy)

    entangle = architecture == "QFM_NC_2L"
    if architecture not in ("QFM_NC_2L", "QFM_NC_Prod"):
        raise ValueError(f"Arquitetura desconhecida: {architecture!r}")

    if not force_numpy:
        try:
            import pennylane as qml

            dev = qml.device("default.qubit", wires=n_qubits, shots=None)

            def _ansatz(x):
                for i in range(n_qubits):
                    qml.RY(x[..., i] + (np.pi / 4.0), wires=i)
                if entangle:
                    for i in range(n_qubits):
                        qml.CNOT(wires=[i, (i + 1) % n_qubits])
                for i in range(n_qubits):
                    qml.RZ(x[..., (i + 1) % n_qubits], wires=i)
                for i in range(n_qubits):
                    qml.RX(x[..., i], wires=i)
                if entangle:
                    for i in range(n_qubits):
                        qml.CNOT(wires=[(i + 1) % n_qubits, (i + 2) % n_qubits])

            @qml.qnode(dev, interface=None, diff_method=None)
            def qnode_expval(x):
                _ansatz(x)
                obs = [qml.expval(qml.PauliZ(i)) for i in range(n_qubits)] + [
                    qml.expval(qml.PauliZ(i) @ qml.PauliZ(i + 1)) for i in range(n_qubits - 1)
                ]
                return tuple(obs)

            @qml.qnode(dev, interface=None, diff_method=None)
            def qnode_state(x):
                _ansatz(x)
                return qml.state()

            def _transform(angles: np.ndarray, batch_size: int = 256) -> np.ndarray:
                arr = np.atleast_2d(np.asarray(angles, dtype=np.float64))
                blocks: list[np.ndarray] = []
                for s in range(0, len(arr), batch_size):
                    blk = arr[s : s + batch_size]
                    if len(blk) == 1:
                        raw = np.asarray(qnode_expval(blk[0]), dtype=np.float64).reshape(1, 2 * n_qubits - 1)
                    else:
                        raw = np.stack(qnode_expval(blk), axis=-1).astype(np.float64)
                    blocks.append(raw)
                return np.concatenate(blocks, axis=0)

            return {
                "architecture": architecture,
                "qubits": n_qubits,
                "entangled": entangle,
                "gate_count": (5 * n_qubits) if entangle else (3 * n_qubits),
                "observable_count": 2 * n_qubits - 1,
                "backend": f"PennyLane {qml.__version__} (default.qubit CPU statevector analítico)",
                "uses_pennylane": True,
                "transform": _transform,
                "state": lambda single: np.asarray(qnode_state(np.asarray(single, dtype=np.float64)), dtype=np.complex128),
                "draw": lambda sample: str(qml.draw(qnode_expval)(np.asarray(sample, dtype=np.float64))),
            }
        except ImportError:
            pass

    def _np_transform(angles: np.ndarray, batch_size: int = 256) -> np.ndarray:
        arr = np.atleast_2d(np.asarray(angles, dtype=np.float64))
        blocks = [numpy_qfm_noncommuting(arr[s : s + batch_size], n_qubits, entangle=entangle)[0] for s in range(0, len(arr), batch_size)]
        return np.concatenate(blocks, axis=0)

    return {
        "architecture": architecture,
        "qubits": n_qubits,
        "entangled": entangle,
        "gate_count": (5 * n_qubits) if entangle else (3 * n_qubits),
        "observable_count": 2 * n_qubits - 1,
        "backend": "NumPy analítico statevector (verificador matemático local)",
        "uses_pennylane": False,
        "transform": _np_transform,
        "state": lambda single: numpy_qfm_noncommuting(np.asarray(single, dtype=np.float64).reshape(1, n_qubits), n_qubits, entangle=entangle)[1][0],
        "draw": lambda _sample: f"{architecture} ({n_qubits}q): RY(θ+π/4) -> {'CNOT_ring -> ' if entangle else ''}RZ(θ_next) -> RX(θ){' -> CNOT_staggered' if entangle else ''} -> <Z>, <ZZ>",
    }


class QuantumFeatureMapTransformer(BaseEstimator, TransformerMixin):
    """Wrapper compatível com `sklearn.pipeline.Pipeline` para evitar vazamento em validação cruzada."""

    def __init__(
        self,
        n_qubits: int = 6,
        architecture: str = "QFM_NC_2L",
        batch_size: int = 256,
        force_numpy: bool = False,
    ) -> None:
        self.n_qubits = n_qubits
        self.architecture = architecture
        self.batch_size = batch_size
        self.force_numpy = force_numpy

    def fit(self, X: np.ndarray, y: Any = None) -> "QuantumFeatureMapTransformer":
        self.qmap_ = build_stage03_quantum_circuit(
            n_qubits=self.n_qubits,
            architecture=self.architecture,
            force_numpy=self.force_numpy,
        )
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        return self.qmap_["transform"](np.asarray(X, dtype=np.float64), batch_size=self.batch_size)


class ExactOneLayerTrigTransformer(BaseEstimator, TransformerMixin):
    """Controle trigonométrico clássico exato compatível com `sklearn.pipeline.Pipeline`."""

    def fit(self, X: np.ndarray, y: Any = None) -> "ExactOneLayerTrigTransformer":
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        return exact_one_layer_classical_trig(np.asarray(X, dtype=np.float64))


def verify_one_layer_classical_equivalence(angles: np.ndarray, n_qubits: int, force_numpy: bool = False) -> dict[str, Any]:
    q1 = stage02.build_quantum_feature_map(n_qubits=n_qubits, layers=1, force_numpy=force_numpy)
    q_out = q1["transform"](angles, batch_size=256)
    c_out = exact_one_layer_classical_trig(angles)
    max_diff = float(np.max(np.abs(q_out - c_out)))
    sign_blind_diff = float(np.max(np.abs(exact_one_layer_classical_trig(-angles) - c_out)))
    assert max_diff < 1e-11, f"Equivalência clássica 1L violada: max_diff={max_diff}"
    return {
        "qubits": n_qubits,
        "amostras_verificadas": int(len(angles)),
        "erro_absoluto_maximo_circuito_vs_formula": max_diff,
        "simetria_par_cega_a_sinal_max_diff": sign_blind_diff,
        "equivalencia_exata_confirmada": bool(max_diff < 1e-11),
        "backend_testado": q1["backend"],
    }


def verify_architecture_sensitivity(angles: np.ndarray, n_qubits: int, force_numpy: bool = False) -> dict[str, Any]:
    """Verifica que NENHUM componente de `QFM_NC_2L` (incluindo `RZ`) é invisível às medições."""
    q_nc = build_stage03_quantum_circuit(n_qubits=n_qubits, architecture="QFM_NC_2L", force_numpy=force_numpy)
    out_full = q_nc["transform"](angles, batch_size=256)
    np_full, states = numpy_qfm_noncommuting(angles[:min(64, len(angles))], n_qubits, entangle=True)
    backend_vs_numpy_err = float(np.max(np.abs(out_full[: len(np_full)] - np_full)))
    assert backend_vs_numpy_err < 1e-11, f"Divergência PennyLane vs NumPy em QFM_NC_2L: {backend_vs_numpy_err}"

    norms = np.linalg.norm(states, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-12)

    sub = angles[: min(256, len(angles))]
    base_sub, _ = numpy_qfm_noncommuting(sub, n_qubits, entangle=True)
    no_ent, _ = numpy_qfm_noncommuting(sub, n_qubits, entangle=False)
    no_bias, _ = numpy_qfm_noncommuting(sub, n_qubits, entangle=True, use_bias=False)
    no_rz, _ = numpy_qfm_noncommuting(sub, n_qubits, entangle=True, use_rz=False)
    no_rx, _ = numpy_qfm_noncommuting(sub, n_qubits, entangle=True, use_rx=False)
    flipped, _ = numpy_qfm_noncommuting(-sub, n_qubits, entangle=True)

    ablations = {
        "sensibilidade_sinal_theta_vs_menos_theta_l2": round(float(np.mean(np.linalg.norm(flipped - base_sub, axis=1))), 6),
        "impacto_emaranhamento_cnot_l2": round(float(np.mean(np.linalg.norm(no_ent - base_sub, axis=1))), 6),
        "impacto_bias_pi4_l2": round(float(np.mean(np.linalg.norm(no_bias - base_sub, axis=1))), 6),
        "impacto_fase_rz_l2": round(float(np.mean(np.linalg.norm(no_rz - base_sub, axis=1))), 6),
        "impacto_misturador_rx_l2": round(float(np.mean(np.linalg.norm(no_rx - base_sub, axis=1))), 6),
    }
    for comp_name, val in ablations.items():
        assert val > 0.05, f"Componente com sensibilidade insuficiente/invisível ({comp_name}={val})"

    centered = out_full - out_full.mean(axis=0, keepdims=True)
    rank = int(np.linalg.matrix_rank(centered, tol=1e-6))
    corr = np.corrcoef(out_full, rowvar=False)
    max_corr = float(np.nanmax(np.abs(corr - np.eye(len(corr)))))
    obs_var_mean = float(np.mean(np.var(out_full, axis=0)))

    return {
        "qubits": n_qubits,
        "dimensao_saida": int(out_full.shape[1]),
        "posto_centrado": rank,
        "correlacao_abs_max": round(max_corr, 6),
        "variancia_media_observaveis": round(obs_var_mean, 6),
        "erro_max_pennylane_vs_numpy": backend_vs_numpy_err,
        **ablations,
    }


# =============================================================================
# 03.4 — Construtor de Pipelines Fatoriais Sem Vazamento entre Folds
# =============================================================================

def build_leakfree_feature_pipeline(
    num_cols: list[str],
    cat_cols: list[str],
    representation: str = "hybrid_nc",
    encoding_mode: str = "static",
    n_qubits: int = 6,
    alpha: float = 0.5,
    force_numpy: bool = False,
    seed: int = STAGE03_SEED,
):
    """Constrói transformador completo de features ajustável DENTRO de cada fold de validação cruzada.

    `representation` in:
      - 'classical_only'       (M1 / M2)
      - 'pca_only'             (R2: PCA sem circuito)
      - 'quantum_only_nc'      (R3: QFM_NC_2L isolado)
      - 'hybrid_nc'            (M3 / M4: Clássico + QFM_NC_2L)
      - 'hybrid_nc_prod'       (R7: Clássico + QFM_NC_Prod sem emaranhamento)
      - 'hybrid_exact_1l_trig' (R6: Clássico + Controle Trigonométrico Exato de 1 camada)
      - 'hybrid_rbf_isodim'    (R4: Clássico + RBFSampler com mesma dimensão 2n - 1)
    """
    from sklearn.kernel_approximation import RBFSampler
    from sklearn.pipeline import FeatureUnion, Pipeline
    from sklearn.preprocessing import StandardScaler

    base_prep = stage02.build_preprocessor(num_cols, cat_cols, scale_numeric=True)
    enc = AdaptiveAngularEncoder(
        n_components=n_qubits,
        mode=encoding_mode,
        alpha=alpha,
        random_state=seed,
    )

    if representation == "classical_only":
        return base_prep

    if representation == "pca_only":
        return Pipeline([("prep", base_prep), ("pca", PCA(n_components=n_qubits, svd_solver="full", random_state=seed))])

    if representation == "quantum_only_nc":
        return Pipeline([
            ("prep", base_prep),
            ("ang", enc),
            ("qfm", QuantumFeatureMapTransformer(n_qubits=n_qubits, architecture="QFM_NC_2L", force_numpy=force_numpy)),
            ("qscale", StandardScaler()),
        ])

    if representation in ("hybrid_nc", "hybrid_nc_prod", "hybrid_exact_1l_trig", "hybrid_rbf_isodim"):
        if representation == "hybrid_nc":
            nonlin_branch = Pipeline([
                ("ang", enc),
                ("qfm", QuantumFeatureMapTransformer(n_qubits=n_qubits, architecture="QFM_NC_2L", force_numpy=force_numpy)),
                ("s", StandardScaler()),
            ])
        elif representation == "hybrid_nc_prod":
            nonlin_branch = Pipeline([
                ("ang", enc),
                ("qfm", QuantumFeatureMapTransformer(n_qubits=n_qubits, architecture="QFM_NC_Prod", force_numpy=force_numpy)),
                ("s", StandardScaler()),
            ])
        elif representation == "hybrid_exact_1l_trig":
            nonlin_branch = Pipeline([
                ("ang", enc),
                ("trig1l", ExactOneLayerTrigTransformer()),
                ("s", StandardScaler()),
            ])
        else:
            nonlin_branch = Pipeline([
                ("ang", enc),
                ("rbf", RBFSampler(gamma=0.5, n_components=2 * n_qubits - 1, random_state=seed)),
                ("s", StandardScaler()),
            ])

        return Pipeline([
            ("prep", base_prep),
            ("union", FeatureUnion([
                ("classical_linear", "passthrough"),
                ("nonlinear_branch", nonlin_branch),
            ])),
        ])

    raise ValueError(f"Representação desconhecida: {representation!r}")


# =============================================================================
# 03.6 — Métricas Probabilísticas, Correção de Prior e Inferência Pareada
# =============================================================================

def adjust_probabilities_for_prior(probs: np.ndarray, pi_sample: float, pi_target: float) -> np.ndarray:
    """Correção analítica de Bayes/Elkan para reamostragem com prevalência artificial `pi_sample`."""
    p = np.clip(np.asarray(probs, dtype=np.float64), 1e-12, 1.0 - 1e-12)
    if not (0.0 < pi_sample < 1.0 and 0.0 < pi_target < 1.0):
        raise ValueError("Prevalências pi_sample e pi_target devem estar estritamente em (0, 1).")
    num = pi_target * (1.0 - pi_sample) * p
    den = num + (1.0 - pi_target) * pi_sample * (1.0 - p)
    return np.clip(num / np.maximum(den, 1e-15), 1e-12, 1.0 - 1e-12)


def compute_calibration_intercept_slope(y_true: np.ndarray, probs: np.ndarray) -> dict[str, float]:
    """Calcula Calibration-in-the-Large (Intercept com slope=1) e Calibration Slope logístico (Van Calster et al.)."""
    from scipy.optimize import minimize
    from sklearn.linear_model import LogisticRegression

    y = np.asarray(y_true, dtype=np.float64)
    p = np.clip(np.asarray(probs, dtype=np.float64), 1e-9, 1.0 - 1e-9)
    logits = np.log(p / (1.0 - p))

    # 1) Calibration-in-the-large: minimiza NLL de sigmoid(alpha + 1.0 * logit(p))
    def _nll_intercept(a_arr: np.ndarray) -> float:
        z = a_arr[0] + logits
        return float(np.mean(np.logaddexp(0.0, z) - y * z))

    opt_a = minimize(_nll_intercept, x0=np.array([0.0]), method="BFGS")
    cal_in_large = float(opt_a.x[0])

    # 2) Recalibração logística irrestrita: logit(P(Y=1)) = beta_0 + beta_1 * logit(p)
    lr = LogisticRegression(C=1e6, solver="lbfgs", max_iter=500)
    lr.fit(logits.reshape(-1, 1), y.astype(int))
    return {
        "calibration_in_the_large_intercept": round(cal_in_large, 6),
        "calibration_logistic_intercept": round(float(lr.intercept_[0]), 6),
        "calibration_slope": round(float(lr.coef_[0, 0]), 6),
    }


def compute_brier_skill_score(y_true: np.ndarray, probs: np.ndarray, ref_prior: float | None = None) -> dict[str, float]:
    from sklearn.metrics import brier_score_loss

    y = np.asarray(y_true, dtype=np.float64)
    p = np.asarray(probs, dtype=np.float64)
    brier_model = float(brier_score_loss(y, p))
    p_clim = float(np.mean(y))
    brier_clim = float(np.mean((y - p_clim) ** 2))
    bss_clim = 1.0 - (brier_model / max(brier_clim, 1e-15))

    out = {
        "brier_score": round(brier_model, 6),
        "brier_skill_score_vs_cohort_climatology": round(bss_clim, 6),
    }
    if ref_prior is not None:
        brier_hist = float(np.mean((y - ref_prior) ** 2))
        out["brier_skill_score_vs_historical_prior"] = round(1.0 - (brier_model / max(brier_hist, 1e-15)), 6)
    return out


def compute_distribution_shift_indicators(x_ref: np.ndarray, x_target: np.ndarray, n_bins: int = 10) -> dict[str, float]:
    """Calcula PSI (Population Stability Index), distância de Wasserstein-1 e estatística KS média."""
    from scipy.stats import ks_2samp, wasserstein_distance

    ref = np.atleast_2d(np.asarray(x_ref, dtype=np.float64))
    tgt = np.atleast_2d(np.asarray(x_target, dtype=np.float64))
    psis: list[float] = []
    wass: list[float] = []
    ks_vals: list[float] = []

    for col in range(ref.shape[1]):
        r_col = ref[:, col][np.isfinite(ref[:, col])]
        t_col = tgt[:, col][np.isfinite(tgt[:, col])]
        if len(r_col) == 0 or len(t_col) == 0:
            continue
        quantiles = np.unique(np.quantile(r_col, np.linspace(0.0, 1.0, n_bins + 1)))
        if len(quantiles) >= 3:
            edges = quantiles.copy()
            edges[0], edges[-1] = -np.inf, np.inf
            r_cnt, _ = np.histogram(r_col, bins=edges)
            t_cnt, _ = np.histogram(t_col, bins=edges)
            r_pct = np.maximum(r_cnt / len(r_col), 1e-4)
            t_pct = np.maximum(t_cnt / len(t_col), 1e-4)
            psis.append(float(np.sum((t_pct - r_pct) * np.log(t_pct / r_pct))))
        wass.append(float(wasserstein_distance(r_col, t_col)))
        ks_vals.append(float(ks_2samp(r_col, t_col).statistic))

    return {
        "psi_mean": round(float(np.mean(psis)) if psis else 0.0, 6),
        "psi_max": round(float(np.max(psis)) if psis else 0.0, 6),
        "wasserstein_mean": round(float(np.mean(wass)) if wass else 0.0, 6),
        "ks_mean": round(float(np.mean(ks_vals)) if ks_vals else 0.0, 6),
    }


def paired_bootstrap_comparison(
    y_true: np.ndarray,
    probs_a: np.ndarray,
    probs_b: np.ndarray,
    strata: np.ndarray | None = None,
    n_boot: int = 1000,
    seed: int = 202699,
) -> dict[str, Any]:
    """Bootstrap pareado (estratificado por classe/bloco temporal quando informado) para Delta AP e Delta Brier (B - A)."""
    from sklearn.metrics import average_precision_score, brier_score_loss

    y = np.asarray(y_true, dtype=int)
    pa = np.asarray(probs_a, dtype=np.float64)
    pb = np.asarray(probs_b, dtype=np.float64)
    rng = np.random.default_rng(seed)

    group_keys = y if strata is None else np.array([f"{s}_{yi}" for s, yi in zip(strata, y)])
    unique_groups = [np.flatnonzero(group_keys == g) for g in np.unique(group_keys)]

    delta_ap = np.empty(n_boot, dtype=np.float64)
    delta_brier = np.empty(n_boot, dtype=np.float64)

    for b in range(n_boot):
        idx = np.concatenate([rng.choice(grp, size=len(grp), replace=True) for grp in unique_groups])
        yb, pab, pbb = y[idx], pa[idx], pb[idx]
        delta_ap[b] = average_precision_score(yb, pbb) - average_precision_score(yb, pab)
        delta_brier[b] = brier_score_loss(yb, pbb) - brier_score_loss(yb, pab)

    obs_dap = float(average_precision_score(y, pb) - average_precision_score(y, pa))
    obs_dbrier = float(brier_score_loss(y, pb) - brier_score_loss(y, pa))

    return {
        "delta_ap_obs_B_minus_A": round(obs_dap, 6),
        "delta_ap_ci95": [round(float(np.quantile(delta_ap, 0.025)), 6), round(float(np.quantile(delta_ap, 0.975)), 6)],
        "prob_ap_B_gt_A": round(float(np.mean(delta_ap > 0.0)), 4),
        "delta_brier_obs_B_minus_A": round(obs_dbrier, 6),
        "delta_brier_ci95": [round(float(np.quantile(delta_brier, 0.025)), 6), round(float(np.quantile(delta_brier, 0.975)), 6)],
        "prob_brier_B_lt_A": round(float(np.mean(delta_brier < 0.0)), 4),
        "n_boot": n_boot,
    }


# =============================================================================
# 03.7 — Verificação Real de Escala (25k e 50k de TRAIN) no Google Colab
# =============================================================================

def run_stage03_scale_validation(
    root: Path | None = None,
    cache_dir: Path | None = None,
    code_revision: str = "working-tree-stage03",
    require_pennylane: bool = True,
) -> dict[str, Any]:
    """Executa no Colab APENAS o benchmark de escala e verificação matemática sobre `TRAIN` (sem OOS/OOT/OOU)."""
    import matplotlib.pyplot as plt

    if require_pennylane:
        import pennylane  # noqa: F401

    stage02.set_global_seeds(STAGE03_SEED)
    base_root = Path(root or os.getenv("QUANTUMCREDIT_ROOT", "/content/quantumcredit"))
    cdir = Path(cache_dir or os.getenv("QUANTUMCREDIT_CACHE_DIR", str(base_root / "data" / "fm12_v3")))
    out = base_root / "results" / "stage03" / "protocol_validation"
    out.mkdir(parents=True, exist_ok=True)

    env_info = stage02.collect_environment_info(
        base_root,
        device_used="CPU",
        backend_name="PennyLane default.qubit analytical statevector (CPU)",
    )

    with stage02.meter() as total_cost:
        # Carrega EXCLUSIVAMENTE a partição TRAIN (OOS, OOT e OOU NÃO são baixados nem consultados!)
        stage02.acquire_partition("TRAIN", cache_dir=cdir)
        stage02.build_core_parquet("TRAIN", cache_dir=cdir)
        dev_raw, val_raw = stage02.prepare_train_internal_split(cache_dir=cdir, seed=STAGE03_SEED)

        x_dev_df, num_cols, cat_cols = stage02.reconstruct_origination_frame(dev_raw)
        x_val_df, _, _ = stage02.reconstruct_origination_frame(val_raw)

        prep = stage02.build_preprocessor(num_cols, cat_cols, scale_numeric=True)
        x_dev_mat = prep.fit_transform(x_dev_df)
        x_val_mat = prep.transform(x_val_df)

        # 1. Equivalência clássica exata do circuito 1L e sensibilidade de QFM_NC_2L
        equiv_checks: list[dict[str, Any]] = []
        sens_checks: list[dict[str, Any]] = []
        saturation_checks: list[dict[str, Any]] = []
        scale_rows: list[dict[str, Any]] = []

        # Diagnóstico de adaptação angular sem rótulos dentro de TRAIN (2016Q1-Q2 treino -> 2016Q3 histórico -> 2016Q4 alvo)
        q_dev = dev_raw["trimestre_concessao"]
        x_q12 = prep.fit_transform(x_dev_df[q_dev.isin(["2016Q1", "2016Q2"])])
        x_q3 = prep.transform(x_dev_df[q_dev == "2016Q3"])
        x_q4 = prep.transform(x_val_df)

        for n_q in (4, 6, 8):
            enc_base = AdaptiveAngularEncoder(n_components=n_q, mode="static", random_state=STAGE03_SEED).fit(x_dev_mat[:25000])
            sample_angles = enc_base.transform(x_dev_mat[:1024])

            if n_q in (4, 6):
                equiv_checks.append(verify_one_layer_classical_equivalence(sample_angles, n_qubits=n_q, force_numpy=not require_pennylane))
            sens = verify_architecture_sensitivity(sample_angles, n_qubits=n_q, force_numpy=not require_pennylane)
            sens["pca_explained_variance_ratio"] = round(enc_base.explained_variance_ratio_sum_, 6)
            sens_checks.append(sens)

            if n_q in (4, 6):
                for mode_name, alpha_val in [("static", 0.0), ("causal_damped", 0.5), ("causal_full", 1.0)]:
                    enc_m = AdaptiveAngularEncoder(n_components=n_q, mode=mode_name, alpha=alpha_val, random_state=STAGE03_SEED).fit(x_q12)
                    if mode_name != "static":
                        enc_m.update_reference_covariates(x_q3)
                    sat = enc_m.diagnose_saturation(x_q4)
                    th_q4 = enc_m.transform(x_q4[:2048])
                    th_static = AdaptiveAngularEncoder(n_components=n_q, mode="static", random_state=STAGE03_SEED).fit(x_q12).transform(x_q4[:2048])
                    qmap_tmp = build_stage03_quantum_circuit(n_qubits=n_q, architecture="QFM_NC_2L", force_numpy=not require_pennylane)
                    obs_drift = float(np.mean(np.linalg.norm(qmap_tmp["transform"](th_q4) - qmap_tmp["transform"](th_static), axis=1)))
                    saturation_checks.append({
                        "qubits": n_q,
                        "modo": mode_name,
                        "alpha": alpha_val,
                        "deslocamento_medio_observaveis_l2_vs_estatico": round(obs_drift, 6),
                        **sat,
                    })

            # Benchmark REAL medido em 25.000 e 50.000 exemplos reais de TRAIN (+ dev completo se rápido)
            archs_to_bench = ["QFM_NC_2L", "QFM_1L_Legacy"] if n_q in (4, 6) else ["QFM_NC_2L"]
            for arch in archs_to_bench:
                qmap = build_stage03_quantum_circuit(n_qubits=n_q, architecture=arch, force_numpy=not require_pennylane)
                (out / f"diagrama_{arch}_{n_q}q.txt").write_text(qmap["draw"](sample_angles[0]) + "\n", encoding="utf-8")

                sizes = [25000, 50000]
                for sz in sizes:
                    if len(x_dev_mat) < sz:
                        continue
                    with stage02.meter() as t_cost:
                        ang_sz = enc_base.transform(x_dev_mat[:sz])
                        feat_sz = qmap["transform"](ang_sz, batch_size=256)
                    secs = t_cost["segundos"]
                    scale_rows.append({
                        "arquitetura": arch,
                        "qubits": n_q,
                        "exemplos_reais_train_medidos": sz,
                        "tipo_medida": "MEDIDO_DIRETAMENTE_NO_COLAB",
                        "dimensao_saida": int(feat_sz.shape[1]),
                        "portas_totais": qmap.get("gate_count", 2 * n_q - 1),
                        "tempo_total_s": round(secs, 4),
                        "tempo_por_1000_exemplos_s": round(1000.0 * secs / sz, 4),
                        "rss_pico_mib": t_cost["rss_pico_mib"],
                        "variancia_media_observaveis": round(float(np.mean(np.var(feat_sz, axis=0))), 6),
                        "colunas_constantes": int(np.sum(np.ptp(feat_sz, axis=0) < 1e-8)),
                        "backend": qmap["backend"],
                    })

                    # Se 6 qubits QFM_NC_2L em 50k rodar em menos de 15s, mede também o TRAIN dev completo (191.072)!
                    if arch == "QFM_NC_2L" and n_q == 6 and sz == 50000 and secs < 15.0 and len(x_dev_mat) > 50000:
                        full_sz = len(x_dev_mat)
                        with stage02.meter() as full_cost:
                            ang_full = enc_base.transform(x_dev_mat)
                            feat_full = qmap["transform"](ang_full, batch_size=256)
                        scale_rows.append({
                            "arquitetura": arch,
                            "qubits": n_q,
                            "exemplos_reais_train_medidos": full_sz,
                            "tipo_medida": "MEDIDO_DIRETAMENTE_NO_COLAB_DEV_COMPLETO",
                            "dimensao_saida": int(feat_full.shape[1]),
                            "portas_totais": qmap.get("gate_count", 30),
                            "tempo_total_s": round(full_cost["segundos"], 4),
                            "tempo_por_1000_exemplos_s": round(1000.0 * full_cost["segundos"] / full_sz, 4),
                            "rss_pico_mib": full_cost["rss_pico_mib"],
                            "variancia_media_observaveis": round(float(np.mean(np.var(feat_full, axis=0))), 6),
                            "colunas_constantes": int(np.sum(np.ptp(feat_full, axis=0) < 1e-8)),
                            "backend": qmap["backend"],
                        })

    df_scale = pd.DataFrame(scale_rows)
    df_scale.to_csv(out / "benchmark_escala_25k_50k.csv", index=False)
    pd.DataFrame(equiv_checks).to_csv(out / "equivalencia_classica_1L.csv", index=False)
    pd.DataFrame(sens_checks).to_csv(out / "sensibilidade_arquitetura_nc.csv", index=False)
    pd.DataFrame(saturation_checks).to_csv(out / "diagnostico_codificacao_adaptativa.csv", index=False)

    if not df_scale.empty:
        fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.3))
        sub_50 = df_scale[df_scale["exemplos_reais_train_medidos"].isin([25000, 50000])]
        for (arch, nq), grp in sub_50.groupby(["arquitetura", "qubits"]):
            axes[0].plot(grp["exemplos_reais_train_medidos"], grp["tempo_total_s"], marker="o", label=f"{arch} ({nq}q)")
        axes[0].set_title("Benchmark Medido em Dados Reais de TRAIN (25k e 50k)")
        axes[0].set_xlabel("Contratos reais transformados")
        axes[0].set_ylabel("Tempo medido (s)")
        axes[0].grid(alpha=0.3)
        axes[0].legend(fontsize=8)

        sens_df = pd.DataFrame(sens_checks)
        axes[1].bar(
            [f"{int(r.qubits)}q" for _, r in sens_df.iterrows()],
            sens_df["variancia_media_observaveis"],
            color=["#1f77b4", "#2ca02c", "#ff7f0e"][: len(sens_df)],
        )
        axes[1].set_title("Variância Média dos Observáveis por Número de Qubits (QFM_NC_2L)")
        axes[1].set_ylabel("Variância média empírica")
        fig.tight_layout()
        fig.savefig(out / "benchmark_escala_stage03.png", dpi=150)
        plt.close(fig)

    manifest = {
        "etapa_tarefa": "03_07_protocol_scale_validation",
        "revisao_codigo": code_revision,
        "sha256_stage03_py": stage02.sha256_file(Path(__file__)) if Path(__file__).exists() else "embedded",
        "semente_global": STAGE03_SEED,
        "particoes_acessadas": ["TRAIN (exclusivamente; OOS, OOT e OOU não carregados nem avaliados)"],
        "experimentos_preditivos_definitivos_executados": False,
        "ambiente": env_info,
        "custo_total_execucao": total_cost,
        "equivalencia_classica_1L": equiv_checks,
        "sensibilidade_qfm_nc": sens_checks,
        "diagnostico_saturacao": saturation_checks,
        "benchmark_escala": scale_rows,
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    stage02.save_json(out / "manifesto_03_protocol_validation.json", manifest)

    report_md = [
        "# Relatório de Verificação de Escala do Protocolo — Etapa 03 (`03_protocol_validation`)",
        "",
        f"- **Timestamp (UTC):** `{manifest['timestamp_utc']}`",
        f"- **Revisão do código:** `{code_revision}`",
        f"- **Semente:** `{STAGE03_SEED}`",
        "- **Isolamento de dados:** Exclusivamente `TRAIN` utilizado (`OOS`, `OOT` e `OOU` intocados).",
        f"- **Tempo total:** `{total_cost['segundos']:.2f} s` | **RSS pico:** `{total_cost['rss_pico_mib']:.1f} MiB`",
    ]
    (out / "relatorio_03_protocol_validation.md").write_text("\n".join(report_md) + "\n", encoding="utf-8")

    # Empacota resultados da Etapa 03 em ZIP compacto
    import zipfile

    zip_path = base_root / "quantumcredit_stage03_protocol_validation.zip"
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for fp in sorted(out.rglob("*")):
            if fp.is_file():
                zf.write(fp, arcname=str(fp.relative_to(base_root)))

    return {"manifesto": manifest, "zip_path": str(zip_path)}
