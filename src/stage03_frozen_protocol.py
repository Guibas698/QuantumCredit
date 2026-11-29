"""QuantumCredit — Componentes congelados do protocolo experimental v1.1 (Tarefa 03.9).

Este módulo complementa `src/stage03.py` SEM alterá-lo (o arquivo `stage03.py` permanece byte a byte
idêntico à revisão validada no Google Colab em `main@70f5e6a`, cujo SHA-256 está embutido no notebook
`notebooks/03_protocol_validation.ipynb`). A Etapa 04 deverá construir TODOS os modelos fatoriais e
controles por meio de `build_factorial_feature_pipeline`, e não por `stage03.build_leakfree_feature_pipeline`
(que, na v1.0, não aplicava adaptação ao ramo linear clássico e, portanto, tornaria `M2` idêntico a `M1`).

Conteúdo:
1. Regra única de adaptação suavizada e limitada (`damped_moments`), compartilhada pelos dois ramos.
2. `AdaptiveLinearStandardizer`: adaptação do ramo linear (somente os atributos numéricos contínuos).
3. Controles não lineares iso-dimensionais (`2n - 1` saídas) que consomem EXATAMENTE os mesmos ângulos
   do ramo quântico: RBF (`IsoDimRBFTransformer`), polinomial de grau 2 (`IsoDimPolyTransformer`),
   equivalente exato 1L e `QFM_NC_Prod` sem emaranhamento.
4. `build_factorial_feature_pipeline` + `set_adaptation_history`: garantem tratamento idêntico entre
   modelos centrais (`M1`–`M4`) e controles estáticos/adaptativos (`R4s/R4a`, `R5s/R5a`, `R6s/R6a`, `R7s/R7a`).
5. Inferência confirmatória: contrastes orientados para melhoria (incluindo a interação fatorial
   `(M4 - M3) - (M2 - M1)`), *bootstrap* pareado estratificado, p-valores bilaterais, Holm-Bonferroni,
   margens de não inferioridade/equivalência e classificação pré-especificada de resultados conflitantes.
"""
from __future__ import annotations

from typing import Any, Iterator, Mapping, Sequence

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.decomposition import PCA
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import StandardScaler

import stage02
import stage03

PROTOCOL_VERSION = "quantumcredit-stage03-protocol-v1.1"
ADAPTATION_MODES = ("static", "causal_full", "causal_damped", "transductive_batch")
NONSTATIC_HISTORY_MODES = ("causal_full", "causal_damped")

# Sentido de otimização das métricas. Todos os contrastes são reportados na orientação de MELHORIA:
# valor positivo = o primeiro termo do contraste é melhor.
METRIC_DIRECTION: dict[str, str] = {
    "average_precision": "max",
    "roc_auc": "max",
    "brier_score": "min",
    "log_loss": "min",
}

CO_PRIMARY_METRICS: tuple[str, str] = ("average_precision", "brier_score")

# Família confirmatória F1 (coorte OOT 2018Q2–Q4): 8 contrastes x 2 métricas co-primárias = 16 hipóteses.
CONFIRMATORY_CONTRASTS: dict[str, dict[str, float]] = {
    "C1_adaptacao_classica_M2_vs_M1": {"M2": 1.0, "M1": -1.0},
    "C2_adaptacao_hibrida_M4_vs_M3": {"M4": 1.0, "M3": -1.0},
    "C3_representacao_estatica_M3_vs_M1": {"M3": 1.0, "M1": -1.0},
    "C4_representacao_adaptativa_M4_vs_M2": {"M4": 1.0, "M2": -1.0},
    "C5_interacao_(M4-M3)-(M2-M1)": {"M4": 1.0, "M3": -1.0, "M2": -1.0, "M1": 1.0},
    "C6_especificidade_M4_vs_R4a_RBF": {"M4": 1.0, "R4a": -1.0},
    "C7_especificidade_M4_vs_R5a_Poly": {"M4": 1.0, "R5a": -1.0},
    "C8_especificidade_M4_vs_R7a_SemEmaranhamento": {"M4": 1.0, "R7a": -1.0},
}


# =============================================================================
# 1. Regra única de adaptação (idêntica à de `stage03.AdaptiveAngularEncoder`)
# =============================================================================

def damped_moments(
    mu0: np.ndarray,
    sigma0: np.ndarray,
    target_mu: np.ndarray,
    target_sigma: np.ndarray,
    mode: str,
    alpha: float,
    clip_mean_sigma: float = 1.5,
    clip_std_ratio: float = 1.5,
) -> tuple[np.ndarray, np.ndarray]:
    """Momentos efetivos (mu_eff, sigma_eff) segundo E0/E1/E2/E3 (ver EXPERIMENTAL_PROTOCOL.md, Seção 4.2)."""
    mu0 = np.asarray(mu0, dtype=np.float64)
    sigma0 = np.maximum(np.asarray(sigma0, dtype=np.float64), 1e-8)
    if mode == "static":
        return mu0, sigma0
    if mode == "causal_full":
        return np.asarray(target_mu, dtype=np.float64), np.maximum(np.asarray(target_sigma, dtype=np.float64), 1e-8)
    if mode not in ("causal_damped", "transductive_batch"):
        raise ValueError(f"Modo de adaptação desconhecido: {mode!r}")
    a = float(np.clip(alpha, 0.0, 1.0))
    delta = np.clip((np.asarray(target_mu) - mu0) / sigma0, -clip_mean_sigma, clip_mean_sigma)
    mu_eff = mu0 + a * sigma0 * delta
    ratio = np.clip(np.maximum(np.asarray(target_sigma), 1e-8) / sigma0, 1.0 / clip_std_ratio, clip_std_ratio)
    sigma_eff = sigma0 * np.exp(a * np.log(ratio))
    return mu_eff, np.maximum(sigma_eff, 1e-8)


class AdaptiveLinearStandardizer(BaseEstimator, TransformerMixin):
    """Adaptação do ramo linear clássico.

    Recebe a saída do pré-processador estático (`ColumnTransformer`: numéricos padronizados primeiro,
    depois indicadores one-hot). Adapta SOMENTE as `n_adapt` primeiras colunas (atributos numéricos
    contínuos de concessão); indicadores categóricos/binários permanecem inalterados em todos os modelos.
    No modo `static`, a transformação é a identidade (até erro de ponto flutuante).
    """

    def __init__(
        self,
        n_adapt: int,
        mode: str = "static",
        alpha: float = 0.5,
        clip_mean_sigma: float = 1.5,
        clip_std_ratio: float = 1.5,
    ) -> None:
        self.n_adapt = n_adapt
        self.mode = mode
        self.alpha = alpha
        self.clip_mean_sigma = clip_mean_sigma
        self.clip_std_ratio = clip_std_ratio

    def fit(self, X: np.ndarray, y: Any = None) -> "AdaptiveLinearStandardizer":
        if self.mode not in ADAPTATION_MODES:
            raise ValueError(f"Modo de adaptação desconhecido: {self.mode!r}")
        arr = np.asarray(X, dtype=np.float64)
        num = arr[:, : self.n_adapt]
        self.mu0_ = num.mean(axis=0)
        self.sigma0_ = np.maximum(num.std(axis=0, ddof=0), 1e-8)
        self.ref_mu_ = self.mu0_.copy()
        self.ref_sigma_ = self.sigma0_.copy()
        self.history_updated_ = False
        return self

    def update_reference_covariates(self, X_hist: np.ndarray) -> "AdaptiveLinearStandardizer":
        """Atualiza a referência com covariáveis (sem rótulos) de períodos estritamente anteriores."""
        num = np.asarray(X_hist, dtype=np.float64)[:, : self.n_adapt]
        self.ref_mu_ = num.mean(axis=0)
        self.ref_sigma_ = np.maximum(num.std(axis=0, ddof=0), 1e-8)
        self.history_updated_ = True
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        arr = np.array(X, dtype=np.float64, copy=True)
        if self.n_adapt == 0:
            return arr
        num = arr[:, : self.n_adapt]
        if self.mode == "transductive_batch":
            t_mu, t_sigma = num.mean(axis=0), np.maximum(num.std(axis=0, ddof=0), 1e-8)
        else:
            t_mu, t_sigma = self.ref_mu_, self.ref_sigma_
        mu_eff, sigma_eff = damped_moments(
            self.mu0_, self.sigma0_, t_mu, t_sigma, self.mode, self.alpha, self.clip_mean_sigma, self.clip_std_ratio
        )
        # Reexpressa na escala do treino: static -> identidade; adaptativo -> recentragem/reescala limitada.
        arr[:, : self.n_adapt] = self.mu0_ + self.sigma0_ * (num - mu_eff) / sigma_eff
        return arr


# =============================================================================
# 2. Controles não lineares iso-dimensionais (consomem os MESMOS ângulos do ramo quântico)
# =============================================================================

class IsoDimPolyTransformer(BaseEstimator, TransformerMixin):
    """Controle polinomial de grau 2 com 2n - 1 saídas: [theta_i^2]_{i<n} ++ [theta_i * theta_{i+1}]_{i<n-1}."""

    def fit(self, X: np.ndarray, y: Any = None) -> "IsoDimPolyTransformer":
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        th = np.asarray(X, dtype=np.float64)
        return np.hstack([th**2, th[:, :-1] * th[:, 1:]])


class IsoDimRBFTransformer(BaseEstimator, TransformerMixin):
    """Random Fourier Features (RBF) com 2n - 1 saídas e gamma fixado a priori pela heurística 'scale'.

    gamma = 1 / (n_features * Var(theta_treino)), calculado apenas no fold de treino (sem grade adicional,
    para não conceder ao controle orçamento de ajuste superior ao do ramo quântico).
    """

    def __init__(self, n_components: int = 11, random_state: int = stage03.STAGE03_SEED) -> None:
        self.n_components = n_components
        self.random_state = random_state

    def fit(self, X: np.ndarray, y: Any = None) -> "IsoDimRBFTransformer":
        from sklearn.kernel_approximation import RBFSampler

        arr = np.asarray(X, dtype=np.float64)
        var = float(np.var(arr))
        self.gamma_ = 1.0 / (arr.shape[1] * max(var, 1e-12))
        self.sampler_ = RBFSampler(gamma=self.gamma_, n_components=self.n_components, random_state=self.random_state)
        self.sampler_.fit(arr)
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        return self.sampler_.transform(np.asarray(X, dtype=np.float64))


# =============================================================================
# 3. Construtor fatorial v1.1 e propagação da história causal
# =============================================================================

NONLINEAR_REPRESENTATIONS = {
    "hybrid_qfm_nc": "M3/M4 — Clássico + QFM_NC_2L",
    "hybrid_rbf": "R4s/R4a — Clássico + RBF iso-dimensional",
    "hybrid_poly": "R5s/R5a — Clássico + polinomial grau 2 iso-dimensional",
    "hybrid_exact_1l": "R6s/R6a — Clássico + equivalente trigonométrico exato do circuito 1L",
    "hybrid_qfm_noent": "R7s/R7a — Clássico + QFM_NC_Prod (sem emaranhamento)",
}


def _nonlinear_map(representation: str, n_qubits: int, seed: int, force_numpy: bool):
    if representation in ("hybrid_qfm_nc", "quantum_only"):
        return stage03.QuantumFeatureMapTransformer(n_qubits=n_qubits, architecture="QFM_NC_2L", force_numpy=force_numpy)
    if representation == "hybrid_qfm_noent":
        return stage03.QuantumFeatureMapTransformer(n_qubits=n_qubits, architecture="QFM_NC_Prod", force_numpy=force_numpy)
    if representation == "hybrid_exact_1l":
        return stage03.ExactOneLayerTrigTransformer()
    if representation == "hybrid_rbf":
        return IsoDimRBFTransformer(n_components=2 * n_qubits - 1, random_state=seed)
    if representation == "hybrid_poly":
        return IsoDimPolyTransformer()
    raise ValueError(f"Representação não linear desconhecida: {representation!r}")


def build_factorial_feature_pipeline(
    num_cols: Sequence[str],
    cat_cols: Sequence[str],
    representation: str = "hybrid_qfm_nc",
    adaptation: str = "static",
    adapt_linear_branch: bool = True,
    adapt_nonlinear_branch: bool = True,
    n_qubits: int = 6,
    alpha: float = 0.5,
    clip_mean_sigma: float = 1.5,
    clip_std_ratio: float = 1.5,
    seed: int = stage03.STAGE03_SEED,
    force_numpy: bool = False,
) -> Pipeline:
    """Transformador de características do protocolo v1.1 (ajustável dentro de cada fold).

    representation:
      - 'classical'        : M1/M2 e entrada do XGBoost (R1s/R1a) — apenas ramo linear.
      - 'pca_linear'       : R2 — PCA (n componentes) sem circuito, estático.
      - 'quantum_only'     : R3s/R3a — QFM_NC_2L isolado (apenas ramo não linear).
      - chaves de NONLINEAR_REPRESENTATIONS: ramo linear + ramo não linear iso-dimensional (2n - 1).

    Regras de equivalência de tratamento (Seção 6.3 do protocolo):
      - Ramo linear: `AdaptiveLinearStandardizer` sobre os atributos numéricos contínuos (mesmo modo e alpha).
      - Ramo não linear: PCA estática de treino -> `AdaptiveAngularEncoder` (mesmo modo e alpha) -> mapa -> padronização.
      - `adapt_linear_branch=False` gera apenas a variante de sensibilidade "adaptação somente angular" (M4-ang).
    """
    if adaptation not in ADAPTATION_MODES:
        raise ValueError(f"Modo de adaptação desconhecido: {adaptation!r}")
    lin_mode = adaptation if adapt_linear_branch else "static"
    nl_mode = adaptation if adapt_nonlinear_branch else "static"

    prep = stage02.build_preprocessor(list(num_cols), list(cat_cols), scale_numeric=True)
    linear = AdaptiveLinearStandardizer(
        n_adapt=len(num_cols), mode=lin_mode, alpha=alpha,
        clip_mean_sigma=clip_mean_sigma, clip_std_ratio=clip_std_ratio,
    )

    def _encoder() -> stage03.AdaptiveAngularEncoder:
        return stage03.AdaptiveAngularEncoder(
            n_components=n_qubits, mode=nl_mode, alpha=alpha,
            clip_mean_sigma=clip_mean_sigma, clip_std_ratio=clip_std_ratio, random_state=seed,
        )

    if representation == "classical":
        return Pipeline([("prep", prep), ("linear", linear)])

    if representation == "pca_linear":
        if adaptation != "static":
            raise ValueError("R2 (PCA sem circuito) é referência exclusivamente estática no protocolo v1.1.")
        return Pipeline([("prep", prep), ("pca", PCA(n_components=n_qubits, svd_solver="full", random_state=seed))])

    if representation == "quantum_only":
        return Pipeline([
            ("prep", prep),
            ("ang", _encoder()),
            ("map", _nonlinear_map("quantum_only", n_qubits, seed, force_numpy)),
            ("s", StandardScaler()),
        ])

    if representation in NONLINEAR_REPRESENTATIONS:
        nonlinear = Pipeline([
            ("ang", _encoder()),
            ("map", _nonlinear_map(representation, n_qubits, seed, force_numpy)),
            ("s", StandardScaler()),
        ])
        return Pipeline([
            ("prep", prep),
            ("union", FeatureUnion([("linear", linear), ("nonlinear", nonlinear)])),
        ])

    raise ValueError(f"Representação desconhecida: {representation!r}")


def _iter_estimators(est: Any) -> Iterator[Any]:
    yield est
    if isinstance(est, Pipeline):
        for _, step in est.steps:
            yield from _iter_estimators(step)
    elif isinstance(est, FeatureUnion):
        for _, tr in est.transformer_list:
            if not isinstance(tr, str):
                yield from _iter_estimators(tr)


def _find_prep(model: Any) -> Any:
    for est in _iter_estimators(model):
        if isinstance(est, Pipeline) and "prep" in est.named_steps:
            return est.named_steps["prep"]
    raise ValueError("Pipeline sem etapa 'prep' — não construído por build_factorial_feature_pipeline.")


def set_adaptation_history(model: Any, X_hist_raw: Any) -> list[dict[str, Any]]:
    """Propaga a MESMA janela histórica H_{<t} (covariáveis, sem rótulos) a todos os componentes adaptativos.

    Deve ser chamada após o ajuste em TRAIN e antes de pontuar o trimestre t, com covariáveis de
    trimestres estritamente anteriores a t (regra causal) — nunca com o próprio trimestre avaliado.
    Retorna o registro auditável dos componentes atualizados (modo, alpha e tamanho da janela).
    """
    prep = _find_prep(model)
    hist = prep.transform(X_hist_raw)
    log: list[dict[str, Any]] = []
    for est in _iter_estimators(model):
        if isinstance(est, (AdaptiveLinearStandardizer, stage03.AdaptiveAngularEncoder)):
            if est.mode in NONSTATIC_HISTORY_MODES:
                est.update_reference_covariates(hist)
                log.append({
                    "componente": type(est).__name__,
                    "modo": est.mode,
                    "alpha": float(est.alpha),
                    "n_historico": int(hist.shape[0]),
                })
    return log


# =============================================================================
# 4. Inferência confirmatória: contrastes, bootstrap pareado, Holm e classificação
# =============================================================================

def compute_metric(metric: str, y: np.ndarray, p: np.ndarray) -> float:
    from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score

    if metric == "average_precision":
        return float(average_precision_score(y, p))
    if metric == "brier_score":
        return float(brier_score_loss(y, p))
    if metric == "roc_auc":
        return float(roc_auc_score(y, p))
    if metric == "log_loss":
        return float(log_loss(y, np.clip(p, 1e-12, 1 - 1e-12), labels=[0, 1]))
    raise ValueError(f"Métrica desconhecida: {metric!r}")


def oriented_contrast(metric_values: Mapping[str, float], weights: Mapping[str, float], metric: str) -> float:
    """Contraste linear na orientação de MELHORIA (positivo = melhor).

    Ex.: AP:    (M4 - M3) - (M2 - M1) = AP4 - AP3 - AP2 + AP1.
         Brier: -[(B4 - B3) - (B2 - B1)] = (B3 - B4) - (B1 - B2).
    """
    raw = float(sum(w * metric_values[m] for m, w in weights.items()))
    return raw if METRIC_DIRECTION[metric] == "max" else -raw


def paired_bootstrap_contrasts(
    y_true: np.ndarray,
    probs: Mapping[str, np.ndarray],
    contrasts: Mapping[str, Mapping[str, float]],
    metrics: Sequence[str] = CO_PRIMARY_METRICS,
    strata: np.ndarray | None = None,
    n_boot: int = 2000,
    seed: int = 202699,
) -> list[dict[str, Any]]:
    """Bootstrap pareado (mesmos índices para todos os modelos), estratificado por estrato x classe.

    p-valor bilateral pelo método do bootstrap centrado:
        p = (1 + #{ |T*_b - T_obs| >= |T_obs| }) / (B + 1).
    Retorna IC percentílico de 95% (decisão) e de 90% (TOST de equivalência / não inferioridade).
    """
    y = np.asarray(y_true, dtype=int)
    models = sorted({m for w in contrasts.values() for m in w})
    missing = [m for m in models if m not in probs]
    if missing:
        raise KeyError(f"Probabilidades ausentes para: {missing}")
    p_arr = {m: np.asarray(probs[m], dtype=np.float64) for m in models}

    keys = y.astype(str) if strata is None else np.array([f"{s}|{yi}" for s, yi in zip(strata, y)])
    groups = [np.flatnonzero(keys == k) for k in np.unique(keys)]
    rng = np.random.default_rng(seed)

    obs_vals = {met: {m: compute_metric(met, y, p_arr[m]) for m in models} for met in metrics}
    boot = {(c, met): np.empty(n_boot) for c in contrasts for met in metrics}
    for b in range(n_boot):
        idx = np.concatenate([rng.choice(g, size=len(g), replace=True) for g in groups])
        yb = y[idx]
        for met in metrics:
            vals = {m: compute_metric(met, yb, p_arr[m][idx]) for m in models}
            for c, w in contrasts.items():
                boot[(c, met)][b] = oriented_contrast(vals, w, met)

    out: list[dict[str, Any]] = []
    for c, w in contrasts.items():
        for met in metrics:
            t_obs = oriented_contrast(obs_vals[met], w, met)
            tb = boot[(c, met)]
            p_val = (1.0 + float(np.sum(np.abs(tb - t_obs) >= abs(t_obs)))) / (n_boot + 1.0)
            out.append({
                "contraste": c,
                "pesos": dict(w),
                "metrica": met,
                "orientacao": "positivo = melhoria (" + ("maior é melhor" if METRIC_DIRECTION[met] == "max" else "menor é melhor") + ")",
                "estimativa": t_obs,
                "ic95": [float(np.quantile(tb, 0.025)), float(np.quantile(tb, 0.975))],
                "ic90": [float(np.quantile(tb, 0.05)), float(np.quantile(tb, 0.95))],
                "p_valor_bilateral": min(1.0, p_val),
                "n_boot": n_boot,
            })
    return out


def holm_bonferroni(pvalues: Mapping[str, float], alpha: float = 0.05) -> dict[str, dict[str, Any]]:
    """Procedimento sequencial de Holm (controle forte do FWER) com p-valores ajustados monotônicos."""
    items = sorted(pvalues.items(), key=lambda kv: kv[1])
    m = len(items)
    res: dict[str, dict[str, Any]] = {}
    running_max = 0.0
    still_rejecting = True
    for i, (name, p) in enumerate(items):
        adj = min(1.0, (m - i) * float(p))
        running_max = max(running_max, adj)
        reject = still_rejecting and float(p) <= alpha / (m - i)
        if not reject:
            still_rejecting = False
        res[name] = {"p": float(p), "p_holm": running_max, "rejeita_H0": bool(reject), "limiar": alpha / (m - i)}
    return res


def apply_holm_to_results(results: list[dict[str, Any]], alpha: float = 0.05) -> list[dict[str, Any]]:
    keyed = {f"{r['contraste']}::{r['metrica']}": r for r in results}
    holm = holm_bonferroni({k: r["p_valor_bilateral"] for k, r in keyed.items()}, alpha=alpha)
    for k, r in keyed.items():
        r.update({"p_holm": holm[k]["p_holm"], "rejeita_H0_holm": holm[k]["rejeita_H0"], "familia_m": len(keyed)})
    return results


def derive_margins_from_internal_validation(
    ap_m1: float, ap_r0: float, brier_m1: float, brier_r0: float, fraction: float = 0.10
) -> dict[str, float]:
    """Margens de não inferioridade/equivalência: 10% do ganho de M1 sobre o Dummy na validação interna de TRAIN.

    delta_AP    = fraction * (AP_M1 - AP_R0)
    delta_Brier = fraction * (Brier_R0 - Brier_M1)
    Calculadas e registradas no manifesto ANTES de qualquer métrica de OOS/OOT/OOU.
    """
    skill_ap = ap_m1 - ap_r0
    skill_brier = brier_r0 - brier_m1
    if skill_ap <= 0 or skill_brier <= 0:
        raise ValueError(
            "M1 não supera o Dummy na validação interna; margens indefinidas — interromper e submeter à conversa principal."
        )
    return {"average_precision": fraction * skill_ap, "brier_score": fraction * skill_brier, "fracao": fraction}


def tost_equivalence(ci90: Sequence[float], margin: float) -> bool:
    """Equivalência (TOST, alfa = 0,05 por lado) se o IC de 90% estiver inteiramente em (-margem, +margem)."""
    return bool(-margin < ci90[0] and ci90[1] < margin)


def non_inferiority(ci95: Sequence[float], margin: float) -> bool:
    """Não inferioridade unilateral (2,5%) se o limite inferior do IC de 95% da melhoria for > -margem."""
    return bool(ci95[0] > -margin)


def classify_contrast_outcome(
    ap_res: Mapping[str, Any], brier_res: Mapping[str, Any], margins: Mapping[str, float]
) -> dict[str, Any]:
    """Classificação pré-especificada do resultado conjunto AP x Brier (Seção 12 do protocolo).

    Requer, em cada resultado: 'estimativa', 'ic95', 'rejeita_H0_holm'.
    """
    res = {"average_precision": ap_res, "brier_score": brier_res}
    sig_up = {m: bool(r["rejeita_H0_holm"] and r["estimativa"] > 0) for m, r in res.items()}
    sig_down = {m: bool(r["rejeita_H0_holm"] and r["estimativa"] < 0) for m, r in res.items()}
    ni = {m: non_inferiority(r["ic95"], margins[m]) for m, r in res.items()}
    ap, br = "average_precision", "brier_score"

    if sig_up[ap] and sig_up[br]:
        cat, success = "superioridade_em_ambas", True
    elif sig_up[ap] or sig_up[br]:
        win = ap if sig_up[ap] else br
        other = br if win == ap else ap
        if sig_down[other]:
            cat, success = f"conflito_melhora_{win}_piora_{other}", False
        elif ni[other]:
            cat, success = f"superioridade_em_{win}_com_nao_inferioridade_em_{other}", True
        else:
            cat, success = f"superioridade_em_{win}_sem_nao_inferioridade_em_{other}", False
    elif sig_down[ap] or sig_down[br]:
        cat, success = "inferioridade", False
    elif ni[ap] and ni[br]:
        cat, success = "nao_inferioridade_sem_superioridade", False
    else:
        cat, success = "inconclusivo", False
    return {"categoria": cat, "criterio_de_sucesso_atendido": success, "nao_inferioridade": ni}
