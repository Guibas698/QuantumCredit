"""Testes unitários, matemáticos e metodológicos do protocolo da Etapa 03."""
from __future__ import annotations

import ast
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

import stage02  # noqa: E402
import stage03  # noqa: E402


@pytest.mark.parametrize("n_qubits", [4, 6])
def test_one_layer_exact_trigonometric_equivalence(n_qubits: int) -> None:
    rng = np.random.default_rng(stage03.STAGE03_SEED)
    angles = rng.uniform(-2.4, 2.4, size=(128, n_qubits))
    res = stage03.verify_one_layer_classical_equivalence(angles, n_qubits=n_qubits, force_numpy=True)
    assert res["equivalencia_exata_confirmada"] is True
    assert res["erro_absoluto_maximo_circuito_vs_formula"] < 1e-13
    assert res["simetria_par_cega_a_sinal_max_diff"] < 1e-14


@pytest.mark.parametrize("n_qubits", [4, 6, 8])
def test_noncommuting_architecture_phase_visibility_and_sensitivity(n_qubits: int) -> None:
    rng = np.random.default_rng(stage03.STAGE03_SEED)
    angles = rng.uniform(-1.8, 1.8, size=(128, n_qubits))
    sens = stage03.verify_architecture_sensitivity(angles, n_qubits=n_qubits, force_numpy=True)
    assert sens["dimensao_saida"] == 2 * n_qubits - 1
    assert sens["posto_centrado"] == 2 * n_qubits - 1
    assert sens["impacto_fase_rz_l2"] > 0.3  # garante que portas RZ NUNCA são invisíveis
    assert sens["impacto_emaranhamento_cnot_l2"] > 0.5
    assert sens["sensibilidade_sinal_theta_vs_menos_theta_l2"] > 0.5
    assert sens["correlacao_abs_max"] < 0.80


def test_adaptive_angular_encoder_modes_and_bounds() -> None:
    rng = np.random.default_rng(stage03.STAGE03_SEED)
    x_train = rng.normal(0.0, 1.0, size=(300, 8))
    # Simula deslocamento forte de covariáveis (+2.5 desvios na média e 2.2x na escala)
    x_shifted = rng.normal(2.5, 2.2, size=(200, 8))

    enc_static = stage03.AdaptiveAngularEncoder(n_components=4, mode="static").fit(x_train)
    enc_zero_alpha = stage03.AdaptiveAngularEncoder(n_components=4, mode="causal_damped", alpha=0.0).fit(x_train)
    enc_zero_alpha.update_reference_covariates(x_shifted)
    assert np.allclose(enc_static.transform(x_shifted), enc_zero_alpha.transform(x_shifted), atol=1e-12)

    enc_damped = stage03.AdaptiveAngularEncoder(
        n_components=4, mode="causal_damped", alpha=0.5, clip_mean_sigma=1.5, clip_std_ratio=1.5
    ).fit(x_train)
    enc_damped.update_reference_covariates(x_shifted)

    sat_static = enc_static.diagnose_saturation(x_shifted)
    sat_damped = enc_damped.diagnose_saturation(x_shifted)
    # A codificação suavizada reduz a saturação de arctan e preserva gradiente angular maior
    assert sat_damped["gradiente_angular_medio"] > sat_static["gradiente_angular_medio"]
    assert sat_damped["frac_abs_theta_gt_2rad"] < sat_static["frac_abs_theta_gt_2rad"]


def test_fold_wise_pipeline_zero_cv_leakage() -> None:
    rng = np.random.default_rng(stage03.STAGE03_SEED)
    df = pd.DataFrame({
        "credit_score": rng.normal(680, 30, size=120),
        "debt_to_income": rng.normal(37, 7, size=120),
        "oloan_to_value": rng.normal(80, 10, size=120),
        "cloan_to_value": rng.normal(81, 10, size=120),
        "original_amount": rng.normal(200000, 50000, size=120),
        "oeir": rng.normal(4.0, 0.5, size=120),
        "loan_purpose": rng.choice(["purc", "cash", "noca"], size=120),
    })
    y = np.zeros(120, dtype=int)
    y[:18] = 1
    rng.shuffle(y)

    num_cols = ["credit_score", "debt_to_income", "oloan_to_value", "cloan_to_value", "original_amount", "oeir"]
    cat_cols = ["loan_purpose"]

    skf = StratifiedKFold(n_splits=3, shuffle=True, random_state=stage03.STAGE03_SEED)
    tr_idx, va_idx = next(skf.split(df, y))

    pipe1 = Pipeline([
        ("feat", stage03.build_leakfree_feature_pipeline(num_cols, cat_cols, representation="hybrid_nc", n_qubits=4, force_numpy=True)),
        ("clf", LogisticRegression(max_iter=300, random_state=stage03.STAGE03_SEED)),
    ])
    pipe1.fit(df.iloc[tr_idx], y[tr_idx])

    # Perturba violentamente os dados do fold de validação: NÃO pode alterar o modelo ajustado em tr_idx!
    df_corrupted = df.copy()
    df_corrupted.loc[df_corrupted.index[va_idx], "credit_score"] = 1e9
    pipe2 = Pipeline([
        ("feat", stage03.build_leakfree_feature_pipeline(num_cols, cat_cols, representation="hybrid_nc", n_qubits=4, force_numpy=True)),
        ("clf", LogisticRegression(max_iter=300, random_state=stage03.STAGE03_SEED)),
    ])
    pipe2.fit(df_corrupted.iloc[tr_idx], y[tr_idx])

    assert np.allclose(pipe1.named_steps["clf"].coef_, pipe2.named_steps["clf"].coef_, atol=1e-13)


def test_prior_correction_calibration_and_bootstrap() -> None:
    rng = np.random.default_rng(stage03.STAGE03_SEED)
    # Probabilidades verdadeiras sob prior natural pi_nat = 0.015
    logits_nat = rng.normal(-4.2, 0.8, size=2000)
    p_nat = 1.0 / (1.0 + np.exp(-logits_nat))
    y_nat = (rng.uniform(size=2000) < p_nat).astype(int)

    pi_nat = 0.015
    pi_artificial = 0.05
    # Distorce probabilidades para simular treino sob prior artificial e depois corrige de volta
    p_distorted = stage03.adjust_probabilities_for_prior(p_nat, pi_sample=pi_nat, pi_target=pi_artificial)
    p_recovered = stage03.adjust_probabilities_for_prior(p_distorted, pi_sample=pi_artificial, pi_target=pi_nat)
    assert np.allclose(p_nat, p_recovered, atol=1e-11)

    cal = stage03.compute_calibration_intercept_slope(y_nat, p_recovered)
    assert abs(cal["calibration_in_the_large_intercept"]) < 0.35
    assert 0.65 < cal["calibration_slope"] < 1.45

    bss = stage03.compute_brier_skill_score(y_nat, p_recovered, ref_prior=pi_nat)
    assert "brier_skill_score_vs_cohort_climatology" in bss
    assert "brier_skill_score_vs_historical_prior" in bss

    shift = stage03.compute_distribution_shift_indicators(
        rng.normal(0, 1, size=(300, 3)),
        rng.normal(0.8, 1.2, size=(300, 3)),
    )
    assert shift["psi_max"] > 0.05
    assert shift["wasserstein_mean"] > 0.4

    p_noise = np.clip(rng.uniform(0.005, 0.03, size=2000), 1e-6, 1 - 1e-6)
    strata = rng.choice(["2016Q1", "2016Q2", "2016Q3", "2016Q4"], size=2000)
    boot = stage03.paired_bootstrap_comparison(y_nat, p_noise, p_recovered, strata=strata, n_boot=200)
    assert boot["delta_ap_obs_B_minus_A"] > 0.0
    assert len(boot["delta_ap_ci95"]) == 2


def test_stage03_notebook_structure_and_isolation() -> None:
    nb_path = REPO_ROOT / "notebooks" / "03_protocol_validation.ipynb"
    assert nb_path.exists()
    raw = nb_path.read_text(encoding="utf-8")
    lower = raw.lower()
    assert "c:\\users" not in lower and "onedrive" not in lower

    s2_sha = hashlib.sha256((REPO_ROOT / "src" / "stage02.py").read_bytes()).hexdigest()
    s3_sha = hashlib.sha256((REPO_ROOT / "src" / "stage03.py").read_bytes()).hexdigest()
    assert s2_sha in raw
    assert s3_sha in raw

    nb = json.loads(raw)
    assert nb["nbformat"] == 4
    for cell in nb["cells"]:
        if cell["cell_type"] == "code":
            assert cell["outputs"] == []
            assert cell["execution_count"] is None
            ast.parse("".join(cell["source"]))
