"""Testes do protocolo congelado v1.1 (Tarefa 03.9): equivalência de tratamento e inferência confirmatória."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

import stage03  # noqa: E402
import stage03_frozen_protocol as fp  # noqa: E402

NUM_COLS = ["credit_score", "debt_to_income", "oloan_to_value", "oeir"]
CAT_COLS = ["loan_purpose"]


def _synthetic_frame(n: int, shift: float, seed: int) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    return pd.DataFrame({
        "credit_score": rng.normal(690 + 10 * shift, 25, size=n),
        "debt_to_income": rng.normal(37 + shift, 7, size=n),
        "oloan_to_value": rng.normal(80, 10, size=n),
        "oeir": rng.normal(3.9 + shift, 0.45, size=n),
        "loan_purpose": rng.choice(["purc", "cash", "noca"], size=n),
    })


def test_damped_moments_matches_angular_encoder_rule() -> None:
    rng = np.random.default_rng(1)
    x_tr, x_hist = rng.normal(0, 1, (400, 6)), rng.normal(1.8, 1.9, (300, 6))
    enc = stage03.AdaptiveAngularEncoder(n_components=4, mode="causal_damped", alpha=0.5).fit(x_tr)
    enc.update_reference_covariates(x_hist)
    z = enc.pca_.transform(x_hist)
    mu_ref, sd_ref = enc._effective_moments(z)
    mu_fp, sd_fp = fp.damped_moments(enc.mu0_, enc.sigma0_, enc.ref_mu_, enc.ref_sigma_, "causal_damped", 0.5)
    assert np.allclose(mu_ref, mu_fp, atol=1e-12) and np.allclose(sd_ref, sd_fp, atol=1e-12)


def test_linear_standardizer_static_is_identity_and_adapts_only_numeric() -> None:
    rng = np.random.default_rng(2)
    x = np.hstack([rng.normal(0, 1, (300, 3)), rng.integers(0, 2, (300, 2)).astype(float)])
    hist = np.hstack([rng.normal(2.0, 1.6, (200, 3)), rng.integers(0, 2, (200, 2)).astype(float)])
    static = fp.AdaptiveLinearStandardizer(n_adapt=3, mode="static").fit(x)
    assert np.allclose(static.transform(hist), hist, atol=1e-12)
    damped = fp.AdaptiveLinearStandardizer(n_adapt=3, mode="causal_damped", alpha=0.5).fit(x)
    damped.update_reference_covariates(hist)
    out = damped.transform(hist)
    assert np.array_equal(out[:, 3:], hist[:, 3:])  # indicadores categóricos nunca adaptados
    assert not np.allclose(out[:, :3], hist[:, :3])
    # Deslocamento limitado: |alpha * clip(delta)| <= 0.5 * 1.5 desvios
    assert np.all(np.abs(out[:, :3].mean(0) - (hist[:, :3].mean(0) - 0.75 * static.sigma0_)) < 0.8)


@pytest.mark.parametrize("adaptation", ["static", "causal_damped"])
def test_isodimensional_budget_across_hybrids_and_controls(adaptation: str) -> None:
    df = _synthetic_frame(160, 0.0, 3)
    dims = {}
    for rep in fp.NONLINEAR_REPRESENTATIONS:
        pipe = fp.build_factorial_feature_pipeline(NUM_COLS, CAT_COLS, rep, adaptation, n_qubits=4, force_numpy=True)
        dims[rep] = pipe.fit_transform(df).shape[1]
    base = fp.build_factorial_feature_pipeline(NUM_COLS, CAT_COLS, "classical", adaptation).fit_transform(df).shape[1]
    assert set(dims.values()) == {base + 2 * 4 - 1}


def test_history_propagates_identically_to_all_adaptive_branches() -> None:
    df_tr, df_hist, df_eval = _synthetic_frame(220, 0.0, 4), _synthetic_frame(150, 1.5, 5), _synthetic_frame(90, 1.6, 6)
    expected = {"classical": 1, "hybrid_qfm_nc": 2, "hybrid_rbf": 2, "hybrid_poly": 2, "hybrid_exact_1l": 2, "hybrid_qfm_noent": 2}
    angles, linear_out = [], []
    for rep, n_expected in expected.items():
        pipe = fp.build_factorial_feature_pipeline(NUM_COLS, CAT_COLS, rep, "causal_damped", n_qubits=4, alpha=0.5, force_numpy=True)
        pipe.fit(df_tr)
        log = fp.set_adaptation_history(pipe, df_hist)
        assert len(log) == n_expected and all(e["n_historico"] == 150 for e in log)
        prep_out = pipe.named_steps["prep"].transform(df_eval)
        if rep == "classical":
            linear_out.append(pipe.named_steps["linear"].transform(prep_out))
        else:
            union = pipe.named_steps["union"]
            linear_out.append(union.transformer_list[0][1].transform(prep_out))
            angles.append(union.transformer_list[1][1].named_steps["ang"].transform(prep_out))
    # Todos os controles adaptativos recebem EXATAMENTE os mesmos ângulos e o mesmo ramo linear que M4
    for a in angles[1:]:
        assert np.allclose(a, angles[0], atol=1e-12)
    for lo in linear_out[1:]:
        assert np.allclose(lo, linear_out[0], atol=1e-12)
    # Variante de sensibilidade "somente angular" adapta apenas o ramo não linear
    ang_only = fp.build_factorial_feature_pipeline(NUM_COLS, CAT_COLS, "hybrid_qfm_nc", "causal_damped",
                                                   adapt_linear_branch=False, n_qubits=4, force_numpy=True).fit(df_tr)
    assert [e["componente"] for e in fp.set_adaptation_history(ang_only, df_hist)] == ["AdaptiveAngularEncoder"]
    static = fp.build_factorial_feature_pipeline(NUM_COLS, CAT_COLS, "hybrid_qfm_nc", "static", n_qubits=4, force_numpy=True).fit(df_tr)
    assert fp.set_adaptation_history(static, df_hist) == []


def test_history_update_never_changes_fitted_classifier() -> None:
    df_tr, df_hist = _synthetic_frame(240, 0.0, 7), _synthetic_frame(120, 2.0, 8)
    y = (np.random.default_rng(9).uniform(size=240) < 0.15).astype(int)
    model = Pipeline([
        ("feat", fp.build_factorial_feature_pipeline(NUM_COLS, CAT_COLS, "hybrid_qfm_nc", "causal_damped", n_qubits=4, force_numpy=True)),
        ("clf", LogisticRegression(max_iter=500)),
    ]).fit(df_tr, y)
    coef = model.named_steps["clf"].coef_.copy()
    fp.set_adaptation_history(model, df_hist)
    assert np.array_equal(coef, model.named_steps["clf"].coef_)


def test_oriented_contrasts_and_interaction_sign() -> None:
    ap = {"M1": 0.030, "M2": 0.031, "M3": 0.032, "M4": 0.036}
    br = {"M1": 0.0140, "M2": 0.0139, "M3": 0.0138, "M4": 0.0134}
    inter = fp.CONFIRMATORY_CONTRASTS["C5_interacao_(M4-M3)-(M2-M1)"]
    assert fp.oriented_contrast(ap, inter, "average_precision") == pytest.approx((0.036 - 0.032) - (0.031 - 0.030))
    # Brier: menor é melhor -> melhoria = (B3 - B4) - (B1 - B2) = 0.0004 - 0.0001 > 0
    assert fp.oriented_contrast(br, inter, "brier_score") == pytest.approx(0.0003)
    assert fp.oriented_contrast(br, {"M2": 1, "M1": -1}, "brier_score") > 0


def test_bootstrap_contrasts_holm_and_classification() -> None:
    rng = np.random.default_rng(10)
    n = 3000
    logit = rng.normal(-4.0, 1.0, n)
    p_true = 1 / (1 + np.exp(-logit))
    y = (rng.uniform(size=n) < p_true).astype(int)
    noisy = 1 / (1 + np.exp(-(logit + rng.normal(0, 1.5, n))))
    probs = {"M1": noisy, "M2": noisy, "M3": noisy, "M4": p_true, "R4a": noisy, "R5a": noisy, "R7a": noisy}
    strata = rng.choice(["2018Q2", "2018Q3", "2018Q4"], size=n)
    res = fp.paired_bootstrap_contrasts(y, probs, fp.CONFIRMATORY_CONTRASTS, strata=strata, n_boot=150, seed=11)
    assert len(res) == 16
    res = fp.apply_holm_to_results(res)
    by = {(r["contraste"], r["metrica"]): r for r in res}
    c2_ap = by[("C2_adaptacao_hibrida_M4_vs_M3", "average_precision")]
    assert c2_ap["estimativa"] > 0 and c2_ap["ic95"][0] > 0
    c1_ap = by[("C1_adaptacao_classica_M2_vs_M1", "average_precision")]
    assert c1_ap["estimativa"] == 0.0 and c1_ap["rejeita_H0_holm"] is False

    holm = fp.holm_bonferroni({"a": 0.01, "b": 0.04, "c": 0.03, "d": 0.005})
    assert holm["d"]["rejeita_H0"] and holm["a"]["rejeita_H0"]
    assert not holm["c"]["rejeita_H0"] and not holm["b"]["rejeita_H0"]  # 0.03 > 0.05/2
    assert holm["b"]["p_holm"] >= holm["c"]["p_holm"] >= holm["a"]["p_holm"]

    margins = {"average_precision": 0.002, "brier_score": 0.00001}
    up = {"estimativa": 0.004, "ic95": [0.001, 0.007], "rejeita_H0_holm": True}
    down = {"estimativa": -0.0001, "ic95": [-0.0002, -0.00005], "rejeita_H0_holm": True}
    flat_ni = {"estimativa": 0.0, "ic95": [-0.000005, 0.000005], "rejeita_H0_holm": False}
    flat_wide = {"estimativa": 0.0, "ic95": [-0.01, 0.01], "rejeita_H0_holm": False}
    assert fp.classify_contrast_outcome(up, up, margins)["categoria"] == "superioridade_em_ambas"
    assert fp.classify_contrast_outcome(up, down, margins)["categoria"].startswith("conflito")
    out = fp.classify_contrast_outcome(up, flat_ni, margins)
    assert out["criterio_de_sucesso_atendido"] and "com_nao_inferioridade" in out["categoria"]
    # Ausência de significância NÃO é equivalência: IC largo => inconclusivo
    assert fp.classify_contrast_outcome(flat_wide, flat_wide, margins)["categoria"] == "inconclusivo"
    assert fp.tost_equivalence([-0.001, 0.001], 0.002) and not fp.tost_equivalence([-0.003, 0.001], 0.002)


def test_margins_from_internal_validation() -> None:
    m = fp.derive_margins_from_internal_validation(0.0348, 0.0144, 0.01413, 0.01421)
    assert m["average_precision"] == pytest.approx(0.00204)
    assert m["brier_score"] == pytest.approx(0.000008)
    with pytest.raises(ValueError):
        fp.derive_margins_from_internal_validation(0.01, 0.02, 0.0142, 0.0141)


def test_freeze_manifest_integrity_and_config_consistency() -> None:
    import hashlib
    import json

    cfg = json.loads((REPO_ROOT / "configs" / "stage03_experimental_protocol.json").read_text(encoding="utf-8"))
    manifest = json.loads((REPO_ROOT / "configs" / "stage03_protocol_freeze_manifest.json").read_text(encoding="utf-8"))

    assert cfg["protocol_id"] == fp.PROTOCOL_VERSION == manifest["protocol_id"]
    assert cfg["sampling"]["primary_scale"] == "TRAIN_completo"
    assert cfg["sampling"]["scale_analysis_train_sizes"] == [25000, 50000]
    assert cfg["quantum_architectures"]["primary_qubits"] == 6
    assert cfg["quantum_architectures"]["ablation_qubits"] == 4
    assert cfg["quantum_architectures"]["excluded_from_main_grid_qubits"] == [8]
    assert cfg["statistical_inference"]["confirmatory_family_F1"]["n_hypotheses"] == 16
    assert cfg["statistical_inference"]["non_significance_is_not_equivalence"] is True
    assert manifest["external_predictive_metrics_consulted"] is False
    assert manifest["stage04_started"] is False

    for rel, info in manifest["frozen_files"].items():
        fp_target = REPO_ROOT / rel
        assert fp_target.exists(), f"Arquivo congelado ausente: {rel}"
        assert hashlib.sha256(fp_target.read_bytes()).hexdigest() == info["sha256"], f"Hash divergente em {rel}"
        assert fp_target.stat().st_size == info["bytes"], f"Tamanho divergente em {rel}"

