"""Testes unitários leves e matemáticos da Etapa 02 (execução local rápida).

Nota científica: dados artificiais são empregados aqui EXCLUSIVAMENTE para validar
propriedades matemáticas, regras de classificação de atributos, tratamento de sentinelas
e ausência de vazamento nos pipelines, jamais como substitutos de dados reais nos relatórios.
"""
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

import stage02  # noqa: E402


def test_spec_integrity_and_selective_sizes() -> None:
    spec = stage02.load_spec()
    assert set(spec.keys()) == {"TRAIN", "OOS", "OOT", "OOU"}
    total_selective_comp = sum(v["compactado"] for v in spec.values())
    total_zip_bytes = spec["TRAIN"]["zip_bytes_totais"] + spec["OOU"]["zip_bytes_totais"]
    assert total_selective_comp < 45 * 2**20  # < 45 MiB seletivo vs > 1 GiB integral
    assert total_zip_bytes > 1000 * 2**20
    assert spec["TRAIN"]["colunas"] == 1468
    assert spec["OOU"]["colunas"] == 1517


def test_attribute_taxonomy_and_leakage_rules() -> None:
    assert stage02.classify_attribute("Credit_Score")["classe_taxonomia"] == "A"
    assert stage02.classify_attribute("Credit_Score")["elegivel_modelo_inicial"] is True

    servicer = stage02.classify_attribute("servicer_wells_fargo")
    assert servicer["classe_taxonomia"] == "B"
    assert servicer["elegivel_modelo_inicial"] is False

    geo = stage02.classify_attribute("postalcode_902")
    assert geo["classe_taxonomia"] == "A"
    assert geo["elegivel_modelo_inicial"] is False
    assert "redlining" in geo["risco_proxy_sensivel"]

    loan_id = stage02.classify_attribute("Loanref")
    assert loan_id["classe_taxonomia"] == "C"
    assert loan_id["elegivel_modelo_inicial"] is False

    org_yr = stage02.classify_attribute("Orgination_year")
    assert org_yr["classe_taxonomia"] == "C"
    assert org_yr["elegivel_modelo_inicial"] is False

    target = stage02.classify_attribute("DFlag")
    assert target["classe_taxonomia"] == "D"
    assert target["elegivel_modelo_inicial"] is False

    unknown = stage02.classify_attribute("mystery_future_field")
    assert unknown["classe_taxonomia"] == "E"
    assert unknown["elegivel_modelo_inicial"] is False


def test_quarter_extraction_and_validation() -> None:
    s = pd.Series(["F16Q1000001", "F16Q4999999", "F18Q2123456", "F19Q3000100"])
    q = stage02.extract_quarters(s)
    assert q.tolist() == ["2016Q1", "2016Q4", "2018Q2", "2019Q3"]

    with pytest.raises(ValueError):
        stage02.extract_quarters(pd.Series(["INVALID_ID"]))


def test_sentinel_cleaning_and_origination_reconstruction() -> None:
    df = pd.DataFrame({
        "credit_score": [680, 9999, 999, 710],
        "debt_to_income": [35, 999, 42, np.inf],
        "oloan_to_value": [80, 95, 999, 75],
        "cloan_to_value": [80, 95, 90, 999],
        "original_amount": [200000, 150000, 300000, 250000],
        "oeir": [3.75, 4.10, 3.90, 4.25],
        "mortgage_insurance": [0, 25, 999, 12],
        "loan_term": [360, 360, 180, 360],
        "number_of_units": [1, 99, 2, 1],
        "single_borrower": [1, 0, 99, 1],
        "is_loan_purpose_purc": [1, 0, 0, 0],
        "is_loan_purpose_cash": [0, 1, 0, 0],
    })
    clean, num_cols, cat_cols = stage02.reconstruct_origination_frame(df)
    assert "credit_score" in num_cols
    assert "loan_purpose" in cat_cols
    assert clean["credit_score"].isna().tolist() == [False, True, True, False]
    assert clean["debt_to_income"].isna().tolist() == [False, True, False, True]
    assert clean["mortgage_insurance"].isna().tolist() == [False, False, True, False]
    assert clean["number_of_units"].isna().tolist() == [False, True, False, False]
    assert clean["loan_purpose"].tolist() == ["purc", "cash", "other_or_missing", "other_or_missing"]


def test_oof_threshold_and_classifier_evaluation_no_validation_leakage() -> None:
    rng = np.random.default_rng(stage02.SEED)
    x_tr = pd.DataFrame({
        "credit_score": rng.normal(660, 35, size=180),
        "debt_to_income": rng.normal(38, 8, size=180),
        "loan_purpose": rng.choice(["purc", "cash", "noca"], size=180),
    })
    logits_tr = -2.2 + 0.03 * (650 - x_tr["credit_score"]) + 0.04 * (x_tr["debt_to_income"] - 38)
    probs_tr = 1.0 / (1.0 + np.exp(-logits_tr))
    y_tr = (rng.uniform(size=180) < probs_tr).astype(int)
    y_tr[:12] = 1  # garante positivos suficientes no teste unitário

    x_va = pd.DataFrame({
        "credit_score": rng.normal(660, 35, size=90),
        "debt_to_income": rng.normal(38, 8, size=90),
        "loan_purpose": rng.choice(["purc", "cash", "unseen_cat"], size=90),
    })
    y_va = np.zeros(90, dtype=int)
    y_va[:10] = 1

    factory = lambda: Pipeline([
        ("prep", stage02.build_preprocessor(["credit_score", "debt_to_income"], ["loan_purpose"])),
        ("clf", LogisticRegression(max_iter=500, random_state=stage02.SEED)),
    ])
    # Mudar y_va não pode alterar o limiar escolhido em x_tr/y_tr
    thr_1 = stage02.select_threshold_oof_train_only(factory, x_tr, y_tr, seed=stage02.SEED)
    rec, preds = stage02.evaluate_binary_classifier("UnitLR", factory, x_tr, y_tr, x_va, y_va, seed=stage02.SEED)
    assert np.isclose(rec["limiar_oof_treino"], thr_1)
    assert len(preds) == 90
    assert 0.0 <= rec["roc_auc"] <= 1.0
    assert 0.0 <= rec["average_precision"] <= 1.0


@pytest.mark.parametrize("n_qubits,layers", [(4, 1), (4, 2), (6, 1), (6, 2)])
def test_quantum_feature_map_mathematics(n_qubits: int, layers: int) -> None:
    qmap = stage02.build_quantum_feature_map(n_qubits=n_qubits, layers=layers, force_numpy=True)
    res = stage02.validate_quantum_mathematics(n_qubits=n_qubits, layers=layers, qmap=qmap)
    assert res["dimensao_saida"] == 2 * n_qubits - 1
    assert res["identidade_zero_ok"] is True
    assert res["identidade_cascata_pi_ok"] is True
    assert res["consistencia_individual_vs_lote65_ok"] is True
    assert res["max_valor_esperado_abs"] <= 1.0 + 1e-10
    assert res["colunas_constantes_teste"] == 0


def test_classical_nonlinear_controls_shapes() -> None:
    rng = np.random.default_rng(stage02.SEED)
    tr = rng.uniform(-1.0, 1.0, size=(32, 4))
    va = rng.uniform(-1.0, 1.0, size=(16, 4))
    ctrls = stage02.build_classical_nonlinear_controls(tr, va, seed=stage02.SEED)
    assert ctrls["trig_classico"][0].shape == (32, 11)
    assert ctrls["trig_classico"][1].shape == (16, 11)
    assert ctrls["rbf_aleatorio"][0].shape == (32, 7)
    assert ctrls["polinomial_grau2"][0].shape[0] == 32
