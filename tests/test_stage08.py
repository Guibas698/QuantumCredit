"""Suíte de validação automatizada da Etapa 08 (Seção 14):
- Travas de execução externa e integridade do manifesto / 14 artefatos da 07.5;
- Ausência de vazamento temporal;
- Maturidade estrita dos rótulos (OOT 2018Q1 -> OOU 2019Q3-Q4);
- Alinhamento por contrato das probabilidades;
- Correção dos contrastes (incluindo interação C5 para AP e Brier);
- Correção estatística v1.2 e paridade exata das métricas otimizadas (PresortedScorer) contra referência;
- Paridade da representação stage075 enxuta e simulação Kraus de ruído quântico;
- Integridade dos caches (sem dados individuais em ZIPs) e retomada após interrupção;
- Compatibilidade entre os 12 notebooks e consolidação sem retreinamento.
"""
from __future__ import annotations

import ast
import json
from pathlib import Path
import shutil
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import average_precision_score, brier_score_loss

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import stage03  # noqa: E402
import stage075_features as features075  # noqa: E402
import stage08 as s  # noqa: E402
import stage08_analysis as analysis  # noqa: E402
import stage08_colab as colab  # noqa: E402


def _make_private_fixture(base_dir: Path, n_per_quarter: int = 72, seed: int = 15) -> Path:
    private = base_dir / "stage08_private"
    rng = np.random.default_rng(seed)
    for part, year in s.prep.CONFIG["years"].items():
        ids = [f"F{year % 100:02}Q{q}{i:06}" for q in range(1, 5) for i in range(n_per_quarter)]
        idx = pd.Index(ids, name="loanref")
        x = pd.DataFrame(rng.uniform(2.0, 7.0, (len(idx), len(s.prep.NUM))), index=idx, columns=s.prep.NUM)
        for c in s.prep.CAT:
            x[c] = np.where(np.arange(len(x)) % 2, "a", "b")
        x["quarter"] = s.prep.data.extract_quarters(idx.to_series())
        s.prep.write_table(x, private / "features" / f"{part}.parquet")
        y_vals = ((np.arange(len(idx)) % 5) == 0).astype(int)
        s.prep.write_table(pd.DataFrame({"dflag": y_vals}, index=idx), private / "outcomes" / f"{part}.parquet")
    return private


# 1. Travas de execução externa e verificação dos 14 artefatos da Etapa 07.5
def test_gate_and_manifest(tmp_path: Path) -> None:
    with pytest.raises(PermissionError):
        s.main("M4", tmp_path / "unopened")
    with pytest.raises(PermissionError):
        colab.run_notebook_task("08_01_final_training", tmp_path / "unopened2", authorized=False)
    with pytest.raises(PermissionError):
        colab.colab_entry("08_03_oot_static", s.ROOT, authorized=False)
    assert not (tmp_path / "unopened").exists()
    assert not (tmp_path / "unopened2").exists()
    assert s.verify() == s.KEY
    assert len(s.PLAN["stage075_inventory"]) == 14
    assert "docs/reports/PARECER_HOMOLOGACAO_ETAPA_07_5.md" in s.PLAN["sources"]
    assert s.PLAN["margins"]["primary"] == s.prep.read_json(s.ROOT / s.PLAN["margin_file"])["primary"]
    assert s.PLAN["margins"]["primary"]["average_precision"] == pytest.approx(0.0021637807535738363, rel=0, abs=1e-18)
    assert s.PLAN["margins"]["primary"]["brier_score"] == pytest.approx(0.0000108321018820131, rel=0, abs=1e-18)

    # Verifica simetria estrita de todos os braços controlled_*
    controlled = {k: v for k, v in s.PLAN["models"].items() if k.startswith("controlled_")}
    assert len(controlled) >= 15
    for k, spec in controlled.items():
        assert spec["family"] == "logistic", k
        assert spec["params"] == {"C": 0.1, "class_weight": None, "l1_ratio": 0}, k


# 2. Alinhamento das probabilidades e pareamento por contrato
def test_model_to_private_pairing_on_fixture(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    private = _make_private_fixture(tmp_path, n_per_quarter=90)
    monkeypatch.setattr(s, "prepare", lambda _: private)
    for name in ("M1", "controlled_M4", "explore_04_classic"):
        s.unit(tmp_path, name, s.PRIMARY, "full")
        frame = analysis.load(tmp_path, name, "OOT", analysis.PRIMARY_Q)
        assert len(frame) == 270 and frame.raw.between(0, 1).all()
        assert frame.sigmoid.between(0, 1).all()
        meta = s.prep.read_json(s.directory(tmp_path) / name / f"full_{s.PRIMARY}" / "metrics.json")
        coh = meta["cohorts"]["OOT_2018Q2_Q4_confirmatory"]["raw"]
        assert "f1_at_train_threshold" in coh
        assert "pr" in coh and "reliability" in coh
        assert "solver_convergence" in meta["train"]
        assert "final_feature_extraction_seconds" in meta["train"]["timings"]

    # Corrupção do Parquet deve ser rejeitada pelo verificador SHA-256
    p = s.directory(tmp_path) / "M1" / f"full_{s.PRIMARY}" / "predictions.parquet"
    with p.open("ab") as f:
        f.write(b"corrupt")
    with pytest.raises(ValueError, match="divergentes"):
        analysis.load(tmp_path, "M1", "OOT", analysis.PRIMARY_Q)


# 3. Prevenção de vazamento temporal e maturidade estrita dos rótulos
def test_temporal_leakage_and_label_maturity(tmp_path: Path) -> None:
    private = _make_private_fixture(tmp_path, n_per_quarter=60, seed=42)

    # Janelas de histórico causal: OOS=None, 2018Q1=TRAIN 2016Q4, 2018Q2=OOT 2018Q1, 2019Q1=OOT 2018Q4
    assert s.prep.history_source("OOS", "2016Q3") is None
    assert s.prep.history_source("OOT", "2018Q1") == ("TRAIN", "2016Q4")
    assert s.prep.history_source("OOT", "2018Q2") == ("OOT", "2018Q1")
    assert s.prep.history_source("OOU", "2019Q1") == ("OOT", "2018Q4")
    assert s.prep.history_source("OOU", "2019Q4") == ("OOU", "2019Q3")

    # Maturidade de rótulos: rejeita 2019Q1/2019Q2 e datas anteriores a 2019-07-01
    for invalid_q, invalid_dt in [("2019Q1", "2019-07-01"), ("2019Q2", "2019-07-01"), ("2019Q3", "2019-06-30")]:
        with pytest.raises(ValueError):
            s.prep.matured_update(private, "OOU", invalid_q, invalid_dt)
    x_mat, y_mat = s.prep.matured_update(private, "OOU", "2019Q3", "2019-07-01")
    assert len(x_mat) == 60 and all(idx.startswith("F18Q1") for idx in x_mat.index)
    assert len(y_mat) == 60

    # Perturbar violentamente OOT 2018Q3-Q4 e todos os desfechos externos NÃO pode alterar treino nem OOT 2018Q2!
    tr1 = s.train_model_artifact(private, s.PLAN["models"]["controlled_M4"], s.PRIMARY, "full")
    p1, _, _, _ = s.score_external_partitions(private, tr1, parts=["OOT"], with_adaptation_diagnostics=False)
    p1_q2 = p1.loc[p1["quarter"].eq("2018Q2"), "raw"].to_numpy()

    oot_feat = pd.read_parquet(private / "features" / "OOT.parquet")
    oot_feat.loc[oot_feat["quarter"].isin(["2018Q3", "2018Q4"]), s.prep.NUM[0]] = 1e7
    s.prep.write_table(oot_feat, private / "features" / "OOT.parquet")
    oot_y = pd.read_parquet(private / "outcomes" / "OOT.parquet")
    oot_y["dflag"] = 1 - oot_y["dflag"]
    s.prep.write_table(oot_y, private / "outcomes" / "OOT.parquet")

    tr2 = s.train_model_artifact(private, s.PLAN["models"]["controlled_M4"], s.PRIMARY, "full")
    p2, _, _, _ = s.score_external_partitions(private, tr2, parts=["OOT"], with_adaptation_diagnostics=False)
    p2_q2 = p2.loc[p2["quarter"].eq("2018Q2"), "raw"].to_numpy()
    np.testing.assert_allclose(p1_q2, p2_q2, atol=1e-13)


# 4. Validação das métricas otimizadas (PresortedScorer) contra referência e contrastes/v1.2
def test_presorted_scorer_contrasts_and_v12_statistics() -> None:
    rng = np.random.default_rng(202699)
    n = 2400
    logits = rng.normal(-4.1, 0.9, size=n)
    p_true = 1.0 / (1.0 + np.exp(-logits))
    y = (rng.uniform(size=n) < p_true).astype(int)
    p_tied = np.round(p_true, 3)
    p_const = np.full(n, 0.014)

    for probs in (p_true, p_tied, p_const):
        scorer = analysis.PresortedScorer(y, probs)
        for _ in range(8):
            idx = rng.integers(0, n, size=n)
            cnt = np.bincount(idx, minlength=n)
            fast_res = scorer.score_counts(cnt, n)
            assert fast_res["average_precision"] == pytest.approx(float(average_precision_score(y[idx], probs[idx])), abs=1e-14)
            assert fast_res["brier_score"] == pytest.approx(float(brier_score_loss(y[idx], probs[idx])), abs=1e-14)

    # Paridade exata de fast_paired_bootstrap_contrasts contra stage03_frozen_protocol.paired_bootstrap_contrasts
    p_base = np.clip(1.0 / (1.0 + np.exp(-(logits + rng.normal(0, 1.1, size=n)))), 1e-6, 1 - 1e-6)
    probs_map = {"M1": p_base, "M2": p_base, "M3": p_base, "M4": p_true, "R4a": p_tied, "R5a": p_base, "R7a": p_base}
    strata = rng.choice(["2018Q2", "2018Q3", "2018Q4"], size=n)

    fast_rows = analysis.fast_paired_bootstrap_contrasts(
        y, probs_map, s.prep.frozen.CONFIRMATORY_CONTRASTS, strata=strata, n_boot=60, seed=77
    )
    ref_rows = s.prep.frozen.paired_bootstrap_contrasts(
        y, probs_map, s.prep.frozen.CONFIRMATORY_CONTRASTS, strata=strata, n_boot=60, seed=77
    )
    for fr, rr in zip(fast_rows, ref_rows, strict=True):
        assert fr["contraste"] == rr["contraste"] and fr["metrica"] == rr["metrica"]
        assert fr["estimativa"] == pytest.approx(rr["estimativa"], abs=1e-13)
        assert fr["p_valor_bilateral"] == pytest.approx(rr["p_valor_bilateral"], abs=1e-13)
        np.testing.assert_allclose(fr["ic95"], rr["ic95"], atol=1e-13)

    # Verifica sentido da interação C5 e que ausência de significância é classificada como inconclusivo (não equivalência)
    idx_pd = pd.Index([f"L{i}" for i in range(n)], name="loanref")
    series_map = {k: pd.Series(v, index=idx_pd) for k, v in probs_map.items()}
    conf = s.inference.confirmatory(pd.Series(y, index=idx_pd), series_map, pd.Series(strata, index=idx_pd), s.PLAN["margins"])
    assert conf["primary"]["C1_adaptacao_classica_M2_vs_M1"]["category"] in ("inconclusivo", "nao_inferioridade_em_ambas")
    assert conf["primary"]["C1_adaptacao_classica_M2_vs_M1"]["success"] is False
    assert conf["primary"]["C5_interacao_(M4-M3)-(M2-M1)"]["metrics"]["average_precision"]["estimate"] > 0
    assert conf["primary"]["C5_interacao_(M4-M3)-(M2-M1)"]["metrics"]["brier_score"]["estimate"] > 0


# 5. Paridade da representação stage075 enxuta (sem linhas individuais) e simulação Kraus de ruído quântico
def test_stage075_slim_representation_and_kraus_noise() -> None:
    rng = np.random.default_rng(123)
    n_fit, n_eval, n_hist = 140, 50, 45
    all_n = n_fit + n_eval + n_hist
    idx = pd.Index([f"id{i}" for i in range(all_n)], name="loanref")
    raw = pd.DataFrame(rng.uniform(2.0, 6.0, (all_n, len(s.prep.NUM))), index=idx, columns=s.prep.NUM)
    for c in s.prep.CAT:
        raw[c] = np.where(np.arange(all_n) % 2, "a", "b")
    y_all = pd.Series((rng.uniform(size=all_n) < 0.2).astype(int), index=idx)

    fit_ids, eval_ids, hist_ids = idx[:n_fit], idx[n_fit : n_fit + n_eval], idx[n_fit + n_eval :]
    rep_cfg = {"arm": "hybrid", "derived": True, "selector": "pca", "alpha": 0.5}
    slim_rep = s.Stage075FittedRepresentation(rep_cfg, seed=202603)
    mat_fit_slim = slim_rep.fit_transform(raw.loc[fit_ids], y_all.loc[fit_ids])
    mat_eval_slim, _ = slim_rep.transform(raw.loc[eval_ids], raw.loc[hist_ids])
    assert not hasattr(slim_rep, "x_fit_num_") and not hasattr(slim_rep, "z_fit_")

    groups = {"fit": fit_ids, "cal": fit_ids[:2], "eval": eval_ids, "hist": hist_ids}
    ref_mats, _ = features075.matrices(SimpleNamespace(raw=raw, y=y_all.loc[fit_ids]), groups, rep_cfg, 202603)
    np.testing.assert_allclose(mat_fit_slim, ref_mats["fit"], atol=1e-12)
    np.testing.assert_allclose(mat_eval_slim, ref_mats["eval"], atol=1e-12)

    # Kraus density-matrix simulator: noiseless == statevector exato; ruído reduz pureza Tr(rho^2) < 1
    angles = rng.uniform(-1.5, 1.5, size=(24, 4))
    sv_obs, _ = stage03.numpy_qfm_noncommuting(angles, n_qubits=4, entangle=True)
    dm_ideal, st_ideal = analysis.simulate_noisy_qfm_nc_kraus(angles, n_qubits=4, channel="noiseless", noise_level=0.0)
    np.testing.assert_allclose(dm_ideal, sv_obs, atol=1e-12)
    assert st_ideal["mean_purity_tr_rho2"] == pytest.approx(1.0, abs=1e-6)

    for ch in ("depolarizing", "phase_damping", "amplitude_damping"):
        dm_noisy, st_noisy = analysis.simulate_noisy_qfm_nc_kraus(angles, n_qubits=4, channel=ch, noise_level=0.03)
        assert dm_noisy.shape == sv_obs.shape and np.all(np.abs(dm_noisy) <= 1.0 + 1e-12)
        assert st_noisy["mean_purity_tr_rho2"] < 0.99
    dm_shots, _ = analysis.simulate_noisy_qfm_nc_kraus(angles, n_qubits=4, channel="noiseless", shots=512, seed=9)
    assert dm_shots.shape == sv_obs.shape and np.max(np.abs(dm_shots - dm_ideal)) < 0.35


# 6. Integridade de caches, retomada e consolidação completa sem retreinamento
def test_cache_resume_and_retrain_free_consolidation(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    private = _make_private_fixture(tmp_path, n_per_quarter=40, seed=99)
    monkeypatch.setattr(colab, "_prepare_selected_partitions", lambda root, parts: private)

    # Reduz temporariamente grupos e réplicas na fixture leve para exercitar o fluxo completo 08_01..08_12 -> 08_10 em poucos segundos
    mini_groups = {
        "core_static": ["R0", "M1", "M3", "controlled_M1", "controlled_M3", "controlled_R4s", "controlled_R5s", "controlled_R6s", "controlled_R7s"],
        "core_adaptive": ["M2", "M4", "R4a", "R5a", "R7a", "controlled_M2", "controlled_M4", "controlled_R4a", "controlled_R5a", "controlled_R6a", "controlled_R7a"],
        "ablation": ["M2_E0", "M2_E1", "M4_E0", "M4_E1", "M4ang"],
        "exploratory_075": ["explore_04_classic", "explore_04_trig"],
        "delayed_update_targets": ["M1", "M3", "controlled_M1", "controlled_M4"],
    }
    mini_schedules = {m: [["full", s.PRIMARY]] for grp in mini_groups.values() for m in grp}
    monkeypatch.setitem(s.PLAN, "model_groups", mini_groups)
    monkeypatch.setattr(s, "PLAN", {**s.PLAN, "model_groups": mini_groups, "schedules": mini_schedules})
    monkeypatch.setattr(colab, "PLAN", s.PLAN)
    monkeypatch.setitem(s.inference.CONFIG, "bootstrap_replicates", 30)
    monkeypatch.setitem(
        s.PLAN,
        "quantum_noise_sensitivity",
        {
            **s.PLAN["quantum_noise_sensitivity"],
            "train_subsample_n": 64,
            "eval_subsample_n": 64,
            "qubits": [4],
            "channels": {"noiseless": [0.0], "depolarizing": [0.02]},
            "finite_shots": [256],
        },
    )

    # Executa 08_01 e verifica que o artefato ajustado não armazena linhas individuais de TRAIN e é reutilizado na retomada
    z01 = colab.run_notebook_task("08_01_final_training", tmp_path, authorized=True)
    rep01, raw01 = colab.read_verified_zip(z01)
    assert rep01["status"] == "complete"
    sample_joblib = s.trained_artifact_path(tmp_path, "M1", "full", s.PRIMARY)
    import joblib

    slim_loaded = joblib.load(sample_joblib)
    assert "train_num_ref" not in slim_loaded and "train_q4_hist" not in slim_loaded

    # Retomada: proíbe novo treino — `ensure_trained_artifact` deve ler do checkpoint existente sem chamar `train_model_artifact`
    monkeypatch.setattr(s, "train_model_artifact", lambda *a, **kw: (_ for _ in ()).throw(AssertionError("Retreinamento indevido!")))
    for tk in (
        "08_02_oos_retrospective",
        "08_03_oot_static",
        "08_04_oot_adaptive",
        "08_05_oou_static",
        "08_06_oou_adaptive",
        "08_07_adaptation_ablation",
        "08_08_delayed_supervised_update",
        "08_09_statistical_inference",
    ):
        zp = colab.run_notebook_task(tk, tmp_path, authorized=True)
        r_tk, f_tk = colab.read_verified_zip(zp)
        assert r_tk["status"] == "complete"
        assert not any(name.endswith(".parquet") for name in f_tk)

    # Restaura train_model_artifact apenas para 08_11 (que treina seus próprios candidatos exploratórios) e roda 08_11 + 08_12
    monkeypatch.undo()
    monkeypatch.setattr(colab, "_prepare_selected_partitions", lambda root, parts: private)
    monkeypatch.setattr(s, "PLAN", {**s.PLAN, "model_groups": mini_groups, "schedules": mini_schedules, "quantum_noise_sensitivity": {
        **s.PLAN["quantum_noise_sensitivity"], "train_subsample_n": 64, "eval_subsample_n": 64, "qubits": [4],
        "channels": {"noiseless": [0.0], "depolarizing": [0.02]}, "finite_shots": [256],
    }})
    monkeypatch.setattr(colab, "PLAN", s.PLAN)
    colab.run_notebook_task("08_11_exploratory_075", tmp_path, authorized=True)
    colab.run_notebook_task("08_12_quantum_noise_sensitivity", tmp_path, authorized=True)

    # Remove completamente os dados privados individuais ANTES da consolidação 08_10 para provar zero acesso a dados brutos e zero retreinamento!
    shutil.rmtree(private)
    z10 = colab.run_notebook_task("08_10_consolidation", tmp_path, authorized=True)
    assert z10.name == "QuantumCredit_08_consolidation.zip"
    rep10, files10 = colab.read_verified_zip(z10)
    assert rep10["status"] == "complete"
    assert "STAGE_08_REPORT.md" in files10
    assert "tabelas/inferencia_confirmatoria_F1.csv" in files10
    assert "graficos/forest_plot_confirmatorio_F1.png" in files10
    assert len(rep10["research_questions"]) == 5


# 7. Validação estrutural e de segurança dos 12 notebooks da Etapa 08
@pytest.mark.parametrize("task_key", list(s.PLAN["notebooks"].keys()))
def test_stage08_notebooks_structure_and_gate(task_key: str) -> None:
    nb_rel = s.PLAN["notebooks"][task_key]["file"]
    nb_path = s.ROOT / nb_rel
    assert nb_path.exists(), f"Notebook ausente: {nb_rel}"
    raw = nb_path.read_text(encoding="utf-8")
    low = raw.lower()
    assert "c:\\users" not in low and "c:/users" not in low and "onedrive" not in low
    assert "AUTHORIZED_BY_MAIN_CONVERSATION = False" in raw
    assert s.KEY in raw

    nb = json.loads(raw)
    assert nb["nbformat"] == 4
    code_blocks = []
    for cell in nb["cells"]:
        src = "".join(cell["source"])
        if cell["cell_type"] == "code":
            assert cell["outputs"] == []
            assert cell["execution_count"] is None
            ast.parse(src, filename=f"{nb_rel}:{cell['id']}")
            code_blocks.append(src)
    joined = "\n".join(code_blocks)
    assert "pip" in joined
    assert "stage08.verify()" in joined
    assert f"task_key='{task_key}'" in joined
