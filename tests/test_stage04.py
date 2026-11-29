"""Testes leves da interface de preparação e das fronteiras temporais."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import stage04 as s


@pytest.fixture
def store(tmp_path):
    rng = np.random.default_rng(221)
    for part, year in s.CONFIG["years"].items():
        quarters = [f"{year}Q{i}" for i in range(1, 5) for _ in range(9)]
        idx = pd.Index([f"{part}{i}" for i in range(36)], name="loanref")
        x = pd.DataFrame(rng.normal(size=(36, len(s.NUM))), columns=s.NUM, index=idx)
        x.iloc[0, 1] = np.nan
        x.iloc[18:27, 0] = 1e-12
        for name in s.CAT:
            x[name] = ["a", "b", "c"] * 9 + ["unseen"] * 9
        x["quarter"] = quarters
        s.write_table(x, tmp_path / "features" / f"{part}.parquet")
        y = pd.DataFrame({"dflag": np.arange(36) % 2}, index=idx)
        s.write_table(y, tmp_path / "outcomes" / f"{part}.parquet")
    return tmp_path


def test_partition_cache_integrity(tmp_path, monkeypatch):
    part = "TRAIN"
    raw = tmp_path / "immutable.sas"
    raw.write_bytes(b"test fixture")
    spec = dict(s.data.SPEC[part], linhas_cabecalho=12)
    monkeypatch.setitem(s.data.SPEC, part, spec)
    names = s.AUDIT[part]["parquet_core"]["lista_colunas_core"]
    core = pd.DataFrame(0., index=range(12), columns=names)
    core["loanref"] = [f"F16Q{i // 3 + 1}{i:05}" for i in range(12)]
    core.loc[0, "credit_score"] = s.data.SPECIAL_SENTINELS["credit_score"][0]
    core.loc[1, "is_loan_purpose_purc"] = 1
    private = tmp_path / "private"
    path = tmp_path / "parquet" / "TRAIN_core.parquet"
    path.parent.mkdir()
    core.to_parquet(path, index=False)
    rec = {"sas": {"sha256_membro_extraido": s.data.sha256_file(raw)},
           "parquet_core": {"parquet_sha256": s.data.sha256_file(path), "lista_colunas_core": names}}
    monkeypatch.setitem(s.AUDIT, part, rec)
    monkeypatch.setattr(s.data, "acquire_partition", lambda *a, **kw: (raw, {"origem": spec}))
    calls = []
    def build(*args, **kwargs):
        calls.append(kwargs["force"])
        return path, rec["parquet_core"]
    monkeypatch.setattr(s.data, "build_core_parquet", build)
    s.prepare_partition(part, tmp_path, private)
    x = s.select_rows(private, part)
    assert pd.isna(x.iloc[0]["credit_score"]) and x.iloc[1]["loan_purpose"] == "purc"
    s.prepare_partition(part, tmp_path, private)
    assert calls == [False]
    (private / "features/TRAIN.parquet").write_bytes(b"broken")
    s.prepare_partition(part, tmp_path, private)
    assert len(calls) == 2
    pd.testing.assert_frame_equal(x, s.select_rows(private, part))
    raw.write_bytes(b"altered")
    with pytest.raises(ValueError, match="hash"):
        s.prepare_partition(part, tmp_path, private)


def test_freeze():
    assert s.verify_freeze() == "quantumcredit-stage03-protocol-v1.1"


@pytest.mark.parametrize("bad", ["loanref", "quarter", "dflag", "delinquency", "servicer_id", "state"])
def test_forbidden(store, bad):
    x, _ = s.train_fold(store)
    with pytest.raises(ValueError):
        s.check_features(x.assign(**{bad: 0}))


def test_fold_and_order(store):
    x, y = s.train_fold(store)
    v = s.select_rows(store, "TRAIN", ["2016Q4"])
    assert x.index.equals(y.index) and not x.index.intersection(v.index).size
    assert y.tolist() == [i % 2 for i in range(27)]
    model = s.fit_features(store, "classical")
    prep = model.named_steps["prep"].named_transformers_
    assert "unseen" not in prep["cat"]["ohe"].categories_[0]
    np.testing.assert_allclose(prep["num"]["imputer"].statistics_, x[s.NUM].median())
    t = s.transform(model, v)
    assert t.index.equals(v.index) and t.shape[1] == s.transform(model, x).shape[1]
    with pytest.raises(ValueError):
        s.train_fold(store, "OOT")
    with pytest.raises(ValueError):
        s.fit_features(store, "classical", "transductive_batch")


def test_sample(store):
    x, _ = s.train_fold(store)
    a = s.natural_sample(x.index, 18, 202603)
    assert a.equals(s.natural_sample(x.index, 18, 202603))
    assert not a.equals(s.natural_sample(x.index, 18, 202613))
    assert a.equals(x.index[x.index.isin(a)]) and a.is_unique


def test_histories(store):
    m = s.fit_features(store, "classical", "causal_damped", scope="final")
    for bad in [("OOT","2018Q2"), ("OOT","2018Q3"), ("OOS","2016Q4")]:
        with pytest.raises(ValueError):
            s.for_cohort(m, store, "OOT", "2018Q2", source=bad)
    retrospective, rec = s.for_cohort(m, store, "OOS", "2016Q1")
    assert rec["history"] == "TRAIN_fit"
    assert not retrospective.named_steps["linear"].history_updated_
    with pytest.raises(ValueError):
        s.for_cohort(retrospective, store, "OOT", "2018Q2")
    with pytest.raises(ValueError):
        s.for_cohort(m, store, "TRAIN", "2016Q4")
    assert s.history_source("OOT","2018Q1") == ("TRAIN","2016Q4")
    assert s.history_source("OOU","2019Q1") == ("OOT","2018Q4")
    path = store / "features/OOT.parquet"
    x = pd.read_parquet(path)
    s.write_table(x.loc[x.quarter != "2018Q1"], path)
    with pytest.raises(ValueError, match="ausente"):
        s.for_cohort(m, store, "OOT", "2018Q2")


def test_maturity(store):
    for part, q, date in [("OOU","2019Q3","2019-06-30"),("OOT","2018Q1","2019-07-01"),
                          ("OOU","2019Q2","2019-04-01"),("OOU","2019Q3","2019-10-01")]:
        with pytest.raises(ValueError):
            s.matured_update(store, part, q, date)
    x, y = s.matured_update(store, "OOU","2019Q3","2019-07-01")
    assert len(x) == 9 and x.index.equals(y.index)
    assert x.index.tolist() == [f"OOT{i}" for i in range(9)]


def test_controls_and_quantum_receive_identical_angles(store):
    x = s.select_rows(store, "TRAIN", ["2016Q4"])
    reference = None
    for rep in s.frozen.NONLINEAR_REPRESENTATIONS:
        base = s.fit_features(store, rep, "causal_damped", force_numpy=True)
        model, rec = s.for_cohort(base, store, "TRAIN", "2016Q4")
        assert rec["ordered_sha256"] == s.membership(s.select_rows(store,"TRAIN",["2016Q3"]).index)["ordered_sha256"]
        assert [c["n_historico"] for c in rec["components"]] == [9, 9]
        branch = dict(model["union"].transformer_list)["nonlinear"]
        angles = branch["ang"].transform(model["prep"].transform(x))
        if reference is None:
            reference = angles
        np.testing.assert_allclose(angles, reference)
        assert s.transform(model, x).shape[1] == model["prep"].transform(x).shape[1] + 11


@pytest.mark.parametrize("failure", ["overlap", "reordered"])
def test_audit_rejects_bad_keys(store, monkeypatch, failure):
    monkeypatch.setitem(s.PROTOCOL, "sampling", {"scale_analysis_train_sizes": [],
        "internal_development_rows_2016Q1_Q3": 27, "internal_validation_rows_2016Q4": 9})
    assert s.audit_splits(store)["splits"]["TRAIN"]["all"]["n"] == 36
    if failure == "overlap":
        for folder in ("features","outcomes"):
            path = store / folder / "OOS.parquet"
            x = pd.read_parquet(path)
            x.index = pd.Index([f"TRAIN{i}" for i in range(36)], name="loanref")
            s.write_table(x, path)
    else:
        path = store / "outcomes/OOS.parquet"
        s.write_table(pd.read_parquet(path).iloc[::-1], path)
    with pytest.raises(ValueError, match="desalinhamento"):
        s.audit_splits(store)
