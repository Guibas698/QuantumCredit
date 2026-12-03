from pathlib import Path
import sys
import numpy as np
import pandas as pd
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
import stage07 as s
import stage07_colab as runner
from test_stage06 import small


@pytest.fixture
def experiment(small,tmp_path):
    data,groups = small
    data.q = pd.Series(["2016Q1"]*30+["2016Q2"]*30+["2016Q3"]*30+["2016Q4"]*54,index=data.raw.index)
    return s.Experiment(data,tmp_path,{})


@pytest.mark.parametrize("rep",sorted(set(s.MODELS.values())))
def test_causal_cache_and_frozen_equivalence(experiment,rep):
    e = experiment
    arrays = e.features(rep,s.E2,.5,e.groups)
    train = e.data.raw.loc[e.data.dev]
    ref = s.pipeline(rep,s.E2,.5,s.SEED).fit(train)
    s.prep.frozen.set_adaptation_history(ref,train.iloc[60:90])
    x = e.data.raw.loc[e.groups["assessment"]]
    np.testing.assert_allclose(ref.transform(x),arrays["assessment"])
    log = next(iter(e.logs.values()))
    assert log["key"]["history"]==s.prep.membership(train.index[60:90])
    if rep!="classical":
        assert "saturation" in log["diagnostics"]
    assert e.features(rep,s.E2,.5,e.groups)["fit"].shape==arrays["fit"].shape


def test_temporal_guard(experiment):
    e = experiment
    with pytest.raises(ValueError):
        s.history_ids(e.data,e.groups["assessment"])
    with pytest.raises(ValueError):
        e.features("classical",s.E2,.5,dict(fit=e.data.dev,selection=e.data.dev))


def test_branches_evaluation_and_delayed(experiment):
    e = experiment
    for mode in ["static","causal_full",s.E2,"transductive_batch"]:
        result = s.evaluate(e,"hybrid_qfm_nc",mode,.5,s.MATCHED,"logistic","cpu")
        assert result["raw"]["n"]==18
        assert (result["mean_abs_probability_change"]==0)==(mode=="static")
    assert runner.delayed()["eligible_rows"]==8


def test_selection_and_interaction():
    rows = [dict(state="complete",result={"AP":ap,"Brier":b},spec=dict(alpha=a,params=s.MATCHED))
            for ap,b,a in [(1,.5,.75),(.8,.1,.5),(.8,.1,.25)]]
    assert s.winner(rows,.01)["alpha"]==.25
    metrics = {k:{v:dict(AP=i,Brier=i) for v in ["raw","sigmoid"]}
               for i,k in enumerate(["M4","M2","M1","R4a","R5a","R7a","M3"])}
    row = runner.contrasts(metrics)[6]
    assert row["AP"]==-5 and row["Brier"]==5


def test_references_and_incomplete():
    _,_,ctx = runner.references()
    assert len(ctx["stage06"])==9
    with pytest.raises(ValueError):
        runner.consolidation([],ctx)


def test_consolidation_accepts_only_published_inputs_and_equal_evidence():
    current = dict(provenance=dict(commit="reader",train_sha="a"),splits={"dev":"b"})
    for commit in runner.INPUT_REVISIONS:
        actual = dict(current,provenance=dict(current["provenance"],commit=commit))
        assert runner.compatible_input(actual,current)
        assert not runner.compatible_input(dict(actual,splits={}),current)
        assert not runner.compatible_input(dict(actual,provenance=dict(actual["provenance"],train_sha="z")),current)
    assert not runner.compatible_input(current,current)


def test_export_consolidation_with_archived_colab_inputs(tmp_path):
    paths = sorted(runner.ARCHIVES.glob("07*/*.zip"))
    inputs = [p for p in paths if p.stem.removeprefix("QuantumCredit_07_") in runner.KINDS]
    if len(inputs) != len(runner.KINDS):
        pytest.skip("Requer os dez ZIPs individuais arquivados")
    _, _, ctx = runner.references()
    report = runner.consolidation(inputs, ctx)
    report.update(kind="consolidation", summary="Teste de exportação")
    exported = runner.base.read_bundle(runner.bundle(tmp_path, report))
    keys = {(row["design"], row["model"], row["variant"]) for row in exported["metrics"]}
    assert len(keys) == len(exported["metrics"]) == 44
    assert ("optimized", "M1", "raw") in keys and ("optimized", "M3", "sigmoid") in keys
    assert len(exported["contrasts"]) == 28
