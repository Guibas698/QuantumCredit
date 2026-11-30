from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
import stage06 as s


@pytest.fixture
def small():
    rng=np.random.default_rng(33)
    keys=pd.Index([f"K{i:03}" for i in range(144)],name="loanref")
    x=pd.DataFrame(rng.normal(size=(len(keys),len(s.prep.NUM))),columns=s.prep.NUM,index=keys)
    for col in s.prep.CAT:
        x[col]=rng.choice(["x","y"],len(keys))
    groups={"fit":keys[:90],"selection":keys[90:108],"calibration":keys[108:126],"assessment":keys[126:]}
    y=pd.Series(np.arange(len(keys))%2,index=keys)
    return SimpleNamespace(raw=x,y=y,dev=groups["fit"],parts={k:v for k,v in groups.items() if k!="fit"},
        split_hashes={k:s.prep.membership(v) for k,v in groups.items()}),groups


@pytest.mark.parametrize("kind",s.REPS)
def test_frozen_map_and_cache(tmp_path,small,kind,monkeypatch):
    data,groups=small
    arrays,rec=s.cache_arrays(tmp_path,data,kind,s.SEED,groups,{"test":1})
    rep,n=s.REPS[kind]
    model=s.prep.frozen.build_factorial_feature_pipeline(s.prep.NUM,s.prep.CAT,
        representation=rep,n_qubits=n,seed=s.SEED,force_numpy=True)
    model.fit(data.raw.loc[groups["fit"]])
    np.testing.assert_allclose(model.transform(data.raw.loc[groups["assessment"]]),arrays["assessment"],atol=1e-9)
    monkeypatch.setattr(s,"representation",lambda *a:pytest.fail("Cache válido recalculado"))
    _,warm=s.cache_arrays(tmp_path,data,kind,s.SEED,groups,{"test":1})
    assert warm["hashes"]==rec["hashes"]


def test_order_and_corruption(tmp_path,small):
    data,groups=small
    matrices,a=s.cache_arrays(tmp_path,data,"pca_control",s.SEED,groups,{})
    del matrices
    p=next(tmp_path.glob("*/assessment.npy"));p.write_bytes(b"bad")
    _,b=s.cache_arrays(tmp_path,data,"pca_control",s.SEED,groups,{})
    assert a["hashes"]==b["hashes"]
    _,alt=s.cache_arrays(tmp_path,data,"pca_control",s.SEED,dict(groups,fit=groups["fit"][::-1]),{})
    assert a["key"]!=alt["key"]


def test_assessment(small,tmp_path):
    data,groups=small
    matrices,_=s.cache_arrays(tmp_path,data,"quantum_only",s.SEED,groups,{})
    out=s.assess(data,groups,matrices,s.base.CFG["logistic_reference"],"quantum_only",tmp_path,{})
    assert len(out["oof_cache"])==3
    assert out["sigmoid"]["n"]==18 and 0<=out["raw"]["roc_auc"]<=1
    assert "calibration_slope" in out["sigmoid"]


def test_reject_incomplete_consolidation(tmp_path):
    with pytest.raises(ValueError,match="oito"):
        s.consolidate([],tmp_path)


def test_experiment_and_consolidation(tmp_path,small,monkeypatch):
    data,groups=small
    data.q=pd.Series("2016Q4",index=data.raw.index)
    data.q.loc[data.dev]="2016Q1"
    spec,refs=s.closure.verify_inputs()
    spec={**spec,"splits":data.split_hashes}
    monkeypatch.setattr(s.closure,"verify_inputs",lambda:(spec,refs))
    monkeypatch.setattr(s.base,"TrainData",lambda cache:data)
    monkeypatch.setattr(s.base,"grid",lambda kind:[s.base.CFG["logistic_reference"]])
    monkeypatch.setitem(s.prep.PROTOCOL["sampling"],"scale_analysis_train_sizes",[70])
    monkeypatch.setattr(s.base,"SEEDS",[s.SEED])
    out=tmp_path/"out"
    paths=[s.run(kind,tmp_path,out) for kind in s.REPS]
    monkeypatch.setattr(s.base,"fit",lambda *a:pytest.fail("Treino na consolidação"))
    report=s.base.read_bundle(s.consolidate(paths,out))
    assert set(report["selected"])==set(s.REPS)
