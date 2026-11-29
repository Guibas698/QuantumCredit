import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1] / "src"))
import stage05 as s


def test_spaces():
    assert len(s.grid("logistic"))==48
    for p in s.grid("logistic"):
        m=s.estimator("logistic",p,s.SEED,"cpu")
        assert m.solver==("lbfgs" if p["l1_ratio"]==0 else "saga")
    xs=s.grid("xgboost")
    assert 100<=len(xs)<=200 and len({s.signature(p) for p in xs})==len(xs)
    assert xs==s.grid("xgboost")


def test_checkpoint(tmp_path):
    spec={"seed":5}
    def fail():
        raise ValueError("interrupção simulada")
    assert s.checkpoint(tmp_path,spec,fail)["state"]=="error"
    result=s.checkpoint(tmp_path,spec,lambda:{"ok":True})
    assert result["attempts"][0]["state"]=="error"
    assert s.checkpoint(tmp_path,spec,fail)==result
    path=next(tmp_path.glob("*.json"))
    path.write_text(path.read_text().replace('"ok": true','"ok": false'))
    with pytest.raises(ValueError,match="Hash"):
        s.checkpoint(tmp_path,spec,fail)


def test_selection():
    def row(c,ap,b):
        return {"state":"complete","spec":{"params":{"C":c}},
                "result":{"folds":{"selection":{"AP":ap,"Brier":b}}}}
    rows=[row(1,.75,.09),row(.1,.75,.092),row(10,.99,.11)]
    assert s.choose(rows,.005)=={"C":.1}
    with pytest.raises(ValueError): s.choose(rows,float("nan"))


def test_budget_cpu_fallback(monkeypatch):
    def trial(k,p,seed,device,mats):
        if device=="cuda":
            raise ValueError("CUDA indisponível")
    monkeypatch.setattr(s,"trial",trial)
    assert s.plan("xgboost",None,True)["device"]=="cpu"


@pytest.fixture
def train_cache(tmp_path,monkeypatch):
    rng=np.random.default_rng(83)
    private=tmp_path/"stage04_private"
    ids=pd.Index([f"F16Q{q}{i:06}" for q in range(1,5) for i in range(240)],name="loanref")
    x=pd.DataFrame(rng.normal(size=(len(ids),len(s.prep.NUM))),columns=s.prep.NUM,index=ids)
    for c in s.prep.CAT:
        x[c]=rng.choice(["a","b","c"],len(ids))
    x["quarter"]=s.prep.data.extract_quarters(ids.to_series())
    y=(x.iloc[:,0]+rng.normal(0,.35,len(ids))>0).astype("int8").rename("dflag")
    s.prep.write_table(x,private/"features/TRAIN.parquet")
    s.prep.write_table(y.to_frame(),private/"outcomes/TRAIN.parquet")
    def accept(part,*args,**kwargs):
        assert part=="TRAIN"
    monkeypatch.setattr(s.prep,"prepare_partition",accept)
    monkeypatch.setitem(s.prep.PROTOCOL["sampling"],"scale_analysis_train_sizes",[400])
    return tmp_path


def test_fold_roles(train_cache):
    d=s.TrainData(train_cache)
    all_roles=[d.dev,*d.parts.values()]
    assert sum(map(len,all_roles))==len(set().union(*all_roles))==len(d.y)
    assert all(d.q.loc[i].eq("2016Q4").all() for i in d.parts.values())
    assert set(d.q.loc[d.dev])=={"2016Q1","2016Q2","2016Q3"}
    _,_,v=d.matrices(["selection"])
    assert list(v)==["selection"] and len(v["selection"][1])==len(d.parts["selection"])


def test_end_to_end(train_cache,monkeypatch):
    pytest.importorskip("xgboost")
    monkeypatch.setattr(s,"SEEDS",[s.SEED])
    original=s.grid
    def tiny(k):
        if k=="logistic": return [s.CFG["logistic_reference"]]
        if k=="xgboost": return [dict(original(k)[0],n_estimators=3,max_depth=2)]
        return original(k)
    monkeypatch.setattr(s,"grid",tiny)
    out=train_cache/"out"
    zips=[s.run_model(k,train_cache,out) for k in s.MODELS]
    assert all(s.read_bundle(p)["status"]=="complete" for p in zips)
    cal=s.calibrate(train_cache,out,zips)
    monkeypatch.setattr(s,"fit",lambda *a: pytest.fail("Consolidação treinou um modelo"))
    final=s.read_bundle(s.consolidate([*zips,cal],out))
    assert set(final["selected"])==set(s.MODELS)
    with pytest.raises(ValueError):
        s.consolidate([*zips,zips[0]],out)
