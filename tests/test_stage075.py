from pathlib import Path
from types import SimpleNamespace
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
import stage03
from stage075_features import financial, matrices, operations, quantum, prep


def tiny():
    rng=np.random.default_rng(31)
    idx=pd.Index([f"loan{i}" for i in range(800)])
    x=pd.DataFrame(rng.uniform(1,4,(800,len(prep.NUM))),index=idx,columns=prep.NUM)
    for k in prep.CAT:
        x[k]=rng.choice(["a","b"],len(x))
    q=pd.Series(np.repeat(["2016Q1","2016Q2","2016Q3","2016Q4"],200),index=idx)
    return SimpleNamespace(raw=x,y=pd.Series(rng.binomial(1,.32,len(x)),index=idx),q=q,parts={"assessment":idx[-150:]})


@pytest.mark.parametrize("n",[4,6])
def test_quantum_reference(n):
    x=np.random.default_rng(n).normal(size=(3,n))
    frozen,_=stage03.numpy_qfm_noncommuting(x,n)
    np.testing.assert_allclose(quantum(x,{}),frozen,atol=1e-12)


@pytest.mark.parametrize("n,layers,entangle",[(4,1,False),(4,2,True),(6,2,False),(6,1,True)])
def test_quantum_pennylane(n,layers,entangle):
    import pennylane as qml
    cfg=dict(layers=layers,entangle=entangle,bias=.3,rz=.8,rx=1.4,reload=.6,stride=2)
    theta=np.random.default_rng(1).normal(size=(2,n))
    @qml.qnode(qml.device("default.qubit",wires=n))
    def circuit(row):
        for layer in range(layers):
            a=row*(1 if layer==0 else .6)
            for j in range(n): qml.RY(a[j]+.3,wires=j)
            if entangle:
                for j in range(n): qml.CNOT(wires=[j,(j+1)%n])
            for j in range(n): qml.RZ(.8*a[(j+1)%n],wires=j)
            for j in range(n): qml.RX(1.4*a[j],wires=j)
            if entangle:
                for j in range(n): qml.CNOT(wires=[(j+1)%n,(j+2)%n])
        pairs = [(0,2),(1,3),(0,1)] if n==4 else [(0,2),(1,3),(2,4),(3,5),(0,4)]
        return [qml.expval(qml.Z(j)) for j in range(n)]+[qml.expval(qml.Z(i)@qml.Z(j)) for i,j in pairs]
    np.testing.assert_allclose(quantum(theta,cfg),[circuit(a) for a in theta],atol=1e-11)


def test_financial_units():
    x=tiny().raw.iloc[:2].copy()
    x["original_amount"],x["loan_term"],x["oeir"]=1200,12,[0,12]
    derived=financial(x)
    np.testing.assert_allclose(derived.payment,[100,12/(1-1.01**-12)])
    assert derived.index.equals(x.index)


def test_focal_derivatives():
    import torch
    from stage075_models import focal
    a=torch.tensor([-2.,.3,3.],dtype=torch.float64,requires_grad=True)
    y=torch.tensor([0.,1.,0.],dtype=torch.float64)
    for g in [0.,.5,2.]:
        assert torch.autograd.gradcheck(lambda z:focal(z,y,g),a)
        assert torch.autograd.gradgradcheck(lambda z:focal(z,y,g),a)
    assert torch.allclose(focal(a,y),torch.nn.functional.binary_cross_entropy_with_logits(a,y))


def test_temporal_guard_and_leakage(tmp_path):
    from stage075_search import Run,folds
    d=tiny()
    r=Run(d,tmp_path,{})
    cfg=dict(rep={"arm":"hybrid","selector":"tree","alpha":.5},model=dict(family="logistic",l1_ratio=0.,C=.1,weight=1))
    groups=folds(d,3,cfg["rep"],1,1)
    assert d.q.loc[groups["fit"]].max()<d.q.loc[groups["eval"]].min()
    assert groups["hist"].difference(groups["fit"]).empty and groups["cal"].intersection(groups["fit"]).empty
    arrays,_=matrices(d,groups,cfg["rep"],1)
    d.y.loc[groups["eval"]]=1-d.y.loc[groups["eval"]]
    other,_=matrices(d,groups,cfg["rep"],1)
    for k in arrays: np.testing.assert_allclose(arrays[k],other[k])
    with pytest.raises(ValueError,match="Q4"): r.evaluate(cfg,4)
    result,p=r.evaluate(cfg,3)
    assert result["raw"]["n"]==200 and p.shape==(200,2)


def test_search_checkpoint_and_zip(tmp_path):
    from stage075_search import Run,independent
    from stage075_colab import package,base
    run=Run(tiny(),tmp_path,{})
    r=independent(run,1,False)
    assert r["status"]=="complete"
    assert independent(run,1,False)["trials"]==r["trials"]
    assert base.read_bundle(package(tmp_path,1,r))["status"]=="complete"


@pytest.mark.parametrize("task,arm",[(5,"hybrid"),(6,"classic"),(7,"hybrid"),(8,"spline"),
                                      (8,"gam"),(8,"ebm"),(8,"ebm_pair"),(9,"hybrid"),(10,"focal")])
def test_model_entry_points(task,arm,tmp_path):
    import optuna
    from stage075_models import settings
    from stage075_search import Run
    trial=optuna.create_study(sampler=optuna.samplers.RandomSampler(seed=7)).ask()
    cfg=settings(task,arm,trial)
    if "trees" in cfg["model"]: cfg["model"]["trees"]=4
    result,p=Run(tiny(),tmp_path,{}).evaluate(cfg,2)
    assert np.isfinite(p).all() and result["raw"]["n"]==200


def test_gated_ensemble_and_locked_consolidation(tmp_path,monkeypatch):
    import stage075_colab as c
    from stage075_search import Run
    from stage075_models import ARMS
    d=tiny()
    run=Run(d,tmp_path,{})
    # Tiny aggregates stand in for the eleven independent searches.
    # Preserve representation labels, selectors and class/weight factor names.
    reports={}
    for t,arms in ARMS.items():
        selected,trials,stable={},{},{}
        for arm in arms:
            role="hybrid" if arm=="hybrid" else "classic"
            cfg=dict(model=dict(family="logistic",C=.1,l1_ratio=0.,weight=1.,gamma=0.),
                     rep=dict(arm=role,derived=False))
            selected[arm]=dict(config=cfg,device="cpu",trial=0)
            met={v:dict(AP=.4,Brier=.2) for v in ("raw","sigmoid")}
            trials[arm]=[dict(scores=met)]
            stable[arm]=[dict(result=met)]
        reports[t]=dict(selected=selected,trials=trials,stability=stable)
    ens=c.ensemble(run,reports)
    ens["inputs"]={str(t):c.base.signature(r) for t,r in reports.items()}
    reports[12]=ens
    monkeypatch.setattr(c,"historical",lambda:{"M1":reports[1]["selected"]["original"]})
    res=c.final(run,reports,{})
    assert res["status"]=="complete" and res["factors"]
    archive=c.package(tmp_path,13,res)
    assert len(c.base.read_bundle(archive)["metrics"])==len(res["metrics"])
    with pytest.raises(RuntimeError,match="Q4"):
        c.final(run,reports,{"different":True})


def test_interrupted_study_resumes_at_uncommitted_trial(tmp_path):
    from stage075_search import search_arm
    calls=[]
    class ToyRun:
        def evaluate(self,cfg,quarter,device):
            calls.append(cfg["rep"]["selector"])
            if len(calls)==2: raise KeyboardInterrupt()
            return {"raw":{"AP":.2,"Brier":.1}},None
    with pytest.raises(KeyboardInterrupt): search_arm(ToyRun(),2,"selected",3,"cpu",tmp_path)
    rows=search_arm(ToyRun(),2,"selected",3,"cpu",tmp_path)
    assert calls==["pca","mi","mi","l1"]
    assert [r["number"] for r in rows]==[0,1,2]
