import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"src"))
import inference_v1_2 as v


def test_both_manifests():
    assert v.prep.verify_freeze().endswith("v1.1")
    manifest = json.loads((ROOT/"configs/statistical_amendment_v1_2_manifest.json").read_bytes())
    for name,entry in manifest["files"].items():
        data=(ROOT/name).read_bytes().replace(b"\r\n",b"\n")
        assert len(data)==entry["bytes"] and hashlib.sha256(data).hexdigest()==entry["sha256"]


@pytest.mark.parametrize("bad",[np.nan,np.inf,-np.inf])
def test_nonfinite(bad):
    with pytest.raises(ValueError): v._margins(bad,.2,.1,.2)
    with pytest.raises(ValueError): v._pvalues(.1,[bad],.01)
    with pytest.raises(ValueError): v._pvalues(bad,[0],.01)
    with pytest.raises(ValueError): v._pvalues(0,[0],bad)
    with pytest.raises(ValueError): v._probabilities(pd.Series([bad]),pd.RangeIndex(1))


def test_margins():
    r=v._margins(.4,.2,.1,.2)
    assert r["primary"]==pytest.approx(dict(zip(v.METRICS,[.02,.01])))
    assert r["sensitivity"]["0.05"]["brier_score"]==pytest.approx(.005)
    with pytest.raises(ValueError): v._margins(.4,.4,.1,.2)
    with pytest.raises(ValueError): v._pvalues(0,[0],0)


def test_shifted_boundary_and_directions():
    # Mesmo erro centrado, três posições em relação à fronteira -0.1.
    errors=np.array([-.02,-.01,0,.01,.02])
    for obs,expected in [(-.1,4/6),(-.13,1),(-.07,1/6)]:
        _,p=v._pvalues(obs,obs+errors,.1)
        assert p==pytest.approx(expected)


def test_two_holm_families():
    margin=dict.fromkeys(v.METRICS,.01)
    keys=[(c,m) for c in v.CONTRASTS for m in v.METRICS]
    obs=dict.fromkeys(keys,0.)
    draws={k:np.zeros(2000) for k in keys}
    # NI nominalmente significativa (~0,02) falha no primeiro limiar de Holm.
    for k in keys:
        draws[k][:39]=.02
    out=v._decisions(obs,draws,margin)
    for r in out.values():
        assert r["category"]=="inconclusivo"
        for m in r["metrics"].values():
            assert m["noninferiority"]["p"]<.025 and not m["noninferiority"]["rejeita_H0"]
            assert m["noninferiority"]["limiar"]<=.025
    del draws[keys[0]]
    with pytest.raises(ValueError): v._decisions(obs,draws,margin)


def test_outcomes():
    def row(e,s,n):
        return {"estimate":e,"superiority":{"rejeita_H0":s},"noninferiority":{"rejeita_H0":n}}
    for a,b,want in [(row(1,1,1),row(-.1,1,1),("conflito",False)),
                     (row(1,1,1),row(.1,0,1),("superioridade_com_nao_inferioridade",True)),
                     (row(1,1,1),row(.1,0,0),("superioridade_isolada",False)),
                     (row(1,1,1),row(.1,1,1),("superioridade_em_ambas",True)),
                     (row(0,0,1),row(0,0,1),("nao_inferioridade_em_ambas",False))]:
        assert v.classify(dict(zip(v.METRICS,[a,b])))==want


def test_paired_api_uses_same_draws(monkeypatch):
    # Rótulos e probabilidades artificiais para testar a implementação matemática.
    monkeypatch.setitem(v.CONFIG,"bootstrap_replicates",4)
    y=pd.Series([0,1]*6)
    q=pd.Series(np.repeat(["2018Q2","2018Q3","2018Q4"],4))
    p={k:pd.Series(np.linspace(.1,.9,len(y))) for w in v.CONTRASTS.values() for k in w}
    with pytest.raises(ValueError,match="Registro"):
        v.confirmatory(y,p,q,{})
    out=v._paired_results(y,p,q,dict.fromkeys(v.METRICS,.01))
    assert len(out["primary"])==8 and set(out["exploratory_sensitivity"])=={"0.05","0.15"}
    for r in out["primary"].values():
        assert all(m["estimate"]==0 for m in r["metrics"].values())
    p["M1"]=p["M1"].iloc[::-1]
    with pytest.raises(ValueError,match="ordem"):
        v._paired_results(y,p,q,dict.fromkeys(v.METRICS,.01))
