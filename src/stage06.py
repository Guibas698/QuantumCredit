"""Representações estáticas em TRAIN. Caches de características são privados."""
from pathlib import Path
from time import perf_counter
from importlib.metadata import version
import io
import json
import zipfile

import numpy as np
import pandas as pd
from filelock import FileLock
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (roc_auc_score, log_loss, precision_score, recall_score,
                             precision_recall_curve)
from sklearn.model_selection import StratifiedKFold

import stage03
import stage05 as base
import stage05_closure as closure

prep = base.prep
CFG = prep.read_json(base.ROOT / "configs/stage06_static.json")
REPS = CFG["representations"]
SEED = base.SEED


class TimedMap(TransformerMixin, BaseEstimator):
    def __init__(self, mapping):
        self.mapping = mapping

    def fit(self, x, y=None):
        self.mapping.fit(x)
        self.seconds_ = 0.
        return self

    def transform(self, x):
        start = perf_counter()
        values = self.mapping.transform(x)
        self.seconds_ += perf_counter() - start
        return values


def representation(kind, seed):
    rep, qubits = REPS[kind]
    model = prep.frozen.build_factorial_feature_pipeline(prep.NUM, prep.CAT, representation=rep,
        adaptation="static", n_qubits=qubits, seed=seed, force_numpy=True)
    key = "map" if rep == "quantum_only" else "union__nonlinear__map"
    mapping = model.get_params(deep=True).get(key)
    if mapping is not None:
        if "batch_size" in mapping.get_params():
            mapping.set_params(batch_size=CFG["batch"])
        model.set_params(**{key:TimedMap(mapping)})
    return model, key


def cache_arrays(folder, data, kind, seed, groups, context):
    key = dict(context=context, representation=kind, architecture=REPS[kind], seed=seed,
               groups={k:prep.membership(v) for k,v in groups.items()})
    folder = folder / base.signature(key)
    folder.mkdir(parents=True, exist_ok=True)
    meta = folder / "features.json"
    with FileLock(str(folder / "write.lock")):
        if meta.exists():
            rec = base.unpack(prep.read_json(meta))
            if rec["key"] == key and all((folder / f"{k}.npy").exists() and
                    prep.data.sha256_file(folder / f"{k}.npy") == sha for k,sha in rec["hashes"].items()):
                return {k:np.load(folder/f"{k}.npy",mmap_mode="r") for k in groups}, rec
        model, map_key = representation(kind, seed)
        hashes = {}
        start = perf_counter()
        for k in ["fit", *(k for k in groups if k != "fit")]:
            frame = prep.check_features(data.raw.loc[groups[k]])
            values = model.fit_transform(frame) if k=="fit" else model.transform(frame)
            if not np.isfinite(values).all() or values.shape[0] != len(frame):
                raise ValueError("Características inválidas")
            if k=="fit":
                dimension = values.shape[1]
                rep, n = REPS[kind]
                linear = model["prep"].transform(frame.iloc[:1]).shape[1]
                expected = n if rep=="pca_linear" else 2*n-1 + (0 if rep=="quantum_only" else linear)
                if dimension != expected:
                    raise ValueError("Dimensão divergente do protocolo")
            elif values.shape[1] != dimension:
                raise ValueError("Dimensão divergente entre folds")
            dest = folder/f"{k}.npy"
            temp = folder/f"{k}.part.npy"
            np.save(temp,values,allow_pickle=False)
            temp.replace(dest)
            hashes[k] = prep.data.sha256_file(dest)
        mapping = model.get_params(deep=True).get(map_key)
        rec = dict(key=key, dimension=dimension, hashes=hashes, extraction_and_cache_seconds=perf_counter()-start,
                   map_seconds=mapping.seconds_ if mapping is not None else None)
        base.checked_json(meta,rec)
        return {k:np.load(folder/f"{k}.npy",mmap_mode="r") for k in groups}, rec


def raw_trial(arrays, data, groups, params, seed):
    start = perf_counter()
    model = base.fit("logistic",params,seed,"cpu",arrays["fit"],data.y.loc[groups["fit"]])
    fit_s = perf_counter()-start
    start = perf_counter()
    p = model.predict_proba(arrays["selection"])[:,1]
    infer_s = perf_counter()-start
    m = base.scores(data.y.loc[groups["selection"]],p)
    return dict(folds={"selection":m},n_fit=len(groups["fit"]),fit_seconds=fit_s,inference_seconds=infer_s)


def extended(y,p,prior,threshold):
    r = base.scores(y,p,True)
    r.update(roc_auc=float(roc_auc_score(y,p)),log_loss=float(log_loss(y,p)),
             ap_lift_over_prevalence=r["AP"]/np.mean(y), threshold=threshold,
             precision_at_train_threshold=float(precision_score(y,p>=threshold,zero_division=0)),
             recall_at_train_threshold=float(recall_score(y,p>=threshold,zero_division=0)))
    r.update(stage03.compute_calibration_intercept_slope(y,p),
             **stage03.compute_brier_skill_score(y,p,prior))
    return r


def f1_threshold(y,p):
    prec,rec,th=precision_recall_curve(y,p)
    return float(th[np.argmax(2*prec[:-1]*rec[:-1]/np.maximum(prec[:-1]+rec[:-1],1e-12))])


def assess(data, groups, arrays, params, kind, features, context):
    train=groups["fit"]
    y=data.y.loc[train].to_numpy()
    cv=StratifiedKFold(n_splits=3,shuffle=True,random_state=SEED)
    oof=np.empty(len(train))
    oof_cache=[]
    for a,b in cv.split(y,y):
        sub={"fit":train[a],"held":train[b]}
        matrices,record=cache_arrays(features,data,kind,SEED,sub,context)
        oof_cache.append(record)
        learner=base.fit("logistic",params,SEED,"cpu",matrices["fit"],y[a])
        oof[b]=learner.predict_proba(matrices["held"])[:,1]
    start=perf_counter()
    model=base.fit("logistic",params,SEED,"cpu",arrays["fit"],y)
    fit_seconds=perf_counter()-start
    start=perf_counter()
    cal=model.predict_proba(arrays["calibration"])[:,1]
    raw=model.predict_proba(arrays["assessment"])[:,1]
    infer_seconds=perf_counter()-start
    sigmoid=LogisticRegression(C=1e6,max_iter=1000).fit(base.logits(cal),data.y.loc[groups["calibration"]])
    def calibrated(p):
        return sigmoid.predict_proba(base.logits(p))[:,1]
    target=data.y.loc[groups["assessment"]].to_numpy()
    return dict(raw=extended(target,raw,y.mean(),f1_threshold(y,oof)),
                sigmoid=extended(target,calibrated(raw),y.mean(),f1_threshold(y,calibrated(oof))),
                shift=stage03.compute_distribution_shift_indicators(arrays["fit"],arrays["assessment"]),
                fit_seconds=fit_seconds,inference_seconds=infer_seconds,oof_cache=oof_cache)


def write_bundle(output,report,extras=None):
    output.mkdir(parents=True,exist_ok=True)
    contents={"report.json":base.packed(report),"resumo.md":report["summary"].encode(),**(extras or {})}
    contents["manifest.json"]=base.packed({k:base.digest(v) for k,v in contents.items()})
    path=output/f"QuantumCredit_06_{report['kind']}.zip"
    tmp=path.with_suffix(".tmp")
    with zipfile.ZipFile(tmp,"w",zipfile.ZIP_DEFLATED) as z:
        for k,v in contents.items():
            z.writestr(k,v)
    tmp.replace(path)
    return path


def run(kind,cache,output):
    data=base.TrainData(cache)
    spec, refs=closure.verify_inputs()
    closure.verify_splits(data,spec)
    margin_record=prep.read_json(base.ROOT/"results/stage05/05_06_confirmatory_margins/margin_record.json")
    context=dict(provenance=base.provenance(),cfg=base.signature(CFG),
                 dependencies={p:version(p) for p in ["numpy","scipy","scikit-learn","pandas"]},
                 backend=CFG["backend"],margin_sha=base.signature(margin_record))
    context["stage06_sha256"]=prep.data.sha256_file(Path(__file__))
    features=cache/"stage06_private"/"features"
    jobs=cache/"stage06_private"/"jobs"/base.signature(context)/kind
    jobs.mkdir(parents=True,exist_ok=True)
    groups={"fit":data.dev,**data.parts}
    rep,n=REPS[kind]
    circuit=rep in ("quantum_only","hybrid_qfm_nc","hybrid_qfm_noent")
    resources=dict(qubits=n if circuit else 0, gates=(3*n if rep=="hybrid_qfm_noent" else 5*n) if circuit else 0,
                   observables=2*n-1 if circuit else 0)
    records=[]
    cached=[]
    def one(params,seed,size,phase,matrices,ids):
        config=dict(kind=kind,phase=phase,params=params,seed=seed,train_scale=size or "full")
        item=base.checkpoint(jobs,config,lambda:raw_trial(matrices,data,ids,params,seed))
        records.append(item)
        print(f"{kind} · {phase} · tentativa {len(records)} · {item['state']} · {item['cost']['segundos']:.2f} s", flush=True)
        return item
    with prep.data.meter() as cost:
        main,info=cache_arrays(features,data,kind,SEED,groups,context)
        cached.append(info)
        for params in base.grid("logistic"):
            one(params,SEED,None,"search",main,groups)
        eligible=[r for r in records if r["state"]=="complete"]
        tolerance=refs["logistic"]["margin"]["delta_brier_selection"]
        selected=base.choose(eligible,tolerance) if eligible else None
        evaluation=None
        if selected is not None:
            for size in prep.PROTOCOL["sampling"]["scale_analysis_train_sizes"]:
                for seed in base.SEEDS:
                    sampled=prep.natural_sample(data.raw.index,size,seed)
                    ids={"fit":sampled[data.q.loc[sampled].isin(prep.CONFIG["development"])],
                         "selection":groups["selection"]}
                    matrices,log=cache_arrays(features,data,kind,seed,ids,context)
                    cached.append(log)
                    one(selected,seed,size,"stability",matrices,ids)
            if rep=="hybrid_rbf" or selected["l1_ratio"]>0:
                for seed in base.SEEDS:
                    if seed==SEED:
                        continue
                    matrices,ids=main,groups
                    if rep=="hybrid_rbf":
                        ids={"fit":groups["fit"],"selection":groups["selection"]}
                        matrices,log=cache_arrays(features,data,kind,seed,ids,context)
                        cached.append(log)
                    one(selected,seed,None,"stability",matrices,ids)
            evaluation=base.checkpoint(jobs,dict(kind=kind,phase="assessment",params=selected,seed=SEED),
                lambda:assess(data,groups,main,selected,kind,features,context))
    complete=bool(evaluation and evaluation["state"]=="complete" and
                  all(r["state"]=="complete" for r in records if r["spec"]["phase"]=="stability"))
    extras={}
    if evaluation and evaluation["state"]=="complete":
        result=evaluation["result"]
        extras["curvas_avaliacao.png"]=base.reliability_plot({k:result[k] for k in ("raw","sigmoid")})
    lines=[f"# {kind} · Etapa 06",f"Busca: {len(eligible)}/{len(base.grid('logistic'))} ajustes válidos.",
           f"Selecionada: {selected}.", "Resultados internos em TRAIN. Simulação analítica em CPU."]
    report=dict(kind=kind,status="complete" if complete else "partial",context=context,splits=data.split_hashes,
                representation=rep,resources=resources,dimension=info["dimension"],history=records,
                selection_tolerance=tolerance,selected=selected,assessment=evaluation,cache=cached,
                cost=cost,environment=base.environment(cache),summary="\n\n".join(lines))
    return write_bundle(output,report,extras)


def consolidate(paths,output):
    spec,refs=closure.verify_inputs()
    by_kind={}
    for path in paths:
        report=base.read_bundle(path)
        kind=report["kind"]
        if kind not in REPS or kind in by_kind or report["status"]!="complete":
            raise ValueError("ZIP de representação inesperado, repetido ou incompleto")
        if (report["splits"]!=spec["splits"] or report["context"]["provenance"]!=base.provenance()
                or report["context"]["cfg"]!=base.signature(CFG)
                or report["context"]["margin_sha"]!=base.signature(prep.read_json(
                    base.ROOT/"results/stage05/05_06_confirmatory_margins/margin_record.json"))):
            raise ValueError("Revisões, margens ou divisões incompatíveis")
        jobs=[j for j in report["history"] if j["spec"]["phase"]=="search"]
        if ([j["spec"]["params"] for j in jobs]!=base.grid("logistic")
                or report["selected"]!=base.choose(jobs,refs["logistic"]["margin"]["delta_brier_selection"])):
            raise ValueError("Busca incompatível com a Etapa 05")
        by_kind[kind]=report
    if set(by_kind)!=set(REPS):
        raise ValueError("A consolidação requer os oito experimentos")
    table=[]
    stability=[]
    curves={}
    for kind,r in by_kind.items():
        for variant in ("raw","sigmoid"):
            m=r["assessment"]["result"][variant]
            table.append(dict(model=kind,variant=variant,**{k:v for k,v in m.items() if k not in ("reliability","pr")}))
            if variant=="sigmoid":
                curves[kind]=m
        for j in r["history"]:
            if j["state"]=="complete" and j["spec"]["params"]==r["selected"]:
                stability.append(dict(model=kind,scale=j["spec"]["train_scale"],seed=j["spec"]["seed"],
                                      **j["result"]["folds"]["selection"]))
    for k,r in refs["calibration"]["history"].items():
        for variant,m in r["result"]["folds"].items():
            table.append(dict(model=k,variant=variant.removeprefix("assessment_"),AP=m["AP"],Brier=m["Brier"],n=m["n"]))
    frame=pd.DataFrame(table)
    summary="# Consolidação da Etapa 06\n\nAvaliação interna reservada, com configurações fixadas na seleção.\n\n"
    summary+=frame[["model","variant","AP","Brier","n"]].to_string(index=False)
    summary+="\n\nAs diferenças observadas nesta reserva têm interpretação descritiva."
    report=dict(kind="consolidation",status="complete",summary=summary,
                context=by_kind["hybrid_static"]["context"],splits=spec["splits"],
                selected={k:r["selected"] for k,r in by_kind.items()},
                inputs={k:base.signature(r) for k,r in by_kind.items()},baseline_inputs=spec["archives"])
    return write_bundle(output,report,{"comparacao.csv":frame.to_csv(index=False).encode(),
        "estabilidade.csv":pd.DataFrame(stability).to_csv(index=False).encode(),
        "curvas_avaliacao.png":base.reliability_plot(curves)})


def colab(kind,persistent=False,upload_again=False):
    from google.colab import drive, files
    root=Path("/content/quantumcredit")
    if persistent:
        drive.mount("/content/drive")
        root=Path("/content/drive/MyDrive/QuantumCredit")
    cache=root/("cache" if persistent else "data")/"fm12_v3"
    output=root/"results"/"stage06"
    output.mkdir(parents=True,exist_ok=True)
    if kind=="consolidation":
        paths={k:output/f"QuantumCredit_06_{k}.zip" for k in REPS}
        missing={k for k,p in paths.items() if upload_again or not p.exists()}
        if missing:
            print("Selecione os ZIPs de",", ".join(sorted(missing)))
            for content in files.upload().values():
                r=base.read_bundle(io.BytesIO(content))
                k=r["kind"]
                if k not in missing or r["status"]!="complete":
                    raise ValueError("Entrada inesperada ou incompleta")
                temp=paths[k].with_suffix(".upload")
                temp.write_bytes(content)
                temp.replace(paths[k])
                missing.remove(k)
            if missing:
                raise ValueError(f"Faltam ZIPs: {missing}")
        result=consolidate(paths.values(),output)
    else:
        with FileLock(str(output/f"{kind}.lock")):
            result=run(kind,cache,output)
    print(base.read_bundle(result)["summary"])
    files.download(str(result))
    return result
