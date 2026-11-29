"""Experimentos clássicos em TRAIN. Os ZIPs contêm somente resultados agregados."""
from __future__ import annotations

import hashlib
import io
import json
import math
import os

import statistics
import subprocess
import time
import warnings
import zipfile
from importlib.metadata import version
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, precision_recall_curve
from sklearn.model_selection import ParameterSampler
from sklearn.exceptions import ConvergenceWarning

import stage04 as prep

ROOT = prep.ROOT
CFG = prep.read_json(ROOT / "configs/stage05_search.json")
SEED = CFG["seed"]
MODELS = ("dummy", "logistic", "xgboost")
SEEDS = prep.PROTOCOL["seeds"]["subsample_seeds_25k_50k"]


def digest(data):
    return hashlib.sha256(data).hexdigest()


def packed(obj):
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()


def signature(obj):
    return digest(packed(obj))


def checked_json(path, payload):
    prep.save_json(path, {"payload": payload, "sha256": signature(payload)})


def unpack(record):
    if signature(record["payload"]) != record["sha256"]:
        raise ValueError("Hash do registro divergente")
    return record["payload"]


def grid(kind):
    if kind == "dummy":
        return [{"strategy": "prior"}]
    if kind == "logistic":
        g = CFG["logistic"]
        return [dict(zip(g, values)) for values in product(*g.values())]
    if kind == "xgboost":
        return list(ParameterSampler(CFG["xgb"], n_iter=CFG["xgb_max_trials"], random_state=SEED))
    raise ValueError("Família desconhecida")


def estimator(kind, params, seed, device):
    if kind == "dummy":
        return DummyClassifier(**params)
    if kind == "logistic":
        ratio = params["l1_ratio"]
        args = dict(C=params["C"], solver="lbfgs" if ratio == 0 else "saga",
                    class_weight=params["class_weight"], max_iter=1500, random_state=seed)
        from packaging.version import Version
        if Version(version("scikit-learn")) < Version("1.8"):
            args["penalty"] = {0: "l2", 1: "l1"}.get(ratio, "elasticnet")
            if 0 < ratio < 1:
                args["l1_ratio"] = ratio
        else:
            args["l1_ratio"] = ratio
        return LogisticRegression(**args)
    if kind != "xgboost":
        raise ValueError(kind)
    from xgboost import XGBClassifier
    return XGBClassifier(**params, random_state=seed, tree_method="hist", device=device,
                         n_jobs=min(8, os.cpu_count() or 1), eval_metric="logloss")


def fit(kind, params, seed, device, x, y):
    model = estimator(kind, params, seed, device)
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)
        model.fit(x, y)
    if kind == "xgboost":
        actual = json.loads(model.get_booster().save_config())["learner"]["generic_param"]["device"]
        if actual.split(":")[0] != device:
            raise RuntimeError(f"Dispositivo solicitado {device}, efetivo {actual}")
    return model


def buckets(keys):
    # A atribuição é estável entre sessões e independente de y.
    return np.fromiter((int(hashlib.sha256(("qc05|" + k).encode()).hexdigest()[:12], 16) % 100
                        for k in keys), dtype=int, count=len(keys))


class TrainData:
    def __init__(self, cache):
        self.private = cache / "stage04_private"
        prep.verify_freeze()
        from filelock import FileLock
        cache.mkdir(parents=True,exist_ok=True)
        with FileLock(str(cache/"stage05_train_prepare.lock")):
            prep.prepare_partition("TRAIN", cache, self.private)
        self.raw, self.y = prep.train_fold(self.private, scope="final")
        self.q = prep.data.extract_quarters(self.raw.index.to_series())
        self.dev = self.raw.index[self.q.isin(prep.CONFIG["development"])]
        q4 = self.raw.index[self.q.eq("2016Q4")]
        group = buckets(q4)
        sel, cal, _ = CFG["q4_percent"]
        self.parts = {"selection": q4[group < sel], "calibration": q4[(group >= sel) & (group < sel+cal)],
                      "assessment": q4[group >= sel+cal]}
        self.split_hashes = {k: prep.membership(ids) for k, ids in {"dev":self.dev, **self.parts}.items()}

    def matrices(self, parts, size=None, seed=SEED):
        ids = self.dev
        if size is not None:
            subset = prep.natural_sample(self.raw.index, size, seed)
            ids = subset[self.q.loc[subset].isin(prep.CONFIG["development"])]
        transformer = prep.frozen.build_factorial_feature_pipeline(prep.NUM, prep.CAT, representation="classical")
        x = transformer.fit_transform(self.raw.loc[ids])
        views = {p:(transformer.transform(self.raw.loc[self.parts[p]]), self.y.loc[self.parts[p]].to_numpy())
                 for p in parts}
        return x, self.y.loc[ids].to_numpy(), views


def scores(y, probs, curves=False):
    if len(np.unique(y)) != 2 or not np.isfinite(probs).all():
        raise ValueError("A avaliação requer duas classes e probabilidades finitas")
    r = {"AP":float(average_precision_score(y, probs)), "Brier":float(brier_score_loss(y, probs)),
         "n":len(y), "positives":int(y.sum())}
    if curves:
        precision, recall, _ = precision_recall_curve(y, probs)
        idx = np.unique(np.linspace(0,len(recall)-1,min(len(recall),101),dtype=int))
        obs, pred = calibration_curve(y, probs, n_bins=10, strategy="quantile")
        r.update(pr={"recall":recall[idx].tolist(),"precision":precision[idx].tolist()},
                 reliability={"observed":obs.tolist(),"predicted":pred.tolist()})
    return r


def trial(kind, params, seed, device, matrices):
    x, y, views = matrices
    model = fit(kind, params, seed, device, x, y)
    return {"n_fit":len(y),"folds":{k:scores(v,model.predict_proba(a)[:,1],True)
                                     for k,(a,v) in views.items()}}


def checkpoint(folder, spec, operation):
    """Retoma tentativas incompletas e mantém o histórico de erros."""
    key = signature(spec)
    path = folder / (key+".json")
    attempts = []
    if path.exists():
        previous = unpack(prep.read_json(path))
        if previous["spec"] != spec:
            raise ValueError("Especificação incompatível")
        if previous["state"] == "complete":
            return previous
        attempts = previous["attempts"] + [{"state":previous["state"],"error":previous.get("error"),
                                           "started":previous["started"],"cost":previous.get("cost")}]
    rec = {"spec":spec, "state":"running","started":time.time(),"attempts":attempts}
    checked_json(path,rec)
    with prep.data.meter() as cost:
        try:
            rec["result"] = operation()
            rec["state"] = "complete"
        except KeyboardInterrupt:
            rec.update(state="interrupted",error="Interrupção pelo usuário")
        except Exception as exc:
            rec.update(state="error",error=f"{type(exc).__name__}: {exc}")
    rec["cost"] = cost
    checked_json(path,rec)
    if rec["state"]=="interrupted":
        raise KeyboardInterrupt
    return rec


def choose(rows, delta):
    good = [r for r in rows if r["state"]=="complete"]
    if not good or not math.isfinite(delta) or delta<=0:
        raise ValueError("Seleção sem configuração válida ou tolerância positiva")
    def metric(r,key):
        return r["result"]["folds"]["selection"][key]
    floor = min(metric(r,"Brier") for r in good)
    eligible = [r for r in good if metric(r,"Brier") <= floor+delta]
    return min(eligible,key=lambda r:(-metric(r,"AP"),r["spec"]["params"].get("C",0),
                                      metric(r,"Brier"),signature(r["spec"]["params"])))["spec"]["params"]


def margin(matrices):
    baseline = trial("dummy",grid("dummy")[0],SEED,"cpu",matrices)["folds"]["selection"]
    ref = trial("logistic",CFG["logistic_reference"],SEED,"cpu",matrices)["folds"]["selection"]
    ap = ref["AP"]-baseline["AP"]
    bs = baseline["Brier"]-ref["Brier"]
    if not (np.isfinite([ap,bs]).all() and min(ap,bs)>0):
        raise ValueError("Referência interna sem ganho positivo. Submeter à conversa principal.")
    return {"delta_brier_selection":0.1*bs,"delta_ap_selection":0.1*ap,"reference":ref,"prior":baseline}


def plan(kind, matrices, gpu):
    candidates = grid(kind)
    indices = [0] if kind != "xgboost" else [0, len(candidates)//2, -1]
    devices = ["cpu","cuda"] if kind=="xgboost" and gpu else ["cpu"]
    logs, times = [], {}
    for device in devices:
        samples = []
        for i in indices:
            t = time.perf_counter()
            try:
                trial(kind,candidates[i],SEED,device,matrices)
                samples.append(time.perf_counter()-t)
                logs.append(dict(device=device,params=candidates[i],seconds=samples[-1],state="ok"))
            except Exception as exc:
                logs.append(dict(device=device,params=candidates[i],error=str(exc),state="error"))
                break
        if len(samples)==len(indices):
            times[device] = statistics.median(samples)
    if not times:
        raise RuntimeError("Benchmark inviável: "+str(logs))
    device=min(times,key=times.get)
    n=len(candidates)
    if kind=="xgboost":
        n=min(n,max(1,math.floor(CFG["xgb_search_hours"]*3600/times[device])))
    return {"device":device,"n_trials":n,"benchmark":logs,"seconds_per_trial":times[device]}


def provenance():
    return {"protocol":prep.verify_freeze(),"config_sha":signature(CFG),
            "source_sha":prep.data.sha256_file(Path(__file__)),
            "preparation_sha":prep.data.sha256_file(ROOT/"src/stage04.py"),
            "train_sha":prep.AUDIT["TRAIN"]["sas"]["sha256_membro_extraido"],
            "commit":subprocess.check_output(["git","rev-parse","HEAD"],cwd=ROOT,text=True).strip()}


def package(folder, report, extra=None):
    folder.mkdir(parents=True,exist_ok=True)
    files={"report.json":packed(report),"resumo.md":report["summary"].encode(),**(extra or {})}
    files["manifest.json"]=packed({n:digest(b) for n,b in files.items()})
    path=folder/("QuantumCredit_05_"+report["kind"]+".zip")
    tmp=path.with_suffix(".tmp")
    with zipfile.ZipFile(tmp,"w",zipfile.ZIP_DEFLATED) as z:
        for name,b in files.items():
            z.writestr(name,b)
    tmp.replace(path)
    return path


def read_bundle(path):
    with zipfile.ZipFile(path) as z:
        manifest=json.loads(z.read("manifest.json"))
        if len(z.namelist())!=len(manifest)+1 or set(z.namelist())!=set(manifest)|{"manifest.json"}:
            raise ValueError("Lista de artefatos divergente")
        for n,sha in manifest.items():
            if digest(z.read(n))!=sha:
                raise ValueError(f"Hash divergente: {n}")
        return json.loads(z.read("report.json"))


def inspect_inputs(paths, expected):
    reports=[read_bundle(p) for p in paths]
    by_kind={r["kind"]:r for r in reports}
    if set(by_kind)!=set(expected) or len(reports)!=len(expected):
        raise ValueError(f"ZIPs necessários: {expected}")
    for r in reports:
        if r["status"]!="complete" or r["provenance"]!=provenance() or r["splits"]!=reports[0]["splits"]:
            raise ValueError("Execuções incompletas ou incompatíveis")
    return by_kind


def environment(folder):
    return prep.data.collect_environment_info(folder,device_used="CPU",backend_name="scikit-learn / XGBoost")


def run_model(kind, cache, output):
    data=TrainData(cache)
    main=data.matrices(["selection"])
    env=environment(cache)
    prov=provenance()
    context={"kind":kind,"provenance":prov,"splits":data.split_hashes,"libs":env["bibliotecas"],
             "gpu":env["gpus_alocadas"],"cpu":env["cpu_logicos"]}
    folder=cache/"stage05_checkpoints"/signature(context)
    jobs=folder/"jobs"
    jobs.mkdir(parents=True,exist_ok=True)
    plan_path=folder/"plan.json"
    if plan_path.exists():
        budget=unpack(prep.read_json(plan_path))
    else:
        try:
            budget=plan(kind,main,bool(env["gpus_alocadas"]))
        except RuntimeError as exc:
            return package(output,dict(kind=kind,status="blocked",provenance=prov,splits=data.split_hashes,
                environment=env,history=[],selected=None,summary=str(exc)))
        checked_json(plan_path,budget)
    device=budget["device"]
    env["dispositivo_efetivamente_utilizado"]=device
    def job(phase,params,seed,size,matrices):
        spec=dict(kind=kind,phase=phase,params=params,seed=seed,train_scale=size or "full",device=device)
        return checkpoint(jobs,spec,lambda:trial(kind,params,seed,device,matrices))
    margins_path=folder/"selection_margin.json"
    margins={}
    if kind!="dummy":
        if margins_path.exists():
            margins=unpack(prep.read_json(margins_path))
        else:
            try:
                margins=margin(main)
            except ValueError as exc:
                return package(output,dict(kind=kind,status="blocked",provenance=prov,splits=data.split_hashes,
                    environment=env,budget=budget,history=[],selected=None,summary=str(exc)))
            checked_json(margins_path,margins)
    rows=[job("search",p,SEED,None,main) for p in grid(kind)[:budget["n_trials"]]]
    if not any(r["state"]=="complete" for r in rows):
        report=dict(kind=kind,status="partial",provenance=prov,splits=data.split_hashes,
                    environment=env,budget=budget,margin=margins,history=rows,selected=None,
                    summary="Nenhuma configuração convergiu. Inspecionar os erros e retomar o checkpoint.")
        return package(output,report,model_artifacts(report))
    selected=grid("dummy")[0] if kind=="dummy" else choose(rows,margins["delta_brier_selection"])
    for size in prep.PROTOCOL["sampling"]["scale_analysis_train_sizes"]:
        for seed in SEEDS:
            views=data.matrices(["selection"],size,seed)
            rows.append(job("stability",selected,seed,size,views))
    if kind=="xgboost" or (kind=="logistic" and selected["l1_ratio"]>0):
        rows.extend(job("stability",selected,seed,None,main) for seed in SEEDS if seed!=SEED)
    complete=all(r["state"]=="complete" for r in rows if r["spec"]["phase"]=="stability")
    if not any(r["state"]=="complete" for r in rows if r["spec"]["phase"]=="search"):
        complete=False
    report=dict(kind=kind,status="complete" if complete else "partial",provenance=prov,splits=data.split_hashes,
                environment=env,budget=budget,margin=margins,history=rows,selected=selected,
                summary=f"# {kind}\n\nBusca em TRAIN. Configuração selecionada: {selected}. "
                        f"{sum(r['state']=='complete' for r in rows)}/{len(rows)} configurações concluídas. "
                        "As métricas em selection são de seleção interna.")
    return package(output,report,model_artifacts(report))


def reliability_plot(series):
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1,2,figsize=(10,4))
    for label,r in series.items():
        axes[0].plot(r["pr"]["recall"],r["pr"]["precision"],label=label)
        axes[1].plot(r["reliability"]["predicted"],r["reliability"]["observed"],marker=".",label=label)
    axes[0].set(xlabel="Recall",ylabel="Precisão")
    axes[1].set(xlabel="Probabilidade média",ylabel="Fração observada")
    axes[1].plot([0,1],[0,1],":",color="gray")
    for ax in axes:
        ax.legend(fontsize=7)
    fig.tight_layout()
    buf=io.BytesIO()
    fig.savefig(buf,format="png",dpi=110)
    plt.close(fig)
    return buf.getvalue()


def model_artifacts(report):
    rows=[]
    selected=None
    for r in report["history"]:
        spec=r["spec"]
        row={**spec,"params":json.dumps(spec["params"],sort_keys=True),"state":r["state"],
             "error":r.get("error"),**r["cost"]}
        if r["state"]=="complete":
            metric=r["result"]["folds"]["selection"]
            row.update(AP=metric["AP"],Brier=metric["Brier"],n_fit=r["result"]["n_fit"],fold="selection")
            if spec["phase"]=="search" and spec["params"]==report["selected"]:
                selected=metric
        rows.append(row)
    files={"trials.csv":pd.DataFrame(rows).to_csv(index=False).encode()}
    if selected:
        files["curvas_selecao.png"]=reliability_plot({report["kind"]:selected})
    return files


def logits(p):
    p=np.clip(p,1e-8,1-1e-8)
    return np.log(p/(1-p)).reshape(-1,1)


def calibrate(cache, output, paths):
    inputs=inspect_inputs(paths,MODELS)
    data=TrainData(cache)
    if data.split_hashes!=inputs["dummy"]["splits"]:
        raise ValueError("Contratos de calibração incompatíveis")
    x,y,views=data.matrices(["calibration","assessment"])
    xc,yc=views["calibration"]
    xt,yt=views["assessment"]
    prov=provenance()
    env=environment(cache)
    # Os três ajustes finais de calibração usam CPU em qualquer sessão.
    context={"provenance":prov,"inputs":{k:signature(v) for k,v in inputs.items()},"libs":env["bibliotecas"]}
    folder=cache/"stage05_calibration"/signature(context)
    records={}
    series={}
    for k in MODELS:
        params=inputs[k]["selected"]
        def evaluate():
            estimator_fit=fit(k,params,SEED,"cpu",x,y)
            a=estimator_fit.predict_proba(xc)[:,1]
            b=estimator_fit.predict_proba(xt)[:,1]
            sigmoid=LogisticRegression(C=1e6,max_iter=1000).fit(logits(a),yc)
            adjusted=sigmoid.predict_proba(logits(b))[:,1]
            return {"folds":{"assessment_raw":scores(yt,b,True),
                             "assessment_sigmoid":scores(yt,adjusted,True)},
                    "calibration_rows":len(yc),"n_fit":len(y),"method":CFG["calibration"]}
        records[k]=checkpoint(folder,dict(kind=k,phase="calibration",params=params,seed=SEED,device="cpu"),evaluate)
        if records[k]["state"]=="complete":
            series.update({k+" "+label:score for label,score in records[k]["result"]["folds"].items()})
    complete=all(r["state"]=="complete" for r in records.values())
    report=dict(kind="calibration",status="complete" if complete else "partial",provenance=prov,
                splits=data.split_hashes,environment=env,inputs=context["inputs"],history=records,
                summary="# Calibração em TRAIN\n\nSigmoide pré-especificada. A avaliação reservada compara "
                        "probabilidades originais e recalibradas, sem escolher configurações no conjunto reservado.")
    return package(output,report,{"curvas_avaliacao.png":reliability_plot(series)} if series else {})


def consolidate(paths, output):
    reports=inspect_inputs(paths,(*MODELS,"calibration"))
    cal=reports["calibration"]
    if cal["inputs"]!={k:signature(reports[k]) for k in MODELS}:
        raise ValueError("A calibração corresponde a outros ZIPs")
    comparison=[]
    stability=[]
    selections={}
    curves={}
    configurations=[]
    commands=[]
    for k in MODELS:
        r=reports[k]
        selections[k]=r["selected"]
        good=[j for j in r["history"] if j["state"]=="complete"]
        for j in good:
            spec=j["spec"]
            if spec["params"]==r["selected"]:
                metric=j["result"]["folds"]["selection"]
                stability.append(dict(model=k,scale=spec["train_scale"],seed=spec["seed"],
                    n_fit=j["result"]["n_fit"],AP=metric["AP"],Brier=metric["Brier"]))
        candidates=[j for j in good if j["spec"]["phase"]=="search"]
        best_brier=min(j["result"]["folds"]["selection"]["Brier"] for j in candidates)
        tolerance=r["margin"].get("delta_brier_selection",0)
        for j in candidates:
            metric=j["result"]["folds"]["selection"]
            configurations.append(dict(model=k,params=json.dumps(j["spec"]["params"],sort_keys=True),
                AP=metric["AP"],Brier=metric["Brier"],within_brier=metric["Brier"]<=best_brier+tolerance,
                selected=j["spec"]["params"]==selections[k],seconds=j["cost"]["segundos"]))
        n_search=len(candidates)
        commands.append(f"- {k}: {n_search}/{r['budget']['n_trials']} configurações válidas na busca. "
                        f"Selecionada: {json.dumps(selections[k],sort_keys=True)}.")
        for variant,m in cal["history"][k]["result"]["folds"].items():
            comparison.append(dict(model=k,variant=variant,AP=m["AP"],Brier=m["Brier"],n=m["n"]))
            curves[k+" "+variant]=m
    table=pd.DataFrame(comparison)
    scale=pd.DataFrame(stability)
    grouped=scale.groupby(["model","scale"],sort=False).agg(
        runs=("seed","size"),AP_mean=("AP","mean"),AP_sd=("AP","std"),
        Brier_mean=("Brier","mean"),Brier_sd=("Brier","std")).reset_index()
    lines=["# Etapa 05 — Baselines em TRAIN","",*commands,"",
           "A tabela compara os baselines já selecionados na avaliação interna reservada.",
           table.to_string(index=False),"","Sensibilidade por tamanho e semente na seleção de Q4.",
           grouped.to_string(index=False),"","Os desvios resumem variação entre execuções. "
           "As sementes não são réplicas populacionais independentes. A calibração foi fixada antes da avaliação."]
    for k in MODELS:
        pair=table.loc[table.model==k].set_index("variant")
        diff=pair.loc["assessment_sigmoid","Brier"]-pair.loc["assessment_raw","Brier"]
        lines.append(f"- {k}: diferença de Brier após a sigmoide {diff:+.6g}.")
    report=dict(kind="consolidation",status="complete",provenance=cal["provenance"],splits=cal["splits"],
                selected=selections,inputs={k:signature(v) for k,v in reports.items()},
                environment=environment(output),summary="\n".join(lines))
    import matplotlib.pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(10,4))
    for k,points in scale.groupby("model"):
        for ax,metric in zip(axes,["AP","Brier"]):
            line=points.groupby("scale",sort=False).agg(n=("n_fit","mean"),value=(metric,"mean")).sort_values("n")
            ax.plot(line.n,line.value,marker="o",label=k)
            ax.set(xlabel="Contratos de desenvolvimento",ylabel=metric)
            ax.legend()
    fig.tight_layout()
    buf=io.BytesIO()
    fig.savefig(buf,format="png")
    plt.close(fig)
    extra={"comparacao.csv":table.to_csv(index=False).encode(),
           "configuracoes.csv":pd.DataFrame(configurations).to_csv(index=False).encode(),
           "sensibilidade_escala.png":buf.getvalue(),
           "estabilidade.csv":scale.to_csv(index=False).encode(),
           "resumo_escalas.csv":grouped.to_csv(index=False).encode(),
           "curvas_avaliacao.png":reliability_plot(curves)}
    return package(output,report,extra)
