"""Busca em Q2, auditoria em Q3 e liberação explícita de Q4 apenas na consolidação."""
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
import json
import sqlite3
import shutil

import numpy as np
import optuna
from filelock import FileLock
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, log_loss

import stage03
from stage07 import base, prep, SEED
from stage075_features import matrices
from stage075_models import ARMS, settings, learner

DESIGN = prep.read_json(base.ROOT/"configs/stage075_design.json")
CAP = dict(enumerate(DESIGN["trial_caps_per_arm"],1))
TOL = base.prep.read_json(next((base.ROOT/"results/stage05").glob("*_logistic/report.json")))["margin"]["delta_brier_selection"]


def folds(data, quarter, rep, seed, fraction):
    if quarter not in (2,3,4) or not 0<fraction<=1:
        raise ValueError("Fold de TRAIN inválido")
    years = [f"2016Q{i}" for i in range(1,quarter)]
    earlier = data.raw.index[data.q.isin(years)]
    last = data.q.loc[earlier].eq(years[-1]).to_numpy()
    bucket = base.buckets(earlier)
    train = earlier[~(last & (bucket>=80))]
    cal = earlier[last & (bucket>=80)]
    if fraction<1:
        idx = np.random.default_rng(seed).choice(len(train),max(1,int(len(train)*fraction)),replace=False)
        train = train[np.sort(idx)]
    hist = train if rep.get("window")=="all" else train[data.q.loc[train].eq(years[-1])]
    val = data.parts["assessment"] if quarter==4 else data.raw.index[data.q.eq(f"2016Q{quarter}")]
    if any(len(p)==0 for p in (train,cal,hist,val)) or not data.q.loc[val].eq(f"2016Q{quarter}").all():
        raise ValueError("Fold temporal incompleto")
    return dict(fit=train,cal=cal,hist=hist,eval=val)


def metrics(y,p):
    r = base.scores(y,p)
    r.update(roc_auc=float(roc_auc_score(y,p)),log_loss=float(log_loss(y,p,labels=[0,1])),
             prevalence=float(np.mean(y)),mean_probability=float(np.mean(p)))
    bins = np.minimum((np.asarray(p)*10).astype(int),9)
    residual = np.bincount(bins,weights=np.asarray(p)-np.asarray(y),minlength=10)
    r.update(ece_10=float(abs(residual).sum()/len(y)),probability_p05=float(np.quantile(p,.05)),
             probability_median=float(np.median(p)),probability_p95=float(np.quantile(p,.95)))
    r.update(stage03.compute_calibration_intercept_slope(y,p))
    return r


class Run:
    def __init__(self,data,folder,context):
        self.data = data
        self.folder = Path(folder)/base.signature(context)
        self.folder.mkdir(parents=True,exist_ok=True)
        self.groups = {}

    def evaluate(self,cfg,quarter,seed=SEED,fraction=1.,device="cpu",*,final=False):
        if quarter==4 and not final:
            raise ValueError("Q4 reservado à consolidação após fixação")
        rep,m = cfg["rep"],cfg["model"]
        key = (quarter,rep.get("window","last"),seed,fraction)
        if key not in self.groups:
            groups = folds(self.data,quarter,rep,seed,fraction)
            self.groups[key] = groups,{k:prep.membership(v) for k,v in groups.items()}
        groups,membership = self.groups[key]
        request = dict(rep=rep,seed=seed,groups=membership)
        folder = self.folder/"features"/base.signature(request)
        folder.mkdir(parents=True,exist_ok=True)
        with FileLock(str(folder/"cache.lock")):
            meta = folder/"manifest.json"
            names = ("fit","cal","eval")
            record = base.unpack(prep.read_json(meta)) if meta.exists() else {}
            if not record or not all((folder/(k+".npy")).exists() and
                    prep.data.sha256_file(folder/(k+".npy"))==record["sha"][k] for k in names):
                a,diagnostics = matrices(self.data,groups,rep,seed)
                hashes = {}
                for k in names:
                    if not np.isfinite(a[k]).all():
                        raise ValueError("Atributos não finitos")
                    p = folder/(k+".npy")
                    temp = folder/(k+".part.npy")
                    np.save(temp,a[k],allow_pickle=False)
                    temp.replace(p)
                    hashes[k] = prep.data.sha256_file(p)
                record = dict(sha=hashes,diagnostics=diagnostics)
                base.checked_json(meta,record)
            a = {k:np.load(folder/(k+".npy"),mmap_mode="r") for k in names}
        predict = learner(m,a["fit"],self.data.y.loc[groups["fit"]].to_numpy(),seed,device)
        p,pc = predict(a["eval"]),predict(a["cal"])
        sig = LogisticRegression(C=1e6,max_iter=1000).fit(base.logits(pc),self.data.y.loc[groups["cal"]])
        adj = sig.predict_proba(base.logits(p))[:,1]
        y = self.data.y.loc[groups["eval"]]
        return dict(raw=metrics(y,p),sigmoid=metrics(y,adj),groups=membership,
                    diagnostics=record["diagnostics"],interpretation=getattr(predict,"interpretation",{})),np.column_stack([p,adj])


def select(rows):
    valid = [r for r in rows if r["state"]=="COMPLETE"]
    if not valid:
        raise ValueError("Nenhum ajuste válido")
    floor = min(r["scores"]["raw"]["Brier"] for r in valid)
    eligible = [r for r in valid if r["scores"]["raw"]["Brier"]<=floor+TOL]
    return min(eligible,key=lambda r:(-r["scores"]["raw"]["AP"],r["scores"]["raw"]["Brier"],
                                      r["scores"]["raw"]["log_loss"],r["number"]))


def pareto(rows):
    valid = [r for r in rows if r["state"]=="COMPLETE"]
    def dominates(a,b):
        ap,bs = a["scores"]["raw"]["AP"],a["scores"]["raw"]["Brier"]
        other = b["scores"]["raw"]
        return ap>=other["AP"] and bs<=other["Brier"] and (ap>other["AP"] or bs<other["Brier"])
    return [r["number"] for r in valid if not any(dominates(a,r) for a in valid)]


def benchmark(run,task,arm,gpu):
    sampler = optuna.samplers.RandomSampler(seed=SEED)
    trial = optuna.create_study(sampler=sampler).ask()
    cfg = settings(task,arm,trial)
    devices = ["cpu","cuda"] if gpu and cfg["model"]["family"] in ("xgb","cat","mlp") else ["cpu"]
    cost = {}
    for device in devices:
        start = perf_counter()
        try:
            # Warm feature extraction before comparing device training times.
            run.evaluate(cfg,2,fraction=.1,device=device)
            t = perf_counter()
            run.evaluate(cfg,2,fraction=.1,device=device)
            cost[device] = dict(seconds=perf_counter()-t,total=perf_counter()-start)
        except Exception as exc:
            cost[device] = dict(error=str(exc),total=perf_counter()-start)
    valid = [d for d in devices if "seconds" in cost[d]]
    if not valid:
        raise RuntimeError(f"Benchmark inviável para {arm}: {cost}")
    best = min(valid,key=lambda d:cost[d]["seconds"])
    return dict(device=best,cost=cost,seconds=cost[best]["seconds"])


def search_arm(run,task,arm,budget,device,directory):
    # SQLite runs on local storage. Persist a consistent snapshot after every trial.
    snapshot = directory/(arm+".sqlite")
    with TemporaryDirectory() as tmp:
        local = Path(tmp)/"study.sqlite"
        if snapshot.exists():
            shutil.copyfile(snapshot,local)
        url = "sqlite:///"+local.as_posix()
        storage = optuna.storages.RDBStorage(url=url)
        try:
            matched = task in (1,2,3,9,10,11)
            sampler = (optuna.samplers.RandomSampler(seed=SEED) if matched else
                       optuna.samplers.TPESampler(seed=SEED,n_startup_trials=min(12,max(2,budget//3))))
            study = optuna.create_study(study_name=arm,storage=storage,load_if_exists=True,sampler=sampler,
                                        directions=["maximize","minimize"])
            def objective(t):
                cfg = settings(task,arm,t)
                t.set_user_attr("config",cfg)
                try:
                    result,_ = run.evaluate(cfg,2,device=device)
                    t.set_user_attr("scores",result)
                    return result["raw"]["AP"],result["raw"]["Brier"]
                except Exception as exc:
                    t.set_user_attr("error",f"{type(exc).__name__}: {exc}")
                    raise
            def persist(st,tr):
                pending = snapshot.with_suffix(".tmp")
                from contextlib import closing
                with closing(sqlite3.connect(local)) as src, closing(sqlite3.connect(pending)) as dest:
                    src.backup(dest)
                pending.replace(snapshot)
            # Recreate seeded random/TPE draws per trial on resume.
            for number in range(len(study.trials),budget):
                sampler = (optuna.samplers.RandomSampler(seed=SEED+number) if matched else
                           optuna.samplers.TPESampler(seed=SEED+number,n_startup_trials=min(12,max(2,budget//3))))
                study = optuna.load_study(study_name=arm,storage=storage,sampler=sampler)
                study.optimize(objective,n_trials=1,callbacks=[persist],catch=(Exception,))
            result = [dict(number=t.number,state=t.state.name,seconds=t.duration.total_seconds() if t.duration else 0,
                         **t.user_attrs) for t in study.trials]
        finally:
            storage.remove_session()
            storage.engine.dispose()
        return result


def independent(run,task,gpu):
    folder = run.folder/f"task_{task:02}"
    folder.mkdir(exist_ok=True)
    arms = ARMS[task]
    plan = folder/"budget.json"
    if not plan.exists():
        estimates = {arm:benchmark(run,task,arm,gpu) for arm in arms}
        # Four GPU/CPU hours per notebook for search, with linear projection from 10% pilot.
        proposed = int(4*3600/(len(arms)*10*max(e["seconds"] for e in estimates.values())))
        minimum = {3:2,11:5}.get(task,1)
        n = CAP[task] if task in (1,2) else max(minimum,min(CAP[task],proposed))
        base.checked_json(plan,dict(per_arm=n,pilot=estimates,cap=CAP[task],hours=4))
    budget = base.unpack(prep.read_json(plan))
    rows,selected,front,stability = {},{},{},{}
    for arm in arms:
        device = budget["pilot"][arm]["device"]
        rows[arm] = search_arm(run,task,arm,budget["per_arm"],device,folder)
        front[arm] = pareto(rows[arm])
        if not front[arm]:
            continue
        best = select(rows[arm])
        selected[arm] = dict(config=best["config"],device=device,trial=best["number"])
        stability[arm] = []
        for seed,fraction in [(SEED,1.),(SEED+10,1.),(SEED,.5)]:
            spec = dict(arm=arm,phase="outer_q3",seed=seed,fraction=fraction,config=best["config"],device=device)
            rec = base.checkpoint(folder,spec,lambda:run.evaluate(best["config"],3,seed,fraction,device)[0])
            stability[arm].append(rec)
    ok = set(selected)==set(arms) and all(j["state"]=="complete" for jobs in stability.values() for j in jobs)
    return dict(status="complete" if ok else "partial",budget=budget,trials=rows,selected=selected,
                pareto=front,stability=stability)
