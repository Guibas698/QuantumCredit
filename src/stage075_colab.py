"""Execução no Colab, agregação de resultados e fechamento exploratório."""
from datetime import datetime, timezone
import argparse
import json
from importlib.metadata import version
from io import BytesIO
from pathlib import Path
import zipfile

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from filelock import FileLock
from sklearn.linear_model import LogisticRegression

import stage07_colab as prior
from stage07 import base, prep, closure, MODELS, SEED
from stage07_train_cache import load_train
from stage075_models import NAMES, ARMS
from stage075_search import Run, TOL, folds, metrics, independent


def historical():
    _,refs = closure.verify_inputs()
    def config(rep,alpha,kind,params):
        return dict(config=dict(rep=dict(frozen=rep,alpha=alpha),model=dict(family="archived",kind=kind,params=params)),
                    device="cpu")
    models = {name:config("classical",0,kind,refs[kind]["selected"])
              for name,kind in [("Dummy","dummy"),("M1","logistic"),("R1s","xgboost")]}
    archives = prior.ARCHIVES/"07_etapa_adaptativa"
    reports = {p.stem.removeprefix("QuantumCredit_07_"):base.read_bundle(p) for p in archives.glob("*.zip")}
    consolidated = reports.pop("consolidation")
    if consolidated["inputs"]!={k:base.signature(r) for k,r in reports.items()}:
        raise ValueError("Assinaturas da Etapa 07 divergentes")
    for label,k in [("M2","classical_adaptive"),("M4","hybrid_adaptive"),("R4a","rbf_adaptive"),
                    ("R5a","polynomial_adaptive"),("R6a","exact_classical_adaptive"),("R7a","no_entanglement_adaptive")]:
        s = reports[k]["selected"]
        models[label] = config(MODELS[k],s["alpha"],"logistic",s["params"])
    for label,k in [("M3","hybrid_static"),("R4s","rbf_control"),("R5s","polynomial_control"),
                    ("R6s","exact_classical_control"),("R7s","no_entanglement")]:
        r = prep.read_json(next(prior.REPORTS.glob("*_"+k+"/report.json")))
        models[label] = config(r["representation"],0,"logistic",r["selected"])
    return models


def selected(reports):
    return {f"{t:02}/{arm}":v for t,r in reports.items() if t<=11 for arm,v in r["selected"].items()}


def inner_score(reports,key):
    number,arm = key.split("/")
    r = reports[int(number)]
    return r["trials"][arm][r["selected"][arm]["trial"]]["scores"]["raw"]


def predict(run,choice,q):
    return run.evaluate(choice["config"],q,device=choice["device"],final=q==4)


def mixture(p,method,params):
    if method=="blend":
        return params["w"]*p[:,0]+(1-params["w"])*p[:,1]
    return 1/(1+np.exp(-np.clip(base.logits(p.ravel()).reshape(p.shape)@params["coef"]+params["intercept"],-40,40)))


def ensemble(run,reports):
    candidates = selected(reports)
    buckets = [[k for k,v in candidates.items() if v["config"]["rep"]["arm"]==a] for a in ("classic","hybrid")]
    members = [min(b,key=lambda k:(-inner_score(reports,k)["AP"],inner_score(reports,k)["Brier"],k)) for b in buckets]
    p = np.column_stack([predict(run,candidates[k],3)[1][:,0] for k in members])
    ids = folds(run.data,3,{},SEED,1)["eval"]
    y = run.data.y.loc[ids].to_numpy()
    split = base.buckets(ids)
    fit = split<50
    corr = float(np.corrcoef(p.T)[0,1]) if np.all(p.std(0)>1e-12) else 1.
    out = dict(status="complete",members=members,correlation=corr,accepted=False,methods={})
    if corr>=.995:
        return dict(out,reason="Correlação de probabilidades acima do limite de redundância")
    # Weights and meta-model use held-out Q3 predictions from base learners trained before Q3.
    w = min([.25,.5,.75],key=lambda w:np.mean((w*p[fit,0]+(1-w)*p[fit,1]-y[fit])**2))
    lr = LogisticRegression(C=.1,max_iter=2000).fit(base.logits(p[fit].ravel()).reshape(-1,2),y[fit])
    methods = dict(blend=dict(w=w),stack=dict(coef=lr.coef_[0].tolist(),intercept=float(lr.intercept_[0])))
    for name,params in methods.items():
        raw = mixture(p,name,params)
        sig = LogisticRegression(C=1e6,max_iter=1000).fit(base.logits(raw[fit]),y[fit])
        checks,passed = [],True
        for mask in [(split>=50)&(split<75),split>=75]:
            s = metrics(y[mask],raw[mask])
            baseline = [metrics(y[mask],p[mask,i]) for i in range(2)]
            passed &= s["AP"]>max(b["AP"] for b in baseline) and s["Brier"]<=min(b["Brier"] for b in baseline)+TOL
            checks.append(dict(candidate=s,individuals=baseline))
        out["methods"][name] = dict(params=params,checks=checks,passes=bool(passed),
                                    sigmoid=[float(sig.coef_[0,0]),float(sig.intercept_[0])])
    for name in ("blend","stack"):
        if out["methods"][name]["passes"]:
            out.update(accepted=True,chosen=name)
            break
    return out


def matched_choices(reports):
    """Transport the anchor arm's Q2 configuration; preserve the factor being compared."""
    result = {}
    for t in (1,2,3,4,5,6,7,9,10,11):
        arms = reports[t]["selected"]
        anchor = next(iter(ARMS[t]))
        ref = arms[anchor]
        for arm,item in arms.items():
            rep = dict(ref["config"]["rep"])
            for field in ("arm","derived"):
                rep[field] = item["config"]["rep"][field]
            model = dict(ref["config"]["model"])
            if t==10:
                for field in ("weight","gamma"):
                    model[field] = item["config"]["model"][field]
            result[f"matched/{t:02}/{arm}"] = dict(config=dict(rep=rep,model=model),device=ref["device"])
    return result


def factor_comparisons(rows):
    frame = pd.DataFrame(rows)
    result = []
    for (q,variant),group in frame.groupby(["quarter","variant"]):
        lookup = group.set_index("model")
        for t,arms in ARMS.items():
            pairs = [(arms[0],a) for a in arms[1:]]
            pairs += [pair for pair in [("derived","hybrid"),("trig","hybrid"),("product","hybrid")]
                      if all(a in arms for a in pair) and pair not in pairs]
            for reference,arm in pairs:
                origin,name = f"matched/{t:02}/{reference}",f"matched/{t:02}/{arm}"
                if origin in lookup.index and name in lookup.index:
                    result.append(dict(task=t,quarter=int(q),variant=variant,reference=origin,candidate=name,
                        AP_gain=float(lookup.loc[name,"AP"]-lookup.loc[origin,"AP"]),
                        Brier_reduction=float(lookup.loc[origin,"Brier"]-lookup.loc[name,"Brier"])))
    return result


def shortlist(reports,reference):
    """At most one system per notebook, determined without accessing Q4."""
    decisions = {}
    for t in range(1,12):
        keys = [f"{t:02}/{a}" for a in reports[t]["selected"]]
        floor = min(inner_score(reports,k)["Brier"] for k in keys)
        eligible = [k for k in keys if inner_score(reports,k)["Brier"]<=floor+TOL]
        best = min(eligible,key=lambda k:(-inner_score(reports,k)["AP"],inner_score(reports,k)["Brier"],k))
        jobs = reports[t]["stability"][best.split("/")[1]]
        scores = [j["result"]["raw"] for j in jobs[:2]]
        passed = all(s["AP"]>reference["AP"] and s["Brier"]<=reference["Brier"]+TOL for s in scores)
        decisions[best] = dict(eligible_for_scientific_review=passed,Q2=inner_score(reports,best),
                               Q3_full_seeds=scores,reference_Q3=reference)
    return decisions


def final(run,reports,context,lock_path=None):
    choices = selected(reports)
    legacy = historical()
    ens = reports[12]
    expected = {str(k):base.signature(r) for k,r in reports.items() if k<=11}
    if ens["inputs"]!=expected:
        raise ValueError("A execução 12 utilizou outros ZIPs individuais")
    matched = matched_choices(reports)
    recommendations = shortlist(reports,predict(run,legacy["M1"],3)[0]["raw"])
    lock = dict(shortlist=recommendations,matched=matched,context=context,inputs={str(k):base.signature(r) for k,r in reports.items()},
                candidates=choices,references=legacy,ensemble=ens.get("chosen"),members=ens["members"])
    path = lock_path or run.folder/"q4_lock.json"
    if path.exists() and base.unpack(prep.read_json(path))!=lock:
        raise RuntimeError("Q4 já vinculado a outra lista de candidatos")
    base.checked_json(path,lock)
    rows = []
    kept = {}
    for key,choice in {**legacy,**choices,**matched}.items():
        quarters = (2,3,4) if key in legacy else (3,4) if key in matched else (4,)
        for q in quarters:
            spec = dict(phase="fixed",model=key,choice=choice,quarter=q,lock=base.signature(lock))
            def score():
                res,p = predict(run,choice,q)
                if q==4 and key in ens["members"]:
                    dest = run.folder/(base.signature(spec)+".npy")
                    tmp = dest.with_suffix(".part.npy")
                    np.save(tmp,p[:,0],allow_pickle=False)
                    tmp.replace(dest)
                    res["private_sha"] = prep.data.sha256_file(dest)
                return res
            rec = base.checkpoint(run.folder,spec,score)
            if rec["state"]!="complete":
                raise RuntimeError(f"Avaliação fixa de {key}: {rec.get('error')}")
            res = rec["result"]
            if q==4 and key in ens["members"]:
                dest = run.folder/(base.signature(spec)+".npy")
                if prep.data.sha256_file(dest)!=res["private_sha"]:
                    raise ValueError("Cache privado de ensemble divergente")
                kept[key] = np.load(dest)
            for variant in ("raw","sigmoid"):
                rows.append(dict(model=key,quarter=q,variant=variant,**res[variant]))
    for t,r in reports.items():
        if t>11:
            continue
        for arm,item in r["selected"].items():
            for q,result in [(2,r["trials"][arm][item["trial"]]["scores"]),(3,r["stability"][arm][0]["result"])]:
                for variant in ("raw","sigmoid"):
                    rows.append(dict(model=f"{t:02}/{arm}",quarter=q,variant=variant,**result[variant]))
    if ens["accepted"]:
        name = ens["chosen"]
        item = ens["methods"][name]
        raw = mixture(np.column_stack([kept[k] for k in ens["members"]]),name,item["params"])
        slope,offset = item["sigmoid"]
        adj = 1/(1+np.exp(-np.clip(slope*base.logits(raw).ravel()+offset,-40,40)))
        y = run.data.y.loc[run.data.parts["assessment"]]
        for variant,p in [("raw",raw),("sigmoid",adj)]:
            rows.append(dict(model="12/"+name,quarter=4,variant=variant,**metrics(y,p)))
    return dict(status="complete",metrics=rows,factors=factor_comparisons(rows),lock=lock,selected=choices)


def package(output,task,report):
    kind = NAMES[task-1]
    summary = f"# QuantumCredit · 07.5.{task:02} · {kind}\n\nEstado: {report['status']}. Exploração em TRAIN."
    extras = {}
    if "metrics" in report:
        frame = pd.DataFrame(report["metrics"])
        extras["efeitos_pareados.csv"] = pd.DataFrame(report["factors"]).to_csv(index=False).encode()
        extras["comparacoes.csv"] = frame.to_csv(index=False).encode()
        fig,ax = plt.subplots(figsize=(8,5))
        view = frame[(frame.quarter==4)&(frame.variant=="raw")]
        ax.scatter(view.Brier,view.AP)
        ax.set(xlabel="Brier original · Q4",ylabel="Average precision",title="Candidatos fixados e referências")
        buf = BytesIO()
        fig.tight_layout()
        fig.savefig(buf,format="png")
        plt.close(fig)
        extras["q4.png"] = buf.getvalue()
        best = view.sort_values(["AP","Brier"],ascending=[False,True]).iloc[0]
        summary += f"\n\nMaior AP descritiva em Q4: {best.model}, AP {best.AP:.6f}, Brier {best.Brier:.8f}."
        summary += "\n\nPara a Etapa 08, apresentar a lista previamente fixada e as divergências entre Q2, Q3 e Q4 à conversa principal. A família confirmatória original segue o protocolo congelado."
        summary += "\n\n## Referências e candidatos fixados\n\n" + view[["model","AP","roc_auc","Brier","log_loss"]].to_string(index=False)
        summary += "\n\nAs diferenças com o mesmo classificador e parâmetros estão em efeitos_pareados.csv. Valores positivos favorecem o candidato. Comparar direção e tamanho em Q3 e Q4. As escolhas usaram AP e Brier em Q2."
        reviewed = [k for k,v in report["lock"]["shortlist"].items() if v["eligible_for_scientific_review"]]
        summary += "\n\nPrioridade para revisão da família exploratória da Etapa 08 segundo a regra fixada em Q2/Q3: " + (", ".join(reviewed) if reviewed else "nenhum candidato atingiu o critério de estabilidade definido.")
        extras["STAGE_07_5_REPORT.md"] = summary.encode()
    if "trials" in report:
        summary += "\n\n"+ "\n".join(f"- {a}: {sum(j['state']=='COMPLETE' for j in jobs)}/{len(jobs)} válidas." for a,jobs in report["trials"].items())
    report.update(task=task,kind=kind,summary=summary)
    items = {"report.json":base.packed(report),"resumo.md":summary.encode(),**extras}
    items["manifest.json"] = base.packed({k:base.digest(v) for k,v in items.items()})
    dest = output/f"QuantumCredit_07_5_{kind}.zip"
    temp = dest.with_suffix(".tmp")
    with zipfile.ZipFile(temp,"w",zipfile.ZIP_DEFLATED) as z:
        for k,v in items.items():
            z.writestr(k,v)
    base.read_bundle(temp)
    temp.replace(dest)
    return dest


def inputs(output,count,context,upload):
    reports = {}
    def accept(r):
        t = r["task"]
        if not 1<=t<=count or t in reports or r["kind"]!=NAMES[t-1] or r["context"]!=context or r["status"]!="complete":
            raise ValueError("Relatório incompatível, parcial ou duplicado")
        reports[t] = r
    for t in range(1,count+1):
        p = output/f"QuantumCredit_07_5_{NAMES[t-1]}.zip"
        if p.exists():
            r = base.read_bundle(p)
            if r.get("context")==context and r.get("status")=="complete":
                accept(r)
    if len(reports)<count:
        print("Importe os ZIPs das tarefas",sorted(set(range(1,count+1))-reports.keys()))
        for content in upload(sorted(set(range(1,count+1))-reports.keys())).values():
            r = base.read_bundle(BytesIO(content))
            accept(r)
            p = output/f"QuantumCredit_07_5_{NAMES[r['task']-1]}.zip"
            temp = p.with_suffix(".upload")
            temp.write_bytes(content)
            temp.replace(p)
    if len(reports)!=count:
        raise ValueError("Faltam entradas obrigatórias")
    return reports


def protocol_manifest():
    """Verify text files using the repository's LF Git blob convention."""
    for name in ("statistical_amendment_v1_2_manifest","stage075_manifest"):
        spec = prep.read_json(base.ROOT/f"configs/{name}.json")
        for filename,rec in spec["files"].items():
            data = (base.ROOT/filename).read_bytes().replace(b"\r\n",b"\n")
            if base.digest(data)!=rec["sha256"]:
                raise ValueError("Manifesto divergente em "+filename)
    return base.signature(spec)


def run_task(task,root,persistent,upload):
    if not 1<=task<=13:
        raise ValueError("Tarefa inválida")
    cache = root/("cache" if persistent else "data")/"fm12_v3"
    out = root/"results/stage07_5"
    out.mkdir(parents=True,exist_ok=True)
    directories = [Path("/content/quantumcredit/data/fm12_v3"),Path("/content"),root/"data/fm12_v3",root]
    spec,_,context = prior.references()
    env = base.environment(out)
    context.update(stage07=prep.data.sha256_file(prior.ARCHIVES/"07_etapa_adaptativa/QuantumCredit_07_consolidation.zip"),
                   design=protocol_manifest())
    versions = {k:version(k) for k in ["numpy","scipy","pandas","scikit-learn","optuna","pennylane",
                                        "xgboost","catboost","lightgbm","interpret-core","torch"]}
    sources = inputs(out,task-1,context,upload) if task>=12 else {}
    data = load_train(cache,directories)
    closure.verify_splits(data,spec)
    run = Run(data,cache/"stage075_private",dict(context=context,libraries=versions))
    with FileLock(str(out/f"{task:02}.lock")),prep.data.meter() as cost:
        if task<=11:
            result = independent(run,task,bool(env["gpus_alocadas"]))
        else:
            result = ensemble(run,sources) if task==12 else final(run,sources,context,out/"q4_lock.json")
            result["inputs"] = {str(k):base.signature(r) for k,r in sources.items()}
        result.update(context=context,versions=versions,environment=env,seed=SEED)
    result.update(cost=cost,utc=datetime.now(timezone.utc).isoformat())
    archive = package(out,task,result)
    print(result["summary"])
    return archive

if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("task",type=int)
    parser.add_argument("root",type=Path)
    parser.add_argument("exchange",type=Path)
    parser.add_argument("--persistent",action="store_true")
    args = parser.parse_args()
    def uploaded(missing):
        paths = sorted(args.exchange.glob("*.zip"))
        if not paths:
            (args.exchange/"missing.json").write_text(json.dumps(missing))
            raise SystemExit(75)
        return {p.name:p.read_bytes() for p in paths}
    archive = run_task(args.task,args.root,args.persistent,uploaded)
    (args.exchange/"archive.json").write_text(json.dumps(str(archive)))
