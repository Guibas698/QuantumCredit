"""Entradas dos onze notebooks e consolidação de agregados."""
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
import zipfile

import numpy as np
import pandas as pd
from filelock import FileLock
from sklearn.linear_model import LogisticRegression

from stage07 import (base, prep, closure, static, Experiment, MODELS, KINDS, MATCHED, E2,
                     evaluate, model_run, winner, ALPHAS, SEED)

REPORTS = base.ROOT/"results/stage06"
ARCHIVES = base.ROOT/"resultados_experimentos_colab"


def references():
    spec, refs = closure.verify_inputs()
    paths = sorted(ARCHIVES.glob("06*/*.zip"))
    reports = {base.read_bundle(p)["kind"]:prep.data.sha256_file(p) for p in paths}
    if set(reports)!=set(static.REPS)|{"consolidation"} or len(paths)!=9:
        raise ValueError("A Etapa 06 exige nove arquivos")
    for path in paths:
        r = base.read_bundle(path)
        saved, = REPORTS.glob("06*_"+r["kind"]+"/report.json")
        if r!=prep.read_json(saved) or r["splits"]!=spec["splits"]:
            raise ValueError("Referência estática divergente")
    margin = base.ROOT/"results/stage05/05_06_confirmatory_margins/margin_record.json"
    return spec,refs,dict(provenance=base.provenance(),stage06=reports,
                          margins_sha256=prep.data.sha256_file(margin),splits=spec["splits"])


def ablation(exp):
    results, transductive = {}, {}
    for kind in ("classical_adaptive","hybrid_adaptive"):
        settings = [("E0","static",0),("E1","causal_full",1),("E2",E2,.5),
                    ("E3","transductive_batch",.5)]
        if kind=="hybrid_adaptive":
            settings.extend([("angular_only",E2,.5),("linear_only",E2,.5)])
        for name,mode,a in settings:
            spec = dict(phase="ablation",kind=kind,name=name,mode=mode,alpha=a,params=MATCHED)
            dest = transductive if name=="E3" else results
            dest[kind+"_"+name] = exp.job(spec, lambda:evaluate(exp,MODELS[kind],mode,a,
                MATCHED,"logistic","cpu",linear=name!="angular_only",angular=name!="linear_only"))
    ok = all(v["state"]=="complete" for v in [*results.values(),*transductive.values()])
    return dict(status="complete" if ok else "partial",causal=results,transductive_sensitivity=transductive)


def delayed():
    # Fixture isolada: as datas exercitam a interface congelada; nenhum dado externo é aberto.
    with TemporaryDirectory() as tmp:
        private = Path(tmp)
        idx = pd.Index(["fixture"+str(i) for i in range(12)],name="loanref")
        x = pd.DataFrame({k:np.arange(12) for k in prep.NUM},index=idx)
        for k in prep.CAT:
            x[k] = "a"
        x["quarter"] = ["2018Q1"]*8+["2018Q2"]*4
        y = pd.DataFrame({"dflag":[0,1]*6},index=idx)
        prep.write_table(x,private/"features/OOT.parquet")
        prep.write_table(y.iloc[::-1],private/"outcomes/OOT.parquet")
        rejected = []
        for q,date in [("2019Q2","2019-04-01"),("2019Q3","2019-06-30"),("2019Q4","2020-01-01")]:
            try:
                prep.matured_update(private,"OOU",q,date)
            except ValueError:
                rejected.append([q,date])
            else:
                raise RuntimeError("Janela inelegível aceita")
        for q in ["2019Q3","2019Q4"]:
            mature,target = prep.matured_update(private,"OOU",q,"2019-07-01")
            if not mature.index.equals(idx[:8]) or not target.equals(y.loc[idx[:8],"dflag"]):
                raise ValueError("Desfechos desalinhados ou imaturos")
            # Escores fictícios fixos para testar a atualização de intercepto e inclinação.
            scores = np.linspace(.1,.8,len(mature))
            recal = LogisticRegression(C=1e6,max_iter=1000).fit(base.logits(scores),target)
            if not np.isfinite(recal.predict_proba(base.logits(scores))).all():
                raise ValueError("Atualização inválida")
    return dict(status="complete",scope="fixture controlada",rejected=rejected,eligible_rows=8,
                eligible_quarters=["2019Q3","2019Q4"])


def contrasts(models):
    pairs = [("M2","M1"),("M4","M3"),("M4","M2"),("M4","R4a"),("M4","R5a"),("M4","R7a")]
    weights = {a+" - "+b:{a:1,b:-1} for a,b in pairs}
    weights["(M4 - M3) - (M2 - M1)"] = dict(M4=1,M3=-1,M2=-1,M1=1)
    rows = []
    for variant in ("raw","sigmoid"):
        for label,w in weights.items():
            row = dict(variant=variant,contrast=label)
            for metric,full in [("AP","average_precision"),("Brier","brier_score")]:
                values = {k:models[k][variant][metric] for k in w}
                row[metric] = prep.frozen.oriented_contrast(values,w,full)
            rows.append(row)
    return rows


def validate_search(kind, report, refs):
    family = "xgboost" if kind=="xgboost_adaptive" else "logistic"
    grid = base.grid(family)
    if family=="xgboost":
        best = refs[family]["selected"]
        grid = [best]+[p for p in grid if p!=best][:7]
    expected = [(a,p) for a in ALPHAS for p in grid]
    jobs = report["history"]
    actual = [(j["spec"]["alpha"],j["spec"]["params"]) for j in jobs]
    if actual!=expected or report["selected"]!=winner(jobs,refs[family]["margin"]["delta_brier_selection"]):
        raise ValueError("Cobertura ou seleção divergente em "+kind)
    assessment = report["assessment"]["optimized"]
    for key in ("alpha","params"):
        if assessment["spec"][key]!=report["selected"][key]:
            raise ValueError("Parâmetro divergente na avaliação")
    if any(j["state"]!="complete" for j in [*report["assessment"].values(),*report["stability"]]):
        raise ValueError("Avaliação incompleta")


# Revisões fixadas nos notebooks 07.01–07.10 antes e depois da correção do cache.
INPUT_REVISIONS = {"a2788c49330743412d0a238b7230f1b6542264bc",
                   "b08c7be06236c2a60aac62267a52bb6ffabe5238"}


def compatible_input(actual, expected):
    revision = actual.get("provenance", {}).get("commit")
    if revision not in INPUT_REVISIONS:
        return False
    return actual == dict(expected, provenance=dict(expected["provenance"], commit=revision))


def consolidation(paths, context):
    reports = {}
    for p in paths:
        r = base.read_bundle(p)
        k = r["kind"]
        if k in reports or k not in KINDS or not compatible_input(r["context"],context) or r["status"]!="complete":
            raise ValueError("Entrada incompatível: "+k)
        reports[k] = r
    if set(reports)!=set(KINDS):
        raise ValueError("São necessários os dez ZIPs")
    _,refs = closure.verify_inputs()
    for k in MODELS:
        validate_search(k,reports[k],refs)
    static_table = pd.read_csv(next(REPORTS.glob("*consolidation/comparacao.csv")))
    def archived(model):
        return static_table.loc[static_table.model.eq(model)].drop(columns="model").set_index("variant").to_dict("index")
    rows,metrics = [],[]
    for design in ("optimized","matched"):
        models = {}
        for label,kind in zip(["M2","M4","R4a","R5a","R6a","R7a","R3a","R1a"],MODELS):
            evaluations = reports[kind]["assessment"]
            if design in evaluations:
                models[label] = evaluations[design]["result"]
        for label,kind,orig in [("M1","classical_adaptive","logistic"),("M3","hybrid_adaptive","hybrid_static")]:
            models[label] = (archived(orig) if design=="optimized" else
                             reports[kind]["assessment"]["matched_static"]["result"])
        rows.extend(dict(design=design,**r) for r in contrasts(models))
        for label,obj in models.items():
            for v in ("raw","sigmoid"):
                metrics.append(dict(design=design,model=label,variant=v,**{
                    k:x for k,x in obj[v].items() if np.isscalar(x) and pd.notna(x)}))
    # Complementos dos três baselines nas mesmas divisões e no CPU de calibração original.
    for family in ("dummy","logistic","xgboost"):
        kind = "xgboost_adaptive" if family=="xgboost" else "classical_adaptive"
        new = reports[kind]["assessment"][family+"_static"]["result"]
        for v in ("raw","sigmoid"):
            old = archived(family)[v]
            for metric in ("AP","Brier"):
                if not np.isclose(new[v][metric],old[metric],rtol=0,atol=1e-8):
                    raise ValueError(f"Reconciliação {family} {v} {metric} divergente")
            metrics.append(dict(design="baseline_reproduced",model=family,variant=v,
                                **{k:x for k,x in new[v].items() if np.isscalar(x)}))
    return dict(status="complete",contrasts=rows,metrics=metrics,
                input_revisions={k:r["context"]["provenance"]["commit"] for k,r in reports.items()},
                inputs={k:base.signature(r) for k,r in reports.items()})


def bundle(output,r):
    items = {"report.json":base.packed(r),"resumo.md":r["summary"].encode()}
    for k in ("metrics","contrasts"):
        if k in r:
            items[k+".csv"] = pd.DataFrame(r[k]).to_csv(index=False).encode()
    items["manifest.json"] = base.packed({k:base.digest(v) for k,v in items.items()})
    path = output/f"QuantumCredit_07_{r['kind']}.zip"
    tmp = path.with_suffix(".tmp")
    with zipfile.ZipFile(tmp,"w",zipfile.ZIP_DEFLATED) as z:
        for k,v in items.items():
            z.writestr(k,v)
    base.read_bundle(tmp)
    tmp.replace(path)
    return path


def colab(kind,persistent=False):
    from google.colab import drive, files
    root = Path("/content/quantumcredit")
    if persistent:
        drive.mount("/content/drive")
        root = Path("/content/drive/MyDrive/QuantumCredit")
    cache = root/("cache" if persistent else "data")/"fm12_v3"
    output = root/"results/stage07"
    output.mkdir(exist_ok=True,parents=True)
    cache.mkdir(exist_ok=True,parents=True)
    spec,refs,context = references()
    env = base.environment(cache)
    with FileLock(str(output/(kind+".lock"))), prep.data.meter() as cost:
        if kind=="delayed_supervised_update":
            report = delayed()
        elif kind=="consolidation":
            paths = {k:output/f"QuantumCredit_07_{k}.zip" for k in KINDS}
            missing = {k for k,p in paths.items() if not p.exists() or base.read_bundle(p)["status"]!="complete"}
            if missing:
                print("Importe os ZIPs completos:",sorted(missing))
                for v in files.upload().values():
                    r = base.read_bundle(BytesIO(v))
                    if r["kind"] not in missing or not compatible_input(r["context"],context) or r["status"]!="complete":
                        raise ValueError("ZIP incompatível")
                    paths[r["kind"]].write_bytes(v)
            report = consolidation(paths.values(),context)
        else:
            from stage07_train_cache import load_train
            directories = [Path("/content/quantumcredit/data/fm12_v3"), Path("/content")]
            if persistent:
                directories.extend([root/"data/fm12_v3", root])
            data = load_train(cache,directories)
            closure.verify_splits(data,spec)
            scope = dict(context=context,libs=env["bibliotecas"],gpu=env["gpus_alocadas"])
            exp = Experiment(data,cache/"stage07_private"/kind,scope)
            report = ablation(exp) if kind=="adaptation_ablation" else model_run(exp,kind,refs,env)
            report["feature_cache"] = exp.logs
    report.update(kind=kind,cost=cost,environment=env,context=context,
                  summary=f"Etapa 07 · {kind} · {report['status']}. Resultados internos ou validação controlada.")
    path = bundle(output,report)
    print(report["summary"])
    files.download(str(path))
    return path
