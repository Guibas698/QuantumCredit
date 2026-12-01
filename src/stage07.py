"""Experimentos internos com adaptação causal. A única partição real lida é TRAIN."""
from copy import deepcopy
from time import perf_counter

import numpy as np
import pandas as pd
from filelock import FileLock
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

import stage06 as static
from stage06 import base, prep, closure, SEED

MODELS = dict(classical_adaptive="classical", hybrid_adaptive="hybrid_qfm_nc",
              rbf_adaptive="hybrid_rbf", polynomial_adaptive="hybrid_poly",
              exact_classical_adaptive="hybrid_exact_1l", no_entanglement_adaptive="hybrid_qfm_noent",
              quantum_only_adaptive="quantum_only", xgboost_adaptive="classical")
KINDS = [*MODELS, "adaptation_ablation", "delayed_supervised_update"]
ALPHAS = (0.25, 0.5, 0.75)
MATCHED = {"C": 0.1, "class_weight": None, "l1_ratio": 0}
E2 = "causal_damped"


def pipeline(rep, mode, alpha, seed, linear=True, angular=True):
    return prep.frozen.build_factorial_feature_pipeline(prep.NUM, prep.CAT, representation=rep,
        adaptation=mode, alpha=alpha, seed=seed, force_numpy=True,
        adapt_linear_branch=linear, adapt_nonlinear_branch=angular)


def history_ids(data, train, quarter="2016Q4"):
    source = prep.history_source("TRAIN", quarter)[1]
    if not data.q.loc[train].isin(prep.CONFIG["development"]).all():
        raise ValueError("Desenvolvimento contém coorte inelegível")
    ids = train[data.q.loc[train].eq(source)]
    if ids.empty:
        raise ValueError("Histórico ausente")
    return ids


def describe(x):
    return dict(mean=x.mean(axis=0).tolist(), sd=x.std(axis=0).tolist(),
                quantiles=np.quantile(x, [.05,.5,.95], axis=0).tolist())


def correlations(x):
    centered = x - x.mean(axis=0)
    norm = np.linalg.norm(centered, axis=0)
    z = centered / np.where(norm > 1e-10, norm, 1)
    return (z.T @ z).tolist()


def effective_parameters(model, frame):
    """Momentos realmente aplicados a um grupo, inclusive na sensibilidade E3."""
    values = model["prep"].transform(frame)
    result = {}
    for est in prep.frozen._iter_estimators(model):
        if isinstance(est, static.stage03.AdaptiveAngularEncoder):
            mu, sd = est._effective_moments(est.pca_.transform(values))
            result["angular"] = [mu.tolist(), sd.tolist()]
        if isinstance(est, prep.frozen.AdaptiveLinearStandardizer):
            numeric = values[:, :est.n_adapt]
            if est.mode == "transductive_batch":
                mu, sd = numeric.mean(0), numeric.std(0)
            else:
                mu, sd = est.ref_mu_, est.ref_sigma_
            result["linear"] = [a.tolist() for a in prep.frozen.damped_moments(
                est.mu0_,est.sigma0_,mu,sd,est.mode,est.alpha,est.clip_mean_sigma,est.clip_std_ratio)]
    return result


class Experiment:
    def __init__(self, data, directory, context):
        self.data = data
        self.directory = directory / base.signature(context)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.groups = {"fit": data.dev, **data.parts}
        self.logs = {}

    def features(self, rep, mode, alpha, groups, seed=SEED, linear=True, angular=True):
        train = groups["fit"]
        data = self.data
        hist = history_ids(data, train) if mode in (E2, "causal_full") else train[:0]
        for name, ids in groups.items():
            if name != "fit" and (not train.intersection(ids).empty or not
                    data.q.loc[ids].isin(prep.CONFIG["development"] if name=="held" else ["2016Q4"]).all()):
                raise ValueError("Divisão temporal inválida")
        frame = prep.check_features(data.raw.loc[train])
        history = prep.check_features(data.raw.loc[hist])
        key = dict(rep=rep, mode=mode, alpha=alpha, linear=linear, angular=angular,
                   clip_mean_sigma=1.5, clip_std_ratio=1.5, seed=seed,
                   history=prep.membership(hist), history_values=base.digest(
                       pd.util.hash_pandas_object(history).to_numpy().tobytes()),
                   groups={k:prep.membership(v) for k,v in groups.items()})
        folder = self.directory / base.signature(key)
        folder.mkdir(exist_ok=True)
        with FileLock(str(folder/"write.lock")):
            meta = folder/"features.json"
            if meta.exists():
                info = base.unpack(prep.read_json(meta))
                if info["key"] != key:
                    raise ValueError("Identidade de cache divergente")
            else:
                info = {}
            paths = {k:folder/(name+".npy") for k,name in info.get("array_keys",{}).items()}
            valid = set(paths)==set(groups) and all(path.is_file() and
                prep.data.sha256_file(path)==info["hashes"][k] for k,path in paths.items())
            if not valid:
                start = perf_counter()
                model = pipeline(rep, "static", alpha, seed).fit(frame)
                hashes, diagnostics, moments = {}, {}, {}
                for k,ids in groups.items():
                    current = deepcopy(model)
                    x = prep.check_features(data.raw.loc[ids])
                    active = k not in ("fit","held")
                    for est in prep.frozen._iter_estimators(current):
                        if isinstance(est, prep.frozen.AdaptiveLinearStandardizer):
                            est.mode = mode if active and linear else "static"
                        if isinstance(est, static.stage03.AdaptiveAngularEncoder):
                            est.mode = mode if active and angular else "static"
                    if active and len(hist):
                        prep.frozen.set_adaptation_history(current, history)
                    values = current.transform(x)
                    if not np.isfinite(values).all():
                        raise ValueError("Representação não finita")
                    moments[k] = effective_parameters(current,x)
                    array_key = base.signature(dict(request=key,group=k,effective=moments[k]))
                    name = paths[k] = folder/(array_key+".npy")
                    tmp = folder/(k+".part.npy")
                    np.save(tmp,values,allow_pickle=False)
                    tmp.replace(name)
                    hashes[k] = prep.data.sha256_file(name)
                    if k=="assessment":
                        arr = current["prep"].transform(x)
                        diagnostics = dict(features=describe(values), correlations=correlations(values),
                                           input=describe(arr))
                        branch = (current if rep=="quantum_only" else
                                  dict(current["union"].transformer_list)["nonlinear"] if "union" in current.named_steps else None)
                        if branch is not None:
                            angles = branch["ang"].transform(arr)
                            diagnostics["map_output"] = describe(branch["map"].transform(angles))
                        for est in prep.frozen._iter_estimators(current):
                            if isinstance(est, static.stage03.AdaptiveAngularEncoder):
                                pc = est.pca_.transform(arr)
                                diagnostics.update(pc=describe(pc), centered_pc=describe(est.transform_standardized(arr)),
                                                   saturation=est.diagnose_saturation(arr))
                            if isinstance(est, prep.frozen.AdaptiveLinearStandardizer):
                                transformed = est.transform(arr)
                                diagnostics["binary_unchanged"] = bool(np.array_equal(
                                    arr[:,est.n_adapt:],transformed[:,est.n_adapt:]))
                info = dict(key=key, array_keys={k:p.stem for k,p in paths.items()}, hashes=hashes, diagnostics=diagnostics, effective_moments=moments,
                            seconds=perf_counter()-start)
                base.checked_json(meta,info)
        effective_key = dict(key, effective_moments=info["effective_moments"])
        self.logs[base.signature(effective_key)] = info
        return {k:np.load(path,mmap_mode="r") for k,path in paths.items()}

    def job(self, spec, operation):
        rec = base.checkpoint(self.directory,spec,operation)
        print(spec["phase"],spec.get("alpha",""),rec["state"],rec.get("error",""),flush=True)
        return rec


def winner(rows, tolerance):
    valid = [r for r in rows if r["state"]=="complete"]
    if not valid:
        raise ValueError("Nenhuma configuração convergiu")
    floor = min(r["result"]["Brier"] for r in valid)
    eligible = [r for r in valid if r["result"]["Brier"]<=floor+tolerance]
    return min(eligible,key=lambda r:(-r["result"]["AP"],r["spec"]["params"].get("C",0),
               r["spec"]["alpha"],r["result"]["Brier"],base.signature(r["spec"]["params"])))["spec"]


def evaluate(exp, rep, mode, alpha, params, family, device, linear=True, angular=True):
    groups, data = exp.groups, exp.data
    arrays = exp.features(rep,mode,alpha,groups,linear=linear,angular=angular)
    train = groups["fit"]
    y = data.y.loc[train].to_numpy()
    oof = np.empty(len(y))
    for a,b in StratifiedKFold(3,shuffle=True,random_state=SEED).split(y,y):
        folds = exp.features(rep,"static",0,{"fit":train[a],"held":train[b]})
        model = base.fit(family,params,SEED,device,folds["fit"],y[a])
        oof[b] = model.predict_proba(folds["held"])[:,1]
    model = base.fit(family,params,SEED,device,arrays["fit"],y)
    raw = model.predict_proba(arrays["assessment"])[:,1]
    reference = exp.features(rep,"static",0,groups)
    static_p = model.predict_proba(reference["assessment"])[:,1]
    cal = model.predict_proba(arrays["calibration"])[:,1]
    sigmoid = LogisticRegression(C=1e6,max_iter=1000).fit(base.logits(cal),data.y.loc[groups["calibration"]])
    def calibrated(p):
        return sigmoid.predict_proba(base.logits(p))[:,1]
    target = data.y.loc[groups["assessment"]]
    delta = np.asarray(arrays["assessment"])-reference["assessment"]
    return dict(raw=static.extended(target,raw,y.mean(),static.f1_threshold(y,oof)),
                sigmoid=static.extended(target,calibrated(raw),y.mean(),static.f1_threshold(y,calibrated(oof))),
                mean_abs_probability_change=float(np.abs(raw-static_p).mean()),
                mean_abs_feature_change=np.abs(delta).mean(0).tolist())


def fit_selection(exp, arrays, params, family, device, groups, seed):
    model = base.fit(family,params,seed,device,arrays["fit"],exp.data.y.loc[groups["fit"]])
    return base.scores(exp.data.y.loc[groups["selection"]], model.predict_proba(arrays["selection"])[:,1])


def model_run(exp, kind, refs, env):
    rep = MODELS[kind]
    family = "xgboost" if kind=="xgboost_adaptive" else "logistic"
    grid = base.grid(family)
    device = "cpu"
    budget = {}
    search = {k:exp.groups[k] for k in ("fit","selection")}
    if family=="xgboost":
        # Include the archived R1s winner and the first seven distinct sampled candidates.
        best = refs[family]["selected"]
        grid = [best]+[p for p in grid if p!=best][:7]
        small = exp.data.matrices(["selection"],size=25000,seed=base.SEEDS[0])
        record = exp.job(dict(phase="benchmark",family=family), lambda:base.plan(
            family,small,bool(env["gpus_alocadas"])))
        budget = record["result"]
        device = budget["device"]
    records = []
    for alpha in ALPHAS:
        arrays = exp.features(rep,E2,alpha,search)
        for params in grid:
            spec = dict(phase="search",kind=kind,alpha=alpha,params=params,device=device)
            records.append(exp.job(spec,lambda:fit_selection(exp,arrays,params,family,device,search,SEED)))
    result = dict(history=records,budget=budget,device=device)
    if not any(r["state"]=="complete" for r in records):
        return dict(result,status="partial")
    selected = winner(records,refs[family]["margin"]["delta_brier_selection"])
    params,alpha = selected["params"],selected["alpha"]
    evals = {}
    settings = [("optimized",E2,alpha,params)]
    if family=="logistic":
        settings.append(("matched",E2,.5,MATCHED))
    if kind in ("classical_adaptive","hybrid_adaptive"):
        settings.append(("matched_static","static",0,MATCHED))
    if kind=="classical_adaptive":
        settings.extend([("logistic_static","static",0,refs["logistic"]["selected"]),
                         ("dummy_static","static",0,refs["dummy"]["selected"])])
    if family=="xgboost":
        settings.append(("xgboost_static","static",0,refs[family]["selected"]))
    for label,mode,a,p in settings:
        f = "dummy" if label=="dummy_static" else family
        spec = dict(phase="assessment",family=f,rep=rep,mode=mode,alpha=a,params=p,device="cpu" if label.endswith("_static") else device)
        evals[label] = exp.job(spec,lambda:evaluate(exp,rep,mode,a,p,f,spec["device"]))
    stability = []
    for size in prep.PROTOCOL["sampling"]["scale_analysis_train_sizes"]:
        for seed in base.SEEDS:
            sampled = prep.natural_sample(exp.data.raw.index,size,seed)
            groups = dict(fit=sampled[exp.data.q.loc[sampled].isin(prep.CONFIG["development"])],
                          selection=search["selection"])
            arrays = exp.features(rep,E2,alpha,groups,seed)
            spec = dict(phase="stability",size=size,seed=seed,params=params,alpha=alpha,kind=kind,device=device)
            stability.append(exp.job(spec,lambda:fit_selection(exp,arrays,params,family,device,groups,seed)))
    ok = all(r["state"]=="complete" for r in [*evals.values(),*stability])
    return dict(result,status="complete" if ok else "partial",selected=selected,assessment=evals,stability=stability)
