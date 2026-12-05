"""Transformações de concessão e circuitos exploratórios, ajustados por fold."""
import numpy as np
from sklearn.cross_decomposition import PLSRegression
from sklearn.decomposition import PCA
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.feature_selection import mutual_info_classif
from sklearn.preprocessing import StandardScaler

from stage07 import base, prep, SEED


def financial(frame):
    x = prep.check_features(frame).copy()
    score, dti, ltv, cltv, amount, rate, _, term = [x[k] for k in prep.data.FINANCIAL_FEATURES]
    monthly = rate / 1200
    x["score_ltv"] = score * ltv / 100
    x["score_dti"] = score * dti / 100
    x["dti_rate"] = dti * rate / 100
    x["cltv_gap"] = cltv - ltv
    x["log_amount"] = np.log1p(amount.where(amount>=0))
    denom = -np.expm1(-term * np.log1p(monthly))
    x["payment"] = (amount*monthly/denom.where(denom!=0)).where(monthly!=0,amount/term.where(term>0))
    x["interest_over_term"] = (term*x.payment-amount).where(term>0)
    for name in prep.NUM:
        x[name+"_missing"] = x[name].isna().astype(float)
    return x


def selection(x, y, method, n, seed):
    if method=="pca":
        return PCA(n_components=n,svd_solver="full").fit(x).transform
    if method=="pls":
        return PLSRegression(n_components=n,scale=False).fit(x,y).transform
    if method=="mi":
        # Explicit discrete mask handles one-hot and missingness indicators.
        mask = np.array([len(np.unique(col))<=2 for col in x.T])
        scores = mutual_info_classif(x,y,discrete_features=mask,random_state=seed)
    elif method=="tree":
        scores = ExtraTreesClassifier(n_estimators=48,max_depth=5,n_jobs=2,random_state=seed).fit(x,y).feature_importances_
    elif method=="l1":
        lr = base.fit("logistic",dict(C=.1,l1_ratio=1,class_weight=None),seed,"cpu",x,y)
        scores = abs(lr.coef_[0])
    elif method=="financial":
        # Score, DTI, LTV, CLTV, amount and rate in the audited numeric order.
        return lambda values:values[:,:n]
    else:
        raise ValueError(method)
    idx = np.argsort(-scores,kind="stable")[:n]
    return lambda values:values[:,idx]


def operations(theta, cfg):
    n = theta.shape[-1]
    for layer in range(cfg.get("layers",1)):
        a = theta if layer==0 else cfg.get("reload",1.)*theta
        for j in range(n):
            yield "RY",j,a[...,j]+cfg.get("bias",np.pi/4)
        if cfg.get("entangle",True):
            for j in range(n):
                yield "CNOT",j,(j+1)%n
        for j in range(n):
            yield "RZ",j,cfg.get("rz",1.)*a[...,(j+1)%n]
        for j in range(n):
            yield "RX",j,cfg.get("rx",1.)*a[...,j]
        if cfg.get("entangle",True):
            for j in range(n):
                yield "CNOT",(j+1)%n,(j+2)%n


def quantum(theta,cfg):
    n = theta.shape[1]
    idx = np.arange(2**n)
    sign = [1-2*((idx>>(n-1-j))&1) for j in range(n)]
    stride = cfg.get("stride",1)
    pairs = list(dict.fromkeys(tuple(sorted((j,(j+offset)%n))) for offset in (stride,1) for j in range(n)))[:n-1]
    basis = np.array(sign+[sign[i]*sign[j] for i,j in pairs])
    batches = []
    for start in range(0,len(theta),256):
        a = theta[start:start+256]
        psi = np.zeros((len(a),len(idx)),complex)
        psi[:,0] = 1
        for gate,j,t in operations(a,cfg):
            bit = 1<<(n-1-j)
            if gate=="CNOT":
                psi = psi[:,idx^(((idx&bit)!=0).astype(int)<<(n-1-t))]
                continue
            lo = idx[(idx&bit)==0]
            hi = lo|bit
            angle = t[:,None]/2
            u,v = psi[:,lo],psi[:,hi]
            if gate=="RZ":
                psi[:,lo],psi[:,hi] = u*np.exp(-1j*angle),v*np.exp(1j*angle)
            else:
                c,s = np.cos(angle),np.sin(angle)
                if gate=="RX":
                    psi[:,lo],psi[:,hi] = c*u-1j*s*v,c*v-1j*s*u
                else:
                    psi[:,lo],psi[:,hi] = c*u-s*v,c*v+s*u
        batches.append(abs(psi)**2 @ basis.T)
    return np.vstack(batches)


def shifted(train,hist,values,cfg):
    mu,sd = train.mean(0),np.maximum(train.std(0),1e-8)
    hm,hs = hist.mean(0),np.maximum(hist.std(0),1e-8)
    alpha = cfg.get("alpha",0.)
    if cfg.get("full",False):
        center,scale = hm,hs
    else:
        limit = cfg.get("clip",1.5)
        ratio = cfg.get("ratio",1.5)
        center = mu+alpha*sd*np.clip((hm-mu)/sd,-limit,limit)
        scale = sd if cfg.get("mean_only",False) else sd*np.exp(alpha*np.clip(np.log(hs/sd),-np.log(ratio),np.log(ratio)))
    return (values-center)/scale


def matrices(data, groups, rep, seed):
    """groups contains disjoint fit/cal/eval; hist precedes eval and has no outcome input."""
    if rep.get("frozen"):
        from stage07 import pipeline
        model = pipeline(rep["frozen"],"causal_damped" if rep.get("alpha") else "static",rep.get("alpha",0),seed)
        x = data.raw
        model.fit(x.loc[groups["fit"]])
        out = {k:model.transform(x.loc[groups[k]]) for k in ("fit","cal")}
        if rep.get("alpha"):
            prep.frozen.set_adaptation_history(model,x.loc[groups["hist"]])
        out["eval"] = model.transform(x.loc[groups["eval"]])
        return out,{}
    frames = {k:prep.check_features(data.raw.loc[v]) for k,v in groups.items()}
    if rep.get("derived",False):
        frames = {k:financial(v) for k,v in frames.items()}
    num = [k for k in frames["fit"] if k not in prep.CAT]
    transformer = prep.data.build_preprocessor(num,prep.CAT).fit(frames["fit"])
    x = {k:transformer.transform(v) for k,v in frames.items()}
    out = {k:x[k].copy() for k in ("fit","cal","eval")}
    width = len(prep.NUM)
    if rep.get("branch","both")!="angular":
        xt = x["fit"][:,:width]
        out["eval"][:,:width] = shifted(xt,x["hist"][:,:width],x["eval"][:,:width],rep)*np.maximum(xt.std(0),1e-8)+xt.mean(0)
    arm = rep.get("arm","classic")
    if arm=="classic":
        return out,dict(feature_names=transformer.get_feature_names_out().tolist())
    n = rep.get("n",6)
    proj = selection(x["fit"],data.y.loc[groups["fit"]],rep.get("selector","pca"),n,seed)
    z = {k:proj(a) for k,a in x.items()}
    sc = StandardScaler().fit(z["fit"])
    zval = {k:sc.transform(z[k]) for k in out}
    if rep.get("branch","both")!="linear":
        zval["eval"] = shifted(z["fit"],z["hist"],z["eval"],rep)
    angles = {k:2*np.arctan(v/rep.get("scale",1.)) for k,v in zval.items()}
    def mapped(a):
        if arm=="selected":
            return a
        if arm=="trig":
            return np.column_stack([np.sin(a),np.cos(a[:,:-1])*np.cos(a[:,1:])])
        return quantum(a,dict(rep,entangle=arm!="product"))
    values = {k:mapped(zval[k] if arm=="selected" else a) for k,a in angles.items()}
    scaler = StandardScaler().fit(values["fit"])
    for k in out:
        v = scaler.transform(values[k])
        out[k] = v if arm in ("isolated","selected") else np.column_stack([out[k],v])
    sample = angles["eval"][:128]
    singular = np.linalg.svd(values["eval"]-values["eval"].mean(0),compute_uv=False)
    energy = singular**2/max(float(np.sum(singular**2)),1e-12)
    centered = values["eval"]-values["eval"].mean(0)
    normalized = centered/np.maximum(np.linalg.norm(centered,axis=0),1e-12)
    corr = normalized.T@normalized
    diagnostics = dict(max_abs_pair_correlation=float(abs(corr[np.triu_indices_from(corr,k=1)]).max()),
                       saturation=float(np.mean(abs(angles["eval"])>2)),
                       effective_rank=float(np.exp(-np.sum(energy*np.log(np.maximum(energy,1e-15))))),
                       mean_variance=float(values["eval"].var(0).mean()))
    if arm in ("hybrid","isolated","product"):
        diagnostics["sign_response"] = float(abs(mapped(sample)-mapped(-sample)).mean())
        diagnostics["phase_response"] = float(abs(mapped(sample)-quantum(sample,dict(rep,rz=0,entangle=arm!="product"))).mean())
    return out,diagnostics
