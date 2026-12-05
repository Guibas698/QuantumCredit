"""Espaços de busca e classificadores para a exploração 07.5."""
import copy
import warnings

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import SplineTransformer

from stage07 import base

NAMES = ["financial_feature_engineering","supervised_feature_selection","quantum_feature_optimization",
         "logistic_fine_tuning","xgboost_optimization","catboost_optimization","lightgbm_optimization",
         "interpretable_models","mlp_optimization","rare_event_losses","temporal_adaptation_optimization",
         "ensemble_stacking","consolidation"]
ARMS = {
    1:["original","derived","selected"],2:["selected","isolated","hybrid","product","trig"],
    3:["hybrid","product","trig"],4:["classic","hybrid","trig"],
    5:["original","derived","hybrid","trig"],6:["classic","hybrid"],7:["classic","hybrid"],
    8:["spline","gam","ebm","ebm_pair"],9:["classic","hybrid"],
    10:["bce","weighted","focal"],11:["classic","hybrid","product","trig"]}
SELECTORS = ["pca","mi","l1","tree","pls","financial"]


def settings(task,arm,t):
    r = dict(arm=arm if arm in ("selected","isolated","hybrid","product","trig") else "classic",
             derived=arm!="original",alpha=0.,selector="pca")
    m = dict(family="logistic",C=.1,l1_ratio=0.,weight=1.)
    if task==2:
        r["selector"] = SELECTORS[t.number%len(SELECTORS)]
    if task==3 and t.number>0:
        r.update(scale=t.suggest_float("scale",.1,5,log=True), n=t.suggest_categorical("qubits",[4,6]),
                 rz=t.suggest_float("rz",.4,1.6),rx=t.suggest_float("rx",.4,1.6),
                 bias=t.suggest_categorical("bias",[0.,np.pi/8,np.pi/4]),layers=t.suggest_int("layers",1,2),
                 reload=t.suggest_float("reload",.4,1.6),stride=t.suggest_int("stride",1,2))
    if task==4:
        m.update(C=t.suggest_float("C",.001,10,log=True),l1_ratio=t.suggest_categorical("l1_ratio",[0.,.1,.25,.5,.75,1.]),
                 weight=t.suggest_categorical("weight",[1.,1.5,2.]),tol=t.suggest_categorical("tol",[1e-4,3e-5]))
        r["alpha"] = t.suggest_categorical("alpha",[0.,.25,.4,.5,.6,.75,1.])
    if task in (5,6,7):
        depth = t.suggest_int("depth",2,6)
        m = dict(family={5:"xgb",6:"cat",7:"lgb"}[task],depth=depth,
                 trees=t.suggest_int("trees",100,700,step=100),lr=t.suggest_float("lr",.012,.18,log=True),
                 weight=t.suggest_categorical("weight",[1.,1.5,2.,3.]),l2=t.suggest_float("l2",.05,25,log=True))
        if task in (5,7):
            m.update(col=t.suggest_float("column_fraction",.55,1),sub=t.suggest_float("row_fraction",.6,1),
                     l1=t.suggest_float("l1",1e-4,5,log=True))
        if task==5:
            m.update(child=t.suggest_int("child_weight",1,32),gamma=t.suggest_float("gamma",0,2))
        if task==6:
            m.update(random=t.suggest_float("random_strength",.05,3,log=True),
                     temp=t.suggest_float("bagging_temperature",0,2),bins=t.suggest_categorical("border_count",[32,64,128]))
        if task==7:
            m.update(leaves=min(2**depth,t.suggest_int("leaves",4,48)),child=t.suggest_int("min_child_samples",30,250))
    if task==8:
        m = (dict(family=arm,knots=t.suggest_int("knots",3,7),C=t.suggest_float("C",.002,2,log=True),
                  curvature=t.suggest_float("curvature",.1,100,log=True) if arm=="gam" else 0.)
             if arm in ("spline","gam") else dict(family="ebm",interactions=0 if arm=="ebm" else 3,
                 bins=t.suggest_categorical("bins",[32,64,128]),lr=t.suggest_float("lr",.01,.1,log=True)))
    if task in (9,10):
        m = dict(family="mlp",layers=t.suggest_int("layers",1,3),width=t.suggest_categorical("width",[16,32,64]),
                 dropout=t.suggest_float("dropout",.05,.4),decay=t.suggest_float("decay",1e-6,.01,log=True),
                 lr=t.suggest_float("lr",.0003,.005,log=True),batch=t.suggest_categorical("batch",[256,512]),
                 gamma=t.suggest_categorical("gamma",[.5,1.,2.]) if arm=="focal" else 0.,
                 weight=t.suggest_categorical("weight",[1.5,2.,3.]) if arm=="weighted" else 1.)
    if task==11 and t.number<4:
        r.update(alpha=[0.,1.,.5,.5][t.number],full=t.number==1,mean_only=t.number==3)
    if task==11 and t.number>=4:
        r.update(alpha=t.suggest_float("alpha",0,1),branch=t.suggest_categorical("branch",["both","angular","linear"]),
                 full=False,mean_only=t.suggest_categorical("mean_only",[False,True]),
                 clip=t.suggest_float("clip",.5,2.5),ratio=t.suggest_float("ratio",1.1,2),
                 window=t.suggest_categorical("window",["last","all"]),scale=t.suggest_float("scale",.1,5,log=True))
    return {"rep":r,"model":m}


def focal(logits,y,gamma=0.,weight=1.):
    import torch
    # log-sigmoid remains finite for extreme margins and gives BCE at gamma=0.
    signed = (2*y-1)*logits
    return (-torch.nn.functional.logsigmoid(signed)*torch.sigmoid(-signed).pow(gamma)*(1+(weight-1)*y)).mean()


def neural(m,x,y,seed,device):
    import torch
    from torch import nn
    torch.manual_seed(seed)
    torch.set_num_threads(2)
    rng = np.random.default_rng(seed)
    idx = rng.permutation(len(y))
    stop,fit = np.split(idx,[max(1,len(y)//8)])
    layers = []
    size = x.shape[1]
    for _ in range(m["layers"]):
        layers.extend([nn.Linear(size,m["width"]),nn.ReLU(),nn.Dropout(m["dropout"])])
        size = m["width"]
    net = nn.Sequential(*layers,nn.Linear(size,1)).to(device)
    tx = torch.tensor(x,dtype=torch.float32,device=device)
    ty = torch.tensor(np.asarray(y),dtype=torch.float32,device=device)
    optim = torch.optim.AdamW(net.parameters(),lr=m["lr"],weight_decay=m["decay"])
    best,stale,state = np.inf,0,None
    for _ in range(40):
        net.train()
        for batch in np.array_split(rng.permutation(fit),max(1,int(np.ceil(len(fit)/m["batch"])))):
            optim.zero_grad()
            loss = focal(net(tx[batch]).flatten(),ty[batch],m["gamma"],m["weight"])
            loss.backward()
            optim.step()
        net.eval()
        with torch.no_grad():
            score = focal(net(tx[stop]).flatten(),ty[stop]).item()
        if score<best-1e-5:
            best,stale,state = score,0,copy.deepcopy(net.state_dict())
        else:
            stale += 1
            if stale>=5:
                break
    if state is None:
        raise ValueError("Treino neural sem perda finita")
    net.load_state_dict(state)
    def predict(values):
        with torch.no_grad():
            return np.concatenate([torch.sigmoid(net(torch.tensor(b,dtype=torch.float32,device=device))).flatten().cpu().numpy()
                                   for b in np.array_split(values,max(1,int(np.ceil(len(values)/4096))))])
    return predict


class AdditiveBasis(TransformerMixin,BaseEstimator):
    """Spline blocks with ridge plus a within-feature second-difference penalty."""
    def __init__(self,knots,curvature):
        self.knots = knots
        self.curvature = curvature

    def fit(self,x,y=None):
        self.numeric_ = [j for j,col in enumerate(x.T) if len(np.unique(col))>2]
        self.binary_ = [j for j in range(x.shape[1]) if j not in self.numeric_]
        self.splines_ = SplineTransformer(n_knots=self.knots,include_bias=False).fit(x[:,self.numeric_])
        width = self.splines_.n_features_out_//len(self.numeric_)
        d = np.diff(np.eye(width),n=2,axis=0)
        # For beta=L^-T eta, the logistic L2 penalty on eta is beta^T (I+lambda D^TD) beta.
        self.mapping_ = np.linalg.inv(np.linalg.cholesky(np.eye(width)+self.curvature*d.T@d).T)
        return self

    def transform(self,x):
        blocks = self.splines_.transform(x[:,self.numeric_]).reshape(len(x),len(self.numeric_),-1)
        return np.column_stack([(blocks@self.mapping_).reshape(len(x),-1),x[:,self.binary_]])


def learner(m,x,y,seed,device):
    f = m["family"]
    if f=="mlp":
        return neural(m,x,y,seed,device)
    if f=="archived":
        fitted = base.fit(m["kind"],m["params"],seed,"cpu",x,y)
        return lambda a:fitted.predict_proba(a)[:,1]
    if f=="logistic":
        ratio = m["l1_ratio"]
        model = LogisticRegression(C=m["C"],solver="lbfgs" if ratio==0 else "saga",
            penalty="l2" if ratio==0 else "l1" if ratio==1 else "elasticnet",
            l1_ratio=ratio if 0<ratio<1 else None,class_weight={0:1,1:m["weight"]},
            tol=m.get("tol",1e-4),max_iter=4000,random_state=seed)
        # sklearn 1.8+ specifies the penalty via l1_ratio.
        from packaging.version import Version
        import sklearn
        if Version(sklearn.__version__)>=Version("1.8"):
            model = LogisticRegression(C=m["C"],solver="lbfgs" if ratio==0 else "saga",l1_ratio=ratio,
                class_weight={0:1,1:m["weight"]},tol=m.get("tol",1e-4),max_iter=4000,random_state=seed)
    elif f=="xgb":
        from xgboost import XGBClassifier
        model = XGBClassifier(tree_method="hist",device=device,n_jobs=2,random_state=seed,
            max_depth=m["depth"],learning_rate=m["lr"],n_estimators=m["trees"],min_child_weight=m["child"],
            gamma=m["gamma"],subsample=m["sub"],colsample_bytree=m["col"],reg_lambda=m["l2"],
            reg_alpha=m["l1"],scale_pos_weight=m["weight"])
    elif f=="cat":
        from catboost import CatBoostClassifier
        model = CatBoostClassifier(task_type="GPU" if device=="cuda" else "CPU",thread_count=2,
            random_seed=seed,verbose=False,allow_writing_files=False,iterations=m["trees"],depth=m["depth"],
            learning_rate=m["lr"],l2_leaf_reg=m["l2"],random_strength=m["random"],bootstrap_type="Bayesian",
            bagging_temperature=m["temp"],border_count=m["bins"],class_weights=[1,m["weight"]])
    elif f=="lgb":
        from lightgbm import LGBMClassifier
        model = LGBMClassifier(n_jobs=2,verbosity=-1,random_state=seed,max_depth=m["depth"],num_leaves=m["leaves"],
            min_child_samples=m["child"],learning_rate=m["lr"],n_estimators=m["trees"],subsample_freq=1,
            subsample=m["sub"],colsample_bytree=m["col"],reg_lambda=m["l2"],reg_alpha=m["l1"],scale_pos_weight=m["weight"])
    elif f in ("spline","gam"):
        model = make_pipeline(AdditiveBasis(m["knots"],m["curvature"]),
                              LogisticRegression(C=m["C"],max_iter=4000))
    elif f=="ebm":
        from interpret.glassbox import ExplainableBoostingClassifier
        model = ExplainableBoostingClassifier(max_bins=m["bins"],interactions=m["interactions"],learning_rate=m["lr"],
                                               outer_bags=4,n_jobs=2,random_state=seed)
    else:
        raise ValueError(f)
    with warnings.catch_warnings():
        warnings.simplefilter("error",ConvergenceWarning)
        model.fit(x,y)
    if f=="xgb":
        import json
        actual = json.loads(model.get_booster().save_config())["learner"]["generic_param"]["device"]
        if actual.split(":")[0]!=device:
            raise ValueError("Fallback de dispositivo XGBoost")
    def predict(a):
        return model.predict_proba(a)[:,1]
    if f=="ebm":
        predict.interpretation = dict(terms=model.term_names_,importance=model.term_importances().tolist())
    if f in ("spline","gam"):
        basis = model[0]
        coef = model[-1].coef_[0]
        stop = len(basis.numeric_)*basis.mapping_.shape[0]
        predict.interpretation = dict(numeric_indices=basis.numeric_,binary_indices=basis.binary_,
            spline_coefficients=(coef[:stop].reshape(len(basis.numeric_),-1)@basis.mapping_.T).tolist(),
            binary_coefficients=coef[stop:].tolist(),knots=[b.t.tolist() for b in basis.splines_.bsplines_])
    return predict
