"""Decision metrics, validation threshold search, and robustness experiments."""
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, confusion_matrix, brier_score_loss)
from .config import FN_COST, FP_COST, SEED, MAX_FPR

def score(model,X):
    return model.predict_proba(X)[:, list(model.classes_).index(1)]

def metrics(y, scores, threshold):
    pred=(scores>=threshold).astype(int)
    tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1]).ravel()
    return {"accuracy":accuracy_score(y,pred),"precision":precision_score(y,pred,zero_division=0),
            "recall":recall_score(y,pred,zero_division=0),"f1":f1_score(y,pred,zero_division=0),
            "roc_auc":roc_auc_score(y,scores) if len(np.unique(y))==2 else float("nan"),
            "brier":brier_score_loss(y,scores),"tn":int(tn),"fp":int(fp),"fn":int(fn),"tp":int(tp),
            "cost":int(FN_COST*fn+FP_COST*fp),"cost_per_record":(FN_COST*fn+FP_COST*fp)/len(y),
            "threshold":float(threshold),"n":len(y)}

def threshold_search(y,scores):
    rows=[]
    for t in np.r_[np.linspace(0,1,101),1.000001]:
        rows.append(metrics(y,scores,t))
    for row in rows:
        row["fpr"] = row["fp"] / max(1, row["fp"] + row["tn"])
        row["eligible"] = row["fpr"] <= MAX_FPR
    feasible = [row for row in rows if row["eligible"]]
    best=min(feasible,key=lambda r:(r["cost"],-r["f1"],abs(r["threshold"]-.5)))
    return best["threshold"],pd.DataFrame(rows)

def robustness(model,Xtrain,Xtest,ytest,threshold):
    rng=np.random.default_rng(SEED)
    # Work on copies. Do not refit or change the threshold.
    missing=Xtest.copy()
    mask=rng.random(missing.shape)<.10
    missing=missing.mask(mask)
    noisy=Xtest.copy().astype(float)
    # Add independent Gaussian perturbations to all nonbinary features,
    # scale derived solely from the training distribution; clip at zero.
    spread=(Xtrain.quantile(.75)-Xtrain.quantile(.25)).to_numpy(dtype=float)
    binary=Xtrain.nunique().to_numpy()<=2
    delta=rng.normal(0,.20,size=noisy.shape)*spread
    delta[:,binary]=0
    noisy.iloc[:,:]=np.maximum(noisy.to_numpy()+delta,0)
    for col in ["host_digit_ratio", "unique_ratio", "vowel_ratio"]:
        noisy[col]=noisy[col].clip(0,1)
    # Observed distribution shift: long hosts, cutoff fixed from training.
    cutoff=float(Xtrain.host_length.quantile(.75))
    long_mask=Xtest.host_length>=cutoff
    tests=[("Clean",Xtest,ytest),("10% feature values missing",missing,ytest),
           ("Numeric noise: 0.20 x train IQR",noisy,ytest),
           ("Long-host subgroup",Xtest.loc[long_mask],ytest.loc[long_mask])]
    rows=[]
    for name,X,y in tests:
        rows.append({"scenario":name,**metrics(y,score(model,X),threshold)})
    return pd.DataFrame(rows),{"missing_fraction_realized":float(mask.mean()),
                              "noise_fraction_of_train_iqr":.20,
                              "long_host_cutoff_train_q75":cutoff}
