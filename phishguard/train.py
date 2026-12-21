"""Reproducible experiments. Only access the held-out test set after model selection."""
import argparse
import json
import time
import warnings
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.base import clone
from sklearn.model_selection import StratifiedGroupKFold,GridSearchCV
from sklearn.metrics import f1_score, roc_curve
from sklearn.neighbors import KNeighborsClassifier
from threadpoolctl import threadpool_limits
from .config import DATA, RESULTS, ARTIFACTS, SEED, FN_COST, FP_COST
from .features import FEATURES
from .baseline_models import baseline_specs
from .advanced_models import advanced_specs
from .preprocess import make_pipeline
from .knn_scratch import ScratchKNN
from .evaluate import metrics, score, threshold_search, robustness

def dump(path,obj):
    path.write_text(json.dumps(obj,indent=2,default=str),encoding="utf-8")

def verify_scratch(knn,Xtrain,ytrain,Xval,yval):
    transform=knn[:-1]
    train=transform.transform(Xtrain)
    val=transform.transform(Xval)
    k=knn.named_steps["model"].n_neighbors
    # Fixed verification subsets, same transformed inputs and same K for both.
    rng=np.random.default_rng(SEED)
    tr_idx=rng.choice(len(train),min(4000,len(train)),replace=False)
    va_idx=rng.choice(len(val),min(1000,len(val)),replace=False)
    a,b=train[tr_idx],val[va_idx]
    ya,yb=ytrain.to_numpy()[tr_idx],yval.to_numpy()[va_idx]
    scratch=ScratchKNN(k=k).fit(a,ya)
    library=KNeighborsClassifier(n_neighbors=k,algorithm="brute",n_jobs=1).fit(a,ya)
    s=scratch.predict_proba(b)[:,1]
    l=library.predict_proba(b)[:,1]
    sp=(s>.5).astype(int); lp=(l>.5).astype(int) # class 0 wins exact vote tie
    d=np.abs(s-l)>1e-10
    boundary=0
    for q in b[d]:
        ds=np.sum((a-q)**2,axis=1)
        v=np.partition(ds,[k-1,k])
        boundary+=int(np.isclose(v[k-1],v[k],rtol=1e-10,atol=1e-10))
    result={"k":int(k),"train_records":len(a),"validation_records":len(b),
            "label_agreement":float(np.mean(sp==lp)),
            "probability_agreement":float(np.mean(~d)),
            "score_mae":float(np.mean(np.abs(s-l))),
            "score_difference_count":int(d.sum()),"boundary_tie_count_among_differences":boundary,
            "scratch_f1":float(f1_score(yb,sp)),"library_f1":float(f1_score(yb,lp))}
    toy=np.array([[0.,0.],[1.,0.],[5.,5.],[6.,5.]])
    ty=np.array([0,0,1,1])
    q=np.array([[.2,.1],[5.8,5.1]])
    equal=np.array_equal(ScratchKNN(1).fit(toy,ty).predict(q),
            KNeighborsClassifier(n_neighbors=1).fit(toy,ty).predict(q))
    result["untied_toy_predictions_equal"]=bool(equal)
    assert equal
    return result

def plots(cv,control,final,roc,robust):
    colors=["#195f8c","#4d97ab","#dca643","#598d70"]
    # Validation-only controlled experiments.
    fig,ax=plt.subplots(figsize=(7.3,3.1))
    ax.barh(control["experiment"],control["f1"],color=[colors[0],colors[1],colors[2]])
    for i,x in enumerate(control.f1):
        ax.text(min(x+.012,.95),i,f"{x:.3f}",va="center",fontsize=9)
    ax.set_xlim(0,1.07); ax.set_xlabel("Validation F1 (threshold 0.5)")
    ax.invert_yaxis(); fig.tight_layout(); fig.savefig(RESULTS/"feature_experiments.png",dpi=170); plt.close(fig)
    depth=cv[(cv.model=="Decision Tree") & cv.params.str.contains('"model__min_samples_leaf": 1',regex=False)].copy()
    depths=[json.loads(p)["model__max_depth"] for p in depth.params]
    depth["depth"]=[999 if x is None else x for x in depths]; depth=depth.sort_values("depth")
    fig,ax=plt.subplots(figsize=(7.3,3.15))
    x=np.arange(len(depth)); ax.plot(x,depth.mean_train_f1,"o-",label="Train",color=colors[0])
    ax.plot(x,depth.mean_cv_f1,"o-",label="CV validation",color=colors[2])
    ax.set_xticks(x,[str(d) if d!=999 else "Unlimited" for d in depth.depth])
    ax.set_xlabel("Decision tree maximum depth"); ax.set_ylabel("F1 score")
    ax.legend(loc="lower right"); ax.grid(alpha=.2); fig.tight_layout()
    fig.savefig(RESULTS/"tree_depth.png",dpi=170); plt.close(fig)
    fig,ax=plt.subplots(figsize=(7.3,3.4))
    for name,(fpr,tpr,auc) in roc.items(): ax.plot(fpr,tpr,label=f"{name} ({auc:.3f})")
    ax.plot([0,1],[0,1],"--",color="grey",alpha=.6); ax.set(xlabel="False positive rate",ylabel="True positive rate",xlim=(0,1),ylim=(0,1.02))
    ax.legend(fontsize=7,loc="lower right"); fig.tight_layout(); fig.savefig(RESULTS/"roc.png",dpi=170); plt.close(fig)
    fig,axes=plt.subplots(2,3,figsize=(8,5))
    for ax,(_,r) in zip(axes.flat,final.iterrows()):
        matrix=np.array([[r.tn,r.fp],[r.fn,r.tp]])
        ax.imshow(matrix,cmap="Blues",vmin=0,vmax=matrix.max())
        for (i,j),v in np.ndenumerate(matrix):
            ax.text(j,i,int(v),ha="center",va="center",color="white" if v>matrix.max()*.6 else "#172a44",fontsize=9)
        ax.set_title(r.model,fontsize=9); ax.set_xticks([0,1],["Legit","Phish"],fontsize=7); ax.set_yticks([0,1],["Legit","Phish"],fontsize=7)
    fig.supxlabel("Predicted"); fig.supylabel("Actual"); fig.tight_layout()
    fig.savefig(RESULTS/"confusion_matrices.png",dpi=170); plt.close(fig)
    fig,ax=plt.subplots(figsize=(7.3,3.1))
    x=np.arange(len(robust)); ax.bar(x-.16,robust.f1,.32,label="F1",color=colors[0]); ax.bar(x+.16,robust.recall,.32,label="Recall",color=colors[2])
    ax.set_xticks(x,["Clean","Missing","Noise","Long hosts"]); ax.set_ylim(0,1.06); ax.legend(); ax.set_ylabel("Score"); fig.tight_layout()
    fig.savefig(RESULTS/"robustness.png",dpi=170); plt.close(fig)

def run():
    RESULTS.mkdir(exist_ok=True); ARTIFACTS.mkdir(exist_ok=True)
    df=pd.read_csv(DATA/"features.csv.gz")
    train=df[df.split.eq("train")].reset_index(drop=True)
    val=df[df.split.eq("validation")].reset_index(drop=True)
    X,y=train[FEATURES],train.label
    V,vy=val[FEATURES],val.label
    assert not set(train.group)&set(val.group)
    cv=list(StratifiedGroupKFold(n_splits=3,shuffle=True,random_state=SEED).split(X,y,train.group))
    specs={**baseline_specs(),**advanced_specs()}
    fitted={}; cv_rows=[]; val_rows=[]; threshold_rows=[]
    for name,(est,scale,grid) in specs.items():
        start=time.perf_counter()
        pipe=make_pipeline(clone(est),scale)
        search=GridSearchCV(pipe,grid,scoring="f1",cv=cv,n_jobs=1,return_train_score=True,error_score="raise")
        search.fit(X,y)
        best=search.best_estimator_
        fitted[name]=best
        res=search.cv_results_
        for i,params in enumerate(res["params"]):
            cv_rows.append({"model":name,"params":json.dumps(params,sort_keys=True),
                            "mean_train_f1":res["mean_train_score"][i],"mean_cv_f1":res["mean_test_score"][i],
                            "std_cv_f1":res["std_test_score"][i],"rank":int(res["rank_test_score"][i]),
                            "cv_winner":i==search.best_index_,"status":"chosen" if i==search.best_index_ else "not chosen"})
        scores=score(best,V)
        if name=="Dummy":
            t=.5
        else:
            t,search_rows=threshold_search(vy,scores)
            search_rows.insert(0,"model",name); threshold_rows.append(search_rows)
        row={"model":name,**metrics(vy,scores,t),"cv_f1":search.best_score_,
             "params":json.dumps(search.best_params_,sort_keys=True),"wall_seconds":time.perf_counter()-start}
        val_rows.append(row)
        print("VALIDATION",name,"F1=",round(row["f1"],4),"threshold=",round(t,6),"cost=",row["cost"],flush=True)
    cv_df=pd.DataFrame(cv_rows); cv_df.to_csv(RESULTS/"cv_trials.csv",index=False)
    validation=pd.DataFrame(val_rows); validation.to_csv(RESULTS/"validation_metrics.csv",index=False)
    pd.concat(threshold_rows).to_csv(RESULTS/"threshold_trials.csv",index=False)
    # Select the lowest validation cost among actual ML classifiers. F1 breaks ties.
    selected=sorted([r for r in val_rows if r["model"]!="Dummy"],key=lambda r:(r["cost"],-r["f1"],r["model"]))[0]
    winner=selected["model"]; threshold=selected["threshold"]
    print("Frozen decision:",winner,"threshold",threshold,flush=True)
    # Controlled raw vs scaled vs reduced feature experiments, same K and rows.
    knn=fitted["KNN"]; k=knn.named_steps["model"].n_neighbors
    control=[]
    for name,scaled,subset in [("Raw / all",False,False),("Scaled / all",True,False),("Scaled / top 10",True,True)]:
        p=make_pipeline(KNeighborsClassifier(n_neighbors=k,algorithm="brute",n_jobs=1),scaled,subset)
        with warnings.catch_warnings(record=True) as recorded:
            warnings.simplefilter("always"); p.fit(X,y)
        columns=np.array(FEATURES)[p.named_steps["selection"].get_support()].tolist() if subset else FEATURES
        control.append({"experiment":name,"k":k,**metrics(vy,score(p,V),.5),
                        "selected_features":";".join(columns),
                        "warnings":"; ".join(str(w.message) for w in recorded)})
    control=pd.DataFrame(control); control.to_csv(RESULTS/"feature_experiments.csv",index=False)
    scratch=verify_scratch(knn,X,y,V,vy); dump(RESULTS/"scratch_verification.json",scratch)
    print("Scratch comparison:",scratch,flush=True)
    # Final holdout: all choices above are frozen; no further model refitting.
    test=df[df.split.eq("test")].reset_index(drop=True)
    assert not set(test.group)&(set(train.group)|set(val.group))
    T,ty=test[FEATURES],test.label
    final=[]; curves={}
    for r in val_rows:
        name=r["model"]; scores=score(fitted[name],T)
        result={"model":name,**metrics(ty,scores,r["threshold"])}
        final.append(result)
        fpr,tpr,_=roc_curve(ty,scores); curves[name]=(fpr,tpr,result["roc_auc"])
    final=pd.DataFrame(final); final.to_csv(RESULTS/"test_metrics.csv",index=False)
    chosen=fitted[winner]; risk=score(chosen,T); pred=(risk>=threshold).astype(int)
    errors=test[["sample_id","label"]+FEATURES].copy()
    errors["predicted"]=pred; errors["model_score"]=risk
    errors["error_type"]=np.select([(errors.label==1)&(pred==0),(errors.label==0)&(pred==1)],
                                    ["False negative","False positive"],default="Correct")
    errors=errors[errors.error_type!="Correct"].sort_values(["error_type","sample_id"])
    errors.to_csv(RESULTS/"error_cases.csv",index=False)
    robust,details=robustness(chosen,X,T,ty,threshold); robust.to_csv(RESULTS/"robustness.csv",index=False)
    details.update({"selected_model":winner,"threshold":threshold,"positive_class":"phishing",
                    "false_negative_cost":FN_COST,"false_positive_cost":FP_COST,
                    "selection_rule":"minimum validation cost under validation FPR cap, F1 tie-break; reused split",
                    "model_seed":SEED,"score_warning":"uncalibrated model score, not a reliable probability"})
    dump(RESULTS/"decision.json",details)
    joblib.dump({"pipeline":chosen,"model_name":winner,"threshold":threshold,"features":FEATURES,
                 "score_warning":details["score_warning"]},ARTIFACTS/"model.joblib",compress=3)
    plots(cv_df,control,final,curves,robust)
    print(final.to_string(index=False),flush=True)
    print(robust[["scenario","n","f1","recall","cost"]].to_string(index=False),flush=True)
    print("Training complete; saved frozen model.",flush=True)

if __name__=="__main__":
    with threadpool_limits(limits=1):
        run()
