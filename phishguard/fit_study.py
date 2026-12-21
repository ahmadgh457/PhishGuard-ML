"""Small-training-set stress study. Reads training and validation partitions only."""
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import f1_score
from .config import DATA,RESULTS,SEED
from .features import FEATURES
from .preprocess import make_pipeline

def run():
    d=pd.read_csv(DATA/"features.csv.gz")
    tr=d[d.split=="train"]; va=d[d.split=="validation"]
    small,_=train_test_split(tr,train_size=150,stratify=tr.label,random_state=SEED)
    rows=[]
    for depth in [1,2,3,6,12,None]:
        p=make_pipeline(DecisionTreeClassifier(max_depth=depth,random_state=SEED),False)
        p.fit(small[FEATURES],small.label)
        rows.append({"training_records":len(small),"max_depth":"unlimited" if depth is None else str(depth),
                     "train_f1":f1_score(small.label,p.predict(small[FEATURES]),zero_division=0),
                     "validation_f1":f1_score(va.label,p.predict(va[FEATURES]),zero_division=0)})
    table=pd.DataFrame(rows); table["gap"]=table.train_f1-table.validation_f1
    table.to_csv(RESULTS/"limited_data_fit_study.csv",index=False)
    fig,ax=plt.subplots(figsize=(7.2,2.8))
    ax.plot(table.max_depth,table.train_f1,"o-",label="Train (150 rows)",color="#195f8c")
    ax.plot(table.max_depth,table.validation_f1,"o-",label="Validation (4,800 rows)",color="#dca643")
    ax.set(xlabel="Maximum depth",ylabel="F1 score"); ax.grid(alpha=.2);ax.legend(loc="lower right")
    fig.tight_layout();fig.savefig(RESULTS/"limited_data_fit_study.png",dpi=170);plt.close(fig)
    print(table.to_string(index=False))
    # Deliberate noisy-label stress: prove why an unconstrained tree can memorize
    # corrupted training labels. The original validation labels remain untouched.
    subset,_=train_test_split(tr,train_size=3000,stratify=tr.label,random_state=SEED)
    noisy_y=subset.label.to_numpy().copy()
    rng=np.random.default_rng(SEED)
    idx=rng.choice(len(subset),size=450,replace=False)
    noisy_y[idx]=1-noisy_y[idx]
    rows=[]
    for depth in [1,3,6,12,None]:
        p=make_pipeline(DecisionTreeClassifier(max_depth=depth,random_state=SEED),False)
        p.fit(subset[FEATURES],noisy_y)
        rows.append({"training_records":len(subset),"flipped_labels":len(idx),
                     "max_depth":"unlimited" if depth is None else str(depth),
                     "noisy_train_f1":f1_score(noisy_y,p.predict(subset[FEATURES]),zero_division=0),
                     "clean_validation_f1":f1_score(va.label,p.predict(va[FEATURES]),zero_division=0)})
    table=pd.DataFrame(rows)
    table.to_csv(RESULTS/"noisy_label_fit_study.csv",index=False)
    fig,ax=plt.subplots(figsize=(7.2,2.8))
    ax.plot(table.max_depth,table.noisy_train_f1,"o-",label="Training (15% labels flipped)",color="#195f8c")
    ax.plot(table.max_depth,table.clean_validation_f1,"o-",label="Clean validation",color="#dca643")
    ax.set(xlabel="Maximum depth",ylabel="F1 score");ax.legend(loc="lower right");ax.grid(alpha=.2)
    fig.tight_layout();fig.savefig(RESULTS/"noisy_label_fit_study.png",dpi=170);plt.close(fig)
    print(table.to_string(index=False))

if __name__=="__main__":
    run()
