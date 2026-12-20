"""Student 2: tree and ensemble classifier definitions."""
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from .config import SEED

def advanced_specs():
    return {
        "Decision Tree": (DecisionTreeClassifier(random_state=SEED),False,
                          {"model__max_depth":[1,3,6,12,None],"model__min_samples_leaf":[1,8]}),
        "Random Forest": (RandomForestClassifier(random_state=SEED,n_jobs=1),False,
                          {"model__n_estimators":[60,120],"model__max_depth":[6,14,None],
                           "model__min_samples_leaf":[2]})
    }
