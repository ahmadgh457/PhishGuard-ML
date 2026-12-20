"""Training-only pipeline; fit imputation, scaling and selection inside each fold."""
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import SelectKBest, f_classif

def make_pipeline(model,scale=False,selected=False):
    steps=[("imputer",SimpleImputer(strategy="median",keep_empty_features=True))]
    if scale:
        steps.append(("scaler",StandardScaler()))
    if selected:
        steps.append(("selection",SelectKBest(f_classif,k=10)))
    steps.append(("model",model))
    return Pipeline(steps)
