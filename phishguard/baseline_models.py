"""Student 1: reproducible KNN and linear/naive baseline definitions."""
from sklearn.dummy import DummyClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.linear_model import LogisticRegression
from .config import SEED

def baseline_specs():
    # name: estimator, whether scaling is enabled, CV parameter grid
    return {
        "Dummy": (DummyClassifier(strategy="prior",random_state=SEED),False,{}),
        "KNN": (KNeighborsClassifier(algorithm="brute",n_jobs=1),True,{"model__n_neighbors":[3,7,15,31]}),
        "Naive Bayes": (GaussianNB(),False,{"model__var_smoothing":[1e-9,1e-7,1e-5]}),
        "Logistic Regression": (LogisticRegression(max_iter=1500,random_state=SEED),True,
                                {"model__C":[0.01,0.1,1,10]})
    }
