"""NumPy-only implementation of uniform-vote Euclidean KNN."""
import numpy as np

class ScratchKNN:
    def __init__(self,k=5,batch_size=128):
        self.k=int(k)
        self.batch_size=int(batch_size)

    def fit(self,X,y):
        self.X=np.asarray(X,dtype=np.float64).copy()
        self.y=np.asarray(y).copy()
        if self.X.ndim!=2 or len(self.X)!=len(self.y) or not 1<=self.k<=len(self.X):
            raise ValueError("Invalid training dimensions or K.")
        if not np.isfinite(self.X).all():
            raise ValueError("KNN requires finite preprocessed features.")
        self.classes_=np.unique(self.y)
        self.norms=np.sum(self.X**2,axis=1)
        return self

    def predict_proba(self,X):
        X=np.asarray(X,dtype=np.float64)
        if not hasattr(self,"X") or X.ndim!=2 or X.shape[1]!=self.X.shape[1] or not np.isfinite(X).all():
            raise ValueError("Model must be fitted; input shape and finite values must match.")
        votes=[]
        for start in range(0,len(X),self.batch_size):
            q=X[start:start+self.batch_size]
            # Squared Euclidean distance; square root cannot change order.
            distance=np.maximum(np.sum(q*q,axis=1)[:,None]+self.norms[None,:]-2*(q@self.X.T),0.0)
            # Stable ordering makes ties reproducible by training-row order.
            nearest=np.argsort(distance,axis=1,kind="stable")[:,:self.k]
            labels=self.y[nearest]
            votes.append(np.stack([(labels==c).mean(axis=1) for c in self.classes_],axis=1))
        return np.vstack(votes) if votes else np.empty((0,len(self.classes_)))

    def predict(self,X):
        return self.classes_[np.argmax(self.predict_proba(X),axis=1)]
