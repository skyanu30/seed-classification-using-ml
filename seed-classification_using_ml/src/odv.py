
import numpy as np
from sklearn.ensemble import IsolationForest

class ODVDetector:
    def __init__(self, n_estimators=200, contamination=0.05, random_state=42):
        self.iso = IsolationForest(
            n_estimators=n_estimators,
            contamination=contamination,
            random_state=random_state
        )
        self.fitted = False

    def fit(self, embeddings):
        self.iso.fit(embeddings)
        self.fitted = True

    def score(self, embeddings):
        if not self.fitted:
            raise RuntimeError("Call fit() before score()")
        raw = self.iso.decision_function(embeddings)  # higher = inlier
        return (raw.min() - raw) / (raw.min() - raw.max() + 1e-6)  # 0..1 ODV
