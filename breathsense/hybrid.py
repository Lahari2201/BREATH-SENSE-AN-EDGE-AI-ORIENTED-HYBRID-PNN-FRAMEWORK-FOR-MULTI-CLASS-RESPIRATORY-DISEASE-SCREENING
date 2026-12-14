"""PNN-hybrid model: [PNN log-posteriors | scaled acoustic features] -> tree ensemble."""
import numpy as np
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from .pnn import PNN


def available_classifiers(seed=0):
    clfs = {
        "PNN + Decision Tree": DecisionTreeClassifier(max_depth=12, random_state=seed),
        "PNN + Gradient Boosting": GradientBoostingClassifier(n_estimators=150, max_depth=3, random_state=seed),
        "PNN + Random Forest": RandomForestClassifier(n_estimators=300, random_state=seed, n_jobs=-1),
    }
    try:
        from catboost import CatBoostClassifier
        clfs["PNN + CatBoost"] = CatBoostClassifier(iterations=300, verbose=0, random_seed=seed)
    except ImportError:
        pass
    try:
        from xgboost import XGBClassifier
        clfs["PNN + XGBoost"] = XGBClassifier(n_estimators=200, max_depth=4, eval_metric="mlogloss", random_state=seed)
    except ImportError:
        pass
    return clfs


def hybrid_features(pnn: PNN, Xs, loo=False):
    return np.hstack([pnn.log_posterior(Xs, loo=loo), Xs])
