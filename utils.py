import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

RANDOM_STATE = 42
METRICS = ["accuracy", "precision", "recall", "f1", "roc_auc"]


def build_preprocessor(num_cols, bin_cols, cat_cols):
    # Imputation + scaling/encoding
    num = Pipeline([("imp", SimpleImputer(strategy="median")),
                    ("sc", StandardScaler())])
    binr = Pipeline([("imp", SimpleImputer(strategy="most_frequent"))])
    cat = Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                    ("oh", OneHotEncoder(handle_unknown="ignore"))])
    return ColumnTransformer([("num", num, num_cols),
                              ("bin", binr, bin_cols),
                              ("cat", cat, cat_cols)])


def get_models(fast_svm=False):
    return {
        "LogisticRegression": LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
        "DecisionTree": DecisionTreeClassifier(max_depth=5, random_state=RANDOM_STATE),
        "RandomForest": RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE, n_jobs=-1),
        "XGBoost": XGBClassifier(n_estimators=200, max_depth=3, learning_rate=0.1,
                                 eval_metric="logloss", random_state=RANDOM_STATE, n_jobs=-1),
        "SVM": CalibratedClassifierCV(SVC(random_state=RANDOM_STATE), ensemble=False),
        "KNN": KNeighborsClassifier(n_neighbors=7),
    }


def make_pipeline(preprocessor, model):
    return Pipeline([("prep", clone(preprocessor)), ("model", clone(model))])


def score(y_true, y_pred, y_proba):
    try:
        auc = roc_auc_score(y_true, y_proba)
    except ValueError:
        auc = np.nan
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "roc_auc": auc,
    }


def cv_evaluate(X, y, preprocessor, models, n_splits=5):
    # Stratified 5 fold CV
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=RANDOM_STATE)
    rows = {}
    for name, model in models.items():
        res = cross_validate(make_pipeline(preprocessor, model), X, y, cv=skf,
                             scoring=METRICS, n_jobs=1)
        rows[name] = {m: res[f"test_{m}"].mean() for m in METRICS}
    return pd.DataFrame(rows).T.round(3)


def holdout_evaluate(X, y, preprocessor, models, test_size=0.2):
    # 80/20 stratified split
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=RANDOM_STATE)
    rows = {}
    for name, model in models.items():
        pipe = make_pipeline(preprocessor, model).fit(X_tr, y_tr)
        rows[name] = score(y_te, pipe.predict(X_te), pipe.predict_proba(X_te)[:, 1])
    return pd.DataFrame(rows).T.round(3)


def external_evaluate(X_train, y_train, test_sets, preprocessor, models):
    rows = []
    for name, model in models.items():
        pipe = make_pipeline(preprocessor, model).fit(X_train, y_train)
        for ds_name, (X_te, y_te) in test_sets.items():
            s = score(y_te, pipe.predict(X_te), pipe.predict_proba(X_te)[:, 1])
            rows.append({"test_set": ds_name, "model": name, **s})
    return pd.DataFrame(rows).round(3)