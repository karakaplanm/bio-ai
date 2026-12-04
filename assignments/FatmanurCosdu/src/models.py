"""Modeller. Gen seçimi her zaman Pipeline içinde, yani her katın yalnızca eğitim kısmında yapılır."""
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

MODEL_NAMES = ["SVM", "LogReg", "RandomForest"]


def make_pipeline(name, k=100, seed=0):
    select = ("select", SelectKBest(f_classif, k=k))
    if name == "SVM":
        clf = SVC(kernel="linear", C=1.0, class_weight="balanced")
        return Pipeline([select, ("scale", StandardScaler()), ("clf", clf)])
    if name == "LogReg":
        clf = LogisticRegression(C=1.0, class_weight="balanced", max_iter=2000)
        return Pipeline([select, ("scale", StandardScaler()), ("clf", clf)])
    if name == "RandomForest":
        clf = RandomForestClassifier(
            n_estimators=500, class_weight="balanced_subsample", random_state=seed, n_jobs=1
        )
        return Pipeline([select, ("clf", clf)])
    raise ValueError(name)


def scores(pipe, X):
    """AUC için sınıf skorları (n, n_classes)."""
    clf = pipe.named_steps["clf"]
    Xt = X
    for _, step in pipe.steps[:-1]:
        Xt = step.transform(Xt)
    if hasattr(clf, "predict_proba"):
        return clf.predict_proba(Xt)
    return clf.decision_function(Xt)
