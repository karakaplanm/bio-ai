"""Tekrarlı katmanlı CV, bootstrap güven aralıkları ve kontrol deneyleri."""
import numpy as np
from joblib import Parallel, delayed
from sklearn.base import clone
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.metrics import accuracy_score, f1_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold

from .models import MODEL_NAMES, make_pipeline, scores

SEEDS = [42, 43, 44]
N_SPLITS = 10


def _fit_fold(name, k, X, y, tr, te, classes, seed):
    pipe = make_pipeline(name, k=k, seed=seed)
    pipe.fit(X[tr], y[tr])
    pred = pipe.predict(X[te])
    sc = scores(pipe, X[te])
    # Eğitim kısmında bazı sınıflar eksikse sütunları hizala (10-katta olmaz, güvenlik için)
    full = np.zeros((len(te), len(classes)))
    cls_idx = [list(classes).index(c) for c in pipe.named_steps["clf"].classes_]
    full[:, cls_idx] = sc
    sel = pipe.named_steps["select"].get_support()
    return te, pred, full, sel


def run_cv(X, y, classes, names=MODEL_NAMES, k=100, seeds=SEEDS, n_jobs=2, y_fit=None):
    """Her model ve tekrar için out-of-fold tahmin ve skorları döndürür.
    y_fit: eğitimde kullanılacak etiketler (permütasyon kontrolü için); değerlendirme y ile yapılmaz, y_fit ile."""
    yy = y if y_fit is None else y_fit
    out = {n: {"pred": [], "score": []} for n in names}
    sel_counts = np.zeros(X.shape[1], dtype=int)
    n_folds = 0
    for s in seeds:
        skf = StratifiedKFold(N_SPLITS, shuffle=True, random_state=s)
        splits = list(skf.split(X, yy))
        for n in names:
            res = Parallel(n_jobs=n_jobs)(
                delayed(_fit_fold)(n, k, X, yy, tr, te, classes, s) for tr, te in splits
            )
            pred = np.empty(len(yy), dtype=object)
            sc = np.zeros((len(yy), len(classes)))
            for te, p, f, sel in res:
                pred[te] = p
                sc[te] = f
                if n == names[0]:
                    sel_counts += sel
                    n_folds += 1
            out[n]["pred"].append(pred)
            out[n]["score"].append(sc)
    out["_sel_freq"] = sel_counts / max(n_folds, 1)
    return out


def metrics_for(y, pred, score, classes):
    y_bin = (y[:, None] == np.array(classes)[None, :]).astype(int)
    auc = roc_auc_score(y_bin, score, average="macro")
    return {
        "acc": accuracy_score(y, pred),
        "macro_f1": f1_score(y, pred, average="macro", labels=classes, zero_division=0),
        "macro_auc": auc,
        "recall": dict(zip(classes, recall_score(y, pred, labels=classes, average=None, zero_division=0))),
    }


def summarize(out, y, classes, names=MODEL_NAMES):
    """Tekrar başına metrikler: ortalama ve min-maks."""
    table = {}
    for n in names:
        per = [metrics_for(y, p, s, classes) for p, s in zip(out[n]["pred"], out[n]["score"])]
        row = {}
        for key in ["acc", "macro_f1", "macro_auc"]:
            v = np.array([m[key] for m in per])
            row[key] = {"mean": float(v.mean()), "min": float(v.min()), "max": float(v.max())}
        row["recall"] = {c: float(np.mean([m["recall"][c] for m in per])) for c in classes}
        table[n] = row
    return table


def bootstrap_f1(out, y, classes, names=MODEL_NAMES, B=2000, seed=0):
    """Örnekler üzerinde bootstrap: her model için makro-F1 (tekrarlar üzerinde ortalama) ve eşleşmiş farklar."""
    rng = np.random.default_rng(seed)
    n = len(y)
    f1s = {m: np.zeros(B) for m in names}
    for b in range(B):
        idx = rng.integers(0, n, n)
        yb = y[idx]
        for m in names:
            f1s[m][b] = np.mean(
                [f1_score(yb, p[idx], average="macro", labels=classes, zero_division=0) for p in out[m]["pred"]]
            )
    ci = {m: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for m, v in f1s.items()}
    diffs = {}
    for i, a in enumerate(names):
        for b_ in names[i + 1 :]:
            d = f1s[a] - f1s[b_]
            diffs[f"{a} - {b_}"] = [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]
    return ci, diffs


def confusion_sum(out, model, y, classes):
    from sklearn.metrics import confusion_matrix

    cm = sum(confusion_matrix(y, p, labels=classes) for p in out[model]["pred"])
    return cm


def leaky_cv(X, y, classes, k=100, seeds=SEEDS, model="SVM"):
    """YALNIZCA gösterim için: gen seçimi tüm veride yapılıp CV. Sızıntının etkisini ölçer, sonuç olarak kullanılmaz."""
    sel = SelectKBest(f_classif, k=k).fit(X, y)
    Xs = sel.transform(X)
    f1s = []
    for s in seeds:
        skf = StratifiedKFold(N_SPLITS, shuffle=True, random_state=s)
        pred = np.empty(len(y), dtype=object)
        for tr, te in skf.split(Xs, y):
            from sklearn.pipeline import Pipeline
            from sklearn.preprocessing import StandardScaler
            from sklearn.svm import SVC

            p = Pipeline([("scale", StandardScaler()), ("clf", SVC(kernel="linear", C=1.0, class_weight="balanced"))])
            p.fit(Xs[tr], y[tr])
            pred[te] = p.predict(Xs[te])
        f1s.append(f1_score(y, pred, average="macro", labels=classes, zero_division=0))
    return float(np.mean(f1s)), [float(v) for v in f1s]
