"""One-hot encoding ile Karar Ağacı ve Random Forest eğitim ve değerlendirme modülü."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.tree import DecisionTreeClassifier, export_text

from src.data_loader import ODOR_COL, RANDOM_STATE, DatasetBundle

CLASS_ORDER = ["e", "p"]
POISONOUS_LABEL = "p"


@dataclass(frozen=True)
class ExperimentResult:
    """Tek bir model deneyinin metriklerini, karar kurallarını ve özellik önemlerini tutar."""

    key: str
    label: str
    model_name: str
    feature_set: str
    uses_odor: bool
    num_raw_features: int
    num_encoded_features: int
    accuracy: float
    poisonous_recall: float
    poisonous_precision: float
    poisonous_f1: float
    cm: np.ndarray
    tn: int
    fp: int
    fn: int
    tp: int
    feature_importances: pd.DataFrame
    tree_rules: str | None = None
    tree_depth: int | None = None
    n_leaves: int | None = None
    n_nodes: int | None = None
    n_estimators: int | None = None
    max_tree_depth_in_forest: int | None = None
    avg_tree_depth_in_forest: float | None = None


def _run_single_experiment(
    key: str,
    label: str,
    model_name: str,
    feature_set: str,
    uses_odor: bool,
    estimator: DecisionTreeClassifier | RandomForestClassifier,
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
) -> ExperimentResult:
    """Bir Pipeline (OneHotEncoder + model) kurar, eğitir ve test metriklerini hesaplar."""
    feature_cols = list(X_train.columns)

    pipeline = Pipeline(
        steps=[
            (
                "encoder",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ),
            ("model", estimator),
        ]
    )
    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)

    encoder: OneHotEncoder = pipeline.named_steps["encoder"]
    fitted_model = pipeline.named_steps["model"]
    encoded_feature_names = list(encoder.get_feature_names_out(feature_cols))

    cm = confusion_matrix(y_test, y_pred, labels=CLASS_ORDER)
    tn, fp, fn, tp = (int(v) for v in cm.ravel())

    importances = pd.DataFrame(
        {
            "feature": encoded_feature_names,
            "importance": fitted_model.feature_importances_,
        }
    ).sort_values("importance", ascending=False, kind="mergesort")
    importances = importances.reset_index(drop=True)

    tree_rules: str | None = None
    tree_depth: int | None = None
    n_leaves: int | None = None
    n_nodes: int | None = None
    n_estimators: int | None = None
    max_tree_depth_in_forest: int | None = None
    avg_tree_depth_in_forest: float | None = None

    if isinstance(fitted_model, DecisionTreeClassifier):
        tree_rules = export_text(
            fitted_model,
            feature_names=encoded_feature_names,
            show_weights=True,
        )
        tree_depth = int(fitted_model.get_depth())
        n_leaves = int(fitted_model.get_n_leaves())
        n_nodes = int(fitted_model.tree_.node_count)
    elif isinstance(fitted_model, RandomForestClassifier):
        depths = [int(est.get_depth()) for est in fitted_model.estimators_]
        n_estimators = int(fitted_model.n_estimators)
        max_tree_depth_in_forest = max(depths)
        avg_tree_depth_in_forest = float(np.mean(depths))

    return ExperimentResult(
        key=key,
        label=label,
        model_name=model_name,
        feature_set=feature_set,
        uses_odor=uses_odor,
        num_raw_features=len(feature_cols),
        num_encoded_features=len(encoded_feature_names),
        accuracy=float(accuracy_score(y_test, y_pred)),
        poisonous_recall=float(
            recall_score(y_test, y_pred, pos_label=POISONOUS_LABEL)
        ),
        poisonous_precision=float(
            precision_score(y_test, y_pred, pos_label=POISONOUS_LABEL)
        ),
        poisonous_f1=float(f1_score(y_test, y_pred, pos_label=POISONOUS_LABEL)),
        cm=cm,
        tn=tn,
        fp=fp,
        fn=fn,
        tp=tp,
        feature_importances=importances,
        tree_rules=tree_rules,
        tree_depth=tree_depth,
        n_leaves=n_leaves,
        n_nodes=n_nodes,
        n_estimators=n_estimators,
        max_tree_depth_in_forest=max_tree_depth_in_forest,
        avg_tree_depth_in_forest=avg_tree_depth_in_forest,
    )


def run_all_experiments(
    bundle: DatasetBundle,
    random_state: int = RANDOM_STATE,
    n_estimators: int = 100,
) -> list[ExperimentResult]:
    """Karar Ağacı ve Random Forest modellerini tüm özelliklerle ve odor olmadan eğitir."""
    X_train_all = bundle.X_train
    X_test_all = bundle.X_test

    X_train_no_odor = bundle.X_train.drop(columns=[ODOR_COL])
    X_test_no_odor = bundle.X_test.drop(columns=[ODOR_COL])

    experiment_specs = [
        (
            "dt_all",
            "Decision Tree\n(All Features)",
            "Decision Tree",
            "All Features",
            True,
            DecisionTreeClassifier(random_state=random_state),
            X_train_all,
            X_test_all,
        ),
        (
            "dt_no_odor",
            "Decision Tree\n(Without odor)",
            "Decision Tree",
            "Without odor",
            False,
            DecisionTreeClassifier(random_state=random_state),
            X_train_no_odor,
            X_test_no_odor,
        ),
        (
            "rf_all",
            "Random Forest\n(All Features)",
            "Random Forest",
            "All Features",
            True,
            RandomForestClassifier(
                n_estimators=n_estimators,
                random_state=random_state,
                n_jobs=-1,
            ),
            X_train_all,
            X_test_all,
        ),
        (
            "rf_no_odor",
            "Random Forest\n(Without odor)",
            "Random Forest",
            "Without odor",
            False,
            RandomForestClassifier(
                n_estimators=n_estimators,
                random_state=random_state,
                n_jobs=-1,
            ),
            X_train_no_odor,
            X_test_no_odor,
        ),
    ]

    results: list[ExperimentResult] = []
    for key, label, model_name, feature_set, uses_odor, est, X_tr, X_te in experiment_specs:
        result = _run_single_experiment(
            key=key,
            label=label,
            model_name=model_name,
            feature_set=feature_set,
            uses_odor=uses_odor,
            estimator=est,
            X_train=X_tr,
            X_test=X_te,
            y_train=bundle.y_train,
            y_test=bundle.y_test,
        )
        results.append(result)

    return results
