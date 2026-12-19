import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    GradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import ElasticNet, Ridge
from sklearn.model_selection import (
    KFold,
    StratifiedKFold,
    cross_validate,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data" / "raw"
MODEL_DIR = ROOT / "models"
RANDOM_STATE = 42


def make_preprocessor(features):
    numeric_features = features.select_dtypes(include=np.number).columns.tolist()
    categorical_features = [
        column for column in features.columns if column not in numeric_features
    ]
    return ColumnTransformer(
        transformers=[
            ("numeric", StandardScaler(), numeric_features),
            (
                "categorical",
                OneHotEncoder(handle_unknown="ignore"),
                categorical_features,
            ),
        ],
        remainder="drop",
    )


def make_pipeline(features, estimator):
    return Pipeline(
        [
            ("preprocessor", make_preprocessor(features)),
            ("model", estimator),
        ]
    )


def summarize_regression_cv(cv_results):
    return {
        "mae": {
            "mean": float(-np.mean(cv_results["test_neg_mean_absolute_error"])),
            "std": float(np.std(cv_results["test_neg_mean_absolute_error"])),
        },
        "rmse": {
            "mean": float(-np.mean(cv_results["test_neg_root_mean_squared_error"])),
            "std": float(np.std(cv_results["test_neg_root_mean_squared_error"])),
        },
        "r2": {
            "mean": float(np.mean(cv_results["test_r2"])),
            "std": float(np.std(cv_results["test_r2"])),
        },
    }


def single_feature_rule_audit(features, target):
    rules = []
    for column in features.columns:
        values = features[column]
        if pd.api.types.is_numeric_dtype(values):
            ordered = np.argsort(values.to_numpy())
            sorted_values = values.to_numpy()[ordered]
            sorted_target = target.to_numpy()[ordered]
            positive_total = int(sorted_target.sum())
            negative_total = len(sorted_target) - positive_total
            positive_left = 0
            negative_left = 0
            for index in range(len(sorted_values) - 1):
                if sorted_target[index] == 1:
                    positive_left += 1
                else:
                    negative_left += 1
                if sorted_values[index] == sorted_values[index + 1]:
                    continue
                positive_right = positive_total - positive_left
                negative_right = negative_total - negative_left
                if negative_left + positive_right == 0:
                    rules.append(
                        {
                            "feature": column,
                            "rule": f"{column} <= {sorted_values[index]!r}",
                        }
                    )
                if positive_left + negative_right == 0:
                    rules.append(
                        {
                            "feature": column,
                            "rule": f"{column} > {sorted_values[index]!r}",
                        }
                    )
        else:
            grouped = pd.DataFrame({"value": values, "target": target}).groupby(
                "value", dropna=False
            )["target"]
            if grouped.nunique().max() == 1:
                rules.append(
                    {
                        "feature": column,
                        "rule": "each category maps to exactly one target class",
                    }
                )
    return rules


def audit_placement_data(placement_data, model_features, target):
    features_for_audit = placement_data.drop(columns=["Placement"])
    duplicate_feature_rows = int(
        placement_data[model_features.columns].duplicated().sum()
    )
    conflicting_duplicate_groups = int(
        placement_data.groupby(
            model_features.columns.tolist(), dropna=False
        )["Placement"]
        .nunique()
        .gt(1)
        .sum()
    )
    rules = single_feature_rule_audit(features_for_audit, target)
    audit_cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=RANDOM_STATE,
    )
    shallow_tree_scores = {}
    for depth in (2, 3, 5):
        scores = cross_validate(
            make_pipeline(
                model_features,
                DecisionTreeClassifier(
                    max_depth=depth,
                    min_samples_leaf=10,
                    random_state=RANDOM_STATE,
                ),
            ),
            model_features,
            target,
            cv=audit_cv,
            scoring="roc_auc",
            n_jobs=1,
            error_score="raise",
        )["test_score"]
        shallow_tree_scores[str(depth)] = {
            "mean": float(np.mean(scores)),
            "std": float(np.std(scores)),
        }
    best_shallow_tree_auc = max(
        result["mean"] for result in shallow_tree_scores.values()
    )
    if rules:
        leakage_note = (
            "The single-feature scan found perfect target rules; investigate "
            "target construction before interpreting cross-validation results."
        )
    elif best_shallow_tree_auc >= 0.99:
        leakage_note = (
            "No perfect one-feature rule was found, but a depth-limited tree "
            "achieved near-perfect cross-validation ROC-AUC. This suggests "
            "strong, compact feature-target separability; provenance and "
            "multi-feature target construction remain unverified."
        )
    else:
        leakage_note = (
            "No perfect one-feature rule was found. This does not rule out "
            "multi-feature target construction or other leakage. The dataset's "
            "provenance and target-generation process are unknown."
        )
    return {
        "single_feature_perfect_rules": rules,
        "shallow_tree_cv_roc_auc": shallow_tree_scores,
        "duplicate_feature_rows": duplicate_feature_rows,
        "conflicting_duplicate_feature_groups": conflicting_duplicate_groups,
        "college_id_used_for_training": False,
        "leakage_note": leakage_note,
    }


def train():
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    performance_features = pd.read_csv(
        DATA_DIR / "student_performance.csv"
    )
    performance_targets = pd.read_csv(
        DATA_DIR / "student_performance_targets.csv"
    )
    assert "row_id" not in performance_features.columns
    assert "row_id" not in performance_targets.columns
    performance_features = performance_features.copy()
    performance_targets = performance_targets.copy()
    performance_features["row_id"] = np.arange(len(performance_features))
    performance_targets["row_id"] = np.arange(len(performance_targets))
    assert performance_features["row_id"].is_unique
    assert performance_targets["row_id"].is_unique
    assert performance_features["row_id"].equals(performance_targets["row_id"])
    assert len(performance_features) == len(performance_targets)
    performance_data = performance_features.merge(
        performance_targets,
        on="row_id",
        how="inner",
        validate="one_to_one",
    )
    performance_data = performance_data.drop(columns="row_id")
    performance_x = performance_data[performance_features.columns.drop("row_id")]
    performance_y = performance_data["G3"]

    regression_candidates = {
        "Ridge": Ridge(),
        "ElasticNet": ElasticNet(max_iter=10000, random_state=RANDOM_STATE),
        "RandomForestRegressor": RandomForestRegressor(
            n_estimators=300,
            min_samples_leaf=2,
            random_state=RANDOM_STATE,
            n_jobs=1,
        ),
        "GradientBoostingRegressor": GradientBoostingRegressor(
            random_state=RANDOM_STATE
        ),
    }
    regression_cv = KFold(
        n_splits=5,
        shuffle=True,
        random_state=RANDOM_STATE,
    )
    regression_results = {}
    for name, estimator in regression_candidates.items():
        scores = cross_validate(
            make_pipeline(performance_x, estimator),
            performance_x,
            performance_y,
            cv=regression_cv,
            scoring={
                "neg_mean_absolute_error": "neg_mean_absolute_error",
                "neg_root_mean_squared_error": "neg_root_mean_squared_error",
                "r2": "r2",
            },
            n_jobs=1,
            error_score="raise",
        )
        regression_results[name] = summarize_regression_cv(scores)

    best_regressor_name = min(
        regression_results,
        key=lambda name: regression_results[name]["mae"]["mean"],
    )
    best_regressor = regression_candidates[best_regressor_name]
    fitted_performance_pipeline = make_pipeline(
        performance_x, clone(best_regressor)
    ).fit(performance_x, performance_y)
    performance_preprocessor = fitted_performance_pipeline.named_steps[
        "preprocessor"
    ]
    transformed_performance_x = performance_preprocessor.transform(performance_x)
    performance_model = Pipeline(
        [("model", clone(fitted_performance_pipeline.named_steps["model"]))]
    ).fit(transformed_performance_x, performance_y)

    placement_data = pd.read_csv(DATA_DIR / "placement_data.csv")
    placement_x = placement_data.drop(
        columns=["College_ID", "Placement"]
    )
    placement_y = placement_data["Placement"].map({"No": 0, "Yes": 1})
    assert placement_y.notna().all()
    placement_y = placement_y.astype(int)
    placement_estimator = RandomForestClassifier(
        n_estimators=300,
        class_weight="balanced",
        random_state=RANDOM_STATE,
        n_jobs=1,
    )
    placement_pipeline = make_pipeline(placement_x, placement_estimator)
    placement_cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=RANDOM_STATE,
    )
    placement_scores = cross_validate(
        placement_pipeline,
        placement_x,
        placement_y,
        cv=placement_cv,
        scoring={
            "f1": "f1",
            "pr_auc": "average_precision",
            "roc_auc": "roc_auc",
        },
        n_jobs=1,
        error_score="raise",
    )
    fitted_placement_pipeline = placement_pipeline.fit(placement_x, placement_y)
    placement_preprocessor = fitted_placement_pipeline.named_steps["preprocessor"]
    transformed_placement_x = placement_preprocessor.transform(placement_x)
    placement_model = Pipeline(
        [("model", clone(fitted_placement_pipeline.named_steps["model"]))]
    ).fit(transformed_placement_x, placement_y)

    joblib.dump(performance_model, MODEL_DIR / "performance_model.joblib")
    joblib.dump(
        performance_preprocessor,
        MODEL_DIR / "performance_preprocessor.joblib",
    )
    joblib.dump(placement_model, MODEL_DIR / "placement_model.joblib")
    joblib.dump(
        placement_preprocessor,
        MODEL_DIR / "placement_preprocessor.joblib",
    )

    placement_audit = audit_placement_data(
        placement_data,
        placement_x,
        placement_y,
    )
    metrics = {
        "performance": {
            "selection_metric": "lowest mean 5-fold CV MAE",
            "selected_model": best_regressor_name,
            "models": regression_results,
            "row_alignment_note": (
                "row_id is generated from file row order and asserted unique "
                "and equal before joining; the files contain no shared source ID, "
                "so semantic row correspondence cannot be independently verified."
            ),
        },
        "placement": {
            "model": "RandomForestClassifier",
            "class_weight": "balanced",
            "cv": {
                metric: {
                    "mean": float(np.mean(placement_scores[f"test_{metric}"])),
                    "std": float(np.std(placement_scores[f"test_{metric}"])),
                    "folds": [
                        float(value)
                        for value in placement_scores[f"test_{metric}"]
                    ],
                }
                for metric in ("f1", "pr_auc", "roc_auc")
            },
            "audit": placement_audit,
        },
    }
    metrics_path = MODEL_DIR / "metrics.json"
    metrics_path.write_text(
        json.dumps(metrics, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"Best performance model by 5-fold CV MAE: {best_regressor_name}")
    print(f"Placement audit: {placement_audit['leakage_note']}")
    print(f"Saved artifacts and metrics to {MODEL_DIR}")


if __name__ == "__main__":
    train()
