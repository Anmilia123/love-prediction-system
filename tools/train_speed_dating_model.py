"""
Offline training pipeline for the Love Prediction course project.

This script adds the missing "data -> cleaning -> feature engineering ->
model training -> evaluation -> export" workflow for the project.

Default input:
    ../speeddating.csv

Default output:
    D:/Desktop/大数据/

Run from the Project directory:
    python tools/train_speed_dating_model.py

Or specify paths explicitly:
    python tools/train_speed_dating_model.py --csv ../speeddating.csv --out D:/Desktop/大数据
"""

from __future__ import annotations

import argparse
import ast
import json
import math
from pathlib import Path
from typing import Dict, Iterable, List

import numpy as np
import pandas as pd

try:
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import (
        accuracy_score,
        classification_report,
        confusion_matrix,
        f1_score,
        precision_score,
        recall_score,
        roc_auc_score,
    )
    from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.tree import DecisionTreeClassifier, export_text
except ModuleNotFoundError as exc:  # pragma: no cover - user-facing dependency hint
    raise SystemExit(
        "Missing dependency: scikit-learn. Install it with:\n"
        "  pip install scikit-learn\n"
        "If you use Anaconda, run this script with your Anaconda Python."
    ) from exc


FEATURE_COLUMNS = [
    "age_gap",
    "samerace",
    "attractive_o",
    "sinsere_o",
    "intelligence_o",
    "funny_o",
    "ambitous_o",
    "shared_interests_o",
    "attractive_important",
    "sincere_important",
    "intellicence_important",
    "funny_important",
    "ambtition_important",
    "shared_interests_important",
    "interests_correlate",
    "like",
    "guess_prob_liked",
    "weighted_rating",
]

RAW_COLUMNS = [
    "age",
    "age_o",
    "samerace",
    "attractive_o",
    "sinsere_o",
    "intelligence_o",
    "funny_o",
    "ambitous_o",
    "shared_interests_o",
    "attractive_important",
    "sincere_important",
    "intellicence_important",
    "funny_important",
    "ambtition_important",
    "shared_interests_important",
    "interests_correlate",
    "like",
    "guess_prob_liked",
    "match",
]


def parse_args() -> argparse.Namespace:
    project_dir = Path(__file__).resolve().parents[1]
    default_csv = project_dir.parent / "speeddating.csv"
    default_out = Path("D:/Desktop/大数据")
    parser = argparse.ArgumentParser(description="Train and export the Speed Dating decision tree model.")
    parser.add_argument("--csv", type=Path, default=default_csv, help="Path to speeddating.csv")
    parser.add_argument("--out", type=Path, default=default_out, help="Directory for reports and exported model")
    parser.add_argument("--random-state", type=int, default=42, help="Random seed")
    parser.add_argument(
        "--drop-like",
        action="store_true",
        help="Train without the like feature to avoid overusing the user's one-sided preference.",
    )
    parser.add_argument(
        "--class-weight",
        choices=["auto", "balanced", "none"],
        default="auto",
        help=(
            "Decision tree class weighting. Use none for better probability calibration; "
            "balanced improves minority recall but can inflate displayed probabilities."
        ),
    )
    parser.add_argument(
        "--model",
        choices=["tree", "logistic"],
        default="tree",
        help="Model type to train and export.",
    )
    return parser.parse_args()


def normalize_cell(value):
    """Convert values like b'0' and b'female' to plain Python values."""
    if pd.isna(value):
        return np.nan
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="ignore")
    text = str(value).strip()
    if text.startswith("b'") or text.startswith('b"'):
        try:
            parsed = ast.literal_eval(text)
            if isinstance(parsed, bytes):
                return parsed.decode("utf-8", errors="ignore")
            return parsed
        except (SyntaxError, ValueError):
            return text[2:-1]
    return text


def to_number(series: pd.Series) -> pd.Series:
    return pd.to_numeric(series.map(normalize_cell), errors="coerce")


def load_and_clean(csv_path: Path) -> pd.DataFrame:
    raw = pd.read_csv(csv_path, low_memory=False)
    missing = [col for col in RAW_COLUMNS if col not in raw.columns]
    if missing:
        raise ValueError(f"CSV is missing required columns: {missing}")

    df = pd.DataFrame()
    for col in RAW_COLUMNS:
        df[col] = to_number(raw[col])

    df["match"] = df["match"].astype("Int64")
    df = df[df["match"].isin([0, 1])].copy()

    # Clip fields to the same practical ranges used by the web form.
    score_cols = [
        "attractive_o",
        "sinsere_o",
        "intelligence_o",
        "funny_o",
        "ambitous_o",
        "shared_interests_o",
        "like",
        "guess_prob_liked",
    ]
    for col in score_cols:
        df[col] = df[col].clip(lower=0, upper=10)

    weight_cols = [
        "attractive_important",
        "sincere_important",
        "intellicence_important",
        "funny_important",
        "ambtition_important",
        "shared_interests_important",
    ]
    for col in weight_cols:
        df[col] = df[col].clip(lower=0, upper=100)

    df["samerace"] = df["samerace"].clip(lower=0, upper=1)
    df["interests_correlate"] = df["interests_correlate"].clip(lower=-1, upper=1)

    return df


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    data = df.copy()
    data["age_gap"] = (data["age"] - data["age_o"]).abs()

    score_cols = [
        "attractive_o",
        "sinsere_o",
        "intelligence_o",
        "funny_o",
        "ambitous_o",
        "shared_interests_o",
    ]
    weight_cols = [
        "attractive_important",
        "sincere_important",
        "intellicence_important",
        "funny_important",
        "ambtition_important",
        "shared_interests_important",
    ]
    weighted_sum = sum(data[s] * data[w] for s, w in zip(score_cols, weight_cols))
    weight_sum = sum(data[w] for w in weight_cols)
    data["weighted_rating"] = weighted_sum / weight_sum.replace(0, np.nan)

    return data[FEATURE_COLUMNS + ["match"]]


def missing_table(features: pd.DataFrame) -> pd.DataFrame:
    rows = []
    total = len(features)
    for col in FEATURE_COLUMNS:
        miss = int(features[col].isna().sum())
        rows.append(
            {
                "feature": col,
                "missing_count": miss,
                "missing_rate": round(miss / total, 4),
            }
        )
    return pd.DataFrame(rows)


def class_weight_candidates(mode: str):
    if mode == "balanced":
        return ["balanced"]
    if mode == "none":
        return [None]
    return [None, "balanced"]


def tune_tree(x_train: pd.DataFrame, y_train: pd.Series, random_state: int, class_weight_mode: str) -> Dict:
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)
    candidates: List[Dict] = []
    for max_depth in [3, 4, 5, 6, 7]:
        for min_samples_leaf in [40, 80, 120, 180]:
            for class_weight in class_weight_candidates(class_weight_mode):
                model = Pipeline(
                    steps=[
                        ("imputer", SimpleImputer(strategy="median")),
                        (
                            "tree",
                            DecisionTreeClassifier(
                                max_depth=max_depth,
                                min_samples_leaf=min_samples_leaf,
                                class_weight=class_weight,
                                random_state=random_state,
                            ),
                        ),
                    ]
                )
                scores = cross_val_score(model, x_train, y_train, scoring="roc_auc", cv=cv)
                candidates.append(
                    {
                        "max_depth": max_depth,
                        "min_samples_leaf": min_samples_leaf,
                        "class_weight": class_weight,
                        "cv_auc_mean": float(scores.mean()),
                        "cv_auc_std": float(scores.std()),
                    }
                )
    return max(candidates, key=lambda item: item["cv_auc_mean"])


def train_model(x_train: pd.DataFrame, y_train: pd.Series, params: Dict, random_state: int) -> Pipeline:
    model = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            (
                "tree",
                DecisionTreeClassifier(
                    max_depth=params["max_depth"],
                    min_samples_leaf=params["min_samples_leaf"],
                    class_weight=params["class_weight"],
                    random_state=random_state,
                ),
            ),
        ]
    )
    model.fit(x_train, y_train)
    return model


def tune_logistic(x_train: pd.DataFrame, y_train: pd.Series, random_state: int, class_weight_mode: str) -> Dict:
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)
    candidates: List[Dict] = []
    for c_value in [0.05, 0.1, 0.2, 0.5, 1.0, 2.0]:
        for class_weight in class_weight_candidates(class_weight_mode):
            model = Pipeline(
                steps=[
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler()),
                    (
                        "logistic",
                        LogisticRegression(
                            C=c_value,
                            class_weight=class_weight,
                            max_iter=2000,
                            random_state=random_state,
                        ),
                    ),
                ]
            )
            scores = cross_val_score(model, x_train, y_train, scoring="roc_auc", cv=cv)
            candidates.append(
                {
                    "C": c_value,
                    "class_weight": class_weight,
                    "cv_auc_mean": float(scores.mean()),
                    "cv_auc_std": float(scores.std()),
                }
            )
    return max(candidates, key=lambda item: item["cv_auc_mean"])


def train_logistic(x_train: pd.DataFrame, y_train: pd.Series, params: Dict, random_state: int) -> Pipeline:
    model = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            (
                "logistic",
                LogisticRegression(
                    C=params["C"],
                    class_weight=params["class_weight"],
                    max_iter=2000,
                    random_state=random_state,
                ),
            ),
        ]
    )
    model.fit(x_train, y_train)
    return model


def evaluate_model(model: Pipeline, x_test: pd.DataFrame, y_test: pd.Series) -> Dict:
    pred = model.predict(x_test)
    prob = model.predict_proba(x_test)[:, 1]
    return {
        "accuracy": float(accuracy_score(y_test, pred)),
        "precision": float(precision_score(y_test, pred, zero_division=0)),
        "recall": float(recall_score(y_test, pred, zero_division=0)),
        "f1": float(f1_score(y_test, pred, zero_division=0)),
        "auc": float(roc_auc_score(y_test, prob)),
        "confusion_matrix": confusion_matrix(y_test, pred).tolist(),
        "classification_report": classification_report(y_test, pred, zero_division=0),
    }


def java_array(name: str, values: Iterable, value_type: str) -> str:
    if value_type == "double":
        body = ", ".join(f"{float(v):.6f}" for v in values)
    else:
        body = ", ".join(str(int(v)) for v in values)
    return f"private static final {value_type}[] {name} = {{\n        {body}\n}};"


def export_java_arrays(model: Pipeline, training_columns: List[str]) -> str:
    imputer: SimpleImputer = model.named_steps["imputer"]
    tree_model: DecisionTreeClassifier = model.named_steps["tree"]
    tree = tree_model.tree_
    positive_index = int(np.where(tree_model.classes_ == 1)[0][0])

    probabilities = []
    for node in range(tree.node_count):
        counts = tree.value[node][0]
        total = counts.sum()
        probabilities.append(0.0 if total == 0 else counts[positive_index] / total)

    medians = dict(zip(FEATURE_COLUMNS, imputer.statistics_))
    feature_importances = dict(zip(training_columns, tree_model.feature_importances_))

    exported_features = []
    for feature_index in tree.feature:
        if feature_index < 0:
            exported_features.append(feature_index)
        else:
            exported_features.append(FEATURE_COLUMNS.index(training_columns[feature_index]))

    return "\n\n".join(
        [
            "/* Generated by tools/train_speed_dating_model.py */",
            java_array("LEFT", tree.children_left, "int"),
            java_array("RIGHT", tree.children_right, "int"),
            java_array("FEATURE", exported_features, "int"),
            java_array("THRESHOLD", tree.threshold, "double"),
            java_array("PROBABILITY", probabilities, "double"),
            "/* Feature order */\n"
            + "\n".join(f"// {i}: {name}" for i, name in enumerate(FEATURE_COLUMNS)),
            "/* Median values used for missing-value imputation */\n"
            + json.dumps(medians, ensure_ascii=False, indent=2),
            "/* Feature importances */\n"
            + json.dumps(feature_importances, ensure_ascii=False, indent=2),
        ]
    )


def export_logistic_java(model: Pipeline, training_columns: List[str]) -> str:
    imputer: SimpleImputer = model.named_steps["imputer"]
    scaler: StandardScaler = model.named_steps["scaler"]
    logistic: LogisticRegression = model.named_steps["logistic"]

    coefs_scaled = logistic.coef_[0]
    intercept_scaled = float(logistic.intercept_[0])
    means = scaler.mean_
    scales = scaler.scale_

    # Convert from scaled-space coefficients to raw feature-space coefficients.
    raw_coefs = coefs_scaled / scales
    raw_intercept = intercept_scaled - float(np.sum(coefs_scaled * means / scales))

    full_coefs = [0.0 for _ in FEATURE_COLUMNS]
    for col, coef in zip(training_columns, raw_coefs):
        full_coefs[FEATURE_COLUMNS.index(col)] = float(coef)

    medians = [0.0 for _ in FEATURE_COLUMNS]
    for col, value in zip(training_columns, imputer.statistics_):
        medians[FEATURE_COLUMNS.index(col)] = float(value)

    return "\n\n".join(
        [
            "/* Generated by tools/train_speed_dating_model.py */",
            f"private static final double LOGISTIC_INTERCEPT = {raw_intercept:.12f};",
            java_array("LOGISTIC_COEFFICIENTS", full_coefs, "double"),
            java_array("MODEL_DEFAULTS", medians, "double"),
            "/* Feature order */\n"
            + "\n".join(f"// {i}: {name}" for i, name in enumerate(FEATURE_COLUMNS)),
        ]
    )


def write_report(
    out_dir: Path,
    csv_path: Path,
    raw_rows: int,
    raw_cols: int,
    features: pd.DataFrame,
    missing: pd.DataFrame,
    params: Dict,
    metrics: Dict,
    model: Pipeline,
    training_columns: List[str],
    dropped_features: List[str],
    model_type: str,
) -> None:
    if model_type == "tree":
        estimator = model.named_steps["tree"]
        importances = pd.DataFrame(
            {
                "feature": training_columns,
                "importance": estimator.feature_importances_,
            }
        ).sort_values("importance", ascending=False)
        model_name = "DecisionTreeClassifier"
    else:
        estimator = model.named_steps["logistic"]
        coefficients = estimator.coef_[0]
        importances = pd.DataFrame(
            {
                "feature": training_columns,
                "importance": np.abs(coefficients),
                "coefficient": coefficients,
            }
        ).sort_values("importance", ascending=False)
        model_name = "LogisticRegression"

    y = features["match"].astype(int)
    positives = int((y == 1).sum())
    negatives = int((y == 0).sum())

    report = f"""# Speed Dating 数据处理与决策树训练报告

## 1. 数据来源

- 输入文件：`{csv_path}`
- 原始样本数：{raw_rows}
- 原始字段数：{raw_cols}
- 建模样本数：{len(features)}
- 正样本 match=1：{positives}，占比 {positives / len(features):.2%}
- 负样本 match=0：{negatives}，占比 {negatives / len(features):.2%}

## 2. 数据清洗

本脚本完成了以下处理：

1. 将 `b'0'`、`b'female'` 等字节字符串格式转换为普通值。
2. 将年龄、评分、偏好权重、兴趣相似性等字段统一转换为数值。
3. 将评分字段限制在 0-10 的合理范围内。
4. 将权重字段限制在 0-100 的合理范围内。
5. 将 `samerace` 限制在 0/1 范围内，将 `interests_correlate` 限制在 -1 到 1。
6. 构造 `age_gap` 和 `weighted_rating` 两个派生特征。
7. 对训练阶段仍缺失的数值特征使用中位数填补。

## 3. 模型特征

最终使用 {len(training_columns)} 个特征：

{chr(10).join(f"- `{name}`" for name in training_columns)}

未进入模型、仅保留在系统输入或解释中的特征：

{chr(10).join(f"- `{name}`" for name in dropped_features) if dropped_features else "- 无"}

## 4. 模型训练

- 模型：{model_name}
- 调参方式：5 折交叉验证
- 优化指标：ROC-AUC
- 最优参数：

```json
{json.dumps(params, ensure_ascii=False, indent=2)}
```

## 5. 测试集评估

| 指标 | 数值 |
|---|---:|
| Accuracy | {metrics["accuracy"]:.4f} |
| Precision | {metrics["precision"]:.4f} |
| Recall | {metrics["recall"]:.4f} |
| F1 | {metrics["f1"]:.4f} |
| AUC | {metrics["auc"]:.4f} |

混淆矩阵 `[ [TN, FP], [FN, TP] ]`：

```text
{metrics["confusion_matrix"]}
```

分类报告：

```text
{metrics["classification_report"]}
```

## 6. 特征重要性 Top 10

| 排名 | 特征 | 重要性 |
|---:|---|---:|
{chr(10).join(f"| {idx + 1} | `{row.feature}` | {row.importance:.4f} |" for idx, row in enumerate(importances.head(10).itertuples(index=False)))}

## 7. 与 Java 后端的关系

本脚本导出了 Java 后端可使用的模型参数文件。

决策树模型会导出：

- `LEFT` / `RIGHT`
- `FEATURE` / `THRESHOLD`
- `PROBABILITY`

逻辑回归模型会导出：

- `LOGISTIC_INTERCEPT`
- `LOGISTIC_COEFFICIENTS`
- `MODEL_DEFAULTS`

这些数组可以替换或对照 `LoveRecordServiceImpl.java` 中当前内置的决策树参数。

汇报时可以这样表述：

> 项目新增离线训练脚本，从 Speed Dating 原始数据集中完成清洗、特征工程、模型训练、评估和参数导出；后端在线服务使用导出的决策树参数完成实时预测。
"""

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "speed_dating_training_report.md").write_text(report, encoding="utf-8")
    missing.to_csv(out_dir / "speed_dating_missing_rates.csv", index=False, encoding="utf-8-sig")
    importances.to_csv(out_dir / "speed_dating_feature_importance.csv", index=False, encoding="utf-8-sig")
    if model_type == "tree":
        (out_dir / "decision_tree_rules.txt").write_text(
            export_text(estimator, feature_names=training_columns),
            encoding="utf-8",
        )
        (out_dir / "decision_tree_java_arrays.txt").write_text(
            export_java_arrays(model, training_columns),
            encoding="utf-8",
        )
    else:
        (out_dir / "logistic_regression_java_params.txt").write_text(
            export_logistic_java(model, training_columns),
            encoding="utf-8",
        )


def main() -> None:
    args = parse_args()
    csv_path = args.csv.resolve()
    out_dir = args.out.resolve()

    if not csv_path.exists():
        raise FileNotFoundError(f"Cannot find CSV file: {csv_path}")

    raw = pd.read_csv(csv_path, low_memory=False)
    raw_rows, raw_cols = raw.shape
    cleaned = load_and_clean(csv_path)
    features = add_features(cleaned)
    missing = missing_table(features)

    training_columns = [col for col in FEATURE_COLUMNS if not (args.drop_like and col == "like")]
    dropped_features = [col for col in FEATURE_COLUMNS if col not in training_columns]

    x = features[training_columns]
    y = features["match"].astype(int)

    x_train, x_test, y_train, y_test = train_test_split(
        x,
        y,
        test_size=0.2,
        stratify=y,
        random_state=args.random_state,
    )

    if args.model == "tree":
        params = tune_tree(x_train, y_train, args.random_state, args.class_weight)
        model = train_model(x_train, y_train, params, args.random_state)
    else:
        params = tune_logistic(x_train, y_train, args.random_state, args.class_weight)
        model = train_logistic(x_train, y_train, params, args.random_state)
    metrics = evaluate_model(model, x_test, y_test)

    write_report(
        out_dir,
        csv_path,
        raw_rows,
        raw_cols,
        features,
        missing,
        params,
        metrics,
        model,
        training_columns,
        dropped_features,
        args.model,
    )

    print("Training finished.")
    print(f"Report: {out_dir / 'speed_dating_training_report.md'}")
    if args.model == "tree":
        print(f"Java arrays: {out_dir / 'decision_tree_java_arrays.txt'}")
    else:
        print(f"Java params: {out_dir / 'logistic_regression_java_params.txt'}")
    print(f"AUC: {metrics['auc']:.4f}, F1: {metrics['f1']:.4f}, Recall: {metrics['recall']:.4f}")


if __name__ == "__main__":
    main()
