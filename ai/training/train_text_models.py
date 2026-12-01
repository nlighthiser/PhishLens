import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import skops.io as sio

from sklearn.feature_extraction.text import (
    HashingVectorizer,
    TfidfTransformer,
)
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.metrics import roc_curve

from ai.inference.text_runtime import (
    TextRuntime,
    file_hash,
    prepare_text,
)
from ai.inference.url_runtime import (
    probability_logits,
    apply_calibration,
)
from ai.evaluation.evaluate_final_url_model import (
    calculate_metrics,
)

ROOT = Path(__file__).resolve().parents[2]

TARGET_FPR = 0.02
SEED = 42
BATCH_SIZE = 2048


def read_partition(path, kind):
    df = pd.read_csv(
        path,
        keep_default_na=False,
    )

    if "text" not in df.columns:
        candidates = [
            name for name in ["message", "content", "body"]
            if name in df.columns
        ]

        if not candidates:
            raise ValueError("Cannot identify text column.")

        df["text"] = df[candidates[0]]

    df["text"] = df["text"].astype(str)
    df["label"] = df["label"].astype(int)

    if set(df["label"].unique()) != {0, 1}:
        raise ValueError("Expected binary labels 0 and 1.")

    if not df["text"].str.strip().all():
        raise ValueError("Empty training records detected.")

    df["prepared"] = df["text"].map(
        lambda value: prepare_text(value, kind)
    )

    return df


def split_validation(df):
    group_column = next(
        (
            column for column in [
                "split_group",
                "group_id",
                "group",
                "content_hash",
            ]
            if column in df.columns
        ),
        "text",
    )

    groups = df[group_column].astype(str)

    splitter = GroupShuffleSplit(
        n_splits=30,
        test_size=0.5,
        random_state=SEED,
    )

    best = None
    best_loss = float("inf")

    prevalence = df["label"].mean()

    for left, right in splitter.split(
        df, df["label"], groups
    ):
        a = df.iloc[left]
        b = df.iloc[right]

        if len(a["label"].unique()) != 2:
            continue

        if len(b["label"].unique()) != 2:
            continue

        if min(
            a["label"].value_counts().min(),
            b["label"].value_counts().min(),
        ) < 10:
            continue

        loss = (
            abs(a["label"].mean() - prevalence)
            + abs(b["label"].mean() - prevalence)
            + abs(len(a) / len(df) - 0.5)
        )

        if loss < best_loss:
            best = (a.copy(), b.copy())
            best_loss = loss

    if best is None:
        raise ValueError(
            "Could not create valid calibration partitions."
        )

    return best[0], best[1], group_column


def create_model(analyzer):
    if analyzer == "word":
        ngrams = (1, 2)
    else:
        ngrams = (3, 3)

    return Pipeline([
        (
            "vectorizer",
            HashingVectorizer(
                analyzer=analyzer,
                ngram_range=ngrams,
                n_features=2**18,
                alternate_sign=False,
                norm=None,
                dtype=np.float32,
            ),
        ),
        (
            "tfidf",
            TfidfTransformer(
                sublinear_tf=True
            ),
        ),
        (
            "classifier",
            LogisticRegression(
                solver="liblinear",
                class_weight="balanced",
                max_iter=300,
                random_state=SEED,
            ),
        ),
    ])


def predict_batches(model, texts):
    texts = list(texts)
    scores = []

    for start in range(0, len(texts), BATCH_SIZE):
        batch = texts[start:start+BATCH_SIZE]

        scores.extend(
            model.predict_proba(batch)[:, 1]
        )

    return np.asarray(scores)


def choose_threshold(labels, scores):
    fpr, tpr, thresholds = roc_curve(
        labels,
        scores,
        drop_intermediate=False,
    )

    candidates = [
        i for i in range(len(thresholds))
        if fpr[i] <= TARGET_FPR
        and np.isfinite(thresholds[i])
        and 0 < thresholds[i] <= 1
    ]

    if not candidates:
        return 1.0

    index = max(
        candidates,
        key=lambda i: (
            tpr[i],
            -fpr[i],
            thresholds[i],
        ),
    )

    return (
        float(thresholds[index])
        if tpr[index] > 0
        else 1.0
    )


def main(kind):
    data = ROOT / "datasets/processed/splits" / kind
    models = ROOT / "ai/models" / kind
    reports = ROOT / "ai/evaluation/reports" / kind

    models.mkdir(parents=True, exist_ok=True)
    reports.mkdir(parents=True, exist_ok=True)

    report_path = reports / "final_results.json"

    if report_path.exists():
        raise RuntimeError(
            "Final evaluation already exists. "
            "Preserve the original report."
        )

    train = read_partition(data / "train.csv", kind)

    validation = read_partition(
        data / "validation.csv", kind
    )

    calibration, threshold_set, group_column = (
        split_validation(validation)
    )

    print("Analysis type:", kind)
    print("Training records:", len(train))
    print("Calibration records:", len(calibration))
    print("Threshold records:", len(threshold_set))
    print("Validation grouping:", group_column)

    cal_scores = []
    threshold_scores = []
    hashes = {}

    for analyzer in ["word", "char"]:
        print(f"\nTraining {analyzer} classifier...")

        model = create_model(analyzer)

        model.fit(
            train["prepared"].tolist(),
            train["label"],
        )

        cal_scores.append(
            predict_batches(
                model, calibration["prepared"]
            )
        )

        threshold_scores.append(
            predict_batches(
                model, threshold_set["prepared"]
            )
        )

        name = f"{analyzer}.skops"
        path = models / name

        sio.dump(model, path)
        hashes[name] = file_hash(path)

        print("Saved:", name)

        del model

    raw_calibration = np.mean(
        cal_scores, axis=0
    )

    raw_threshold = np.mean(
        threshold_scores, axis=0
    )

    calibrator = LogisticRegression(
        max_iter=1000,
        random_state=SEED,
    )

    calibrator.fit(
        probability_logits(
            raw_calibration
        ).reshape(-1, 1),
        calibration["label"],
    )

    coefficient = float(calibrator.coef_[0, 0])
    intercept = float(calibrator.intercept_[0])

    if (
        not np.isfinite(coefficient)
        or not np.isfinite(intercept)
        or coefficient <= 0
    ):
        raise ValueError("Invalid calibration parameters.")

    scores = apply_calibration(
        raw_threshold,
        coefficient,
        intercept,
    )

    threshold = choose_threshold(
        threshold_set["label"],
        scores,
    )

    config = {
        "model": f"{kind}_ensemble",
        "version": 1,
        "coefficient": coefficient,
        "intercept": intercept,
        "threshold": threshold,
        "target_false_positive_rate": TARGET_FPR,
        "hashes": hashes,
        "deployment_approved": False,
    }

    config_path = models / "config.json"

    config_path.write_text(
        json.dumps(config, indent=4)
    )

    print("Model configuration frozen.")
    print("Threshold:", threshold)

    # Load reserved test data only after configuration is frozen.

    test = read_partition(
        data / "test.csv", kind
    )

    runtime = TextRuntime(kind)
    predictions = []

    for start in range(0, len(test), BATCH_SIZE):
        batch = test.iloc[start:start+BATCH_SIZE]

        predictions.extend(
            runtime.probabilities(
                batch["text"].tolist()
            )
        )

    metrics = calculate_metrics(
        test["label"],
        predictions,
        threshold,
    )

    report = {
        "kind": kind,
        "training_records": len(train),
        "calibration_records": len(calibration),
        "threshold_selection_records": len(threshold_set),
        "test_records": len(test),
        "validation_group_column": group_column,
        "threshold": threshold,

        "threshold_selection_metrics": calculate_metrics(
            threshold_set["label"],
            scores,
            threshold,
        ),

        "metrics": metrics,
        "configuration_sha256": file_hash(config_path),
        "test_sha256": file_hash(data / "test.csv"),
        "test_data_used_for_tuning": False,
        "deployment_approved": False,
    }

    with report_path.open("x") as file:
        json.dump(
            report,
            file,
            indent=4,
            allow_nan=False,
        )

    print("\nFINAL HELD-OUT RESULTS")
    print(json.dumps(metrics, indent=4))
    print("Report:", report_path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "kind",
        choices=["email", "sms"],
    )

    main(parser.parse_args().kind)
