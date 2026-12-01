import hashlib
import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import skops.io as sio

from scipy.special import expit, logit

from ai.features.url_features import (
    MAX_URL_LENGTH,
    prepare_url,
    extract_url_features,
    extract_feature_table,
)


ROOT = Path(__file__).resolve().parents[2]
MODELS = ROOT / "ai/models/v3"

EPSILON = 1e-7

MODEL_FILES = {
    "numeric": ["url_numeric_v3.skops"],
    "character": ["url_character_v3.skops"],
    "extra_trees": ["url_extra_trees_v3.skops"],
    "lightgbm": ["url_lightgbm_v3.txt"],
    "ensemble": [
        "url_character_v3.skops",
        "url_extra_trees_v3.skops",
    ],
}


def read_json(path):
    return json.loads(
        path.read_text(encoding="utf-8")
    )


def file_hash(path):
    with path.open("rb") as file:
        return hashlib.file_digest(
            file, "sha256"
        ).hexdigest()


def model_hashes(name):
    filenames = list(MODEL_FILES[name])

    if name != "character":
        filenames.append(
            "url_feature_schema.json"
        )

    return {
        filename: file_hash(MODELS / filename)
        for filename in filenames
    }


def safe_load(filename):
    path = MODELS / filename

    unknown = set(
        sio.get_untrusted_types(file=path)
    )

    approved = set()

    if filename == "url_extra_trees_v3.skops":
        approved.add("sklearn.tree._tree.Tree")

    unapproved = unknown - approved

    if unapproved:
        raise ValueError(
            f"Unreviewed model types: {unapproved}"
        )

    return sio.load(
        path,
        trusted=sorted(unknown & approved),
    )


def probability_logits(probabilities):
    values = np.asarray(
        probabilities, dtype=float
    )

    if (
        not np.isfinite(values).all()
        or np.any(values < 0)
        or np.any(values > 1)
    ):
        raise ValueError(
            "Invalid model probabilities."
        )

    return logit(
        np.clip(
            values,
            EPSILON,
            1 - EPSILON,
        )
    )


def apply_calibration(
    probabilities,
    coefficient,
    intercept,
):
    values = probability_logits(
        probabilities
    )

    calibrated = expit(
        coefficient * values + intercept
    )

    return np.clip(
        calibrated,
        EPSILON,
        1 - EPSILON,
    )


class URLRuntime:

    def __init__(self, name):
        if name not in MODEL_FILES:
            raise ValueError(
                "Unknown URL classifier."
            )

        self.name = name
        self.models = {}

        self.schema = read_json(
            MODELS / "url_feature_schema.json"
        )

        for filename in MODEL_FILES[name]:

            if filename.endswith(".txt"):
                model = lgb.Booster(
                    model_file=str(
                        MODELS / filename
                    )
                )

            else:
                model = safe_load(filename)

                if list(model.classes_) != [0, 1]:
                    raise ValueError(
                        "Unexpected model classes."
                    )

            self.models[filename] = model

    def raw_probabilities(self, urls):
        texts = [
            prepare_url(url)
            for url in urls
        ]

        features = None

        if self.name != "character":
            features = extract_feature_table(
                texts
            )

            features = features[self.schema]

        predictions = []

        for filename, model in (
            self.models.items()
        ):

            if "character" in filename:
                scores = model.predict_proba(
                    texts
                )[:, 1]

            elif filename.endswith(".txt"):
                scores = model.predict(features)

            else:
                scores = model.predict_proba(
                    features
                )[:, 1]

            predictions.append(
                np.asarray(scores)
            )

        return np.mean(
            predictions,
            axis=0,
        )


class CalibratedURLRuntime:

    def __init__(self):
        self.config = read_json(
            MODELS / "url_production_candidate.json"
        )

        name = self.config["model"]

        if model_hashes(name) != (
            self.config["artifact_sha256"]
        ):
            raise ValueError(
                "Model artifact integrity check failed."
            )

        self.runtime = URLRuntime(name)

    def probabilities(self, urls):
        raw = self.runtime.raw_probabilities(
            urls
        )

        return apply_calibration(
            raw,
            self.config["coefficient"],
            self.config["intercept"],
        )

    def analyze(self, url):
        if not isinstance(url, str):
            raise ValueError(
                "URL must be a string."
            )

        url = url.strip()

        if not url or len(url) > MAX_URL_LENGTH:
            raise ValueError(
                "Invalid URL input length."
            )

        features = extract_url_features(url)

        if features["parse_error"]:
            raise ValueError(
                "Unable to parse URL."
            )

        score = float(
            self.probabilities([url])[0]
        )

        flagged = (
            score >= self.config["threshold"]
        )

        return {
            "model": self.config["model"],
            "model_version": 3,

            "risk_score": round(
                score * 100, 2
            ),

            "decision": (
                "high_risk"
                if flagged
                else "below_warning_threshold"
            ),

            "phishing_flag": bool(flagged),

            "notice": (
                "AI assessment only. "
                "A low score does not establish "
                "that a website is safe."
            ),
        }
