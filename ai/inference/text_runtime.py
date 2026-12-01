import hashlib
import json
from pathlib import Path

import numpy as np
import skops.io as sio

from ai.inference.url_runtime import apply_calibration

ROOT = Path(__file__).resolve().parents[2]

LIMITS = {
    "email": 20000,
    "sms": 5000,
}

FEATURE_LIMITS = {
    "email": 4000,
    "sms": 2000,
}


def prepare_text(text, kind):
    text = " ".join(str(text).split())
    limit = FEATURE_LIMITS[kind]

    if len(text) > limit:
        half = limit // 2
        text = text[:half] + " " + text[-half:]

    return text


def file_hash(path):
    with path.open("rb") as file:
        return hashlib.file_digest(
            file, "sha256"
        ).hexdigest()


def load_model(path):
    approved = {
        "numpy.float32",
        "numpy.float64",
        "numpy.dtype",
        "scipy.sparse._csr.csr_matrix",
        "sklearn.feature_extraction._hash.FeatureHasher",
    }

    unknown = set(
        sio.get_untrusted_types(file=path)
    )

    if unknown - approved:
        raise ValueError(
            f"Unreviewed model types: {unknown - approved}"
        )

    model = sio.load(
        path,
        trusted=sorted(unknown),
    )

    if list(model.classes_) != [0, 1]:
        raise ValueError("Invalid model classes.")

    return model


class TextRuntime:

    def __init__(self, kind):
        if kind not in LIMITS:
            raise ValueError("Invalid analysis type.")

        self.kind = kind
        self.directory = ROOT / "ai/models" / kind

        self.config = json.loads(
            (self.directory / "config.json").read_text()
        )

        self.models = {}

        for name, digest in self.config["hashes"].items():
            path = self.directory / name

            if file_hash(path) != digest:
                raise ValueError("Model integrity failure.")

            self.models[name] = load_model(path)

    def probabilities(self, texts):
        texts = [
            prepare_text(text, self.kind)
            for text in texts
        ]

        raw = np.mean(
            [
                model.predict_proba(texts)[:, 1]
                for model in self.models.values()
            ],
            axis=0,
        )

        return apply_calibration(
            raw,
            self.config["coefficient"],
            self.config["intercept"],
        )

    def analyze(self, text):
        if not isinstance(text, str):
            raise ValueError("Input must be text.")

        if not text.strip():
            raise ValueError("Input cannot be empty.")

        if len(text) > LIMITS[self.kind]:
            raise ValueError("Input exceeds maximum length.")

        score = float(
            self.probabilities([text])[0]
        )

        flagged = score >= self.config["threshold"]

        return {
            "model": f"{self.kind}_ensemble",
            "model_version": 1,
            "risk_score": round(score * 100, 2),
            "phishing_flag": bool(flagged),
            "decision": (
                "high_risk"
                if flagged
                else "below_warning_threshold"
            ),
            "notice": (
                "AI assessment only. "
                "A low score does not guarantee safety."
            ),
        }
