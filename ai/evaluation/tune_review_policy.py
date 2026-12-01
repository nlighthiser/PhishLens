"""Exploratory advisory threshold selection on development data only."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve

from ai.inference.url_runtime import CalibratedURLRuntime, file_hash
from ai.inference.text_runtime import TextRuntime
from ai.evaluation.evaluate_final_url_model import calculate_metrics

ROOT = Path(__file__).resolve().parents[2]
TARGET_FPR = 0.05
MODELS = ROOT / 'ai/models'
POLICY = MODELS / 'review_policy.json'
REPORT = ROOT / 'ai/evaluation/reports/review_policy_development.json'


def select_review(labels, points, warning):
    fpr, tpr, thresholds = roc_curve(labels, points, drop_intermediate=False)
    eligible = [i for i, t in enumerate(thresholds)
                if np.isfinite(t) and 0 < t < warning and fpr[i] <= TARGET_FPR]
    if not eligible:
        return None
    i = max(eligible, key=lambda j: (tpr[j], -fpr[j], thresholds[j]))
    return float(thresholds[i])


def main():
    specs = {
        'website': (CalibratedURLRuntime(), 'urls_v3', MODELS / 'v3/url_production_candidate.json'),
        'email': (TextRuntime('email'), 'email', MODELS / 'email/config.json'),
        'sms': (TextRuntime('sms'), 'sms', MODELS / 'sms/config.json'),
    }
    policy, report = {}, {}
    for kind, (runtime, partition, config_path) in specs.items():
        path = ROOT / 'datasets/processed/splits' / partition / 'validation.csv'
        df = pd.read_csv(path, keep_default_na=False)
        col = next(c for c in ('text', 'message', 'content', 'body') if c in df)
        labels = df['label'].astype(int).to_numpy()
        if set(labels) != {0, 1}:
            raise ValueError(f'{kind}: expected both binary labels')
        texts = df[col].astype(str).tolist()
        raw = np.concatenate([runtime.probabilities(texts[i:i+1024]) for i in range(0, len(texts), 1024)])
        points = np.array([round(float(p)*100, 2) for p in raw])
        warning = float(runtime.config['threshold']) * 100
        review = select_review(labels, points, warning)
        original = calculate_metrics(labels, raw, warning / 100)
        # Report the actual union of the existing warning and the proposed review rule.
        flagged = raw >= warning / 100
        combined = flagged if review is None else flagged | (points >= review)
        fpr = float(combined[labels == 0].mean())
        recall = float(combined[labels == 1].mean())
        if review is not None and (fpr > TARGET_FPR or recall <= original['recall']):
            review = None
            fpr, recall = original['false_positive_rate'], original['recall']
        policy[kind] = {'warning_threshold': warning, 'review_threshold': review,
                        'config_sha256': file_hash(config_path)}
        report[kind] = {'records': len(df), 'warning_threshold': warning,
                        'review_threshold': review, 'original_recall': original['recall'],
                        'original_fpr': original['false_positive_rate'],
                        'combined_recall': recall, 'combined_fpr': fpr}
        print(kind, json.dumps(report[kind], indent=2), flush=True)
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps({'scope': 'development validation only; reused development data, not independent evidence',
                                  'target_combined_fpr': TARGET_FPR, 'models': report}, indent=2))
    temporary = POLICY.with_suffix('.tmp')
    temporary.write_text(json.dumps(policy, indent=2))
    temporary.replace(POLICY)
    print('Policy saved:', POLICY)


if __name__ == '__main__':
    main()
