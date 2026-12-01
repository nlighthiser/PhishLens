"""Add advisory metadata without changing the original AI decision."""
import json
from functools import lru_cache
from pathlib import Path

from ai.inference.url_runtime import file_hash

ROOT = Path(__file__).resolve().parents[2] / 'ai/models'
CONFIGS = {'website': 'v3/url_production_candidate.json',
           'email': 'email/config.json', 'sms': 'sms/config.json'}


@lru_cache(maxsize=3)
def policy_for(kind):
    try:
        config = ROOT / CONFIGS[kind]
        warning = float(json.loads(config.read_text())['threshold']) * 100
    except (OSError, ValueError, KeyError, TypeError):
        return None, None
    try:
        policy = json.loads((ROOT / 'review_policy.json').read_text())[kind]
        review = policy['review_threshold']
        if policy['config_sha256'] == file_hash(config) and review is not None:
            review = float(review)
            if 0 < review < warning <= 100:
                return warning, review
    except (OSError, ValueError, KeyError, TypeError):
        pass
    return warning, None


def review_fields(result, warning, review):
    flagged = bool(result['phishing_flag'])
    return {'warning_threshold': warning, 'review_threshold': review,
            'review_recommended': None if review is None else
            (not flagged and float(result['risk_score']) >= review)}


def add_review(kind, result):
    result.update(review_fields(result, *policy_for(kind)))
    return result
