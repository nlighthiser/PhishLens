"""Read-only numeric SMS V4 inference. No pickle loading in the serving process."""
from functools import lru_cache
from pathlib import Path
import numpy as np
from scipy.special import expit
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.pipeline import FeatureUnion
from sklearn.utils.extmath import safe_sparse_dot

ROOT = Path(__file__).resolve().parents[2]
ARTIFACT = ROOT / 'ai/models/v4/sms/serving_weights.npz'

def clean(text):
    text = ' '.join(str(text).split())
    return text if len(text) <= 2000 else text[:1000] + ' ' + text[-1000:]

class SMSV4:
    def __init__(self, path=ARTIFACT):
        with np.load(path, allow_pickle=False) as a:
            self.coef = a['coef'].copy()
            self.intercept = a['intercept'].copy()
            self.cal_coef = a['cal_coef'].copy()
            self.cal_intercept = a['cal_intercept'].copy()
            self.threshold = float(a['threshold'].item())
        for array, shape in [(self.coef,(1,2**19)), (self.intercept,(1,)), (self.cal_coef,(1,1)), (self.cal_intercept,(1,))]:
            if array.shape != shape or array.dtype.kind != 'f' or not np.isfinite(array).all():
                raise ValueError('Invalid V4 weight array')
        if not 0 < self.threshold < 1 or self.cal_coef[0,0] <= 0:
            raise ValueError('Invalid V4 threshold or calibration')
        self.features = FeatureUnion([
            ('word', HashingVectorizer(n_features=2**18, analyzer='word', ngram_range=(1,2), token_pattern=r'(?u)\b\w+\b', alternate_sign=False, dtype=np.float32)),
            ('char', HashingVectorizer(n_features=2**18, analyzer='char', ngram_range=(3,4), alternate_sign=False, dtype=np.float32))])

    def probabilities(self, texts):
        x = self.features.transform([clean(t) for t in texts])
        raw = (safe_sparse_dot(x, self.coef.T, dense_output=True) + self.intercept).ravel()
        p = expit((safe_sparse_dot(raw.reshape(-1,1), self.cal_coef.T, dense_output=True) + self.cal_intercept).ravel())
        if not np.isfinite(p).all():
            raise ValueError('Nonfinite SMS V4 probabilities')
        return p

    def analyze(self, content):
        p = float(self.probabilities([content])[0])
        return {'risk_score': round(100*p,2), 'phishing_flag': p >= self.threshold,
                'model': 'SMS character + word classifier', 'model_version': 4,
                'analysis_type': 'sms', 'warning_threshold': 100*self.threshold,
                'review_threshold': None, 'review_recommended': None}

@lru_cache(maxsize=1)
def runtime():
    return SMSV4()

def analyze_sms_v4(content):
    return runtime().analyze(content)
