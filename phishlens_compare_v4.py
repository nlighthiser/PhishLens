"""Compare trusted, local V4 training reports with deployed models on the same development rows.
Run from PhishLens root using its existing production .venv. No deployment or test scoring.
"""
import gc
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, average_precision_score, brier_score_loss,
                             confusion_matrix)

REPORTS = Path('ai/evaluation/reports/v4')
KINDS = {'website': ('urls_v3', .01), 'email': ('email', .02), 'sms': ('sms', .02)}
METRICS = ('accuracy', 'precision', 'recall', 'f1', 'roc_auc',
           'false_positive_rate', 'false_negative_rate', 'brier')


def measure(y, p, threshold):
    y, p = np.asarray(y), np.asarray(p, dtype=float)
    if p.shape != y.shape or not np.isfinite(p).all() or ((p < 0) | (p > 1)).any():
        raise ValueError('Invalid probability output')
    if set(y) != {0, 1}:
        raise ValueError('Both classes are required')
    pred = p >= threshold
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0,1]).ravel()
    return dict(records=len(y), accuracy=float(accuracy_score(y,pred)),
                precision=float(precision_score(y,pred,zero_division=0)),
                recall=float(recall_score(y,pred)), f1=float(f1_score(y,pred,zero_division=0)),
                roc_auc=float(roc_auc_score(y,p)), average_precision=float(average_precision_score(y,p)),
                brier=float(brier_score_loss(y,p)), false_positive_rate=float(fp/(tn+fp)),
                false_negative_rate=float(fn/(fn+tp)), tn=int(tn), fp=int(fp), fn=int(fn), tp=int(tp))


def decision(old, new, target):
    failures = []
    if new['recall'] < old['recall'] + .01 - 1e-10:
        failures.append('Recall improvement below 1 percentage point')
    if new['false_positive_rate'] > target + 1e-10:
        failures.append('False positive rate exceeds development target')
    if new['false_positive_rate'] > old['false_positive_rate'] + .005 + 1e-10:
        failures.append('False positive rate increased by more than 0.5 percentage points')
    if new['precision'] < old['precision'] - .01 - 1e-10:
        failures.append('Precision decreased by more than 1 percentage point')
    if new['f1'] < old['f1'] - 1e-10:
        failures.append('F1 decreased')
    if new['roc_auc'] < old['roc_auc'] - .01 - 1e-10:
        failures.append('ROC-AUC decreased by more than 1 percentage point')
    return {'recommendation': 'ADVANCE_TO_FURTHER_TESTING' if not failures else 'KEEP_CURRENT_MODEL',
            'reasons': failures}


def main():
    from ai.inference.url_runtime import CalibratedURLRuntime
    from ai.inference.text_runtime import TextRuntime
    result = {'scope': 'Reused development validation subset, not independent test evidence',
              'candidate_metrics_source': 'Saved V4 training reports; candidate probabilities not recomputed',
              'deployed': False, 'models': {}}
    for kind, (partition,target) in KINDS.items():
        print('\n'+'='*64+'\n'+kind.upper(), flush=True)
        report = json.loads((REPORTS/f'{kind}_candidate.json').read_text())
        if report['kind'] != kind or report['deployed'] or report['original_test_scored']:
            raise ValueError(f'{kind}: unexpected report metadata')
        if not (Path('ai/models/v4')/kind/'candidate.joblib').is_file():
            raise FileNotFoundError(f'{kind}: missing candidate artifact')
        df = pd.read_csv(Path('datasets/processed/splits')/partition/'validation.csv',keep_default_na=False)
        row_data = pd.read_csv(REPORTS/f'{kind}_candidate_validation_rows.csv')['validation_row']
        numeric = pd.to_numeric(row_data,errors='raise').to_numpy()
        if not np.isfinite(numeric).all() or not np.equal(numeric,np.floor(numeric)).all():
            raise ValueError(f'{kind}: invalid row positions')
        rows = numeric.astype(int)
        if len(rows) != report['validation_records'] or len(set(rows)) != len(rows) or np.any(rows<0) or np.any(rows>=len(df)):
            raise ValueError(f'{kind}: validation rows mismatch')
        df = df.iloc[rows]
        y = df.label.astype(int).to_numpy()
        new = report['validation_metrics']
        if new['records'] != len(y) or new['tn']+new['fp'] != int((y==0).sum()) or new['tp']+new['fn'] != int((y==1).sum()):
            raise ValueError(f'{kind}: candidate report class counts mismatch')
        for metric in METRICS:
            if not np.isfinite(new[metric]) or not 0<=new[metric]<=1:
                raise ValueError(f'{kind}: invalid candidate metric {metric}')
        runtime = CalibratedURLRuntime() if kind=='website' else TextRuntime(kind)
        threshold = float(runtime.config['threshold'])
        texts = df.text.astype(str).tolist()
        probabilities = np.concatenate([np.asarray(runtime.probabilities(texts[i:i+512]),dtype=float) for i in range(0,len(texts),512)])
        old = measure(y,probabilities,threshold)
        assessment = decision(old,new,target)
        print(f"Records: {len(y):,} | Candidate training additions: {report['added_train']:,}")
        print(f"{'Metric':24s}{'Current':>12s}{'V4':>12s}")
        for metric in METRICS:
            print(f'{metric:24s}{old[metric]:12.2%}{new[metric]:12.2%}')
        print(f"Current threshold: {threshold:.4f}; candidate threshold: {report['threshold']:.4f}")
        print(assessment['recommendation'])
        for reason in assessment['reasons']:
            print(' - '+reason)
        if 'new_development_challenge' in report:
            print('Candidate-only new development challenge:',json.dumps(report['new_development_challenge']))
        result['models'][kind] = {'records':len(y),'additional_training_records':report['added_train'],
                                  'current_threshold':threshold,'candidate_threshold':report['threshold'],
                                  'current':old,'candidate':new,**assessment}
        del runtime, probabilities, df, texts
        gc.collect()
    output = REPORTS/'baseline_comparison.json'
    tmp = output.with_suffix('.tmp')
    tmp.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    tmp.replace(output)
    print('\nSaved:',output)
    print('No live models were changed. Further evaluation required before deployment.')


if __name__=='__main__':
    main()
