"""Export trusted local SMS V4 weights, verify parity, then patch live API source.
Run from PhishLens root. Does not restart services; backups retained for rollback.
"""
import argparse
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import time
import numpy as np

MODEL = Path('ai/models/v4/sms')
TEST = Path('datasets/processed/splits/sms/test.csv')
MODERN = Path('datasets/v4/processed/sms_modern_challenge.csv')
REPORTS = Path('ai/evaluation/reports/v4')
API = Path('backend/phishlens_api.py')
RUNTIME = Path('ai/inference/sms_v4_runtime.py')
BACKUP = Path.home() / 'PhishLens-backups' / 'phishlens_api_before_sms_v4.py'
MARKER = '# PHISHLENS_SMS_V4'


def save_npz(path, **values):
    fd, temp = tempfile.mkstemp(dir=path.parent, prefix='.sms-v4-', suffix='.npz')
    os.close(fd)
    try:
        np.savez(temp, **values)
        os.replace(temp, path)
    finally:
        if os.path.exists(temp): os.unlink(temp)


def export():
    import joblib
    import pandas as pd
    sys.path.insert(0, 'ai/training/v4')
    from phishlens_train_v4 import make_features, decisions
    candidate = joblib.load(MODEL / 'candidate.joblib') # trusted artifact created locally by user
    assert candidate['kind'] == 'sms'
    model, cal = candidate['model'], candidate['calibrator']
    assert np.array_equal(model.classes_, [0,1]) and np.array_equal(cal.classes_, [0,1])
    threshold = float(candidate['threshold'])
    report = json.loads((REPORTS/'sms_v4_test.json').read_text())
    old = json.loads((REPORTS/'sms_original_test.json').read_text())
    dev = json.loads((REPORTS/'sms_candidate.json').read_text())
    assert report['records'] == old['records'] == 805
    assert report['false_positive_rate'] <= .02 and report['fn'] <= old['fn'] + 2 and report['f1'] >= old['f1']
    assert dev['new_development_challenge']['recall'] >= .97
    assert abs(report['threshold'] - threshold) < 1e-12
    features = make_features('sms')
    arrays = {}
    for name, path in [('test',TEST),('modern',MODERN)]:
        df = pd.read_csv(path,keep_default_na=False)
        p = cal.predict_proba(decisions(df,'sms',features,model).reshape(-1,1))[:,1]
        assert np.isfinite(p).all()
        arrays[name] = p
    save_npz(MODEL/'serving_weights.npz', coef=model.coef_, intercept=model.intercept_,
             cal_coef=cal.coef_,cal_intercept=cal.intercept_,threshold=np.array(threshold))
    save_npz(MODEL/'serving_parity.npz', **arrays)
    print('Exported numeric weights and reference probabilities. No live changes.')


def verify():
    import pandas as pd
    from ai.inference.sms_v4_runtime import SMSV4
    rt = SMSV4()
    with np.load(MODEL/'serving_parity.npz',allow_pickle=False) as ref:
        for name,path in [('test',TEST),('modern',MODERN)]:
            df = pd.read_csv(path,keep_default_na=False)
            texts = df.text.tolist()
            p = np.concatenate([rt.probabilities(texts[i:i+512]) for i in range(0,len(texts),512)])
            expected = ref[name]
            if p.shape != expected.shape or not np.allclose(p,expected,rtol=1e-5,atol=1e-6) or not np.array_equal(p>=rt.threshold,expected>=rt.threshold):
                raise RuntimeError('Prediction parity failed: '+name)
            y = df.label.to_numpy()
            pred = p>=rt.threshold
            counts = dict(tp=int(((y==1)&pred).sum()),fn=int(((y==1)&~pred).sum()),fp=int(((y==0)&pred).sum()),tn=int(((y==0)&~pred).sum()))
            report = json.loads((REPORTS/('sms_v4_test.json' if name=='test' else 'sms_candidate.json')).read_text())
            if name=='modern': report=report['new_development_challenge']
            if len(y)!=report['records'] or any(counts[k]!=report[k] for k in counts):
                raise RuntimeError('Saved report mismatch: '+name)
            print(name, len(y), 'predictions match;', counts)
    print('Production environment parity checks passed.')


def install():
    verify()
    text = API.read_text()
    if MARKER in text:
        raise SystemExit('Already patched; no changes made.')
    anchors = [
        '    result["analysis_type"] = payload.kind\n\n    return add_review(payload.kind, result)',
        '    result["analysis_type"] = payload.kind\n\n    return result',
    ]
    matches = [a for a in anchors if text.count(a)==1]
    if len(matches)!=1:
        raise SystemExit('API layout differs from expected; no live changes made. Send the output and API source around analysis return.')
    anchor=matches[0]
    branch = ('    '+MARKER+'\n'
              '    if payload.kind == "sms":\n'
              '        from ai.inference.sms_v4_runtime import analyze_sms_v4\n'
              '        return analyze_sms_v4(payload.content)\n\n')
    patched=text.replace(anchor,branch+anchor,1)
    compile(patched,str(API),'exec')
    BACKUP.parent.mkdir(parents=True,exist_ok=True)
    if BACKUP.exists():
        raise SystemExit('Rollback backup already exists; refusing to overwrite it.')
    shutil.copy2(API,BACKUP)
    temp=API.with_suffix('.v4.tmp')
    temp.write_text(patched)
    os.chmod(temp,API.stat().st_mode & 0o777)
    temp.replace(API)
    print('API patched. Original backup:', BACKUP)
    print('Restart phishlens-api and check SMS API response before committing.')

if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('action',choices=['export','verify','install']); a=p.parse_args()
    {'export':export,'verify':verify,'install':install}[a.action]()
