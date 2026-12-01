"""Train isolated PhishLens V4 candidates. Never deploys or scores original test set."""
import argparse
import hashlib
import json
import re
import unicodedata
from pathlib import Path
from urllib.parse import urlsplit

import joblib
import numpy as np
import pandas as pd
from scipy.special import expit
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.linear_model import SGDClassifier, LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, brier_score_loss,
                             confusion_matrix, f1_score, precision_score, recall_score,
                             roc_auc_score, roc_curve)
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import FeatureUnion

ROOT = Path('datasets/processed/splits')
NEW = Path('datasets/v4')
MODELS = Path('ai/models/v4')
REPORTS = Path('ai/evaluation/reports/v4')
SEED = 42


def normalize(s):
    return ' '.join(unicodedata.normalize('NFKC', str(s)).casefold().split())


def fingerprint(s):
    return hashlib.sha256(normalize(s).encode('utf-8')).hexdigest()


def sms_template(s):
    s = normalize(s)
    s = re.sub(r'https?://[^\s]+|www\.[^\s]+', ' URL ', s)
    s = re.sub(r'\b[\w.+-]+@[\w.-]+\.\w+\b', ' EMAIL ', s)
    return ' '.join(re.sub(r'\d+', ' NUMBER ', s).split())


def load_old(kind):
    directory = ROOT / ('urls_v3' if kind == 'website' else kind)
    out = {}
    for split in ('train', 'validation', 'test'):
        df = pd.read_csv(directory / f'{split}.csv', keep_default_na=False)
        if not {'text', 'label', 'split_group'}.issubset(df.columns):
            raise ValueError(f'{kind}/{split}: expected text, label, split_group')
        df['label'] = pd.to_numeric(df.label, errors='raise')
        if set(df.label) != {0, 1} or df.text.str.strip().eq('').any():
            raise ValueError(f'{kind}/{split}: invalid labels or empty records')
        df['label'] = df.label.astype(int)
        df['origin'] = 'original'
        out[split] = df
    groups = [set(out[x].split_group.astype(str)) for x in out]
    if any(groups[i] & groups[j] for i in range(3) for j in range(i+1,3)):
        raise ValueError(f'{kind}: old split_group overlap; investigate before training')
    hashes = [set(out[x].text.map(fingerprint)) for x in out]
    if any(hashes[i] & hashes[j] for i in range(3) for j in range(i+1,3)):
        raise ValueError(f'{kind}: old normalized text overlap; investigate before training')
    return out


def split_groups(df, groups, test_size=.20):
    groups = np.asarray(groups)
    if len(set(groups)) < 2:
        raise ValueError('Insufficient distinct groups')
    # Try several deterministic splits so both labels remain represented if available.
    for seed in range(SEED, SEED + 30):
        a,b = next(GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=seed).split(df, groups=groups))
        if set(df.iloc[a].label) == set(df.label) == set(df.iloc[b].label):
            return a,b
    raise ValueError('Could not make label-preserving grouped split')


def additional(kind, old):
    # Existing test content is used for overlap exclusion only, never model fitting/scoring.
    original = pd.concat([old[s][['text','label']] for s in old], ignore_index=True)
    existing = set(original.text.map(fingerprint))
    if kind == 'email':
        print('Email additions quarantined pending source-family overlap review.', flush=True)
        return pd.DataFrame(), pd.DataFrame(), 'Original training only; new MeAJOR data excluded pending source audit.'
    if kind == 'sms':
        path = NEW / 'processed/sms_additional_candidates.csv'
        df = pd.read_csv(path, keep_default_na=False)
        df = df[df.label.eq(1)].copy()
        df['group_id'] = df.text.map(sms_template)
        df = df[~df.group_id.isin(set(original.text.map(sms_template)))].copy()
    else:
        import tldextract
        extract = tldextract.TLDExtract(suffix_list_urls=(), include_psl_private_domains=True)
        def domain(s):
            try:
                s = str(s).strip()
                host = urlsplit(s if '://' in s else '//'+s).hostname
                if not host:
                    return ''
                host = host.rstrip('.').encode('idna').decode('ascii').lower()
                e = extract(host)
                return e.top_domain_under_public_suffix or host
            except (ValueError, UnicodeError):
                return ''
        files = sorted((NEW/'raw/website').glob('train-*.parquet'))
        if len(files) != 56:
            raise ValueError(f'Expected 56 pinned training shards, got {len(files)}')
        df = pd.concat([pd.read_parquet(p, columns=['url','label']) for p in files], ignore_index=True)
        df = df.rename(columns={'url':'text'})
        labels = df.label.astype(str).str.strip().str.lower()
        mapped = labels.map({'benign':0, 'phish':1})
        if mapped.isna().any():
            raise ValueError(f'Unexpected URL labels: {sorted(labels.unique())}')
        df['label'] = mapped.astype(int)
        df = df[df.text.notna()].copy()
        df['text'] = df.text.astype(str)
        df = df[df.text.str.len().between(4,4096)].copy()
        df['group_id'] = df.text.map(domain)
        old_domains = set(original.text.map(domain))
        df = df[df.group_id.ne('') & ~df.group_id.isin(old_domains)].copy()
    df = df[df.text.astype(str).str.strip().ne('')].copy()
    df['fp'] = df.text.map(fingerprint)
    df = df[~df.fp.isin(existing)].copy()
    df = df[df.groupby('fp').label.transform('nunique').eq(1)].drop_duplicates('fp').copy()
    if kind == 'sms':
        df = df.drop_duplicates('group_id')
    df['origin'] = 'additional'
    print(f'{kind}: eligible new records={len(df)}, labels={df.label.value_counts().to_dict()}', flush=True)
    if len(df) < 20 or (kind == 'website' and set(df.label) != {0,1}):
        raise ValueError('Insufficient eligible new records; inspect data before proceeding')
    a,b = split_groups(df, df.group_id)
    return df.iloc[a], df.iloc[b], 'New groups separated from original records; new challenge is development-only, not independent final evidence.'


def make_features(kind):
    return FeatureUnion([
        ('word', HashingVectorizer(n_features=2**18, analyzer='word', ngram_range=(1,2),
                                  token_pattern=r'(?u)\b\w+\b', alternate_sign=False, dtype=np.float32)),
        ('char', HashingVectorizer(n_features=2**18, analyzer='char',
                                  ngram_range=(3,5) if kind=='website' else (3,4),
                                  alternate_sign=False, dtype=np.float32))])


def clean(s, kind):
    s = ' '.join(str(s).split()) if kind != 'website' else str(s).strip()
    cap = {'website':4096,'email':4000,'sms':2000}[kind]
    return s if len(s) <= cap else s[:cap//2]+' '+s[-cap//2:]


def decisions(df, kind, features, model):
    result=[]
    for i in range(0,len(df),512):
        x=features.transform([clean(t,kind) for t in df.text.iloc[i:i+512]])
        result.extend(model.decision_function(x))
    return np.asarray(result)


def metrics(y,p,t):
    y=np.asarray(y); pred=(p>=t).astype(int)
    tn,fp,fn,tp=confusion_matrix(y,pred,labels=[0,1]).ravel()
    return dict(records=int(len(y)), accuracy=float(accuracy_score(y,pred)),
                precision=float(precision_score(y,pred,zero_division=0)),
                recall=float(recall_score(y,pred,zero_division=0)) if tp+fn else None,
                f1=float(f1_score(y,pred,zero_division=0)),
                roc_auc=float(roc_auc_score(y,p)) if len(set(y))==2 else None,
                average_precision=float(average_precision_score(y,p)) if len(set(y))==2 else None,
                brier=float(brier_score_loss(y,p)),
                false_positive_rate=float(fp/(fp+tn)) if fp+tn else None,
                false_negative_rate=float(fn/(fn+tp)) if fn+tp else None,
                tn=int(tn),fp=int(fp),fn=int(fn),tp=int(tp))


def train(kind, epochs):
    old=load_old(kind)
    extra,challenge,note=additional(kind,old)
    df=pd.concat([old['train'],extra],ignore_index=True) if not extra.empty else old['train'].copy()
    df=df.reset_index(drop=True)
    # Equalize class contribution, and within each class balance original/additional sources.
    weights=np.zeros(len(df),dtype=np.float64)
    for label in (0,1):
        sub=df[df.label.eq(label)]
        for _,group in sub.groupby('origin'):
            weights[group.index]=len(df)/(2*sub.origin.nunique()*len(group))
    features=make_features(kind)
    model=SGDClassifier(loss='log_loss',alpha=1e-5,average=True,random_state=SEED)
    rng=np.random.default_rng(SEED)
    for epoch in range(epochs):
        order=rng.permutation(len(df))
        for i in range(0,len(order),512):
            ix=order[i:i+512]
            x=features.transform([clean(t,kind) for t in df.text.iloc[ix]])
            model.partial_fit(x,df.label.iloc[ix],classes=np.array([0,1]),sample_weight=weights[ix])
        print(f'{kind}: epoch {epoch+1}/{epochs} complete',flush=True)
    val=old['validation']
    a,b=split_groups(val,val.split_group.astype(str),test_size=.5)
    cal,dev=val.iloc[a],val.iloc[b]
    calibrator=LogisticRegression(random_state=SEED).fit(decisions(cal,kind,features,model).reshape(-1,1),cal.label)
    if calibrator.coef_[0,0] <= 0:
        raise ValueError('Calibration reversed ranking; candidate rejected')
    p=calibrator.predict_proba(decisions(dev,kind,features,model).reshape(-1,1))[:,1]
    fpr,tpr,thresholds=roc_curve(dev.label,p,drop_intermediate=False)
    target=.01 if kind=='website' else .02
    allowed=np.flatnonzero(fpr<=target)
    ix=allowed[np.argmax(tpr[allowed])]
    threshold=float(thresholds[ix])
    if not np.isfinite(threshold) or threshold>1:
        threshold=float(np.nextafter(1.,2.))
    report=dict(kind=kind,training_records=int(len(df)),original_train=int(len(old['train'])),
                added_train=int(len(extra)),calibration_records=int(len(cal)),
                validation_records=int(len(dev)),threshold=threshold, target_fpr=target,
                validation_metrics=metrics(dev.label,p,threshold), note=note,
                original_test_scored=False, deployed=False)
    if not challenge.empty:
        pc=calibrator.predict_proba(decisions(challenge,kind,features,model).reshape(-1,1))[:,1]
        report['new_development_challenge']=metrics(challenge.label,pc,threshold)
    dest=MODELS/kind; dest.mkdir(parents=True,exist_ok=True)
    REPORTS.mkdir(parents=True,exist_ok=True)
    # Local trusted candidate only. Never load untrusted joblib artifacts.
    joblib.dump({'model':model,'calibrator':calibrator,'kind':kind,'threshold':threshold},dest/'candidate.joblib.tmp')
    (dest/'candidate.joblib.tmp').replace(dest/'candidate.joblib')
    report_path=REPORTS/f'{kind}_candidate.json'
    temp=report_path.with_suffix('.tmp')
    temp.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n'); temp.replace(report_path)
    # Preserve row positions for comparison against deployed baseline on the same validation subset.
    pd.DataFrame({'validation_row':b}).to_csv(REPORTS/f'{kind}_candidate_validation_rows.csv',index=False)
    print(json.dumps(report,indent=2),flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('kind',choices=['website','email','sms'])
    parser.add_argument('--epochs',type=int,default=3,choices=range(1,11))
    args=parser.parse_args()
    train(args.kind,args.epochs)
