"""Read-only local company reference directory. No outbound network at request time."""
from pathlib import Path
from contextlib import closing
import re
import sqlite3
import unicodedata

DB_PATH = Path(__file__).resolve().parents[1] / 'ai/models/company_reference.sqlite3'
LEGAL_SUFFIXES = {'inc','incorporated','corp','corporation','ltd','limited','llc','plc','gmbh','ag','sa','nv','bv','llp'}

def name_key(name):
    return ' '.join(re.findall(r'[^\W_]+', unicodedata.normalize('NFKC', name).casefold()))

def short_key(name):
    parts = name_key(name).split()
    while len(parts)>1 and parts[-1] in LEGAL_SUFFIXES:
        parts.pop()
    return ' '.join(parts)

def lookup_company(name, path=None):
    path = Path(path or DB_PATH)
    if not path.is_file():
        return None
    key = name_key(name)
    try:
        with closing(sqlite3.connect(path.resolve().as_uri()+'?mode=ro', uri=True, timeout=2)) as db:
            rows = db.execute('SELECT DISTINCT c.id,c.name FROM aliases a JOIN companies c ON c.id=a.company_id WHERE a.key=? LIMIT 2', (key,)).fetchall()
            if not rows:
                return None
            if len(rows)>1:
                return {'ambiguous': True}
            ident, label = rows[0]
            domains = [r[0] for r in db.execute('SELECT domain FROM domains WHERE company_id=? ORDER BY domain',(ident,))]
            return {'name':label,'domains':domains,'source':'https://www.wikidata.org/wiki/'+ident,'ambiguous':False}
    except sqlite3.Error:
        return None
