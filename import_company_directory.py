#!/usr/bin/env python3
"""Import ranked Wikidata website references. Never fetch company websites."""
import argparse
from contextlib import closing
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import sqlite3
import tempfile
from urllib.parse import urlsplit, urlencode
from urllib.request import Request, urlopen
from backend.company_directory import DB_PATH, name_key, short_key

ENDPOINT = 'https://query.wikidata.org/sparql'
QUERY = '''SELECT DISTINCT ?item ?name ?website ?links WHERE {
  VALUES ?class { wd:Q783794 wd:Q4830453 wd:Q6881511 wd:Q891723 wd:Q658255 }
  ?item wdt:P31 ?class; wdt:P856 ?website; wikibase:sitelinks ?links; rdfs:label ?name.
  FILTER(LANG(?name) = "en")
  FILTER NOT EXISTS { ?item wdt:P576 ?dissolved. }
} ORDER BY DESC(?links) STR(?item) STR(?website) LIMIT 35000'''
# Shared/consumer infrastructure must never become a general trusted company reference.
SHARED = {'gmail.com','googlemail.com','outlook.com','hotmail.com','live.com','yahoo.com','icloud.com','aol.com','proton.me','protonmail.com','gmx.com','mail.com','facebook.com','instagram.com','linkedin.com','twitter.com','x.com','youtube.com','wikipedia.org','wikidata.org','github.com','github.io','wordpress.com','blogspot.com','wixsite.com','weebly.com','sites.google.com','medium.com','notion.site','linktr.ee','example.com','example.org','example.net'}

def make_domain_parser():
    import tldextract
    extract = tldextract.TLDExtract(suffix_list_urls=(), include_psl_private_domains=True)
    def parse(value):
        try:
            u = urlsplit(value)
            if u.scheme not in ('http','https') or not u.hostname or u.username or u.password or u.port not in (None,80,443): return None
            # Reject profiles and hosted pages; allow root or simple language landing path.
            if u.query or u.fragment or not re.fullmatch(r'/?(?:[a-zA-Z]{2}(?:[-_][a-zA-Z]{2})?/?)*', u.path): return None
            host = u.hostname.rstrip('.').encode('idna').decode('ascii').lower()
            if host.startswith('www.'): host=host[4:]
            if len(host)>253 or not all(re.fullmatch(r'[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?',p) for p in host.split('.')): return None
            if any(host==d or host.endswith('.'+d) for d in SHARED): return None
            parts=extract(host)
            if not parts.domain or not parts.suffix or parts.is_private: return None
            # Preserve subdomains instead of trusting a parent not asserted by the source.
            return host
        except (ValueError, UnicodeError): return None
    return parse

def collect(rows, parse_domain, target):
    grouped={}
    for row in rows:
        try:
            ident=row['item']['value'].rsplit('/',1)[-1]
            name=row['name']['value'].strip()
            rank=int(row['links']['value'])
            domain=parse_domain(row['website']['value'])
        except (KeyError,TypeError,ValueError,AttributeError): continue
        if not re.fullmatch(r'Q[1-9][0-9]*',ident) or not name_key(name) or len(name)>120 or not domain: continue
        obj=grouped.setdefault(ident, {'id':ident,'name':name,'links':rank,'domains':set()})
        obj['domains'].add(domain)
    ranked=sorted(grouped.values(),key=lambda r:(-r['links'],int(r['id'][1:])))
    if len(ranked)<target:
        raise ValueError(f'Only {len(ranked)} eligible companies; need {target}. Existing database left unchanged.')
    return ranked[:target]

def build_database(records, path):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent,suffix='.sqlite3',delete=False) as f: tmp=Path(f.name)
    try:
        with closing(sqlite3.connect(tmp)) as db, db:
            db.executescript('''CREATE TABLE companies(id TEXT PRIMARY KEY, name TEXT NOT NULL, sitelinks INTEGER NOT NULL);
CREATE TABLE domains(company_id TEXT NOT NULL, domain TEXT NOT NULL, PRIMARY KEY(company_id,domain));
CREATE TABLE aliases(key TEXT NOT NULL, company_id TEXT NOT NULL, PRIMARY KEY(key,company_id));
CREATE TABLE metadata(key TEXT PRIMARY KEY,value TEXT NOT NULL);''')
            for r in records:
                db.execute('INSERT INTO companies VALUES(?,?,?)',(r['id'],r['name'],r['links']))
                db.executemany('INSERT INTO domains VALUES(?,?)',[(r['id'],d) for d in sorted(r['domains'])])
                keys={name_key(r['name']),short_key(r['name'])}
                db.executemany('INSERT INTO aliases VALUES(?,?)',[(k,r['id']) for k in keys if k])
            db.executemany('INSERT INTO metadata VALUES(?,?)',[('source',ENDPOINT),('ranking','Wikimedia sitelink count, selected direct company classes'),('imported_utc',datetime.now(timezone.utc).isoformat()),('license','CC0'),('count',str(len(records)))])
            if db.execute('PRAGMA integrity_check').fetchone()[0]!='ok': raise RuntimeError('Database integrity check failed')
        tmp.chmod(0o600)
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)

def main():
    p=argparse.ArgumentParser(); p.add_argument('--input',type=Path,help='Use saved Wikidata SPARQL JSON instead of network'); p.add_argument('--contact',default='',help='Optional contact email or project URL for the user agent'); p.add_argument('--output',type=Path,default=DB_PATH); args=p.parse_args()
    parser=make_domain_parser()
    if args.input:
        data=json.loads(args.input.read_text())
    else:
        print('Requesting ranked company references from Wikidata...',flush=True)
        req=Request(ENDPOINT,data=urlencode({'query':QUERY,'format':'json'}).encode(),headers={'Accept':'application/sparql-results+json','User-Agent':'PhishLens/3.2 (educational company reference importer'+('; '+args.contact if args.contact else '')+')','Content-Type':'application/x-www-form-urlencoded'})
        with urlopen(req,timeout=110) as response:
            raw=response.read(64*1024*1024+1)
        if len(raw)>64*1024*1024: raise ValueError('Source response too large')
        data=json.loads(raw)
    records=collect(data['results']['bindings'],parser,10000)
    build_database(records,args.output)
    print(f'Imported {len(records):,} companies into {args.output}')
    print('Source: Wikidata official website property P856; not verified email domains.')
if __name__=='__main__': main()
