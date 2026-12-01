import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from backend.company_directory import lookup_company
from backend.sender_verify import verify_address
from import_company_directory import build_database, collect

def rec(qid,name,domain,links=1): return {'id':qid,'name':name,'domains':{domain},'links':links}
class DirectoryTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory(); self.path=Path(self.tmp.name)/'db.sqlite3'
        build_database([rec('Q1','Example Corp','example.test'),rec('Q2','Shared Ltd','shared.test'),rec('Q3','Shared Inc','other.test')],self.path)
        self.mock=patch('backend.sender_verify.lookup_company',side_effect=lambda n:lookup_company(n,self.path)); self.mock.start()
    def tearDown(self): self.mock.stop(); self.tmp.cleanup()
    def test_lookup(self): self.assertEqual(lookup_company('EXAMPLE CORPORATION',self.path),None); self.assertEqual(lookup_company(' Example ',self.path)['domains'],['example.test'])
    def test_match(self): self.assertEqual(verify_address('Example','user@sub.example.test')['status'],'match')
    def test_lookalike(self): self.assertEqual(verify_address('Example','user@example.test.bad.test')['status'],'mismatch')
    def test_ambiguous(self): self.assertEqual(verify_address('Shared','user@shared.test')['status'],'inconclusive')
    def test_source(self): self.assertEqual(verify_address('Example','user@example.test')['reference_source'],'https://www.wikidata.org/wiki/Q1')
    def test_no_auth(self): self.assertFalse(verify_address('Example','user@example.test')['authentication_verified'])
    def test_builtin(self): self.assertEqual(verify_address('Microsoft','user@microsoft.com')['status'],'match')
    def test_rank(self):
        rows=[{'item':{'value':'https://www.wikidata.org/wiki/'+i},'name':{'value':n},'website':{'value':d},'links':{'value':str(l)}} for i,n,d,l in [('Q1','A','a.test',2),('Q2','B','b.test',7),('Q2','B','b2.test',7)]]
        out=collect(rows,lambda d:d,1); self.assertEqual(out[0]['id'],'Q2'); self.assertEqual(len(out[0]['domains']),2)
        with self.assertRaises(ValueError): collect(rows,lambda d:d,3)
    def test_missing_db(self): self.assertIsNone(lookup_company('Example',self.path.parent/'missing.sqlite3'))
if __name__=='__main__': unittest.main()
