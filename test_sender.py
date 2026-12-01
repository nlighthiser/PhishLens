import unittest
from backend.sender_verify import verify
class SenderTests(unittest.TestCase):
    def test_match(self):
        self.assertEqual(verify('From: Microsoft <notice@account.microsoft.com>\nSubject: Notice\n\nHi','Microsoft')['status'],'match')
    def test_suffix_trick(self):
        self.assertEqual(verify('From: Microsoft <notice@microsoft.com.example.org>\n\nHi','Microsoft')['status'],'mismatch')
    def test_missing(self):
        self.assertEqual(verify('Contact support@microsoft.com now','Microsoft')['status'],'inconclusive')
    def test_reply(self):
        self.assertTrue(verify('From: notice@microsoft.com\nReply-To: support@example.org\n\nHi','Microsoft')['reply_to_differs'])
    def test_unknown(self):
        self.assertEqual(verify('From: hi@example.org\n\nHi','Example Inc')['status'],'inconclusive')
        self.assertEqual(verify('From: hi@example.org\n\nHi','Example Inc',official_domain='example.org')['status'],'match')
    def test_conflict(self):
        self.assertEqual(verify('From: hi@example.org\n\nHi','Microsoft',sender='hi@microsoft.com')['status'],'inconclusive')
    def test_multiple(self):
        self.assertEqual(verify('From: hi@microsoft.com, hi@example.org\n\nHi','Microsoft')['status'],'inconclusive')
    def test_no_authentication(self):
        self.assertFalse(verify('From: hi@microsoft.com\nAuthentication-Results: fake; dmarc=pass\n\nHi','Microsoft')['authentication_verified'])
    def test_override(self):
        self.assertEqual(verify('From: hi@example.org\n\nHi','Microsoft',official_domain='example.org')['status'],'mismatch')
if __name__=='__main__': unittest.main()
