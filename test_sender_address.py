import unittest
from backend.sender_verify import verify_address
class AddressTests(unittest.TestCase):
    def test_match(self): self.assertEqual(verify_address('Microsoft','notifications@microsoft.com')['status'],'match')
    def test_published(self): self.assertTrue(verify_address('Microsoft','account-security-noreply@accountprotection.microsoft.com')['published_address_match'])
    def test_not_published(self): self.assertFalse(verify_address('Microsoft','notifications@microsoft.com')['published_address_match'])
    def test_lookalike(self): self.assertEqual(verify_address('Microsoft','security@microsoft.com.example.org')['status'],'mismatch')
    def test_prefix(self): self.assertEqual(verify_address('Microsoft','security@notmicrosoft.com')['status'],'mismatch')
    def test_unknown(self): self.assertEqual(verify_address('Unknown Corp','hello@example.org')['status'],'inconclusive')
    def test_no_domain_guess(self): self.assertEqual(verify_address('example.org','hello@example.org')['status'],'inconclusive')
    def test_case(self): self.assertEqual(verify_address(' MICROSOFT ','Hello@MICROSOFT.COM')['status'],'match')
    def test_invalid(self):
        for value in ('','test','A <hello@example.org>','a@example.org,b@example.org','a@example.org\nFrom: b@example.org'):
            with self.subTest(value=value), self.assertRaises(ValueError): verify_address('Microsoft',value)
    def test_no_authentication(self):
        result=verify_address('Microsoft','notifications@microsoft.com')
        self.assertFalse(result['authentication_verified']); self.assertFalse(result['mailbox_verified'])
if __name__=='__main__': unittest.main()
