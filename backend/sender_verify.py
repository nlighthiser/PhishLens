"""Conservative, offline sender domain comparison; never opens links or queries DNS."""
import asyncio
from collections import deque
from email import policy
from email.parser import HeaderParser
import json
import re
import time
from fastapi import Request
from fastapi.responses import JSONResponse
from backend.company_directory import lookup_company

# Primary public domains only: deliberately not exhaustive lists of outbound mail services.
COMPANIES = {
    'microsoft': ('microsoft.com',), 'apple': ('apple.com',),
    'google': ('google.com',), 'amazon': ('amazon.com',),
    'paypal': ('paypal.com',), 'netflix': ('netflix.com',),
    'illinois state university': ('illinoisstate.edu',), 'isu': ('illinoisstate.edu',),
}
MAX_BYTES = 96 * 1024
recent = deque()

def normalize_domain(value):
    value = value.strip().lower().rstrip('.')
    try:
        value = value.encode('idna').decode('ascii')
    except UnicodeError:
        return None
    labels = value.split('.')
    if len(value) > 253 or len(labels) < 2 or not all(re.fullmatch(r'[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?', p) for p in labels) or labels[-1].isdigit():
        return None
    return value

def parse_address(value):
    if not value or '\n' in value or '\r' in value:
        return None
    try:
        header = HeaderParser(policy=policy.default).parsestr('From: ' + value + '\n\n')['From']
        if header.defects or len(header.addresses) != 1:
            return None
        addr = header.addresses[0]
        host = normalize_domain(addr.domain)
        if not addr.username or not host:
            return None
        return {'address': addr.addr_spec, 'domain': host}
    except (ValueError, TypeError, AttributeError, IndexError):
        return None

def get_headers(content):
    # Only a leading header block, never quoted/forwarded headers in the body.
    lines = content.lstrip('\r\n ').splitlines()
    headers = {}
    key = None
    for line in lines[:100]:
        if not line.strip():
            break
        if line.startswith((' ', '\t')) and key:
            headers[key][-1] += ' ' + line.strip()
            continue
        match = re.fullmatch(r'([A-Za-z][A-Za-z0-9-]*):[ \t]*(.*)', line)
        if not match:
            break
        key = match.group(1).lower()
        headers.setdefault(key, []).append(match.group(2))
    return headers

def matches(domain, expected):
    return domain == expected or domain.endswith('.' + expected)

def verify(content, company, sender='', official_domain=''):
    headers = get_headers(content)
    from_values = headers.get('from', [])
    parsed = parse_address(from_values[0]) if len(from_values) == 1 else None
    supplied = parse_address(sender) if sender.strip() else None
    expected = COMPANIES.get(' '.join(company.lower().split()), ())
    basis = 'built-in primary-domain list' if expected else 'not available'
    if not expected and official_domain.strip():
        normalized = normalize_domain(official_domain)
        if not normalized:
            raise ValueError('Enter a known official domain, without https:// or a path.')
        expected = (normalized,)
        basis = 'user-supplied domain'
    if not expected and not official_domain.strip():
        normalized = normalize_domain(company)
        if normalized:
            expected = (normalized,)
            basis = 'user-supplied domain'
    if sender.strip() and not supplied:
        raise ValueError('Enter one complete sender email address.')
    conflict = bool(from_values and (not parsed or (supplied and supplied['address'].lower() != parsed['address'].lower())))
    address = parsed or (supplied if not from_values else None)
    reply_values = headers.get('reply-to', [])
    reply = parse_address(reply_values[0]) if len(reply_values) == 1 else None
    reply_differs = bool(reply and address and reply['domain'] != address['domain'])
    status = 'inconclusive'
    if conflict:
        reason = 'The pasted From header is ambiguous or conflicts with the entered address.'
    elif not address:
        reason = 'No complete From address found. Expand sender details and paste the address.'
    elif not expected:
        reason = 'Company not in the primary-domain list. Enter an independently known official domain.'
    elif not any(matches(address['domain'], d) for d in expected):
        status = 'mismatch'
        reason = 'Sender does not match the listed domain(s). Legitimate alternate sending domains may exist.'
    else:
        status = 'match'
        reason = 'Visible sender domain matches the reference. This does not authenticate the email.'
    return {'status': status, 'reason': reason, 'company': company, 'sender_address': address['address'] if address else None,
            'sender_domain': address['domain'] if address else None, 'reference_domains': list(expected), 'reference_basis': basis,
            'reply_to_domain': reply['domain'] if reply else None, 'reply_to_differs': reply_differs,
            'reply_to_ambiguous': bool(reply_values and not reply), 'authentication_verified': False}

# Published addresses are examples, not a complete directory of company mailboxes.
PUBLISHED_ADDRESSES = {
    'microsoft': {'account-security-noreply@accountprotection.microsoft.com'},
    'paypal': {'phishing@paypal.com'},
}
REFERENCE_SOURCES = {
    'microsoft': 'https://support.microsoft.com/en-us/accounts-billing/security/what-happens-if-there-s-an-unusual-sign-in-to-your-account',
    'paypal': 'https://www.paypal.com/us/security/report-suspicious-messages',
}

def verify_address(company, sender):
    key = ' '.join(company.lower().split())
    # Require one bare address, not a display name or pasted message.
    sender = sender.strip()
    parsed = parse_address(sender)
    if not parsed or parsed['address'] != sender or not re.fullmatch(r'[^\s@<>]+@[^\s@<>]+', sender):
        raise ValueError('Enter one complete email address.')
    expected = COMPANIES.get(key, ())
    directory = lookup_company(company) if not expected else None
    ambiguous = bool(directory and directory.get('ambiguous'))
    if directory and not ambiguous:
        expected = tuple(directory['domains'])
    host = parsed['domain']
    published = sender.lower() in PUBLISHED_ADDRESSES.get(key, set())
    if not expected:
        status = 'inconclusive'
        reason = ('Multiple companies share this name. Enter a more specific legal name.' if ambiguous else 'This company is not in our reference database. No conclusion can be drawn.')
    elif any(matches(host, d) for d in expected):
        status = 'match'
        reason = 'Address domain matches the company reference. Mailbox existence and message authenticity are not verified.'
        if directory:
            reason = 'Address matches a Wikidata website-derived domain. This is not a verified email domain or proof of authenticity.'
    else:
        status = 'mismatch'
        reason = 'Address is outside the listed company domain references. Alternate legitimate sending domains may exist.'
    return {'status': status, 'reason': reason, 'company': company.strip(),
            'sender_address': sender, 'sender_domain': host, 'reference_domains': list(expected),
            'reference_basis': ('Wikidata website reference: '+directory['name'] if directory and not ambiguous else 'Built-in company reference' if expected else 'Ambiguous company name' if ambiguous else 'Company not listed'),
            'published_address_match': published, 'reference_source': directory['source'] if directory and not ambiguous else REFERENCE_SOURCES.get(key),
            'authentication_verified': False, 'mailbox_verified': False}

def register_sender_route(app):
    def response(code, body):
        return JSONResponse(status_code=code, content=body, headers={'Cache-Control':'no-store'})
    @app.post('/v1/sender')
    async def check_sender(request: Request):
        now = time.monotonic()
        while recent and now-recent[0] >= 60:
            recent.popleft()
        if len(recent) >= 30:
            return response(429, {'detail':'Sender verification busy.'})
        recent.append(now)
        try:
            body = bytearray()
            async with asyncio.timeout(10):
                async for chunk in request.stream():
                    if len(body)+len(chunk)>MAX_BYTES:
                        return response(413, {'detail':'Request too large.'})
                    body.extend(chunk)
            data = json.loads(body)
            if not isinstance(data, dict):
                raise ValueError('Invalid request.')
            values = [data.get(k,'') for k in ('content','company','sender','official_domain')]
            if any(not isinstance(v,str) or len(v)>lim for v,lim in zip(values,(20000,120,320,253))) or not values[1].strip():
                raise ValueError('Provide a company name and sender information within the limits.')
            if not values[0].strip():
                return response(200, verify_address(values[1], values[2]))
            return response(200, verify(*values))
        except TimeoutError:
            return response(408, {'detail':'Upload timed out.'})
        except (ValueError, UnicodeError, RecursionError):
            return response(422, {'detail':'Check the email and company information.'})
