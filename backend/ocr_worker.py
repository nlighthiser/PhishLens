"""Loopback-only document text extraction; no AI model credentials needed."""
import json
import re
import subprocess
import tempfile
import warnings
from email import policy
from email.parser import BytesParser
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

from PIL import Image, ImageOps

MAX_BYTES = 5 * 1024 * 1024
MAX_TEXT = 20000
MAX_PAGES = 3
Image.MAX_IMAGE_PIXELS = 16_000_000
warnings.simplefilter('error', Image.DecompressionBombWarning)
URL_PATTERN = re.compile(r'https?://[^\s<>"\']+|\bwww\.[^\s<>"\']+', re.I)


def run(args, timeout=8):
    return subprocess.run(args, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                          check=True, timeout=timeout).stdout.decode('utf-8', errors='replace')


def image_text(path, folder):
    clean = folder / 'ocr.png'
    with Image.open(path) as im:
        if im.format not in {'JPEG', 'PNG', 'WEBP', 'PPM'}:
            raise ValueError('Unsupported image type.')
        im = ImageOps.exif_transpose(im).convert('RGB')
        im.thumbnail((2500, 2500))
        im.save(clean, format='PNG')
    return run(['/usr/bin/tesseract', str(clean), 'stdout', '-l', 'eng', '--psm', '3'], timeout=12)


def extract(data, mime):
    if not data or len(data) > MAX_BYTES:
        raise ValueError('File must be between 1 byte and 5 MiB.')
    mime = mime.split(';', 1)[0].strip().lower()
    with tempfile.TemporaryDirectory(prefix='phishlens-') as tmp:
        folder = Path(tmp)
        source = folder / 'input'
        source.write_bytes(data)
        if data.startswith(b'%PDF-'):
            info = run(['/usr/bin/pdfinfo', str(source)])
            match = re.search(r'^Pages:\s+(\d+)', info, re.M)
            if not match or not 1 <= int(match.group(1)) <= MAX_PAGES:
                raise ValueError('PDF must contain 1 to 3 pages.')
            pages = []
            for i in range(1, int(match.group(1)) + 1):
                text = run(['/usr/bin/pdftotext', '-f', str(i), '-l', str(i), '-layout', str(source), '-'])
                # OCR all pages, including mixed image/text pages; avoid duplicates when possible.
                prefix = folder / 'page'
                run(['/usr/bin/pdftoppm', '-f', str(i), '-l', str(i), '-scale-to', '1800', '-singlefile', '-png', str(source), str(prefix)])
                ocr = image_text(prefix.with_suffix('.png'), folder)
                pages.append(ocr if not text.strip() else text + ('\n' + ocr if ocr.strip() and ' '.join(ocr.split()) != ' '.join(text.split()) else ''))
            text = '\n\n'.join(pages)
            kind = 'pdf'
        elif mime == 'message/rfc822':
            msg = BytesParser(policy=policy.default).parsebytes(data)
            body = msg.get_body(preferencelist=('plain',))
            if body is None:
                raise ValueError('Email has no plain-text body. Use a screenshot or TXT file.')
            text = '\n'.join(f'{key}: {msg.get(key, "")}' for key in ('From', 'Reply-To', 'Subject')) + '\n\n' + body.get_content()
            kind = 'email'
        elif mime == 'text/plain':
            text = data.decode('utf-8-sig')
            if '\x00' in text:
                raise ValueError('Invalid text file.')
            kind = 'text'
        else:
            text = image_text(source, folder)
            kind = 'image'
    text = text.strip()
    if not text:
        raise ValueError('No readable text found. Try a sharper photo.')
    truncated = len(text) > MAX_TEXT
    text = text[:MAX_TEXT]
    urls = list(dict.fromkeys(m.group(0).rstrip('.,;!?)]}') for m in URL_PATTERN.finditer(text)))[:20]
    return {'text': text, 'urls': urls, 'file_type': kind, 'truncated': truncated}


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def setup(self):
        super().setup()
        self.connection.settimeout(15)

    def reply(self, code, data):
        raw = json.dumps(data, ensure_ascii=True).encode()
        self.send_response(code)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(raw)))
        self.send_header('Cache-Control', 'no-store')
        self.end_headers()
        self.wfile.write(raw)

    def do_POST(self):
        if self.path != '/extract':
            return self.reply(404, {'detail': 'Not found.'})
        try:
            count = int(self.headers.get('Content-Length', '0'))
            if not 0 < count <= MAX_BYTES:
                return self.reply(413, {'detail': 'File exceeds 5 MiB or is empty.'})
            data = self.rfile.read(count)
            if len(data) != count:
                raise ValueError('Incomplete file.')
            result = extract(data, self.headers.get('Content-Type', ''))
        except subprocess.TimeoutExpired:
            return self.reply(503, {'detail': 'Text extraction timed out. Try a smaller file.'})
        except Exception:
            return self.reply(422, {'detail': 'Cannot read this file. Use a clear image, UTF-8 TXT, plain-text EML, or PDF of at most 3 pages.'})
        return self.reply(200, result)


if __name__ == '__main__':
    HTTPServer(('127.0.0.1', 8002), Handler).serve_forever()
