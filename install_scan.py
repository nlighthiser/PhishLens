from pathlib import Path
p = Path('backend/public_gateway.py')
s = p.read_text()
marker = 'register_scan_route(app)'
if marker not in s:
    p.write_text(s.rstrip() + '\n\nfrom backend.scan_gateway import register_scan_route\nregister_scan_route(app)\n')
    print('Gateway route installed.')
else:
    print('Gateway route already installed.')
