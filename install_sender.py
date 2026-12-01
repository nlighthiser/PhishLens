from pathlib import Path
p = Path('backend/public_gateway.py')
s = p.read_text()
if 'register_sender_route(app)' not in s:
    updated = s.rstrip() + '\n\nfrom backend.sender_verify import register_sender_route\nregister_sender_route(app)\n'
    compile(updated, str(p), 'exec')
    p.write_text(updated)
print('Sender route installed.')
