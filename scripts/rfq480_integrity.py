"""Check all hashes in the extracted portable package, offline."""
import hashlib
from pathlib import Path
root=Path(__file__).resolve().parents[1]
manifest=(root/'SHA256SUMS.txt').read_text(encoding='utf8').splitlines()
for line in manifest:
    expected,name=line.split('  ',1)
    path=(root/name).resolve()
    if not path.is_relative_to(root) or not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest()!=expected:
        raise SystemExit('File missing or changed: '+name)
print('Matched',len(manifest),'files against the supplied SHA-256 manifest.')
