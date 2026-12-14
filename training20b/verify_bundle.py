"""Verify the uploaded release using only Python's standard library."""
import hashlib,json
from pathlib import Path

def main():
    root=Path(__file__).resolve().parent.parent
    manifest=json.loads((root/'BUNDLE_MANIFEST.json').read_text())
    for name,spec in manifest['files'].items():
        path=root/name
        if not path.is_file() or path.stat().st_size!=spec['bytes']:raise SystemExit('Missing/wrong size: '+name)
        digest=hashlib.sha256()
        with path.open('rb') as stream:
            for block in iter(lambda:stream.read(8<<20),b''):digest.update(block)
        if digest.hexdigest()!=spec['sha256']:raise SystemExit('Checksum mismatch: '+name)
    print(f'Verified {len(manifest["files"])} release files. No jobs submitted.')

if __name__=='__main__':main()
