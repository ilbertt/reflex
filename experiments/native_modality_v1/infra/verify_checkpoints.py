"""Verify the optimizer checkpoint inventory in a downloaded tar archive without extracting."""
import argparse
import hashlib
import json
from pathlib import Path
import tarfile

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('archive',type=Path)
    p.add_argument('--inventory',type=Path,default=Path('results/checkpoints.json'))
    a=p.parse_args()
    inventory={r['path']:r for r in json.loads(a.inventory.read_text())}
    seen=set()
    with tarfile.open(a.archive,mode='r|gz') as archive:
        for member in archive:
            if not member.isfile() or not member.name.endswith('/adapter.pt'):
                continue
            key=member.name.removeprefix('runs/')
            item=inventory[key]
            if key in seen or member.size!=item['bytes'] or hashlib.file_digest(archive.extractfile(member),'sha256').hexdigest()!=item['sha256']:
                raise ValueError(f'checkpoint integrity error: {key}')
            seen.add(key)
    if set(inventory)!=seen:
        raise ValueError('incomplete archive')
    print(f'{len(seen)} complete optimizer checkpoints verified')
if __name__=='__main__':
    main()
