"""Fetch only the pinned upstream checkpoint at build time, checking its digest."""
import hashlib
import json
from pathlib import Path
import sys
import time
from urllib.request import urlopen


def main(directory):
    directory = Path(directory)
    manifest = json.loads((directory/'manifest.json').read_text())
    url = manifest['checkpoint_url']
    if not url.startswith('https://huggingface.co/Prior-Labs/TabPFN-v2-reg/resolve/02a44705ff7790b50cded404bc59adb94da456a1/'):
        raise ValueError('Unexpected checkpoint source')
    target = directory/'model.ckpt'
    temporary = directory/'model.ckpt.part'
    try:
        for attempt in range(3):
            try:
                digest = hashlib.sha256()
                size = 0
                with urlopen(url,timeout=30) as response, temporary.open('wb') as out:
                    while chunk := response.read(1024*1024):
                        size += len(chunk)
                        if size > 100*1024*1024:
                            raise ValueError('Checkpoint exceeds expected size limit')
                        digest.update(chunk); out.write(chunk)
                break
            except OSError:
                if attempt == 2:
                    raise
                time.sleep(2)
        if digest.hexdigest() != manifest['checkpoint_sha256']:
            raise ValueError('Checkpoint checksum mismatch')
        temporary.replace(target)
    finally:
        temporary.unlink(missing_ok=True)


if __name__ == '__main__':
    main(sys.argv[1])
