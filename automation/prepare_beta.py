"""Run from project root after reviewing a new Windows beta, before publishing."""
from hashlib import sha256
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from beta_updates import SOURCES


def descriptor(version, sequence):
    return dict(schema=1, version=version, release_sequence=sequence,
                files={name: sha256((ROOT / name).read_bytes().replace(b'\r\n', b'\n')).hexdigest()
                       for name in SOURCES})


if __name__ == '__main__':
    target = ROOT / 'automation/beta_release.json'
    data = descriptor(sys.argv[1], int(sys.argv[2]))
    if target.exists() and data['release_sequence'] <= json.loads(target.read_bytes())['release_sequence']:
        raise SystemExit('Use a new, increasing beta release sequence.')
    target.write_text(json.dumps(data, indent=2, sort_keys=True) + '\n', encoding='utf-8')
