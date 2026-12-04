"""Verify the frozen release and create portable runtime dataset configurations."""
import argparse
import hashlib
import json
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = ROOT / 'data/corrected_v2'


def verify(data=DEFAULT_DATA):
    data = Path(data).resolve()
    manifest = ROOT / 'dataset/FINALIZED.json'
    finalized = json.loads(manifest.read_text())
    checksums_path = ROOT / 'dataset/checksums.json'
    assert hashlib.sha256(checksums_path.read_bytes()).hexdigest() == finalized['checksums_sha256']
    for name, expected in json.loads(checksums_path.read_text()).items():
        path = data / name
        if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError(f'Frozen dataset missing or changed: {path}')
    return finalized


def configuration(data=DEFAULT_DATA, include_test=False):
    config = yaml.safe_load((ROOT / 'dataset/data.yaml').read_text())
    config['path'] = str(Path(data).resolve())
    if not include_test:
        config.pop('test', None)
    return config


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument('--data', type=Path, default=DEFAULT_DATA)
    args = parser.parse_args()
    result = verify(args.data)
    print(f"Verified {result['total_images']} images in the frozen corrected_v2 release.")


if __name__ == '__main__':
    main()
