"""Prepare development candidates from the approved signed v13 archives.

Stage approved source files for testing. Never copy runtime data into a package.
"""
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import zipfile

from secure_updates import download, download_package, unpack_release, verify_envelope


VERSION = '2026.11.28-v14'
SEQUENCE = 25
BASE_VERSION = '2026.11.12-v13'
MANIFEST = '_internal/update_manifest.json'
DETECTOR = '_internal/instance_detector.py'


def stage_candidate(source, output, unpacked, channel, *, with_coin=False):
    if channel not in {'school', 'parsonal'}:
        raise ValueError('Unknown release channel')

    prefix = f'https://raw.githubusercontent.com/sasakinoriyuki/kaiko_size_check/{channel}/'
    key = json.loads((source / 'update_public_key.json').read_text(encoding='utf-8'))
    base = verify_envelope(download(prefix + '.updates/channel.json', 65536), key)
    if base.get('channel') != channel or base.get('version') != BASE_VERSION or base['release_sequence'] != SEQUENCE - 1:
        raise ValueError('The signed base has changed; review the update against the new release.')
    base_archive = download_package(base)
    unpack_release(base_archive, base, unpacked.parent / f'{channel}-base')
    version = '2026.12.14-coin-live-check' if with_coin else VERSION
    updates = {DETECTOR: (source / 'instance_detector.py').read_bytes()}
    if with_coin:
        for name in ('app.py', 'coin_scale.py', 'ai_measurement.py', 'improvement_ui.py', 'improvement_review.py',
                     'review_learning.py', 'review_detector_training.py', 'review_detector_evaluation.py'):
            updates['_internal/' + name] = (source / name).read_bytes()

    package = BytesIO()
    with zipfile.ZipFile(BytesIO(base_archive)) as original:
        manifest = json.loads(original.read(MANIFEST))
        for name, content in updates.items():
            digest = sha256(content).hexdigest()
            if manifest['files'].get(name) == digest:
                raise ValueError('The staged source is already present in the signed base.')
            manifest['files'][name] = digest
        manifest.update(version=version, release_sequence=SEQUENCE)
        with zipfile.ZipFile(package, 'w', zipfile.ZIP_DEFLATED) as candidate:
            for name in original.namelist():
                if name == MANIFEST:
                    payload = json.dumps(manifest, ensure_ascii=False, indent=2).encode('utf-8')
                elif name in updates:
                    payload = updates[name]
                else:
                    payload = original.read(name)
                candidate.writestr(original.getinfo(name), payload)
            for name in updates.keys() - set(original.namelist()):
                candidate.writestr(zipfile.ZipInfo(name), updates[name], compress_type=zipfile.ZIP_DEFLATED)

    raw = package.getvalue()
    digest = sha256(raw).hexdigest()
    package_name = f'package_{SEQUENCE}_{digest[:12]}.b64'
    info = {
        'schema': 1,
        'release_sequence': SEQUENCE,
        'version': version,
        'minimum_bootstrap': 2,
        'channel': channel,
        'encoding': 'base64',
        'url': prefix + '.updates/' + package_name,
        'bytes': len(raw),
        'sha256': digest,
    }
    unpack_release(raw, info, unpacked)
    with zipfile.ZipFile(BytesIO(base_archive)) as original, zipfile.ZipFile(package) as candidate:
        changed = {name for name in original.namelist() if original.read(name) != candidate.read(name)}
        changed.update(set(candidate.namelist()) - set(original.namelist()))
    if changed != {MANIFEST, *updates}:
        raise AssertionError(f'Unexpected changes in staged update: {changed}')

    output.mkdir(parents=True, exist_ok=False)
    (output / 'payload.zip').write_bytes(raw)
    (output / 'release_info.json').write_text(json.dumps(info, indent=2), encoding='utf-8')
    print(json.dumps({'staged_version': version, 'channel': channel,
                      'bytes': len(raw), 'sha256': digest,
                      'detector_code_only': not with_coin, 'signed': False}), flush=True)
    return info
