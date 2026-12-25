"""Opt-in beta updates. No signing key, account token or user records leave the PC.

Trust is scoped to the owner's successful Windows push run and its immutable
source revision on GitHub over HTTPS. Signed production channels are separate.
"""
import hashlib
import json
from pathlib import Path
import re
import shutil
import tempfile
import urllib.request

from secure_updates import strict_json, read_package, sequence
from update_and_start import check_path, is_link

REPO = 'sasakinoriyuki/kaiko_size_check'
BRANCH = 'codex/windows-tile-review-20261210'
RAW = 'https://raw.githubusercontent.com/' + REPO + '/'
RELEASE = '/automation/beta_release.json'
RUNS = ('https://api.github.com/repos/' + REPO + '/actions/workflows/448339175/runs'
        '?branch=codex%2Fwindows-tile-review-20261210&event=push&status=success&per_page=1')
SOURCES = ('app.py', 'coin_scale.py', 'ai_measurement.py', 'improvement_ui.py',
           'improvement_review.py', 'review_learning.py', 'review_detector_training.py',
           'review_detector_evaluation.py', 'instance_detector.py', 'beta_updates.py')
MANIFEST = '_internal/update_manifest.json'


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):
        return None


def fetch_url(url, limit):
    # Callers construct URLs from constants, hex revisions and the allowlist.
    request = urllib.request.Request(url, headers={'User-Agent': 'KaikoBeta/1',
                                                  'Cache-Control': 'no-cache'})
    with urllib.request.build_opener(NoRedirect()).open(request, timeout=4) as response:
        data = response.read(limit + 1)
        if response.status != 200 or len(data) > limit:
            raise ValueError('更新の応答が不正です。')
        return data


def verified_release(current, fetch=fetch_url):
    notice = strict_json(fetch(RAW + BRANCH + RELEASE, 8192))
    if sequence(notice) <= current:
        return None
    run = strict_json(fetch(RUNS, 131072))['workflow_runs'][0]
    revision = run['head_sha']
    if not (run['repository']['id'] == run['head_repository']['id'] == 1429355974
            and run['actor']['id'] == run['triggering_actor']['id'] == 206627263
            and run['head_branch'] == BRANCH and run['event'] == 'push'
            and run['workflow_id'] == 448339175
            and run['path'] == '.github/workflows/windows_tile_review_check.yml'
            and run['status'] == 'completed' and run['conclusion'] == 'success'
            and re.fullmatch('[0-9a-f]{40}', revision)):
        raise ValueError('Windows試験結果を確認できません。')
    info = strict_json(fetch(RAW + revision + RELEASE, 8192))
    if (info != notice or info['schema'] != 1 or sequence(info) <= current
            or not re.fullmatch(r'v[0-9]+-beta\.[0-9]+', info['version'])
            or set(info['files']) != set(SOURCES)
            or not all(re.fullmatch('[0-9a-f]{64}', h) for h in info['files'].values())):
        raise ValueError('試験済みの版と更新案内が一致しません。')
    return revision, info


def choose_beta(package, current, root, log, fetch=fetch_url):
    """Stage only checked application sources. Bootstrap owns locking and rollback."""
    stage = None
    try:
        root = Path(root)
        local = read_package(package)
        if (not local.get('isolated_beta') or local.get('storage_mode') != 'portable'
                or local.get('auto_update_channel') != 'windows-beta'
                or (root / '更新停止.txt').exists()):
            return None
        release = verified_release(max(current, sequence(local)), fetch)
        if not release:
            return None
        revision, info = release
        log('試験済みの ' + info['version'] + ' を準備しています。')
        parent = root / 'updates'
        if is_link(parent):
            raise ValueError('更新先を確認してください。')
        parent.mkdir(exist_ok=True)
        stage = Path(tempfile.mkdtemp(prefix='beta_', dir=parent))
        hashes = dict(local['files'])
        for name in SOURCES:
            key = '_internal/' + name
            digest = info['files'][name]
            if hashes[key] == digest:
                continue
            data = fetch(RAW + revision + '/' + name, 512 * 1024).replace(b'\r\n', b'\n')
            if hashlib.sha256(data).hexdigest() != digest:
                raise ValueError('更新内容が一致しません。')
            compile(data, name, 'exec')
            target = stage / key
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
            hashes[key] = digest
        for key in hashes:
            target = stage / key
            if not target.exists():
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(check_path(Path(package), Path(key)), target)
        local.update(files=hashes, version=info['version'], release_sequence=sequence(info))
        (stage / MANIFEST).write_text(json.dumps(local, ensure_ascii=False, indent=2,
                                                sort_keys=True), encoding='utf-8')
        read_package(stage)
        return stage
    except Exception as exc:
        if stage is not None:
            shutil.rmtree(stage, ignore_errors=True)
        log('更新を確認できないため、手元の版を使います。(' + type(exc).__name__ + ')')
        return None
