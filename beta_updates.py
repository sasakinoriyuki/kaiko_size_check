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


# Only the installed GUI calls this, after it has reported a successful start.
def _plain(path):
    if is_link(path):
        return False
    return path.resolve() == path


def _children(folder):
    if folder.is_dir() and _plain(folder):
        return list(folder.iterdir())
    return []


def _remove_owned(folder, accept):
    """Refuse the entire tree on any unfamiliar file or redirected subfolder."""
    import os
    if not _plain(folder):
        return
    def fail(exc):
        raise exc
    for base, dirs, names in os.walk(folder, onerror=fail):
        for item in dirs + names:
            path = Path(base) / item
            if is_link(path) or item.casefold() in {'data', 'logs', 'backups', 'output'}:
                return
        for item in names:
            path = Path(base) / item
            if not path.is_file() or not accept(path.relative_to(folder).as_posix(), path):
                return
    shutil.rmtree(folder)


def _trim_backups(root):
    completed = []
    for folder in _children(root / 'backups'):
        if not re.fullmatch(r'self_model_\d{8}_\d{6}_[a-z0-9_]{8}', folder.name):
            continue
        try:
            record = folder / '_kaiko_backup/record.json'
            if not _plain(record) or record.stat().st_size > 256000:
                continue
            info = strict_json(record.read_bytes())
            if info['status'] != 'complete' or Path(info['target']) != root:
                continue
            hashes = {f['path']: f['original_sha256'] for f in info['files'] if f['existed']}
            if MANIFEST not in hashes or '_internal/app.py' not in hashes:
                continue
            completed.append((record.stat().st_mtime_ns, folder, hashes))
        except (OSError, ValueError, KeyError, TypeError):
            continue
    for _, folder, hashes in sorted(completed, reverse=True)[1:]:
        def original(name, path):
            if name == '_kaiko_backup/record.json':
                return True
            return (name in hashes and (name.startswith('_internal/') or name == 'はじめに.txt')
                    and hashlib.sha256(path.read_bytes()).hexdigest() == hashes[name])
        _remove_owned(folder, original)


def _trim_runtime(root, active):
    import time
    runtime = root / 'runtime'
    if not _plain(runtime):
        return
    installer = runtime / 'Downloads/python-3.12.10-amd64.exe'
    if (installer.is_file() and _plain(installer) and (runtime / 'Python312/python.exe').is_file()
            and hashlib.sha256(installer.read_bytes()).hexdigest() ==
            '67b5635e80ea51072b87941312d00ec8927c4db9ba18938f7ad2d27b328b95fb'):
        installer.unlink()
    for cache in _children(runtime / 'pip-cache'):
        if cache.name in ('http', 'http-v2') and cache.is_dir():
            _remove_owned(cache, lambda n, p: re.fullmatch(r'(?:[a-f0-9]/){5}[a-f0-9]{56}(?:\.body)?', n))
    for folder in _children(runtime / 'retired'):
        if (re.fullmatch(re.escape(active.name) + r'_[a-f0-9]{8}', folder.name)
                and _plain(folder) and _plain(folder / 'pyvenv.cfg')
                and (folder / 'pyvenv.cfg').is_file()
                and 'include-system-site-packages' in (folder / 'pyvenv.cfg').read_text(errors='replace')
                and {p.name for p in folder.iterdir()} <= {'Lib', 'Scripts', 'Include', 'pyvenv.cfg', 'share'}):
            _remove_owned(folder, lambda n, p: n == 'Lib/site-packages/pip/_vendor/certifi/cacert.pem'
                          or p.suffix.lower() not in
                          {'.jpg', '.jpeg', '.png', '.mp4', '.avi', '.zip', '.csv', '.pem', '.key'})
    cutoff = time.time() - 86400
    for file in _children(runtime / 'Downloads'):
        if (re.fullmatch('[0-9a-f]{32}[.]download', file.name) and _plain(file)
                and file.is_file() and file.stat().st_mtime < cutoff):
            file.unlink()
    for folder in _children(runtime / 'tmp'):
        if (re.fullmatch(r'pip-(unpack|build-tracker|install|ephem-wheel-cache)-[a-z0-9_]{8}', folder.name)
                and folder.is_dir() and _plain(folder) and folder.stat().st_mtime < cutoff):
            _remove_owned(folder, lambda n, p: p.name.endswith(('.whl', '.whl.metadata')))
    for folder in _children(root / 'updates'):
        if (re.fullmatch('beta_[a-z0-9_]{8}', folder.name) and folder.is_dir()
                and _plain(folder) and folder.stat().st_mtime < cutoff):
            try:
                info = read_package(folder)
                if info.get('isolated_beta'):
                    _remove_owned(folder, lambda n, p: n == MANIFEST or n in info['files'])
            except (ValueError, OSError, KeyError, TypeError):
                continue


def cleanup_after_launch(root, environment):
    from instance_lock import FileLock
    root = Path(root).resolve()
    try:
        if not _plain(root / '_internal/data') or (root / '清掃停止.txt').exists():
            return
        lock = root / '_internal/data/.setup.lock'
        if not _plain(lock):
            return
        with FileLock(lock):
            info = read_package(root)
            state = strict_json((root / '_internal/data/install_state.json').read_bytes())
            active = state['active_environment']
            if (info.get('auto_update_channel') != 'windows-beta' or not info.get('isolated_beta')
                    or info.get('storage_mode') != 'portable'
                    or state['installed_sequence'] != sequence(info)
                    or not re.fullmatch('runtime/venvs/[0-9a-f]{20}', active)
                    or root / active != Path(environment).resolve()
                    or not (root / active / 'Scripts/python.exe').is_file()):
                return
            for prefix in ('setup', 'app'):
                logs = sorted((p for p in _children(root / 'logs')
                               if re.fullmatch(prefix + r'_\d{8}_\d{6}\.txt', p.name)
                               and p.is_file() and _plain(p)), reverse=True)
                for old in logs[3:]:
                    try:
                        old.unlink()
                    except OSError:
                        pass
            _trim_backups(root)
            _trim_runtime(root, root / active)
    except (OSError, ValueError, TypeError, KeyError, AttributeError, RuntimeError):
        # Cleanup is optional. A busy, incomplete or linked install is left alone.
        return
