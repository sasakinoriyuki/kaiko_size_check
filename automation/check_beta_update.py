"""Offline update drill for disposable Windows installations only."""
from hashlib import sha256
import json
from pathlib import Path
import shutil
import sys
from unittest.mock import patch


def check(root):
    marker = root / 'data/beta-marker.txt'
    assert marker.read_bytes() == b'local beta test'
    sys.path.insert(0, str(root / '_internal'))
    import bootstrap
    import beta_updates as beta

    bat = (root / '蚕チェック.bat').read_bytes()
    previous = bootstrap.load_state(root)
    current = beta.read_package(root)
    state = root / '_internal/data/install_state.json'
    before = state.read_bytes()
    revision = 'a' * 40
    payload = (root / '_internal/app.py').read_bytes() + b'\n# update fixture\n'
    hashes = {n: current['files']['_internal/' + n] for n in beta.SOURCES}
    hashes['app.py'] = sha256(payload).hexdigest()
    next_seq = current['release_sequence'] + 1
    info = dict(schema=1, version='v14-beta.999', release_sequence=next_seq, files=hashes)
    run = dict(repository=dict(id=1429355974), head_repository=dict(id=1429355974),
               actor=dict(id=206627263), triggering_actor=dict(id=206627263),
               head_branch=beta.BRANCH, event='push', workflow_id=448339175,
               path='.github/workflows/windows_tile_review_check.yml', status='completed',
               conclusion='success', head_sha=revision)
    calls = []
    def fetch(url, limit):
        calls.append(url)
        if url in (beta.RAW + beta.BRANCH + beta.RELEASE, beta.RAW + revision + beta.RELEASE):
            return json.dumps(info).encode()
        if url == beta.RUNS:
            return json.dumps(dict(workflow_runs=[run])).encode()
        if url == beta.RAW + revision + '/app.py':
            return payload
        raise AssertionError(url)

    def trial(request=fetch, blocked=0):
        original = beta.choose_beta
        with patch.object(beta, 'choose_beta', lambda *args: original(*args, fetch=request)):
            return bootstrap.choose_online(root, max(next_seq-1, blocked), root, print)

    assert trial(lambda *a: b'bad') is None
    assert trial(blocked=next_seq) is None
    stop = root / '更新停止.txt'
    stop.touch(exist_ok=False)
    calls.clear()
    assert trial() is None and not calls
    stop.unlink()
    for key, bad in [('conclusion', 'failure'), ('actor', dict(id=0)), ('event', 'pull_request'),
                     ('head_repository', dict(id=0)), ('head_branch', 'untrusted')]:
        with patch.dict(run, {key: bad}):
            assert trial() is None
    with patch.dict(hashes, {'app.py': '0' * 64}):
        assert trial() is None
    with patch.dict(hashes, {'../data/file': '0' * 64}):
        assert trial() is None
    assert beta.read_package(root) == current
    calls.clear()
    stage = trial()
    assert stage and len(calls) == 4 and calls[-1].endswith('/app.py')
    environment = root / previous['active_environment']
    backup, _ = bootstrap.activate(stage, root, environment, previous)
    assert beta.read_package(root)['release_sequence'] == next_seq
    assert (root / '_internal/app.py').read_bytes() == payload
    assert marker.read_bytes() == b'local beta test'
    assert trial() is None
    bootstrap.restore_update(backup, root)
    state.write_bytes(before)
    shutil.rmtree(stage)
    assert (root / '蚕チェック.bat').read_bytes() == bat
    assert marker.read_bytes() == b'local beta test'
    assert beta.read_package(root) == current
    # Run installed cleanup against disposable fixtures on both Windows profiles.
    logs = [root / 'logs' / f'setup_20000101_00000{i}.txt' for i in range(5)]
    for item in logs:
        item.write_text('fixture')
    cache = root / 'runtime/pip-cache/http-v2/a/b/c/d/e' / ('a' * 56 + '.body')
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_bytes(b'test')
    beta.cleanup_after_launch(root, environment)
    assert not logs[0].exists() and not logs[1].exists() and not cache.exists()
    assert marker.read_bytes() == b'local beta test'
    assert beta.read_package(root) == current
    print('Cleanup passed on installed beta.', flush=True)
    print('Beta update, rejection, pause, data retention and rollback passed.', flush=True)


if __name__ == '__main__':
    check(Path(sys.argv[1]).resolve())
