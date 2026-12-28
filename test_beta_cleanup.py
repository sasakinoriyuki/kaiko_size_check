import hashlib
import json
import os
from pathlib import Path
import tempfile
import time
import unittest

from beta_updates import cleanup_after_launch, MANIFEST
from instance_lock import FileLock


class CleanupTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve() / 'sizecheck' / 'app'
        self.key = 'a' * 20
        self.env = self.root / 'runtime/venvs' / self.key
        self.exe = self.write('runtime/venvs/' + self.key + '/Scripts/python.exe')
        files = {}
        for name in ['_internal/app.py', '_internal/bootstrap.py', '_internal/a.py']:
            files[name] = hashlib.sha256(self.write(name).read_bytes()).hexdigest()
        self.write(MANIFEST, json.dumps(dict(files=files, layout='one_click', schema_version=2,
                   entrypoint='external_launcher', release_sequence=27, storage_mode='portable',
                   isolated_beta=True, auto_update_channel='windows-beta')))
        self.write('_internal/data/install_state.json', json.dumps(dict(installed_sequence=27,
                   active_environment='runtime/venvs/' + self.key)))
        self.logs = [self.write(f'logs/setup_20010101_00000{i}.txt') for i in range(5)]

    def write(self, path, text='fixture'):
        p = self.root / path
        p.parent.mkdir(exist_ok=True, parents=True)
        p.write_text(text, encoding='utf8')
        return p

    def clean(self):
        cleanup_after_launch(self.root, self.env)

    def test_keep_user_data_and_runtime(self):
        kept = [self.write(n) for n in ['data/photos/image.jpg', 'data/improvement/test.json',
                '../photo.jpg', 'logs/my.txt', 'runtime/Python312/python.exe',
                'runtime/Downloads/python-3.12.10-amd64.exe', 'runtime/tmp/file.zip',
                'runtime/tmp/pip-unpack-12345678/photo.jpg', 'backups/notes.txt',
                'runtime/pip-cache/http-v2/important.csv', 'updates/beta_abcd1234/data/job.json']]
        stale = self.write('runtime/tmp/pip-unpack-aaaa2222/old.whl')
        os.utime(stale.parent, (1, 1))
        recent = self.write('runtime/tmp/pip-unpack-bbbb2222/new.whl')
        retired = self.write('runtime/retired/' + self.key + '_0123abcd/pyvenv.cfg',
                             'include-system-site-packages = false')
        self.clean()
        self.clean()
        self.assertEqual([p.exists() for p in self.logs], [False, False, True, True, True])
        self.assertFalse(stale.exists())
        self.assertFalse(retired.exists())
        for p in kept + [self.exe, recent]:
            self.assertEqual(p.read_text(), 'fixture')

    def test_skip_if_busy_paused_or_changed(self):
        with FileLock(self.root / '_internal/data/.setup.lock'):
            self.clean()
        stop = self.write('清掃停止.txt')
        self.clean()
        stop.unlink()
        cleanup_after_launch(self.root, self.root / 'different')
        self.write('_internal/app.py', 'changed')
        self.clean()
        self.assertTrue(all(p.exists() for p in self.logs))

    def test_ignore_link(self):
        target = self.write('../logs/setup_19990101_000000.txt')
        try:
            (self.root / 'logs' / target.name).symlink_to(target)
        except OSError:
            self.skipTest('Symlinks unavailable')
        self.clean()
        self.assertTrue(target.exists())
        self.assertTrue((self.root / 'logs' / target.name).is_symlink())

    def test_backups(self):
        backups = []
        for i, status in enumerate(['complete', 'rollback_incomplete', 'complete', 'complete']):
            base = f'backups/self_model_20260101_00000{i}_abcdefgh/'
            entries = []
            for name in [MANIFEST, '_internal/app.py']:
                p = self.write(base + name)
                entries.append(dict(path=name, existed=True,
                                    original_sha256=hashlib.sha256(p.read_bytes()).hexdigest()))
            record = self.write(base + '_kaiko_backup/record.json',
                                json.dumps(dict(status=status, files=entries, target=str(self.root))))
            os.utime(record, (100+i, 100+i))
            backups.append(record)
            if i == 2:
                self.write(base + 'photo.jpg')
        self.clean()
        self.assertEqual([p.exists() for p in backups], [False, True, True, True])
