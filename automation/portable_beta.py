"""Build an isolated Windows beta with opt-in updates, separate from production."""
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import zipfile

from secure_updates import read_package, unpack_release

RELEASE = json.loads(Path(__file__).with_name('beta_release.json').read_bytes())
VERSION = RELEASE['version']
MODEL = 'silkworm_dsri.pt'
MODEL_SHA = 'ddd6e7d9fb2911588f4e6d13fc78a2680f585c95ec13c1e651ba6b3197a8e217'
BAT = '蚕チェック.bat'
MANIFEST = '_internal/update_manifest.json'

LAUNCH = r'''@echo off
setlocal DisableDelayedExpansion
chcp 65001 >nul
set "KAIKO_INSTALL_ROOT="
set "KAIKO_STORAGE_ROOT="
set "KAIKO_SCHOOL_MODE="
set "PYTHONUTF8=1"
set "PIP_DISABLE_PIP_VERSION_CHECK=1"
set "PIP_NO_CACHE_DIR=1"
set "TORCH_HOME=%~dp0runtime\torch"
set "XDG_CACHE_HOME=%~dp0runtime\cache"
set "MPLCONFIGDIR=%~dp0runtime\matplotlib"
"%SystemRoot%\System32\WindowsPowerShell\v1.0\powershell.exe" -NoLogo -NoProfile -ExecutionPolicy Bypass -File "%~dp0_internal\bootstrap_windows.ps1"
set "KAIKO_EXIT_CODE=%ERRORLEVEL%"
if not "%KAIKO_EXIT_CODE%"=="0" pause
exit /b %KAIKO_EXIT_CODE%
'''


def build(staged, channel, output, model):
    if channel not in ('parsonal', 'school'):
        raise ValueError('Unknown channel')
    root = Path(staged)
    manifest = read_package(root)
    config = json.loads((root / '_internal/update_channel.json').read_bytes())
    school = channel == 'school'
    if (manifest['installation_flavor'] != ('school' if school else 'desktop')
            or config['channel'] != channel or manifest['storage_mode'] != 'portable'
            or manifest['release_sequence'] != 25):
        raise ValueError('Unexpected staged package')
    # Copy only manifest entries, never the working folder, samples or caches.
    files = {name: (root / name).read_bytes() for name in manifest['files']}
    if any(name.startswith(('_internal/data/', 'data/', 'logs/', 'runtime/')) or
           name.endswith(('.pem', '.key', '.bat', '.jpg', '.png', '.zip'))
           for name in files):
        raise ValueError('Unexpected payload')
    weights = Path(model).read_bytes()
    if sha256(weights).hexdigest() != MODEL_SHA:
        raise ValueError('Wrong detector weights')
    files['_internal/models/' + MODEL] = weights
    files[BAT] = LAUNCH.replace('\n', '\r\n').encode()
    files['_internal/update_channel.json'] = b'{"schema":1,"feed_url":""}'
    # This edition must not import records from a different installation.
    bootstrap = '_internal/bootstrap.py'
    guard = b"if not state.get('legacy_import_checked'):"
    if files[bootstrap].count(guard) != 1:
        raise ValueError('Review legacy import handling before building')
    files[bootstrap] = files[bootstrap].replace(
        guard, b"if not manifest.get('isolated_beta') and not state.get('legacy_import_checked'):")
    start = b'def ensure_environment('
    install = b'    command(pip+'
    if files[bootstrap].count(start) != 1 or files[bootstrap].count(install) != 2:
        raise ValueError('Review dependency setup before packaging')
    retry = """def install_libraries(args, log):
    # pip versions bundled with Python 3.12 may exit mid-wheel without retrying.
    for attempt in range(3):
        timed_out = False

        def report(line):
            nonlocal timed_out
            if any(term in line.lower() for term in
                   ('readtimeout', 'read timed out', 'read operation timed out')):
                timed_out = True
            log(line)

        try:
            return command(args + ['--timeout', '120', '--retries', '3'], report)
        except SetupError as exc:
            if not timed_out:
                raise
            if attempt == 2:
                raise SetupError('ライブラリの受信が3回タイムアウトしました。通信が安定したら同じBATを開き直してください。') from exc
            log(f'受信が途切れました。自動で再試行します（{attempt + 2}/3）。')
            time.sleep(2 ** (attempt + 1))


""".encode('utf-8')
    files[bootstrap] = files[bootstrap].replace(start, retry + start).replace(
        install, b'    install_libraries(pip+')
    hook = b"    if not config.get('feed_url'): return None"
    if files[bootstrap].count(hook) != 1:
        raise ValueError('Review the online update hook before packaging')
    files[bootstrap] = files[bootstrap].replace(hook, (
        b"    if config.get('beta_updates') == 1:\n"
        b"        from beta_updates import choose_beta\n"
        b"        return choose_beta(package, current_sequence, root, log)\n" + hook))
    files['_internal/update_channel.json'] = b'{"schema":1,"feed_url":"","beta_updates":1}'
    files['_internal/beta_updates.py'] = (Path(__file__).resolve().parents[1] / 'beta_updates.py').read_bytes()
    title = '学校用' if school else '自宅用'
    runtime = (r'学校用は X:\python 3.12\python.exe を使います。Xドライブを接続してください。'
               if school else '自宅用は64ビット版のPython 3.12を探し、必要なら自動で準備します。')
    guide = f"""蚕チェック　{VERSION}　{title}（Windows 64ビット）

1　起動
新規利用は、ZIPを短いパスの新しいフォルダにすべて展開してください。
β1・β2からの移行は、同じ用途の版を使い、アプリと改善モードを閉じてから
BATのあるフォルダに一度だけ上書き展開できます。正式版には上書きしないでください。
「蚕チェック.bat」を開きます。初回は無料のライブラリを取得するため、ネット接続が必要です。
{runtime}
2回目からも同じBATを使います。準備後はフォルダを移動しないでください。

2　頭数を確認
元画像を開くと解析が始まります。1円玉が写っていない写真でも頭数を推定できます。
1齢や3齢、餌の影や重なりでは見逃しや余分な検出が残ります。輪郭を確認してください。
黄色い網の上に白い蚕が集まっているときは、向きを変えた追加確認を行うことがあります。
追加確認で拾った個体は、2方向で一致した範囲の可視部だけを測れる場合があります。判定に少し時間がかかる場合があります。
縮小した配信画像では「縮小画像を再探索」も試せます。

3　大きさを確認
1円玉を蚕と同じ高さに置き、外周を隠さず真上から撮影します。
「1円玉で基準を合わせる」を押し、硬貨の中央をクリックします。
青い円が外周と合う場合だけ承認してください。直径20 mmで換算します。
カメラやズームを変えたら再設定します。基準を確認できないときはpx表示になります。
緑は全長の推定、黄点線は見える部分の参考値です。全長が出ない個体も頭数には含まれます。
実寸の誤差は未検証です。

4　保存と終了
以後はBAT起動時にGitHubのベータ版を確認し、Windows試験に合格した変更を自動取得します。
ベータ版は正式版の署名とは別に、GitHubの配布元・試験結果・ファイルのハッシュを確認します。
通信できない場合は手元の版を使います。自動更新を止めるにはBATと同じ場所に「更新停止.txt」を置きます。
更新できるのは対応するプログラム部分です。起動方式やライブラリの大きな変更は別途案内します。
記録は展開先の data、準備の記録は logs に保存します。撮影データや診断ファイルは公開しないでください。
ベータ版の記録を残す場合は data を保管してください。
"""
    files['はじめに.txt'] = guide.replace('\n', '\r\n').encode('utf-8-sig')
    files['_internal/ONE_CLICK.md'] = guide.encode()
    # Keep archive contents and checksums identical on Windows and Linux.
    for name, body in files.items():
        if name.endswith('.py'):
            files[name] = body.replace(b'\r\n', b'\n')
    manifest.pop('entrypoint', None)
    from beta_updates import SOURCES
    actual = {n: sha256(files['_internal/' + n]).hexdigest() for n in SOURCES}
    if RELEASE['files'] != actual:
        raise ValueError('Regenerate the beta release descriptor after source changes')
    manifest.update(version=VERSION, release_sequence=RELEASE['release_sequence'],
                    auto_update_channel='windows-beta', isolated_beta=True,
                    files={n: sha256(body).hexdigest() for n, body in files.items()})
    files[MANIFEST] = json.dumps(manifest, sort_keys=True, indent=2, ensure_ascii=False).encode()
    stream = BytesIO()
    with zipfile.ZipFile(stream, 'w') as z:
        for name, body in sorted(files.items()):
            member = zipfile.ZipInfo(name, (2026, 12, 24, 0, 0, 0))
            member.create_system = 0
            member.external_attr = 32
            z.writestr(member, body)
    raw = stream.getvalue()
    info = dict(version=VERSION, release_sequence=manifest['release_sequence'],
                bytes=len(raw), sha256=sha256(raw).hexdigest(), channel=channel)
    with Path(output).open('xb') as fp:
        fp.write(raw)
    print('BETA ' + json.dumps(info, sort_keys=True), flush=True)
    return info
