"""Run the existing signed BAT on a free, disposable Windows CI runner.

No user photos, measurements or signing credentials are used.
The school X: mapping and junction are created only on this disposable runner.
"""
import argparse
import ctypes
import json
import os
import shutil
from pathlib import Path
import subprocess
import sys
import time
from urllib.parse import quote

SOURCE=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(SOURCE))
from secure_updates import download,verify_envelope


def close_gui(pid,expected_version):
    from ctypes import wintypes as w
    user=ctypes.WinDLL('user32',use_last_error=True)
    kernel=ctypes.WinDLL('kernel32',use_last_error=True)
    callback_type=ctypes.WINFUNCTYPE(w.BOOL,w.HWND,w.LPARAM)
    user.GetWindowThreadProcessId.argtypes=[w.HWND,ctypes.POINTER(w.DWORD)]
    user.GetWindowTextW.argtypes=[w.HWND,w.LPWSTR,ctypes.c_int]
    user.PostMessageW.argtypes=[w.HWND,w.UINT,w.WPARAM,w.LPARAM]
    user.EnumWindows.argtypes=[callback_type,w.LPARAM]
    kernel.OpenProcess.argtypes=[w.DWORD,w.BOOL,w.DWORD];kernel.OpenProcess.restype=w.HANDLE
    kernel.WaitForSingleObject.argtypes=[w.HANDLE,w.DWORD];kernel.WaitForSingleObject.restype=w.DWORD
    kernel.CloseHandle.argtypes=[w.HANDLE]
    matches=[]
    @callback_type
    def visit(hwnd,_):
        process=w.DWORD();user.GetWindowThreadProcessId(hwnd,ctypes.byref(process))
        if process.value==pid:
            title=ctypes.create_unicode_buffer(512);user.GetWindowTextW(hwnd,title,512)
            if expected_version in title.value:matches.append(hwnd)
        return True
    user.EnumWindows(visit,0)
    assert matches,'The launched process has no release-labelled GUI window'
    handle=kernel.OpenProcess(0x00100000,False,pid)
    assert handle,'Cannot monitor the launched GUI'
    try:
        for hwnd in matches:user.PostMessageW(hwnd,0x0010,0,0)
        assert kernel.WaitForSingleObject(handle,45000)==0,'GUI did not close cleanly'
    finally:kernel.CloseHandle(handle)


def check_portable_beta(staged, channel, base, env, model):
    """Exercise the distributable ZIP, independent of the signed release folder."""
    from portable_beta import build, unpack_release
    archive = base / ('kaiko-v14-auto-' + channel + '.zip')
    info = build(staged, channel, archive, model)
    root = base / ('beta ' + channel + ' 蚕 & テスト')
    manifest = unpack_release(archive.read_bytes(), info, root)
    assert manifest['isolated_beta'] and manifest['storage_mode'] == 'portable'
    assert json.loads((root / '_internal/update_channel.json').read_bytes())['beta_updates'] == 1
    bat = root / '蚕チェック.bat'
    assert list(root.rglob('*.bat')) == [bat]
    raw = bat.read_bytes()
    runtime = []
    for attempt in range(2):
        log = base / f'beta-start-{attempt}.log'
        with log.open('wb') as out:
            result = subprocess.run(
                '"' + os.environ['COMSPEC'] + '" /d /s /c ""' + str(bat) + '""',
                cwd=root, env=env, stdin=subprocess.DEVNULL,
                stdout=out, stderr=subprocess.STDOUT, timeout=600)
        if result.returncode:
            print(log.read_text(encoding='utf-8', errors='replace')[-5000:])
            raise AssertionError('Standalone beta startup failed')
        state = root / '_internal/data'
        pid = json.loads((state / 'app_state.json').read_bytes())['pid']
        close_gui(int(pid), info['version'])
        runtime.append(json.loads((state / 'install_state.json').read_bytes())['active_environment'])
        assert raw == bat.read_bytes()
        assert not (root / 'data/keep.txt').exists()
        marker = root / 'data/beta-marker.txt'
        if attempt == 0:
            marker.parent.mkdir(exist_ok=True)
            marker.write_bytes(b'local beta test')
            subprocess.run([sys.executable, '-I', '-X', 'utf8',
                            str(SOURCE / 'automation/check_beta_update.py'), str(root)],
                           env=env, cwd=base, check=True, timeout=60)
        else:
            assert marker.read_bytes() == b'local beta test'
    assert runtime[0] == runtime[1] and runtime[0].startswith('runtime/')
    assert not (Path(env['LOCALAPPDATA']) / 'KaikoChannel').exists()
    if channel == 'school':
        logs = [p.read_text(encoding='utf-8-sig', errors='replace') for p in (root / 'logs').glob('setup_*.txt')]
        assert any(r'X:\python 3.12\python.exe' in text for text in logs)
    print('Standalone beta BAT passed twice, SHA256 ' + info['sha256'], flush=True)
    return root, info, root / runtime[0] / 'Scripts/python.exe'


def run(channel):
    assert os.name=='nt','Windows CI only'
    assert sys.version_info[:2]==(3,12)
    base=Path(os.environ['RUNNER_TEMP'])/'kaiko verification'
    base.mkdir(exist_ok=True)
    root=base/(channel+' 蚕 & 日本語');root.mkdir()
    (root/'data').mkdir();marker=root/'data/keep.txt';marker.write_bytes(b'synthetic retention fixture')
    env=os.environ.copy()
    env['LOCALAPPDATA']=str(base/'empty-profile/AppData/Local')
    env['PYTHONUTF8']='1';env['OMP_NUM_THREADS']='1';env['OPENBLAS_NUM_THREADS']='1'
    prefix='https://raw.githubusercontent.com/sasakinoriyuki/kaiko_size_check/'+channel+'/'
    info=verify_envelope(download(prefix+'.updates/channel.json',65536),
                         json.loads((SOURCE/'update_public_key.json').read_text()))
    assert info['channel']==channel
    bat=root/'蚕チェック.bat';raw=download(prefix+quote(bat.name),65536);bat.write_bytes(raw)
    mapped=False;school_python=None
    try:
        if channel=='school':
            assert not Path('X:/').exists(),'X: already exists; no existing drive is replaced'
            school_drive=base/'school-drive';school_drive.mkdir()
            subprocess.run(['subst','X:',str(school_drive)],check=True);mapped=True
            school_python=Path('X:/python 3.12')
            command='mklink /J "'+str(school_python)+'" "'+sys.base_prefix+'"'
            subprocess.run('"'+os.environ['COMSPEC']+'" /d /s /c "'+command+'"',check=True,capture_output=True)
            assert (school_python/'python.exe').is_file()
        environments=[];processes=[]
        for iteration in range(2):
            log=root/('ci-launch-'+str(iteration+1)+'.log')
            with log.open('wb') as stream:
                completed=subprocess.run('"'+os.environ['COMSPEC']+'" /d /s /c ""'+str(bat)+'""',
                    cwd=root,env=env,stdin=subprocess.DEVNULL,stdout=stream,stderr=subprocess.STDOUT,timeout=600)
            if completed.returncode:
                print(log.read_text(encoding='utf-8',errors='replace')[-5000:])
                raise AssertionError('BAT returned '+str(completed.returncode))
            manifest=json.loads((root/'_internal/update_manifest.json').read_text(encoding='utf-8'))
            assert manifest['version']==info['version']
            state=json.loads((root/'_internal/data/install_state.json').read_text(encoding='utf-8'))
            environments.append(state['active_environment'])
            app_state=json.loads((root/'_internal/data/app_state.json').read_text(encoding='utf-8'))
            close_gui(int(app_state['pid']),info['version']);processes.append(app_state['pid'])
            assert marker.read_bytes()==b'synthetic retention fixture'
            assert bat.read_bytes()==raw
        assert environments[0]==environments[1]
        assert len(list(root.glob('*.bat')))==1
        assert not (Path(env['LOCALAPPDATA'])/'KaikoChannel').exists()
        if channel=='school':
            logs='\n'.join(p.read_text(encoding='utf-8-sig',errors='replace') for p in (root/'logs').glob('setup_*.txt'))
            assert str(school_python/'python.exe') in logs
        interpreter=root/environments[-1]/'Scripts/python.exe'
        modules=['test_measurement','test_body_dimensions','test_compare_size_reference','test_improvement_review','test_review_learning','test_review_detector_evaluation','test_instance_geometry','test_instance_counting',
                 'test_visible_measurement','test_app','test_ai_measurement',
                 'test_instance_detector','test_archive_batch','test_archive_review']
        check_code=("import sys,unittest;sys.path.insert(0,sys.argv[1]);"
                    "suite=unittest.defaultTestLoader.loadTestsFromNames("+repr(modules)+
                    ");result=unittest.TextTestRunner(verbosity=1).run(suite);"
                    "raise SystemExit(0 if result.wasSuccessful() else 1)")
        subprocess.run([str(interpreter),'-I','-X','utf8','-c',check_code,str(SOURCE)],
                       cwd=root,env=env,check=True,timeout=180)
        subprocess.run([str(interpreter),'-I','-X','utf8',str(SOURCE/'automation/runtime_gui_check.py'),
                        '--installed-root',str(root),'--expected-version',info['version'],'--rounds','3'],
                       cwd=root,env=env,check=True,timeout=240)
        if os.environ.get('KAIKO_CHECK_DETECTION_TRACE') == '1':
            sample = root/'trace input.zip'
            fixture = (
                "import sys, zipfile, cv2, numpy as np; "
                "img = np.full((300, 410, 3), 100, np.uint8); "
                "cv2.line(img, (70, 100), (140, 160), (220, 220, 220), 12); "
                "z = zipfile.ZipFile(sys.argv[1], 'w'); "
                "z.writestr('source.png', cv2.imencode('.png', img)[1].tobytes()); "
                "z.writestr('source.json', '{}'); z.close()"
            )
            subprocess.run([str(interpreter),'-I','-c',fixture,str(sample)],
                           cwd=root,env=env,check=True,timeout=30)
            trace_bat=root/'kaiko_detection_trace.bat'
            trace_bat.write_bytes((SOURCE/'tools'/trace_bat.name).read_bytes())
            command=f'"{os.environ["COMSPEC"]}" /d /s /c ""{trace_bat}" "{sample}""'
            subprocess.run(command,cwd=root,env={**env,'CI':'1'},check=True,timeout=120)
            result=json.loads((root/'data'/'detection_trace.json').read_text(encoding='utf-8'))
            assert result['release']==info['version']
            assert set(result['runs'])=={'standard','fine'}
            assert all({'before_filters','after_filters','final'} <= row.keys()
                       for row in result['runs'].values())
            print('Local detection tracing passed on an installed v13 synthetic ZIP.',flush=True)
        if os.environ.get('KAIKO_STAGE_V14') == '1':
            from stage_fine_search_release import stage_candidate
            output=Path(os.environ['RUNNER_TEMP'])/'kaiko-staged-updates'
            profile_only = os.environ.get('KAIKO_STAGE_PROFILE_ONLY') == '1'
            coin_check = os.environ.get('KAIKO_STAGE_COIN') == '1'
            for profile in ((channel,) if profile_only else ('school','parsonal')):
                staged=base/(profile+' v14 candidate')
                candidate=stage_candidate(SOURCE,output/profile,staged,profile,with_coin=coin_check)
                shutil.copyfile(root/'_internal/models/silkworm_dsri.pt',
                                staged/'_internal/models/silkworm_dsri.pt')
                if profile_only and coin_check:
                    staged, candidate, interpreter = check_portable_beta(
                        staged, profile, base, env, root/'_internal/models/silkworm_dsri.pt')
                if profile_only:
                    # Import the app from the extracted package and the fixture from source.
                    fixture_code = (
                        "import sys, unittest; sys.path[:0] = sys.argv[1:3];"
                        "suite = unittest.defaultTestLoader.loadTestsFromNames(["
                        "'test_ai_measurement.LiveTrackingTest',"
                        "'test_visible_measurement.ConfirmedSegmentTests',"
                        "'test_instance_detector.ContrastGroupTests."
                        "test_complementary_angles_add_one_count_only_and_keep_existing_masks',"
                        "'test_instance_detector.ContrastGroupTests."
                        "test_complementary_views_require_distinct_votes_both_angles_and_a_strong_peak',"
                        "'test_instance_detector.ContrastGroupTests."
                        "test_complementary_edge_needs_an_unmeasured_review_and_respects_vetoes',"
                        "'test_instance_detector.InstanceTests."
                        "test_clipped_tiles_add_one_review_outline_without_counting_or_measuring',"
                        "'test_instance_detector.InstanceTests."
                        "test_tile_review_confirmation_requires_two_views_and_holds_length']);"
                        "result = unittest.TextTestRunner(verbosity=2).run(suite);"
                        "raise SystemExit(not result.wasSuccessful() or result.testsRun != 15)"
                    )
                    subprocess.run([str(interpreter),'-I','-X','utf8','-c',fixture_code,
                                    str(staged/'_internal'),str(SOURCE)],
                                   cwd=staged,env=env,check=True,timeout=90)
                gui = [str(interpreter),'-I','-X','utf8',str(SOURCE/'automation/runtime_gui_check.py'),
                       '--installed-root',str(staged),'--expected-version',candidate['version'],'--rounds','1']
                if coin_check:
                    gui.append('--coin-trial')
                subprocess.run(gui,
                               cwd=staged,env=env,check=True,timeout=180)
        report={'channel':channel,'release':info['version'],'signed_bat_fresh_and_repeat_start':True,
                'same_runtime_reused':True,'old_data_preserved':True,'one_unchanged_bat':True,
                'portable_storage':True,'school_fixed_python_executed':channel=='school',
                'windows_ci':True,'core_regression_modules_passed':modules,
                'user_photos_or_records_uploaded':False}
        print(json.dumps(report),flush=True)
        return report
    finally:
        if school_python is not None and school_python.exists():
            # Remove only this disposable junction, never its Python target.
            os.rmdir(school_python)
        if mapped:subprocess.run(['subst','X:','/D'],check=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--channel',choices=['school','parsonal'],required=True)
    run(p.parse_args().channel)
