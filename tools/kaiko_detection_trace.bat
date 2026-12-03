@echo off
setlocal DisableDelayedExpansion
set "KAIKO_TRACE_BAT=%~f0"
set "KAIKO_TRACE_SAMPLE=%~1"
echo Choose the saved verification ZIP. Analysis may take a minute.
"%SystemRoot%\System32\WindowsPowerShell\v1.0\powershell.exe" -NoLogo -NoProfile -Command "$ErrorActionPreference='Stop'; try { $file=$env:KAIKO_TRACE_BAT; $root=[IO.Path]::GetDirectoryName($file); $state=Get-Content -LiteralPath (Join-Path $root '_internal/data/install_state.json') -Raw -Encoding UTF8 | ConvertFrom-Json; if (-not $state.active_environment) { throw 'Start Kaiko once before running the diagnostic.' }; $python=Join-Path (Join-Path $root $state.active_environment) 'Scripts/python.exe'; if (-not (Test-Path -LiteralPath $python -PathType Leaf)) { throw 'The existing Kaiko Python runtime was not found.' }; $body=[IO.File]::ReadAllText($file); $marker=('# KAIKO_'+'TRACE_PYTHON'); $start=$body.IndexOf($marker); if ($start -lt 0) { throw 'The diagnostic BAT is incomplete.' }; $code=$body.Substring($start+$marker.Length); $OutputEncoding=[Text.Encoding]::ASCII; $cli=@('--root',$root); if ($env:KAIKO_TRACE_SAMPLE) { $cli+=@('--sample',$env:KAIKO_TRACE_SAMPLE) }; $code | & $python -I -X utf8 - @cli; exit $LASTEXITCODE } catch { Write-Host $_; Write-Host 'Put this BAT next to the usual Kaiko launcher.'; exit 1 }"
set "KAIKO_TRACE_EXIT=%ERRORLEVEL%"
if not defined CI pause
exit /b %KAIKO_TRACE_EXIT%
# KAIKO_TRACE_PYTHON
"""Trace the installed v13 detector on a local verification ZIP."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
from unittest.mock import patch


def analyze(root, sample):
    sys.path.insert(0, str(root / '_internal'))
    import cv2
    import torch
    import instance_detector as detector
    from ai_measurement import content_view
    from improvement_review import atomic, read_source
    from measurement import Settings

    models = root / '_internal' / 'models'
    checkpoint = models / detector.MODEL_FILE
    if not checkpoint.is_file() or hashlib.sha256(checkpoint.read_bytes()).hexdigest() != detector.MODEL_SHA256:
        raise ValueError('Open the usual app and finish an AI analysis first.')
    manifest = json.loads((root / '_internal' / 'update_manifest.json').read_text(encoding='utf-8'))
    if manifest['version'] != '2026.11.12-v13':
        raise ValueError('This diagnostic is for the installed v13 release.')
    _, frame, _ = read_source(sample)
    roi = detector.automatic_camera_roi(frame)
    view, (ox, oy) = content_view(frame, roi)
    if view is None:
        raise ValueError('No visible pixels in the selected ZIP.')
    height, width = view.shape[:2]

    engine = detector.LocalInstanceSegmenter(model_path=checkpoint, texture_model_path=models / 'kaiko_texture.pt')
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    native_predict = engine.predict
    native_merge = detector.merge_views
    runs = {}

    for mode in ('standard', 'fine'):
        calls = []
        merged_inputs = []

        def observe_predict(image, *args, **kwargs):
            proposals = native_predict(image, *args, **kwargs)
            calls.append([(tuple(map(int, p['box'])), float(p['score'])) for p in proposals])
            return proposals

        def place(box, origin=(0, 0)):
            x, y = origin
            return [box[0] + x + ox, box[1] + y + oy, box[2] + x + ox, box[3] + y + oy]

        def observe_merge(proposals, shape):
            rows = []
            for p in proposals:
                x, y = p['offset']
                h, w = p['mask'].shape
                rows.append({'box': place((x, y, x + w, y + h)),
                             'score': float(p['score']), 'source': p['source']})
            merged_inputs.append(rows)
            return native_merge(proposals, shape)

        with patch.object(engine, 'predict', observe_predict), patch.object(detector, 'merge_views', observe_merge):
            candidates, _ = engine.analyze(frame, Settings(ai_search=mode), roi)
        small = engine.last_info['small_body_search']
        origins = [('whole', (0, 0))]
        if small or mode == 'fine' or max(height, width) > 1152:
            side = (384 if mode == 'fine' else 512) if small else (896 if mode == 'fine' else 1152)
            origins.extend(('tile', (x, y)) for y in detector.tile_positions(height, side)
                           for x in detector.tile_positions(width, side))
        if len(calls) != len(origins) + engine.last_info['thin_recheck_views']:
            raise RuntimeError('Unexpected detector call order.')
        raw_boxes = [{'box': place(box, origin), 'score': score, 'source': kind}
                     for proposals, (kind, origin) in zip(calls, origins) for box, score in proposals]
        final = []
        for c in candidates:
            x, y, w, h = cv2.boundingRect(c.contour.astype('int32'))
            final.append({'box': [x, y, x + w, y + h], 'counted': c.counted,
                          'confidence': c.confidence, 'reason': c.reason})
        runs[mode] = {'summary': engine.last_info, 'before_filters': raw_boxes,
                      'after_filters': merged_inputs[0], 'final': final}

    report = root / 'data' / 'detection_trace.json'
    atomic(report, {'release': manifest['version'], 'source_size': [frame.shape[1], frame.shape[0]],
                    'box_format': 'x1,y1,x2,y2 in source pixels; pre-filter boxes exclude recheck crops',
                    'runs': runs})
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path.cwd())
    parser.add_argument('--sample', type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    if args.sample is None:
        import tkinter as tk
        from tkinter import filedialog
        window = tk.Tk()
        window.withdraw()
        try:
            path = filedialog.askopenfilename(title='Select the original 2nd instar verification ZIP',
                                              initialdir=root / 'data' / 'samples',
                                              filetypes=[('Verification ZIP', '*.zip')])
        finally:
            window.destroy()
        if not path:
            return
        args.sample = Path(path)
    print(analyze(root, args.sample), flush=True)


if __name__ == '__main__':
    main()
