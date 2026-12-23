"""Merge offline kaiko-spot-v1 answers into a separate, private draft ZIP.

python merge_spot_reviews.py ORIGINAL.zip ANSWERS.json MERGED.zip
Use the original AI draft ZIP every time. No full-frame confirmations are
inferred. Source photos and the original preview overlays are not copied.
"""
import argparse
from collections import Counter
import hashlib
from io import BytesIO
import json
from pathlib import Path
import re
from zipfile import ZipFile, ZIP_DEFLATED


def require(ok):
    if not ok:
        raise ValueError('確認用JSONと元のAI下書きZIPの組み合わせを確認してください。')


def merge(pack, payload):
    require(len(payload) <= 50000)
    progress = json.loads(payload)
    require(progress['format'] == 'kaiko-spot-v1')
    answers = progress['answers']
    require(isinstance(answers, list) and all(type(a) is int and 0 <= a <= 5 for a in answers))
    result = BytesIO()
    seen = set()
    counts = Counter()
    with ZipFile(pack) as source, ZipFile(result, 'w', ZIP_DEFLATED) as out:
        names = source.namelist()
        require(len(set(names)) == len(names) <= 10000)
        require(sum(e.file_size for e in source.infolist()) <= 512 * 1024**2)
        manifest = json.loads(source.read('spot-map.json'))
        tasks = manifest['tasks']
        require(isinstance(tasks, list) and len(tasks) == len(answers) > 0)
        digest = hashlib.sha256(json.dumps(tasks).encode()).hexdigest()
        require(progress['pack'] == manifest['pack'] == digest)
        for name in sorted(names):
            if not name.startswith('drafts/'):
                continue
            require(re.fullmatch(r'drafts/[a-f0-9]{64}\.json', name))
            frame = json.loads(source.read(name))
            key = frame['source_sha256']
            require(name == f'drafts/{key}.json' and frame['status'] in ('draft', 'withheld'))
            require('spot_checks' not in frame)
            require(all(o['review_status'] == 'unreviewed' for o in frame['objects']))
            counts['frames'] += 1
            counts['before'] += len(frame['objects'])
            checks = []
            pending = []
            for i in frame['pending']:
                require(type(i) is int and 0 <= i < len(tasks) and i not in seen)
                seen.add(i)
                task = tasks[i]
                require(task['key'] == key)
                poly = task['polygon']
                old = task['previous']
                if old is not None:
                    require(type(old) is int and 0 <= old < len(frame['original']))
                    require(frame['original'][old] == poly)
                require(all(o['polygon'] != poly for o in frame['objects']))
                answer = answers[i]
                checks.append(dict(index=i, answer=answer, polygon=poly))
                if answer in (1, 2):
                    frame['objects'].append(dict(origin='spot', review_status='presence_only',
                                                 visibility='full' if answer == 1 else 'partial',
                                                 polygon=poly))
                elif answer != 3:
                    pending.append(i)
            frame.update(spot_checks=checks, pending=pending)
            counts['after'] += len(frame['objects'])
            counts['pending'] += len(pending)
            out.writestr(name, json.dumps(frame, allow_nan=False))
        require(len(seen) == len(tasks))
        counts.update(dict(unanswered=answers.count(0), full=answers.count(1),
                           partial=answers.count(2), rejected=answers.count(3),
                           unknown=answers.count(4), multiple=answers.count(5)))
        out.writestr('spot-map.json', source.read('spot-map.json'))
        out.writestr('summary.json', json.dumps(dict(counts), indent=2))
        out.writestr('README.txt', (
            '蚕チェック　個別判定を反映した非公開の下書き\n'
            'presence_only は対象の見え方を確認した記録です。輪郭や写真全体は未確定です。\n'
            '未回答、不明、複数のものは保留し、背景の正解にも使いません。\n'
            '元のプレビュー画像は修正前なので省いています。改善モードへの直接取り込み用ではありません。\n'
        ).encode('utf-8-sig'))
    result.seek(0)
    return result


def main():
    parser = argparse.ArgumentParser(description='個別判定を別の下書きZIPに反映します。')
    parser.add_argument('original', type=Path)
    parser.add_argument('answers', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    require(args.answers.stat().st_size <= 50000)
    result = merge(args.original, args.answers.read_bytes())
    with args.output.open('xb') as f:
        f.write(result.getbuffer())


if __name__ == '__main__':
    main()
