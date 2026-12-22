"""Convert a local Chromebook review and its original draft pack to an improvement ZIP.

Run python convert_chromebook_reviews.py START.zip REVIEW.json COMPLETED.zip
Use the exact draft pack used to build the HTML. The v1 JSON identifies images
by hash but refers to the original outlines by index. Keep both ZIPs private.
"""
import argparse
import copy
from datetime import datetime, timezone
import hashlib
from io import BytesIO
import json
from pathlib import Path
import re
from zipfile import ZIP_DEFLATED, ZipFile

import cv2
import numpy as np
from PIL import Image

from review_learning import validate_review


def require(condition):
    if not condition:
        raise ValueError('元の下書きZIPとChromebookの修正JSONを確認してください。')


def check_archive(archive, limit):
    members = archive.infolist()
    require(len(members) <= 10000 and sum(m.file_size for m in members) <= limit)
    require(len({m.filename for m in members}) == len(members))


def apply_edits(draft, frame, image):
    require(draft['status'] == 'draft' and draft['source_sha256'] == frame['key'])
    require(draft['objects'] == draft['original_predictions'] and not draft['rejected_predictions'])
    record = copy.deepcopy(draft)
    record.pop('source_zip', None)
    age = frame['age']
    require(age in ('auto', 'unknown', '1', '2', '3', '4', '5'))
    if age != 'auto':
        record.setdefault('collection', {})['instar_override'] = int(age) if age.isdigit() else age
    objects = copy.deepcopy(record['original_predictions'])
    seen = set()
    require(isinstance(frame['edits'], list) and isinstance(frame['added'], list))
    for edit in frame['edits']:
        i = edit['i']
        require(type(i) is int and 0 <= i < len(objects) and i not in seen)
        seen.add(i)
        require(type(edit.get('del', False)) is bool)
        if edit.get('del'):
            record['rejected_predictions'].append(objects[i])
            objects[i] = None
        else:
            objects[i]['visibility'] = edit['v']
            if 'p' in edit:
                objects[i].update(polygon=edit['p'], origin='human')
    objects = [o for o in objects if o is not None]
    for obj in frame['added']:
        require(re.fullmatch(r'a[0-9]{2,20}', obj['id']))
        objects.append(dict(id=obj['id'], origin='human', polygon=obj['p'], visibility=obj['v']))
    for obj in objects:
        obj['review_status'] = 'human_confirmed'
    record.update(objects=objects, status='completed', unreviewed_pixels='ignore',
                  timestamp=datetime.now(timezone.utc).isoformat())
    return validate_review(record, image)


def read_draft(source, key):
    require(re.fullmatch(r"[0-9a-f]{64}", key))
    draft = json.loads(source.read(f'data/improvement/reviews/{key}.json'))
    with ZipFile(BytesIO(source.read(draft['source_zip']))) as sample:
        check_archive(sample, 64 * 1024**2)
        images = [n for n in sample.namelist() if n.lower().endswith('.png')]
        require(len(images) == 1)
        raw = sample.read(images[0])
    require(hashlib.sha256(raw).hexdigest() == key)
    with Image.open(BytesIO(raw)) as probe:
        require(probe.format == 'PNG' and probe.width * probe.height <= 40_000_000)
    image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
    require(image is not None)
    return draft, raw, image


def convert(pack, progress):
    """Return an in-memory ZIP. Do not extract archive paths or write partial conversions."""
    require(len(progress) <= 16 * 1024**2)
    data = json.loads(progress)
    require(data['format'] == 'kaiko-annotation-v1' and isinstance(data['frames'], list))
    frames = data['frames']
    require(0 < len(frames) <= 5000 and any(f['done'] is True for f in frames))
    result = BytesIO()
    total = 0
    with ZipFile(pack) as source, ZipFile(result, 'w', ZIP_DEFLATED) as out:
        check_archive(source, 512 * 1024**2)
        keys = {f['key'] for f in frames}
        available = {Path(n).stem for n in source.namelist()
                     if re.fullmatch(r'data/improvement/reviews/[0-9a-f]{64}\.json', n)}
        require(len(keys) == len(frames) and keys == available)
        for frame in frames:
            require(type(frame['done']) is bool)
            if not frame['done']:
                continue
            key = frame['key']
            draft, raw, image = read_draft(source, key)
            record = apply_edits(draft, frame, image)
            encoded = json.dumps(record, ensure_ascii=False, allow_nan=False).encode()
            total += len(raw) + len(encoded)
            require(total <= 128 * 1024**2)
            out.writestr(key + '/source.png', raw)
            out.writestr(key + '/review.json', encoded)
    result.seek(0)
    return result


def main():
    parser = argparse.ArgumentParser(description='完了した写真だけを改善モード用ZIPに変換します。')
    parser.add_argument('pack', type=Path)
    parser.add_argument('review', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    require(args.review.stat().st_size <= 16 * 1024**2)
    result = convert(args.pack, args.review.read_bytes())
    with args.output.open('xb') as target:
        target.write(result.getbuffer())


if __name__ == '__main__':
    main()
