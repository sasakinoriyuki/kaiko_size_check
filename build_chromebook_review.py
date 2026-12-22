"""Build a private, offline Chromebook page from a local 1920x1080 draft pack.

Use the exact same pack with convert_chromebook_reviews.py after review.
Optional hints require a local DSRI model and are never added automatically.
"""
import argparse
import base64
from hashlib import sha256
import json
from pathlib import Path
import re
from zipfile import ZipFile

import cv2

from convert_chromebook_reviews import apply_edits, check_archive, read_draft, require
from review_learning import review_instar


def render(pack, detector=None):
    frames = []
    with ZipFile(pack) as source:
        check_archive(source, 512 * 1024**2)
        keys = [Path(n).stem for n in source.namelist()
                if re.fullmatch(r'data/improvement/reviews/[0-9a-f]{64}\.json', n)]
        require(0 < len(keys) <= 100)
        for key in keys:
            draft, _, image = read_draft(source, key)
            require(image.shape[:2] == (1080, 1920))
            # Validate a copy. No draft or status is changed on disk.
            apply_edits(draft, dict(key=key, age='auto', edits=[], added=[]), image)
            age, _ = review_instar(draft.get('collection', {}))
            hints = []
            if detector is not None:
                from review_suggestions import suggest_outlines
                hints = suggest_outlines(detector, image, draft['objects'], age)
            ok, jpg = cv2.imencode('.jpg', image, [cv2.IMWRITE_JPEG_QUALITY, 90])
            require(ok)
            frames.append(dict(key=key, age=age or '?', hints=hints,
                               base=[obj['polygon'] for obj in draft['objects']],
                               img=base64.b64encode(jpg).decode('ascii')))
    template = Path(__file__).with_name('chromebook_review_template.html').read_text(encoding='utf-8')
    data = json.dumps(frames, separators=(',', ':'), allow_nan=False).replace('<', r'\u003c')
    return template.replace('/* PRIVATE_FRAMES */[]', data)


def main():
    parser = argparse.ArgumentParser(description='元の下書きZIPから非公開の写真確認用HTMLを作ります。')
    parser.add_argument('pack', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--model', type=Path, help='追加候補の作成用に保存済みのDSRIモデルを指定')
    args = parser.parse_args()
    detector = None
    if args.model:
        from instance_detector import LocalInstanceSegmenter, MODEL_BYTES, MODEL_SHA256
        if (not args.model.is_file() or args.model.stat().st_size != MODEL_BYTES
                or sha256(args.model.read_bytes()).hexdigest() != MODEL_SHA256):
            parser.error('指定したファイルが既存のDSRIモデルと一致しません。')
        detector = LocalInstanceSegmenter(args.model)
    page = render(args.pack, detector)
    with args.output.open('x', encoding='utf-8') as destination:
        destination.write(page)


if __name__ == '__main__':
    main()
