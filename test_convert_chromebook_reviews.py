"""Offline tests for the Chromebook adapter. No camera data or weights needed."""
from io import BytesIO
import hashlib
import json
import unittest
from zipfile import ZipFile

import cv2
import numpy as np

from convert_chromebook_reviews import convert


class ChromebookTests(unittest.TestCase):
    def setUp(self):
        self.frames = []
        self.pack = BytesIO()
        with ZipFile(self.pack, 'w') as pack:
            for i in range(2):
                raw = cv2.imencode('.png', np.full((32, 32, 3), i, np.uint8))[1].tobytes()
                key = hashlib.sha256(raw).hexdigest()
                nested = BytesIO()
                with ZipFile(nested, 'w') as sample:
                    sample.writestr('image.png', raw)
                path = f'data/samples/{i}.zip'
                pack.writestr(path, nested.getvalue())
                base = [dict(id='p1', polygon=[[0, 0], [2, 3], [2, 0]], visibility='unknown')]
                draft = dict(schema=1, source_sha256=key, source_zip=path, status='draft',
                             image_size=[32, 32], objects=base, original_predictions=base,
                             rejected_predictions=[], collection={})
                pack.writestr(f'data/improvement/reviews/{key}.json', json.dumps(draft))
                self.frames.append(dict(key=key, age='auto', done=i == 0, edits=[], added=[]))

    def convert(self):
        progress = dict(format='kaiko-annotation-v1', frames=self.frames)
        return ZipFile(convert(self.pack, json.dumps(progress).encode()))

    def test_only_completed_even_if_reordered(self):
        frame = self.frames[0]
        frame.update(age='2', edits=[dict(i=0, v='partial', p=[[1, 1], [8, 3], [3, 4]])],
                     added=[dict(id='a12', v='full', p=[[10, 10], [14, 14], [12, 15]])])
        self.frames.reverse()
        with self.convert() as out:
            self.assertEqual(len(out.namelist()), 2)
            r = json.loads(out.read(frame['key'] + '/review.json'))
            raw = out.read(frame['key'] + '/source.png')
        self.assertEqual(hashlib.sha256(raw).hexdigest(), frame['key'])
        self.assertNotIn('source_zip', r)
        self.assertEqual(r['status'], 'completed')
        self.assertEqual(r['unreviewed_pixels'], 'ignore')
        self.assertEqual(r['collection']['instar_override'], 2)
        self.assertEqual(r['original_predictions'][0]['polygon'][0], [0, 0])
        self.assertEqual(r['objects'][0]['polygon'][0], [1, 1])
        self.assertEqual([o['visibility'] for o in r['objects']], ['partial', 'full'])

    def test_rejections_preserved(self):
        frame = self.frames[0]
        frame['edits'] = [{'i': 0, 'del': True}]
        with self.convert() as out:
            r = json.loads(out.read(frame['key'] + '/review.json'))
        self.assertEqual(r['objects'], [])
        self.assertEqual(r['rejected_predictions'], r['original_predictions'])

    def test_invalid_changes(self):
        frame = self.frames[0]
        for edits in ([dict(i=0, v='full')] * 2, [dict(i=-1, v='full')],
                      [dict(i=0, v='partial', p=[[0, 0], [60, 0], [1, 2]])]):
            with self.subTest(edits=edits), self.assertRaises(ValueError):
                frame['edits'] = edits
                self.convert()

    def test_wrong_or_duplicate_photo(self):
        for key in ('0' * 64, self.frames[0]['key']):
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.frames[1]['key'] = key
                self.convert()

    def test_no_completed_image(self):
        self.frames[0]['done'] = False
        with self.assertRaises(ValueError):
            self.convert()


if __name__ == '__main__':
    unittest.main()
