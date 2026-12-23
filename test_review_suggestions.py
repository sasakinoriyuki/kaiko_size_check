"""Synthetic-only tests of the offline review assistant."""
import hashlib
from io import BytesIO
import json
import unittest
from unittest.mock import Mock, patch
from zipfile import ZipFile

import cv2
import numpy as np

from build_chromebook_review import render
from convert_chromebook_reviews import convert
from review_suggestions import suggest_outlines


def proposal(x, y, w, h, score=.8):
    return dict(mask=np.ones((h, w), np.uint8), offset=(x, y), box=(x, y, x+w, y+h), score=score)


class SuggestionTests(unittest.TestCase):
    def setUp(self):
        self.frame = np.zeros((300, 460, 3), np.uint8)
        self.frame[10:290, 30:430] = (90, 170, 180)
        self.frame[50:70, 100:200] = 145
        self.seed = proposal(70, 40, 100, 20)
        self.rotated = proposal(220, 70, 20, 100)
        self.roi = patch('review_suggestions.automatic_camera_roi', return_value=(0, 0, 460, 300))
        self.roi.start()
        self.addCleanup(self.roi.stop)

    def suggest(self, seed, peer, existing=()):
        model = Mock()
        model.predict.side_effect = [seed, peer, []]
        return suggest_outlines(model, self.frame, existing, 3)

    def test_source_coordinates_and_deduplication(self):
        hints = self.suggest([self.seed, self.seed], [self.rotated])
        self.assertEqual(len(hints), 1)
        self.assertEqual(cv2.boundingRect(np.int32(hints[0])), (100, 50, 100, 20))
        existing = [dict(polygon=hints[0])]
        self.assertEqual(self.suggest([self.seed], [self.rotated], existing), [])
        self.assertEqual(existing, [dict(polygon=hints[0])])

    def test_unconfirmed_and_displaced_seeds_are_not_suggested(self):
        self.assertEqual(self.suggest([self.seed], []), [])
        self.assertEqual(self.suggest([self.seed], [proposal(220, 170, 20, 100)]), [])
        self.assertEqual(self.suggest([proposal(70, 40, 100, 20, .6)],
                                      [proposal(220, 70, 20, 100, .6)]), [])

    def test_edge_hint_requires_two_distinct_confirming_views(self):
        existing = [dict(polygon=[[x, 200], [x+20, 200], [x, 220]]) for x in (80, 200)]
        seed = proposal(0, 40, 100, 20)
        rotated = proposal(220, 0, 20, 100)
        self.frame[50:70, 30:130] = 145
        for groups, count in (([[rotated, rotated], []], 0), ([[rotated], [rotated]], 1)):
            model = Mock()
            model.predict.side_effect = [[seed], *groups, [seed], [seed]]
            hints = suggest_outlines(model, self.frame, existing, 3)
            self.assertEqual(len(hints), count)
            if hints:
                self.assertEqual(cv2.boundingRect(np.int32(hints[0])), (30, 50, 100, 20))
        self.assertEqual(len(existing), 2)

    def test_empty_or_unsupported_frames_skip_inference(self):
        model = Mock()
        for instar in (None, 4, 5):
            self.assertEqual(suggest_outlines(model, self.frame, [], instar), [])
        self.assertEqual(suggest_outlines(model, self.frame*0, [], 1), [])
        model.predict.assert_not_called()

    def test_dark_profile_requires_a_dark_body(self):
        self.frame[50:70, 100:200] = 180
        self.frame[50:56, 100:140] = 55
        self.seed = proposal(70, 40, 40, 6)
        self.rotated = proposal(234, 70, 6, 40)
        model = Mock()
        model.predict.side_effect = [[self.seed], [self.rotated]]
        self.assertEqual(len(suggest_outlines(model, self.frame, [], 1)), 1)
        self.frame[50:56, 100:140] = 145
        model.predict.side_effect = [[self.seed], [self.rotated]]
        self.assertEqual(suggest_outlines(model, self.frame, [], 1), [])


class PageTests(unittest.TestCase):
    def test_only_explicitly_accepted_hint_is_exported(self):
        raw = cv2.imencode('.png', np.full((1080, 1920, 3), 150, np.uint8))[1].tobytes()
        key = hashlib.sha256(raw).hexdigest()
        sample = BytesIO()
        with ZipFile(sample, 'w') as inner:
            inner.writestr('photo.png', raw)
        pack = BytesIO()
        draft = dict(schema=1, source_sha256=key, source_zip='sample.zip', status='draft',
                     image_size=[1920, 1080], objects=[], original_predictions=[],
                     collection=dict(video_title='3齢 private title'), rejected_predictions=[])
        with ZipFile(pack, 'w') as z:
            z.writestr('sample.zip', sample.getvalue())
            z.writestr(f'data/improvement/reviews/{key}.json', json.dumps(draft))
        hint = [[0, 0], [20, 0], [20, 5]]
        with patch('review_suggestions.suggest_outlines', return_value=[hint]):
            html = render(pack, Mock())
        self.assertIn('"age":3,"hints":[[[0,0],[20,0],[20,5]]]', html)
        self.assertNotIn('private title', html)
        self.assertIn("default-src 'none'", html)
        self.assertNotIn('/* PRIVATE_FRAMES */', html)
        for additions in ([], [dict(id='a000', p=hint, v='partial')]):
            state = dict(key=key, age='auto', done=True, edits=[], added=additions)
            payload = json.dumps(dict(format='kaiko-annotation-v1', frames=[state])).encode()
            with ZipFile(convert(pack, payload)) as out:
                record = json.loads(out.read(key+'/review.json'))
            self.assertEqual(len(record['objects']), len(additions))
            self.assertEqual(record['rejected_predictions'], [])
            self.assertEqual(record['original_predictions'], [])


if __name__ == '__main__':
    unittest.main()
