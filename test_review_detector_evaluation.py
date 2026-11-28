import hashlib
from pathlib import Path
import tempfile
import unittest

import numpy as np

from measurement import Candidate
from review_detector_evaluation import compare_instance_models, score_frame, summarize_scores


def animal(start, instance_id, *, counted=True, length_px=None):
    x, y = start
    contour = np.array([[x, y], [x+30, y], [x+30, y+10], [x, y+10]])
    return Candidate(contour, None, length_px, 'fixture', counted=counted,
                     instance_id=instance_id)


def confirmation(item, review_id, visibility='full'):
    return {'id': review_id, 'polygon': item.contour.tolist(), 'visibility': visibility}


class ReviewDetectorEvaluationTests(unittest.TestCase):
    def test_right_total_can_hide_one_missed_animal_and_one_wrong_count(self):
        first, second, background = [animal((x, 10), i) for i, x in enumerate((10, 50, 90), 1)]
        second.counted = False
        truth = [confirmation(first, 'A'), confirmation(second, 'B')]
        score = score_frame([first, second, background], truth)
        self.assertEqual(score['absolute_count_error'], 0)
        self.assertEqual(score['missed_review_ids'], ['B'])
        self.assertEqual(score['unmatched_counted_ids'], [3])
        self.assertEqual(summarize_scores([score])['matched_animals'], 1)

    def test_duplicate_candidates_and_partial_full_length_are_reported(self):
        first = animal((10, 10), 1, length_px=30.)
        duplicate = animal((12, 10), 2, length_px=30.)
        truth = [confirmation(first, 'A', 'partial')]
        score = score_frame([first, duplicate], truth)
        self.assertEqual(score['unmatched_counted_ids'], [2])
        self.assertEqual(score['matches'][0]['contour_iou'], 1.)
        self.assertEqual(summarize_scores([score])['full_length_estimates_on_partial_animals'], 1)

    def test_signed_assets_compare_review_candidate_without_replacing_weights(self):
        from instance_detector import MODEL_FILE
        from review_learning import prepare, train_candidate
        from test_review_learning import reviewed

        models = Path.cwd() / '_internal' / 'models'
        base = models / 'kaiko_texture.pt'
        detector = models / MODEL_FILE
        if not (base.is_file() and detector.is_file()):
            self.skipTest('Run from an installed release with the pinned models to compare actual inference')
        digest = hashlib.sha256(base.read_bytes()).hexdigest()
        with tempfile.TemporaryDirectory() as data:
            reviewed(data, 'one', 90, 'aaaaaaaaaaa', '20260101')
            reviewed(data, 'two', 110, 'bbbbbbbbbbb', '20260102')
            dataset, _ = prepare(data)
            experiment, _ = train_candidate(dataset, base, steps=2)
            result = compare_instance_models(dataset, base, experiment / 'candidate.pt',
                                             detector_path=detector)
            self.assertEqual(result['images'], 1)
            self.assertEqual(result['before']['reviewed_animals'], 1)
            self.assertEqual(result['candidate']['reviewed_animals'], 1)
            self.assertFalse(result['model_applied'])
            self.assertEqual(hashlib.sha256(base.read_bytes()).hexdigest(), digest)


if __name__ == '__main__':
    unittest.main()
