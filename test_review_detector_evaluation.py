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
    def test_empty_instar_metrics_are_unknown(self):
        result = summarize_scores([])
        self.assertEqual(result['images'], 0)
        self.assertIsNone(result['recall'])
        self.assertIsNone(result['precision'])
        self.assertIsNone(result['mean_absolute_count_error'])

    def test_classifier_ignores_unreviewed_anchors(self):
        import torch
        from types import SimpleNamespace
        from review_detector_training import classifier_loss

        row, col = torch.meshgrid(torch.arange(8), torch.arange(8), indexing='ij')
        centers = torch.stack([col.flatten(), row.flatten()]).float() * 8 + 4
        logits = torch.zeros((1, 1, 8, 8), requires_grad=True)
        boxes = torch.cat([centers, torch.full_like(centers, 8)])[None]
        head = SimpleNamespace(anchors=centers, strides=torch.ones(64))

        class Detector:
            model = [head]

            def __call__(self, pixels):
                return boxes, ([logits], None, None)

        negatives = np.zeros((64, 64), bool)
        negatives[4, 12] = True
        loss, positive, negative = classifier_loss(
            Detector(), np.zeros((64, 64, 3), np.uint8), [[0, 0, 8, 8]], negatives, 'cpu'
        )
        self.assertEqual((positive, negative), (1, 1))
        loss.backward()
        gradient = logits.grad.flatten()
        self.assertLess(float(gradient[0]), 0)
        self.assertGreater(float(gradient[1]), 0)
        self.assertEqual(int(gradient[2:].count_nonzero()), 0)

        logits.grad = None
        loss, positive, negative = classifier_loss(
            Detector(), np.zeros((64, 64, 3), np.uint8), [[0, 0, 16, 16]], negatives, 'cpu'
        )
        self.assertEqual((positive, negative), (4, 0))
        loss.backward()
        self.assertGreater(float(logits.grad.flatten()[0]), 0)

        logits.grad = None
        loss, positive, negative = classifier_loss(
            Detector(), np.zeros((64, 64, 3), np.uint8), [], negatives, 'cpu'
        )
        self.assertEqual((positive, negative), (0, 1))
        loss.backward()
        self.assertEqual(int(logits.grad.count_nonzero()), 1)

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

    def test_detector_training_keeps_original_model_and_compares_separate_sources(self):
        from instance_detector import MODEL_FILE
        from review_learning import prepare
        from review_detector_training import train_and_compare
        from test_review_learning import reviewed

        models = Path.cwd() / '_internal' / 'models'
        detector = models / MODEL_FILE
        if not detector.is_file() or not (models / 'kaiko_texture.pt').is_file():
            self.skipTest('Requires the installed detector and texture model')
        digest = hashlib.sha256(detector.read_bytes()).hexdigest()
        with tempfile.TemporaryDirectory() as data:
            reviewed(data, 'one', 90, 'aaaaaaaaaaa', '20260101')
            folder, _ = prepare(data)
            output = Path(data) / 'trial'
            with self.assertRaises(ValueError):
                train_and_compare(folder, models, output, steps=3, size=256)
            self.assertFalse(output.exists())
            reviewed(data, 'two', 110, 'bbbbbbbbbbb', '20260102')
            folder, _ = prepare(data)
            report = train_and_compare(folder, models, output, steps=3, size=256)
            self.assertEqual(report['before']['overall']['images'], 1)
            self.assertEqual(report['candidate']['overall']['reviewed_animals'], 1)
            self.assertFalse(report['model_applied'])
            self.assertTrue((output / 'candidate.pt').is_file())
            self.assertTrue((output / 'detector_evaluation_standard.json').is_file())
        self.assertEqual(hashlib.sha256(detector.read_bytes()).hexdigest(), digest)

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
