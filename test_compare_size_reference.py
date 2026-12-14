import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import cv2
import numpy as np

from coin_scale import CoinRim
from measurement import Candidate
from tools.compare_size_reference import evaluate


class CompareSizeReferenceTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory(prefix="蚕の確認 ")
        self.addCleanup(self.directory.cleanup)
        self.folder = Path(self.directory.name)
        self.sample = self.folder / "検証画像.zip"
        self.polygon = [[180, 220], [310, 220], [310, 246], [180, 246]]
        self.reference = {
            "ruler": {"points_xy": [[55, 305], [380, 305]], "length_mm": 50},
            "coin_center_xy": [100, 110],
        }

    def write_sample(self, show_coin=True):
        frame = np.full((360, 440, 3), (55, 75, 90), np.uint8)
        if show_coin:
            cv2.circle(frame, (100, 110), 65, (190, 190, 190), cv2.FILLED)
        cv2.rectangle(frame, self.polygon[0], self.polygon[2], (230, 230, 230), cv2.FILLED)
        cv2.rectangle(frame, (45, 290), (390, 320), (180, 210, 220), cv2.FILLED)
        for x in range(55, 381, 65):
            cv2.line(frame, (x, 296), (x, 313), (10, 10, 10), 1)
        png = cv2.imencode(".png", frame)[1].tobytes()
        with ZipFile(self.sample, "w") as archive:
            archive.writestr("source.png", png)
            archive.writestr("source.json", "{}")
        return hashlib.sha256(png).hexdigest()

    def test_rim_recovers_ruler_length_and_abstains_when_missing(self):
        self.reference["source_sha256"] = self.write_sample()
        scales = evaluate(self.sample, self.reference)["scale"]
        self.assertEqual(scales["coin_status"], "operator_review_required")
        self.assertAlmostEqual(scales["ruler_length_at_coin_scale_mm"], 50, delta=.3)
        new_hash = self.write_sample(show_coin=False)
        with self.assertRaisesRegex(ValueError, "元PNG"):
            evaluate(self.sample, self.reference)
        self.reference["source_sha256"] = new_hash
        scales = evaluate(self.sample, self.reference)["scale"]
        self.assertEqual(scales["coin_status"], "no_rim")
        self.assertIsNone(scales["ruler_length_at_coin_scale_mm"])

    def test_reports_geometry_error_and_keeps_a_held_or_missed_body_blank(self):
        self.write_sample()
        animals = [
            {"id": "measured", "polygon": self.polygon, "centerline_xy": [[180, 233], [310, 233]],
             "width_segments_xy": [[[210, 220], [210, 246]], [[245, 220], [245, 246]]]},
            {"id": "held", "polygon": [[250, 170], [350, 170], [350, 184], [250, 184]],
             "centerline_xy": [[250, 177], [350, 177]]},
            {"id": "missed", "polygon": [[180, 130], [280, 130], [280, 144], [180, 144]],
             "centerline_xy": [[180, 137], [280, 137]]},
        ]
        self.reference["animals"] = animals
        complete, partial, unverified = (
            np.asarray(obj["polygon"], np.int32).reshape(-1, 1, 2) for obj in animals
        )
        measured = Candidate(complete, None, 117., "ok", counted=True, width_px=26.)
        held = Candidate(partial, None, None, "partial", counted=True, visible_length_px=70.)
        rejected = Candidate(unverified, None, None, "unverified")
        models = self.folder / "models"
        models.mkdir()
        payload = b"mock detector"
        (models / "silkworm_dsri.pt").write_bytes(payload)
        (models / "kaiko_texture.pt").touch()
        with (patch("instance_detector.MODEL_SHA256", hashlib.sha256(payload).hexdigest()),
              patch("instance_detector.LocalInstanceSegmenter") as engine):
            engine.return_value.analyze.return_value = [measured, held, rejected], "cpu"
            engine.return_value.model_sha256 = hashlib.sha256(payload).hexdigest()
            engine.return_value.metadata = {"texture_veto_sha256": None}
            # Increase the rim candidate's diameter to isolate scale bias
            # from the candidate's underestimated body length.
            with patch("tools.compare_size_reference.find_coin_rim", return_value=CoinRim(100, 110, 75)):
                report = evaluate(self.sample, self.reference, models, "fine")
            with patch("tools.compare_size_reference.find_coin_rim", return_value=None):
                no_scale = evaluate(self.sample, {"animals": animals}, models)
        json.dumps(report)
        self.assertAlmostEqual(report["scale"]["ruler_error_mm"], 325 / 7.5 - 50)
        recognition = report["recognition"]
        self.assertEqual(recognition["search_mode"], "fine")
        self.assertEqual(recognition["matched_count"], 2)
        rows = recognition["animals"]
        self.assertEqual([row["status"] for row in rows],
                         ["full_length_measured", "full_length_held", "unmatched"])
        length = rows[0]["dimensions"]["full_length_px"]
        self.assertAlmostEqual(length["geometry_error_mm"], -2.)
        self.assertAlmostEqual(length["combined_error_mm"], 117 / 7.5 - 20)
        self.assertAlmostEqual(rows[0]["dimensions"]["body_width_px"]["geometry_error_mm"], 0.)
        for row in rows[1:]:
            self.assertIsNone(row["dimensions"]["full_length_px"]["yolo_at_coin_scale_mm"])
        pixels = no_scale["recognition"]["animals"][0]["dimensions"]["full_length_px"]
        self.assertEqual(pixels["geometry_error_px"], -13.)
        self.assertIsNone(pixels["geometry_error_mm"])


if __name__ == "__main__":
    unittest.main()
