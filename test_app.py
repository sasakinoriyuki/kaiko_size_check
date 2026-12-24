"""Headless integration tests for recording, source resets and video acquisition."""
import csv
import json
from pathlib import Path
from queue import Queue
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import cv2
import numpy as np

from ai_measurement import AIJob
from app import App, Capture, application_version
from coin_scale import CoinRim, find_coin_rim
from measurement import Candidate, Settings, demo_frame


class FakeValue:
    def __init__(self):
        self.value = ""

    def set(self, value):
        self.value = value

    def get(self):
        return self.value

    def delete(self, *_):
        pass

    def insert(self, *_):
        pass


def headless_app(directory):
    app = App.__new__(App)
    app.capture = None
    app.frame = demo_frame()
    app.source = "test.png"
    app.ppmm = 10
    app.calibration_points = [(700, 450), (800, 450)]
    app.calibration_coin = app.coin_reference = app.coin_preview = None
    app.roi = None
    app.position = None
    app.mode = "auto"
    app.points = []
    app.settings = Settings()
    app.paused = app.ended = False
    app.data = Path(directory)
    app.csv_path = app.data / "measurements.csv"
    app.obs_path = app.data / "obs_status.txt"
    app.io_error = ""
    app.items = FakeValue()
    app.status = FakeValue()
    app.result = FakeValue()
    app.render = lambda: None
    app.show_mask = FakeValue()
    app.ai_worker = None
    app.ai_mode = "off"
    app.ai_pending = False
    app.new_series()
    return app


def read_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def coin_frame(radius=60, denomination='1'):
    frame = np.full((300, 480, 3), 96, np.uint8)
    cv2.circle(frame, (125, 145), radius, (194, 194, 195), -1)
    cv2.putText(frame, denomination, (103, 169), cv2.FONT_HERSHEY_SIMPLEX, 2,
                (140, 140, 140), 4, cv2.LINE_AA)
    return frame


class ApplicationTests(unittest.TestCase):
    def test_coin_exposure_retry_requires_original_pattern_and_new_outline(self):
        from coin_scale import CoinReference, coin_pattern
        frame = coin_frame()
        rim = find_coin_rim(frame, (125, 145))
        reference = CoinReference(rim, coin_pattern(frame, rim))
        dim = cv2.convertScaleAbs(frame, alpha=.85)
        with patch('coin_scale.find_coin_rim', side_effect=[None, rim]) as search:
            self.assertTrue(reference.is_visible(dim))
        first, second = search.call_args_list
        np.testing.assert_array_equal(second.args[0], cv2.convertScaleAbs(first.args[0], alpha=1.2))
        self.assertEqual(first.args[1], second.args[1])
        with patch('coin_scale.find_coin_rim', return_value=None) as search:
            self.assertFalse(reference.is_visible(dim))
            self.assertEqual(search.call_count, 2)
        for invalid in [np.zeros_like(frame), coin_frame(denomination='5')]:
            with patch('coin_scale.find_coin_rim', return_value=None) as search:
                self.assertFalse(reference.is_visible(invalid))
                self.assertEqual(search.call_count, 1)
        moved = CoinRim(rim.x + 20, rim.y, rim.radius)
        resized = CoinRim(rim.x, rim.y, rim.radius * 1.15)
        for wrong in (moved, resized):
            with patch('coin_scale.find_coin_rim', side_effect=[None, wrong]):
                self.assertFalse(reference.is_visible(dim))

    def test_twenty_mm_reference_converts_known_spans_at_multiple_resolutions(self):
        from coin_scale import ONE_YEN_DIAMETER_MM
        from measurement import calibrate

        for radius in (36, 60, 85):
            frame = coin_frame(radius)
            rim = find_coin_rim(frame, (125, 145))
            self.assertIsNotNone(rim)
            pixels_per_mm = calibrate(rim.diameter_points, ONE_YEN_DIAMETER_MM)
            self.assertAlmostEqual(5 * radius / pixels_per_mm, 50., delta=1.)

    def test_coin_rim_confirmation_uses_source_pixels_and_records_reference(self):
        with tempfile.TemporaryDirectory() as directory:
            app = headless_app(directory)
            app.root = object()
            app.mode = "coin"
            app.display_scale = .5
            app.paused = True
            rim = CoinRim(300, 200, 65)
            with patch("app.find_coin_rim", return_value=rim) as find, \
                 patch("app.messagebox.askyesno", return_value=True):
                app.click(SimpleNamespace(x=150, y=100, num=1))
            find.assert_called_once_with(app.frame, (300, 200))
            self.assertEqual(app.ppmm, 6.5)
            self.assertEqual(app.calibration_points, [(235, 200), (365, 200)])
            self.assertIsNone(app.coin_preview)
            self.assertEqual(app.mode, "auto")
            saved = app.save_sample()
            with ZipFile(saved) as archive:
                metadata = json.loads(archive.read(saved.stem + ".json"))
            self.assertEqual(metadata["calibration_reference"]["diameter_mm"], 20)
            self.assertEqual(metadata["calibration_reference"]["diameter_px"], 130)
            app.set_calibration([(10, 10), (110, 10)], 10)
            self.assertEqual(app.ppmm, 10)
            self.assertIsNone(app.calibration_coin)

    def test_coin_rim_failure_or_cancel_preserves_current_reference(self):
        with tempfile.TemporaryDirectory() as directory:
            app = headless_app(directory)
            app.root = object()
            app.mode = "coin"
            original = app.calibration_points.copy()
            with patch("app.find_coin_rim", return_value=None), patch("app.messagebox.askyesno") as ask:
                app.confirm_coin_scale((300, 200))
                ask.assert_not_called()
            with patch("app.find_coin_rim", return_value=CoinRim(300, 200, 65)), \
                 patch("app.messagebox.askyesno", return_value=False):
                app.confirm_coin_scale((300, 200))
            self.assertEqual(app.calibration_points, original)
            self.assertEqual(app.ppmm, 10)
            self.assertIsNone(app.coin_preview)

    def test_coin_rim_prefers_outer_circle_and_rejects_a_steep_oval(self):
        blank = np.full((280, 460, 3), 90, np.uint8)
        centered = blank.copy()
        cv2.circle(centered, (225, 130), 48, (180, 180, 183), -1)
        cv2.circle(centered, (225, 130), 43, (208, 208, 210), 1)
        rim = find_coin_rim(centered, (229, 128))
        self.assertIsNotNone(rim)
        self.assertAlmostEqual(rim.x, 225, delta=3)
        self.assertAlmostEqual(rim.y, 130, delta=3)
        self.assertAlmostEqual(rim.radius, 48, delta=3)
        tilted = blank.copy()
        cv2.ellipse(tilted, (225, 130), (53, 29), 0, 0, 360, (180, 180, 183), -1)
        self.assertIsNone(find_coin_rim(tilted, (225, 130)))
        self.assertIsNone(find_coin_rim(blank, (225, 130)))
        centered[:, :220] = blank[:, :220]
        self.assertIsNone(find_coin_rim(centered, (225, 130)))

    def test_native_resolution_recovers_small_coin_and_holds_missing_rim(self):
        from coin_scale import CoinReference, coin_pattern

        # A small rim can shrink below the minimum size in the initial search.
        frame = np.full((1800, 2300, 3), 170, np.uint8)
        center = (1200, 880)
        cv2.circle(frame, center, 27, (220, 220, 220), -1, lineType=cv2.LINE_AA)
        cv2.circle(frame, (1210, 870), 9, (248, 248, 248), -1, lineType=cv2.LINE_AA)
        rim = find_coin_rim(frame, (1203, 879))
        self.assertIsNotNone(rim)
        self.assertAlmostEqual(rim.x, center[0], delta=1)
        self.assertAlmostEqual(rim.y, center[1], delta=1)
        self.assertAlmostEqual(rim.radius, 27, delta=1.5)
        reference = CoinReference(rim, coin_pattern(frame, rim))
        self.assertTrue(reference.is_visible(frame))
        frame[:, :1199] = 170
        self.assertIsNone(find_coin_rim(frame, center))
        self.assertFalse(reference.is_visible(frame))

    def test_radial_rim_follows_contact_but_rejects_occlusion_and_false_circles(self):
        from coin_scale import radial_rim

        gray = np.full((320, 320), 177, np.uint8)
        center = (160, 160)
        cv2.circle(gray, center, 56, 85, -1, cv2.LINE_AA)
        cv2.circle(gray, (233, 160), 18, 85, -1, cv2.LINE_AA)
        # Even a plausible proposal needs independent edge and contrast support.
        proposal = np.float32([[[160, 160, 56]]])
        with patch('coin_scale.cv2.HoughCircles', return_value=proposal):
            rim = radial_rim(gray, center)
            self.assertIsNotNone(rim)
            self.assertAlmostEqual(rim.radius, 56, delta=1.5)
            self.assertIsNone(radial_rim(gray, (200, 160)))
            gray[:140] = 177
            self.assertIsNone(radial_rim(gray, center))
            self.assertIsNone(radial_rim(np.full_like(gray, 177), center))

    def test_small_coin_reference_rejects_changed_inscription(self):
        from coin_scale import CoinReference, coin_pattern

        frame = coin_frame(42)
        rim = find_coin_rim(frame, (125, 145))
        self.assertIsNotNone(rim)
        reference = CoinReference(rim, coin_pattern(frame, rim))
        self.assertTrue(reference.is_visible(frame))
        self.assertFalse(reference.is_visible(coin_frame(42, '5')))

    def test_large_coin_keeps_outer_rim_inside_search_range(self):
        image = np.full((280, 340, 3), 90, np.uint8)
        center = (170, 140)
        cv2.circle(image, center, 123, (180, 180, 183), -1)
        cv2.circle(image, center, 86, (238, 238, 240), 3)
        rim = find_coin_rim(image, (174, 135))
        self.assertIsNotNone(rim)
        self.assertAlmostEqual(rim.radius, 123, delta=2)

    def test_live_coin_reference_falls_back_to_pixels_and_resumes(self):
        frame = coin_frame()
        rim = find_coin_rim(frame, (125, 145))
        self.assertIsNotNone(rim)
        with tempfile.TemporaryDirectory() as directory:
            app = headless_app(directory)
            app.frame = frame
            app.set_calibration(rim.diameter_points, 20, coin=rim)
            confirmed_series, scale = app.series, app.ppmm
            app.root = SimpleNamespace(after=lambda *_: None)
            app.capture = SimpleNamespace(frames=Queue(), camera=False, terminal=None)

            def tick(sample):
                app.last_analysis = 0
                app.capture.frames.put((sample, 1, time.monotonic()))
                app.tick()

            tick(coin_frame(denomination='5'))
            self.assertIsNone(app.ppmm)
            self.assertIsNone(app.calibration_coin)
            self.assertNotEqual(app.series, confirmed_series)
            self.assertIn('1円玉を確認できないためpx表示', app.result.get())
            saved = app.save_sample()
            with ZipFile(saved) as archive:
                info = json.loads(archive.read(saved.stem + '.json'))
            self.assertIsNone(info['pixels_per_mm'])
            self.assertNotIn('calibration_reference', info)

            tick(coin_frame(radius=75))
            self.assertIsNone(app.ppmm)
            tick((frame * .90).astype(np.uint8))
            self.assertEqual(app.ppmm, scale)
            self.assertEqual(app.calibration_coin, rim)
            self.assertEqual(app.calibration_points, rim.diameter_points)

            app.clear_scale()
            tick(frame)
            self.assertIsNone(app.ppmm)
            self.assertIsNone(app.coin_reference)

    def test_live_ai_converts_using_the_frame_analyzed_by_the_worker(self):
        frame = coin_frame()
        rim = find_coin_rim(frame, (125, 145))
        self.assertIsNotNone(rim)
        with tempfile.TemporaryDirectory() as directory:
            app = headless_app(directory)
            app.frame = frame
            app.set_calibration(rim.diameter_points, 20, coin=rim)
            app.capture = object()
            app.ai_mode = 'live'

            def publish_frame(sample):
                body = Candidate(np.array([[250, 120], [370, 120], [370, 150], [250, 150]]),
                                 None, 120., 'fixture', counted=True)
                job = AIJob(sample, 2, app.settings, None, (app.series, app.ai_generation), backend='instance')
                reply = {'job': job, 'error': None, 'candidates': [body], 'device': 'cpu', 'seconds': 1.}
                app.ai_worker = SimpleNamespace(receive=lambda: reply)
                app.poll_ai()
                return app.last_model_info['instances'][0]['full_length_cm']

            self.assertIsNone(publish_frame(np.full_like(frame, 96)))
            self.assertIsNone(app.ppmm)
            self.assertAlmostEqual(publish_frame(frame), 2., delta=.03)
            self.assertIsNotNone(app.ppmm)

    def test_release_version_is_local_and_ignores_invalid_metadata(self):
        with tempfile.TemporaryDirectory() as directory:
            path=Path(directory)/'update_manifest.json'
            self.assertEqual(application_version(directory),'')
            path.write_text(json.dumps({'version':'2026.11.11-v9'}))
            self.assertEqual(application_version(directory),'2026.11.11-v9')
            for value in ['unexpected\ntext',123,None]:
                path.write_text(json.dumps({'version':value}))
                self.assertEqual(application_version(directory),'')
            path.write_text('[]');self.assertEqual(application_version(directory),'')

    def test_validation_sample_preserves_original_crop_pixels_and_scale_metadata(self):
        with tempfile.TemporaryDirectory() as directory:
            app = headless_app(directory)
            app.roi = (50, 30, 650, 400)
            path = app.save_sample()
            self.assertIsNotNone(path)
            self.assertEqual(path.suffix, ".zip")
            with ZipFile(path) as archive:
                self.assertEqual(len(archive.namelist()), 2)
                saved = cv2.imdecode(np.frombuffer(archive.read(path.stem+".png"), dtype=np.uint8), cv2.IMREAD_COLOR)
                metadata = json.loads(archive.read(path.stem+".json"))
            np.testing.assert_array_equal(saved, app.frame[30:400, 50:650])
            self.assertEqual(list((app.data / "samples").iterdir()), [path])
            self.assertEqual(metadata["crop_xyxy"], [50, 30, 650, 400])
            self.assertEqual(metadata["source_resolution"], [960, 540])
            self.assertEqual(metadata["pixels_per_mm"], 10)
            self.assertEqual(metadata["settings"]["appearance"], "light")
            self.assertFalse(app.csv_path.exists())

    def test_failed_sample_export_leaves_no_incomplete_zip(self):
        with tempfile.TemporaryDirectory() as directory:
            app = headless_app(directory)
            with patch("app.os.replace", side_effect=OSError("test write failure")):
                self.assertIsNone(app.save_sample())
            self.assertEqual(list((app.data / "samples").iterdir()), [])
            self.assertIn("保存に失敗", app.status.value)

    def test_auto_csv_scale_and_obs_output(self):
        with tempfile.TemporaryDirectory() as directory:
            app = headless_app(directory)
            app.process()
            rows = read_rows(app.csv_path)
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["unit"], "mm")
            self.assertEqual(rows[0]["method"], "auto_candidate")
            self.assertEqual(rows[0]["count"], "2")
            obs = app.obs_path.read_text(encoding="utf-8-sig")
            self.assertIn("蚕の認識は未確認", obs)
            self.assertIn("体長の測定値なし", obs)
            self.assertNotIn("平均体長", obs)
            self.assertNotIn("匹", obs)
            self.assertIn("未確認候補", app.result.value)
            app.process()  # The same frame must not produce a second automatic row immediately.
            self.assertEqual(len(read_rows(app.csv_path)), 1)

    def test_source_change_invalidates_scale_roi_history_and_old_obs(self):
        with tempfile.TemporaryDirectory() as directory:
            app = headless_app(directory)
            app.process()
            old_series = app.series
            app.roi = (10, 10, 900, 500)
            app.reset_source("camera:1")
            self.assertIsNone(app.ppmm)
            self.assertIsNone(app.roi)
            self.assertIsNone(app.frame)
            self.assertEqual(app.calibration_points, [])
            self.assertEqual(app.history, [])
            self.assertNotEqual(old_series, app.series)
            self.assertIn("測定値なし", app.obs_path.read_text(encoding="utf-8-sig"))

    def test_paused_frame_is_not_recorded_as_new_automatic_measurement(self):
        with tempfile.TemporaryDirectory() as directory:
            app = headless_app(directory)
            app.paused = True
            app.process()
            self.assertFalse(app.csv_path.exists())
            self.assertIn("停止・静止値", app.obs_path.read_text(encoding="utf-8-sig"))

    def test_manual_polyline_is_recorded_separately(self):
        with tempfile.TemporaryDirectory() as directory:
            app = headless_app(directory)
            app.mode = "manual"
            app.points = [(0, 0), (30, 40), (60, 0)]
            app.finish_manual()
            rows = read_rows(app.csv_path)
            self.assertEqual(rows[0]["method"], "manual")
            self.assertEqual(float(rows[0]["mean"]), 10)
            self.assertEqual(app.history, [])

    def test_video_reader_delivers_frames_then_reports_eof(self):
        with tempfile.TemporaryDirectory() as directory:
            path = str(Path(directory) / "test.avi")
            frame = demo_frame()
            writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"MJPG"), 10, (960, 540))
            self.assertTrue(writer.isOpened())
            for _ in range(5):
                writer.write(frame)
            writer.release()
            reader = Capture(path)
            try:
                sample, position, acquired = reader.frames.get(timeout=3)
                self.assertEqual(sample.shape, frame.shape)
                self.assertIsNotNone(position)
                deadline = time.monotonic() + 3
                while reader.terminal is None and time.monotonic() < deadline:
                    time.sleep(.05)
                self.assertIn("終端", reader.terminal or "")
            finally:
                reader.close()
            self.assertFalse(reader.thread.is_alive())


if __name__ == "__main__":
    unittest.main()
