"""Instance updates must keep source coordinates, honest units and private data."""
import hashlib
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch
import cv2
import numpy as np
from ai_measurement import AIJob,AIWorker
from instance_detector import hold_crowded_lengths,ensure_instance_model,automatic_camera_roi,neutral_boost,LocalInstanceSegmenter,tile_positions,thin_recheck_seeds,review_clipped_tiles
from instance_geometry import measure_proposals
from measurement import Settings
from test_app import headless_app,FakeValue,read_rows

class ContrastGroupTests(unittest.TestCase):
    def scene(self, background, color, *, small=False):
        from instance_geometry import contour_candidate

        image = np.full((480, 640, 3), background, np.uint8)
        candidates = []
        for x in (105, 235, 365, 515):
            mask = np.zeros(image.shape[:2], np.uint8)
            axes = (7, 38) if small else (19, 88)
            cv2.ellipse(mask, (x, 180), axes, 13, 0, 360, 1, -1)
            image[mask > 0] = color
            if x != 515:
                c = contour_candidate(mask)
                c.counted = True
                candidates.append(c)
        return image, candidates, mask

    def run_check(self, view, group, target, missing=None, scores=(.9, .75, .8, .65)):
        detector = LocalInstanceSegmenter.__new__(LocalInstanceSegmenter)
        sizes = []

        def predict(image, size, confidence):
            index = len(sizes)
            sizes.append(size)
            self.assertEqual(confidence, .55)
            if index == missing:
                return []
            mask = cv2.rotate(target, cv2.ROTATE_90_CLOCKWISE) if index % 2 else target
            self.assertEqual(image.shape[:2], mask.shape)
            x, y, w, h = cv2.boundingRect(mask)
            p = dict(mask=mask[y:y+h, x:x+w], offset=(x, y), box=(x, y, x+w, y+h),
                     score=scores[index])
            return [p, p]  # Repeated detections in one view cannot add votes.

        detector.predict = predict
        matches, calls = detector.recheck_contrast_group(view, group)
        self.assertEqual(calls, len(sizes))
        return matches, sizes

    def test_yellow_grid_matches_all_four_views_and_counts_once(self):
        view, group, target = self.scene((55, 205, 215), (165, 165, 168))
        self.assertEqual(self.run_check(view, group, target), (1, [512, 768, 768, 640]))
        found = group[-1]
        self.assertTrue(found.counted)
        self.assertEqual(found.count_reason, 'contrast_group_recheck')
        self.assertAlmostEqual(found.confidence, .65)
        self.assertEqual(cv2.boundingRect(np.int32(found.contour)), cv2.boundingRect(target))
        self.assertIsNone(found.length_px)
        self.assertIsNone(found.width_px)
        self.assertIsNone(found.visible_length_px)
        self.assertEqual(self.run_check(view, group, target)[0], 0)
        self.assertEqual(len(group), 4)

    def test_pale_edge_requires_strong_evidence_and_remains_count_only(self):
        view, group, target = self.scene((55, 205, 215), (165, 165, 168))
        x, _, width, _ = cv2.boundingRect(target)
        view[target > 0] = (55, 205, 215)
        target = np.roll(target, target.shape[1] - x - width, axis=1)
        view[target > 0] = (165, 165, 168)
        self.assertEqual(self.run_check(view, group, target, scores=(.89,)*4)[0], 0)
        self.assertEqual(self.run_check(view, group, target, scores=(.95,)*4)[0], 1)
        self.assertTrue(group[-1].counted)
        self.assertIsNone(group[-1].length_px)
        self.assertIsNone(group[-1].width_px)

    def test_one_missing_view_or_no_strong_detection_is_insufficient(self):
        view, group, target = self.scene((55, 205, 215), (165, 165, 168))
        for i in range(4):
            self.assertEqual(self.run_check(view, group, target, missing=i)[0], 0)
        self.assertEqual(self.run_check(view, group, target, scores=(.8,)*4)[0], 0)
        self.assertEqual(self.run_check(view, group[:1], target), (0, []))

    def test_replaces_only_an_unmeasured_low_confidence_region(self):
        from instance_geometry import contour_candidate

        for reason, expected in [('possible_coin_rim', 0), ('possible_feed_fragment', 0),
                                 ('tile_edge_review', 0), ('low_confidence', 1)]:
            view, group, target = self.scene((55, 205, 215), (165, 165, 168))
            review = contour_candidate(target, reason=reason)
            review.counted = False
            group.append(review)
            self.assertEqual(self.run_check(view, group, target)[0], expected)
            self.assertEqual(len(group), 4)
            self.assertEqual(group[-1].counted, bool(expected))

    def test_dark_larva_on_neutral_surface_or_leaf_needs_local_contrast(self):
        for background in [(205, 205, 205), (90, 165, 80)]:
            view, group, target = self.scene(background, (40, 40, 40), small=True)
            self.assertEqual(self.run_check(view, group, target)[0], 1)
            view, group, target = self.scene(background, (40, 40, 40), small=True)
            view[target > 0] = background
            self.assertEqual(self.run_check(view, group, target)[0], 0)


    def paired_scene(self):
        from instance_geometry import contour_candidate
        view, group, target = self.scene((55, 205, 215), (165, 165, 168))
        for x in (120, 320):
            mask = np.zeros_like(target)
            cv2.ellipse(mask, (x, 390), (17, 60), 10, 0, 360, 1, -1)
            view[mask > 0] = (165, 165, 168)
            c = contour_candidate(mask)
            c.counted = True
            group.append(c)
        return view, group, target

    def paired_check(self, view, group, target, indices, score=.90):
        detector = LocalInstanceSegmenter.__new__(LocalInstanceSegmenter)
        calls = []
        def predict(image, size, confidence):
            i = len(calls)
            calls.append(size)
            mask = target if i in indices else np.roll(target, -410, axis=1)
            if i in (1, 3, 4, 6):
                mask = cv2.rotate(mask, cv2.ROTATE_90_CLOCKWISE)
            self.assertEqual(image.shape[:2], mask.shape)
            x, y, w, h = cv2.boundingRect(mask)
            p = dict(mask=mask[y:y+h, x:x+w], offset=(x, y), box=(x, y, x+w, y+h),
                     score=score)
            return [p, p]

        detector.predict = predict
        matches, total = detector.recheck_contrast_group(view, group)
        self.assertEqual(calls, [512, 768, 768, 640] * 2)
        self.assertEqual(total, 8)
        return matches

    def test_complementary_angles_add_one_count_only_and_keep_existing_masks(self):
        view, group, target = self.paired_scene()
        prior = [c.contour.copy() for c in group]
        self.assertEqual(self.paired_check(view, group, target, {0, 1, 2, 4, 6}), 1)
        self.assertEqual(len(group), 6)
        self.assertTrue(group[-1].counted)
        self.assertEqual(cv2.boundingRect(np.int32(group[-1].contour)), cv2.boundingRect(target))
        self.assertIsNone(group[-1].length_px)
        self.assertIsNone(group[-1].width_px)
        self.assertIsNone(group[-1].visible_length_px)
        self.assertEqual(self.paired_check(view, group, target, set(range(8))), 0)
        for first, last in zip(prior, group):
            np.testing.assert_array_equal(first, last.contour)

    def test_complementary_views_require_distinct_votes_both_angles_and_a_strong_peak(self):
        for indices, score in [({0, 1, 2, 4}, .95), ({0, 2, 4, 5, 7}, .95),
                               ({0, 1, 2, 4, 6}, .82)]:
            view, group, target = self.paired_scene()
            self.assertEqual(self.paired_check(view, group, target, indices, score), 0)
            self.assertEqual(len(group), 5)

    def test_complementary_edge_needs_an_unmeasured_review_and_respects_vetoes(self):
        from instance_geometry import contour_candidate
        for reason, expected in [(None, 0), ('low_confidence', 1), ('possible_coin_rim', 0),
                                 ('possible_feed_fragment', 0), ('tile_edge_review', 0)]:
            view, group, target = self.paired_scene()
            x, _, width, _ = cv2.boundingRect(target)
            view[target > 0] = (55, 205, 215)
            target = np.roll(target, target.shape[1] - x - width, axis=1)
            view[target > 0] = (165, 165, 168)
            if reason:
                review = contour_candidate(target, reason=reason)
                review.counted = False
                group.append(review)
            self.assertEqual(self.paired_check(view, group, target, {0, 1, 2, 4, 6}), expected)
            self.assertEqual(len(group), 5 + int(bool(reason)))
            self.assertEqual(sum(c.counted for c in group), 5 + expected)

class CrowdedLengthTests(unittest.TestCase):
    @staticmethod
    def group():
        from measurement import Candidate

        def body(x, y, w, h):
            contour = np.int32([[[x, y]], [[x+w, y]], [[x+w, y+h]], [[x, y+h]]])
            c = Candidate(contour, None, None, 'branch')
            c.counted = True
            c.count_reason = 'detector_consensus'
            return c

        target = body(20, 80, 120, 20)
        target.path = np.float32([[20, 90], [140, 90]])
        target.length_px, target.width_px, target.reason = 120., 20., 'ok'
        return target, body(65, 98, 35, 50), body(144, 60, 20, 60)

    def test_crowded_tip_holds_dimensions_and_keeps_detection(self):
        group = self.group()
        target = group[0]
        outline = target.contour.copy()
        self.assertEqual(hold_crowded_lengths(group), 1)
        self.assertTrue(target.counted)
        self.assertEqual(target.count_reason, 'detector_consensus')
        self.assertEqual(target.reason, 'overlap_at_end')
        np.testing.assert_array_equal(target.contour, outline)
        self.assertIsNone(target.path)
        self.assertIsNone(target.length_px)
        self.assertIsNone(target.width_px)
        self.assertEqual(hold_crowded_lengths(group), 0)

    def test_crowded_tip_needs_two_distinct_counted_neighbours(self):
        target, side, tip = self.group()
        tip.counted = False
        self.assertEqual(hold_crowded_lengths([target, side, tip]), 0)
        tip.counted = True
        side.contour += [0, 40]
        tip.contour -= [7, 0]  # This one neighbour both overlaps and touches a tip.
        self.assertEqual(hold_crowded_lengths([target, side, tip]), 0)
        self.assertEqual(target.length_px, 120.)

    def test_crowded_tip_uses_body_width(self):
        target, side, tip = self.group()
        target.width_px = 10.
        self.assertEqual(hold_crowded_lengths([target, side, tip]), 0)
        self.assertEqual(target.width_px, 10.)
        self.assertEqual(target.length_px, 120.)


class InstanceTests(unittest.TestCase):
    def test_asset_checks_hash_before_loading_and_reuses_verified_cache(self):
        raw=b'example pinned test asset'
        with tempfile.TemporaryDirectory() as folder,patch('instance_detector.MODEL_BYTES',len(raw)),patch('instance_detector.MODEL_SHA256',hashlib.sha256(raw).hexdigest()):
            path=Path(folder)/'models/test.pt';calls=[]
            def fetch(*args,**kwargs):calls.append(args);return raw
            ensure_instance_model(path,fetch);ensure_instance_model(path,lambda *a,**k:self.fail('cache downloaded twice'))
            self.assertEqual(path.read_bytes(),raw);self.assertEqual(len(calls),1)
            path.write_bytes(b'corrupt')
            with self.assertRaises(ValueError):ensure_instance_model(path,lambda *a,**k:b'incorrect')
            self.assertEqual(path.read_bytes(),b'corrupt')

    def test_asset_rejects_linked_output_folder(self):
        with tempfile.TemporaryDirectory() as folder:
            root=Path(folder);(root/'real').mkdir();(root/'link').symlink_to(root/'real',target_is_directory=True)
            with self.assertRaises(ValueError):ensure_instance_model(root/'link/test.pt',lambda *a,**k:self.fail('network used'))

    def test_obs_sidebar_is_detected_without_cropping_a_plain_camera(self):
        image=np.full((500,1000,3),160,np.uint8)
        self.assertEqual(automatic_camera_roi(image),(0,0,1000,500))
        image[:,770:]=20
        roi=automatic_camera_roi(image)
        self.assertLess(abs(roi[2]-770),18)
        image[:]=20
        self.assertEqual(automatic_camera_roi(image),(0,0,1000,500))

    def test_boost_preserves_image_coordinates_and_input(self):
        image=np.zeros((31,47,3),np.uint8);image[10:20,20:30]=60;copy=image.copy()
        boosted=neutral_boost(image)
        self.assertEqual(boosted.shape,image.shape);np.testing.assert_array_equal(image,copy)
        self.assertGreater(int(boosted[15,25,0]),60)
        self.assertEqual(tile_positions(1200,512)[-1],688)

    def test_analyzer_keeps_roi_offset_in_original_pixels(self):
        engine=LocalInstanceSegmenter.__new__(LocalInstanceSegmenter)
        engine.device='test';engine.last_info={}
        mask=np.zeros((35,210),np.uint8);cv2.line(mask,(16,17),(193,17),1,18)
        # Eight repeated proposals prevent an unnecessary small-body search;
        # deduplication must still return a single original-coordinate body.
        engine.predict=lambda *a,**k:[{'mask':mask,'offset':(40,50),'box':(40,50,250,85),'score':.95} for _ in range(8)]
        cs,_=engine.analyze(np.full((400,700,3),180,np.uint8),Settings(),(100,80,600,380))
        self.assertEqual(len(cs),1);self.assertIsNotNone(cs[0].length_px)
        self.assertAlmostEqual(cs[0].path[:,1].mean(),147,delta=1)
        self.assertGreater(cs[0].path[:,0].min(),140)
        self.assertEqual(engine.last_info['measurable_count'],1)

    def test_low_confidence_does_not_become_a_measurement(self):
        mask=np.zeros((30,200),np.uint8);cv2.line(mask,(10,15),(185,15),1,16)
        cs=measure_proposals([{'mask':mask,'offset':(30,30),'score':.55}],(300,500))
        self.assertIsNone(cs[0].length_px);self.assertEqual(cs[0].reason,'low_confidence')

    def test_black_frame_clears_all_previous_instance_metadata(self):
        engine=LocalInstanceSegmenter.__new__(LocalInstanceSegmenter)
        engine.device='test';engine.last_info={'estimated_count':8,'measurable_count':6,
                                            'visible_segment_count':2,'thin_recheck_matches':1}
        engine.predict=lambda *a,**k:self.fail('black frame used the detector')
        cs,_=engine.analyze(np.zeros((240,320,3),np.uint8),Settings())
        self.assertEqual(cs,[])
        for key in ['estimated_count','measured_count','unmeasured_count','uncertain_regions',
                    'detected_count','measurable_count','visible_segment_count','thin_recheck_matches']:
            self.assertEqual(engine.last_info[key],0,key)
        self.assertEqual(engine.last_info['effective_roi'],[0,0,320,240])

    def test_dark_recheck_uses_rotated_evidence_and_source_coordinates(self):
        engine = LocalInstanceSegmenter.__new__(LocalInstanceSegmenter)
        engine.device = 'test'
        engine.texture_model = object()
        frame = np.full((440, 580, 3), 175, np.uint8)
        roi = (50, 20, 550, 420)
        mask = np.zeros((18, 80), np.uint8)
        cv2.line(mask, (8, 9), (71, 9), 1, 10)
        frame[130:148, 170:250][mask > 0] = 75
        original = {'mask': mask, 'score': .86, 'offset': (120, 110),
                    'box': (120, 110, 200, 128)}
        rotated = {'mask': np.rot90(mask, 3), 'score': .72, 'offset': (272, 120),
                   'box': (272, 120, 290, 200)}
        probability = np.ones((400, 500), np.float32)

        def predict(image, size=960, confidence=.35):
            if confidence != .6:
                return []
            if image.shape[:2] == (500, 400):
                self.assertEqual(image[150, 280, 0], 180)
                return [rotated]
            self.assertEqual(image[120, 150, 0], 180)
            return [original, original]

        engine.predict = predict
        with patch('silkworm_scratch.predict', return_value=probability):
            candidates, _ = engine.analyze(frame, Settings(), roi)
        self.assertEqual(engine.last_info['dark_recheck_views'], 2)
        self.assertEqual(engine.last_info['dark_recheck_matches'], 1)
        self.assertEqual(engine.last_info['local_contrast_views'], 0)
        self.assertEqual(engine.last_info['estimated_count'], 1)
        body, = candidates
        self.assertEqual(body.count_reason, 'dark_body_recheck')
        self.assertIsNone(body.length_px)
        self.assertIsNone(body.width_px)
        self.assertEqual(cv2.boundingRect(body.contour.astype(np.int32))[:2], (173, 134))

        view = frame[20:420, 50:550]
        self.assertEqual(engine.recheck_dark_bodies(view, probability, [original])[0], [])
        self.assertEqual(engine.recheck_dark_bodies(view, probability * 0, []), ([], 1))
        engine.predict = lambda *args: [original]
        self.assertEqual(engine.recheck_dark_bodies(view, probability, []), ([], 2))
        self.assertEqual(engine.recheck_dark_bodies(255 - view, probability, []), ([], 0))

    def test_local_contrast_fallback_only_counts_confirmed_bodies_without_sizes(self):
        engine = LocalInstanceSegmenter.__new__(LocalInstanceSegmenter)
        engine.device = 'test'
        engine.texture_model = object()
        frame = np.full((440, 580, 3), 160, np.uint8)
        roi = (50, 20, 550, 420)
        mask = np.zeros((16, 80), np.uint8)
        cv2.line(mask, (8, 8), (71, 8), 1, 8)
        frame[130:146, 170:250][mask > 0] = 45
        original = {'mask': mask, 'score': .90, 'offset': (120, 110),
                    'box': (120, 110, 200, 126)}
        rotated = {'mask': np.rot90(mask, 3), 'score': .87, 'offset': (274, 120),
                   'box': (274, 120, 290, 200)}
        probability = np.ones((400, 500), np.float32)

        def predict(image, size=960, confidence=.35):
            if confidence != .8:
                return []
            if image.shape[:2] == (500, 400):
                self.assertEqual(image[150, 281, 0], 255)
                return [rotated]
            self.assertEqual(image[118, 150, 0], 255)
            return [original, original]

        engine.predict = predict
        with patch('silkworm_scratch.predict', return_value=probability):
            candidates, _ = engine.analyze(frame, Settings(), roi)
        self.assertEqual(engine.last_info['local_contrast_views'], 2)
        self.assertEqual(engine.last_info['local_contrast_matches'], 1)
        self.assertEqual(engine.last_info['estimated_count'], 1)
        body, = candidates
        self.assertEqual(body.count_reason, 'local_contrast_recheck')
        self.assertEqual(cv2.boundingRect(body.contour.astype(np.int32))[:2], (174, 134))
        self.assertIsNone(body.length_px)
        self.assertIsNone(body.visible_length_px)
        self.assertIsNone(body.width_px)
        view = frame[20:420, 50:550]
        self.assertEqual(engine.recheck_local_contrast(view, probability, [original]), ([], 2))
        self.assertEqual(engine.recheck_local_contrast(view, probability * 0, []), ([], 1))
        engine.predict = lambda *args: [original]
        self.assertEqual(engine.recheck_local_contrast(view, probability, []), ([], 2))
        view[110:126, 120:200][mask > 0] = (20, 50, 80)
        self.assertEqual(engine.recheck_local_contrast(view, probability, []), ([], 1))
        engine.analyze(frame * 0, Settings())
        self.assertEqual(engine.last_info['local_contrast_matches'], 0)
        self.assertEqual(engine.last_info['local_contrast_views'], 0)

    def test_leaf_recheck_needs_two_distinct_dark_bodies_on_local_green_background(self):
        engine = LocalInstanceSegmenter.__new__(LocalInstanceSegmenter)
        view = np.full((480, 640, 3), (60, 120, 85), np.uint8)
        probability = np.zeros(view.shape[:2], np.float32)
        mask = np.zeros((14, 72), np.uint8)
        cv2.line(mask, (7, 7), (64, 7), 1, 8)
        proposals, confirmations = [], []
        for x in (120, 240):
            view[150:164, x:x+72][mask > 0] = (40, 48, 39)
            proposals.append({'mask': mask, 'score': .88, 'offset': (x, 150)})
            confirmations.append({'mask': np.rot90(mask, 3), 'score': .85,
                                  'box': (316, x, 330, x+72)})
        engine.predict = lambda image, *_: proposals if image.shape == view.shape else confirmations
        added, calls = engine.recheck_local_contrast(view, probability, [])
        self.assertEqual((len(added), calls), (2, 2))
        self.assertTrue(all(c.counted and c.length_px is None for c in added))
        self.assertEqual(engine.recheck_local_contrast(view, probability, [proposals[0]]), ([], 2))
        confirmations.pop()
        self.assertEqual(engine.recheck_local_contrast(view, probability, []), ([], 2))
        # Two identical masks do not constitute a group.
        proposals[1] = proposals[0]
        self.assertEqual(engine.recheck_local_contrast(view, probability, []), ([], 2))
        view[130:184, 100:210] = (85, 85, 85)
        view[150:164, 120:192][mask > 0] = 40
        self.assertEqual(engine.recheck_local_contrast(view, probability, []), ([], 1))

    def test_strong_edge_veto_requires_rotation_and_never_measures(self):
        engine = LocalInstanceSegmenter.__new__(LocalInstanceSegmenter)
        engine.device = 'test'
        engine.texture_model = object()
        frame = np.full((360, 500, 3), (55, 90, 115), np.uint8)
        frame[150:190, 340:480] = 180
        roi = (20, 20, 480, 340)
        prob = np.zeros((320, 460), np.float32)
        prob[130:146, 320:] = .9
        mask = np.ones((40, 140), np.uint8)
        seed = dict(box=(320,130,460,170), offset=(320,130), score=.94, mask=mask, source='whole')
        rotated = dict(box=(150,320,190,460), score=.93, mask=np.rot90(mask, 3))
        confirmations = [rotated]

        def predict(image, size=960, confidence=.35):
            if confidence == .9:
                self.assertEqual(image.shape[:2], (460, 320))
                return confirmations
            return [seed.copy()] if confidence == .35 else []

        engine.predict = predict
        with patch('silkworm_scratch.predict', return_value=prob):
            cs, _ = engine.analyze(frame, Settings(), roi)
            body, = cs
            self.assertTrue(body.counted)
            self.assertEqual(body.reason, 'edge_texture_recheck')
            self.assertEqual(cv2.boundingRect(body.contour.astype(np.int32)), (340,150,140,40))
            self.assertIsNone(body.length_px)
            self.assertIsNone(body.width_px)
            self.assertEqual(engine.last_info['edge_texture_matches'], 1)
            confirmations.clear()
            self.assertEqual(engine.analyze(frame, Settings(), roi)[0], [])
            self.assertEqual(engine.last_info['edge_texture_matches'], 0)
            confirmations.append(rotated)
            prob.fill(0)
            self.assertEqual(engine.analyze(frame, Settings(), roi)[0], [])
            self.assertEqual(engine.last_info['edge_texture_views'], 0)

    def test_competing_contours_swap_only_with_two_confirmations(self):
        from measurement import Candidate
        engine = LocalInstanceSegmenter.__new__(LocalInstanceSegmenter)
        view = np.full((300, 400, 3), 150, np.uint8)
        prior = Candidate(np.int32([[60,70],[119,70],[119,129],[60,129]]),
                          None, None, 'fragmented', counted=True, confidence=.75)
        body = Candidate(np.int32([[100,90],[219,90],[219,119],[100,119]]),
                         None, None, 'low_confidence', counted=False, confidence=.55)
        args = (view, [prior, body])
        first = [dict(box=(180,100,210,220), mask=np.ones((120,30), np.uint8), score=.53)]
        second = [dict(box=(180,180,300,210), mask=np.ones((30,120), np.uint8), score=.68)]
        engine.predict = lambda image, *_: first if image.shape[0] == 400 else second
        prior.length_px = 30
        self.assertEqual(engine.recheck_competing_contours(*args), (0, 0))
        prior.length_px = None
        first.append(dict(box=(170,60,230,120), mask=np.ones((60,60), np.uint8), score=.72))
        self.assertEqual(engine.recheck_competing_contours(*args), (0, 1))
        first.pop()
        second[0]['score'] = .55
        self.assertEqual(engine.recheck_competing_contours(*args), (0, 2))
        self.assertTrue(prior.counted)
        self.assertFalse(body.counted)
        second[0]['score'] = .68
        self.assertEqual(engine.recheck_competing_contours(*args), (1, 2))
        self.assertFalse(prior.counted)
        self.assertTrue(body.counted)
        self.assertIsNone(body.length_px)
        self.assertEqual(body.count_reason, 'rotated_contour_recheck')

    def test_rotated_recovery_shares_views_and_preserves_uncertain_regions(self):
        from measurement import Candidate
        engine = LocalInstanceSegmenter.__new__(LocalInstanceSegmenter)
        frame = np.full((300, 500, 3), 145, np.uint8)
        probability = np.ones((300, 500), np.float32)
        existing = Candidate(np.int32([[15,60],[45,60],[45,80],[15,80]]),
                             None, None, 'fragmented', counted=True)
        mask = np.zeros((24, 140), np.uint8)
        cv2.line(mask, (10,12), (129,12), 1, 16)
        quarter = dict(box=(176,150,200,290), mask=np.rot90(mask, -1), score=.91)
        half = dict(box=(210,176,350,200), mask=np.rot90(mask, 2), score=.86)
        cache = {}
        calls = []

        def predict(image, *_):
            calls.append(image.shape)
            return [quarter, quarter] if image.shape[0] == 500 else [half]

        engine.predict = predict
        self.assertFalse(engine.recover_rotated_bodies(frame, [], probability, cache))
        self.assertEqual(calls, [])
        engine.rotated_proposals(frame, 1, cache)
        bodies = engine.recover_rotated_bodies(frame, [existing], probability, cache)
        body, = bodies
        self.assertEqual(len(calls), 2)
        self.assertEqual(cv2.boundingRect(body.contour.astype(np.int32))[:2], (152,104))
        self.assertTrue(body.counted)
        self.assertIsNone(body.length_px)
        self.assertIsNone(body.width_px)
        self.assertEqual(body.count_reason, 'rotated_body_recheck')
        body.counted = False
        self.assertFalse(engine.recover_rotated_bodies(frame, [existing, body], probability, cache))
        self.assertFalse(engine.recover_rotated_bodies(frame, [existing], probability * 0, cache))
        self.assertFalse(body.counted)
        body.reason = 'low_confidence'
        self.assertFalse(engine.recover_rotated_bodies(frame, [existing, body], probability, cache))
        self.assertTrue(body.counted)
        self.assertEqual(body.reason, 'rotated_body_recheck')
        cache[2][0]['offset'] = (180, 100)
        self.assertFalse(engine.recover_rotated_bodies(frame, [existing], probability, cache))
        self.assertEqual(len(calls), 2)

    def test_capture_scale_only_for_pale_group_on_feed_in_automatic_obs_roi(self):
        from instance_detector import use_capture_scale
        engine = LocalInstanceSegmenter.__new__(LocalInstanceSegmenter)
        engine.device = 'test'
        engine.texture_model = object()
        frame = np.zeros((900, 1800, 3), np.uint8)
        frame[:, :1300] = (55, 85, 125)
        proposals = []
        for x in [120, 530]:
            frame[200:430, x:x+35] = 175
            proposals.append(dict(mask=np.ones((230, 35), np.uint8), offset=(x, 200),
                                  score=.82, source='whole', box=(x, 200, x+35, 430)))
        self.assertTrue(use_capture_scale(frame[:, :1300], proposals))
        self.assertFalse(use_capture_scale(frame[:, :1300], proposals[:1]))
        dark = frame.copy()
        dark[200:430] = 65
        self.assertFalse(use_capture_scale(dark[:, :1300], proposals))
        grid = frame.copy()
        grid[:350] = (45, 220, 225)
        self.assertFalse(use_capture_scale(grid[:, :1300], proposals))

        def predict(image, *args):
            return proposals if not args else []

        engine.predict = predict
        with patch('silkworm_scratch.predict', return_value=np.ones(frame.shape[:2])):
            for roi, mode, side in [(None, 'standard', 360),
                                    ((0, 0, 1300, 900), 'standard', 512),
                                    (None, 'fine', 384)]:
                engine.analyze(frame, Settings(ai_search=mode), roi)
                self.assertEqual(engine.last_info['tile_side_px'], side)
                self.assertEqual(engine.last_info['automatic_capture_scale'], side == 360)
            compact = frame[:, :1280].copy()
            compact[:, 920:] = 0
            for manual in (False, True):
                engine.analyze(compact, Settings(), adaptive_tiles=manual)
                self.assertEqual(engine.last_info['tile_side_px'], 256)
                self.assertEqual(engine.last_info['automatic_capture_scale'], not manual)
            engine.analyze(frame[:, :1300], Settings())
            self.assertFalse(engine.last_info['automatic_capture_scale'])

    def test_explicit_scaled_tiles_use_capture_width(self):
        engine = LocalInstanceSegmenter.__new__(LocalInstanceSegmenter)
        engine.device = 'test'
        engine.texture_model = object()
        sizes = []
        def predict(image, *args):
            if args and args[0] == 640:
                sizes.append(image.shape[1])
            return []
        engine.predict = predict
        roi = (0, 0, 720, 540)
        with patch('silkworm_scratch.predict', return_value=np.zeros((540, 720))):
            for width, mode, options, expected in [
                    (2175, 'standard', {}, 512),
                    (2175, 'standard', dict(adaptive_tiles=True), 435),
                    (1000, 'standard', dict(adaptive_tiles=True), 320),
                    (3200, 'standard', dict(adaptive_tiles=True), 512),
                    (2175, 'fine', dict(adaptive_tiles=True), 384)]:
                sizes.clear()
                frame = np.full((540, width, 3), 150, np.uint8)
                engine.analyze(frame, Settings(ai_search=mode), roi, **options)
                self.assertEqual(set(sizes), {expected})
                self.assertEqual(engine.last_info['tile_side_px'], expected)

    def test_reflection_and_resolution_must_agree_to_replace_partial(self):
        from measurement import Candidate
        engine = LocalInstanceSegmenter.__new__(LocalInstanceSegmenter)
        view = np.full((300, 400, 3), 150, np.uint8)
        fragment = Candidate(np.int32([[60,70],[119,70],[119,129],[60,129]]),
                             None, None, 'fragmented', counted=True, confidence=.75,
                             visible_length_px=44., visible_width_px=8., visible_note='partial')
        body = Candidate(np.int32([[100,90],[219,90],[219,119],[100,119]]),
                         None, None, 'low_confidence', counted=False, confidence=.55)
        mask = np.ones((30, 120), np.uint8)
        mirror = [dict(box=(180,90,300,120), mask=mask, score=.94)]
        second = []
        engine.predict = lambda image, size, threshold: mirror if size == 960 else second
        args = (view, [fragment, body])
        self.assertEqual(engine.recheck_competing_contours(*args), (0, 2))
        self.assertEqual(fragment.visible_length_px, 44.)
        second.append(dict(offset=(100,90), mask=mask, score=.75))
        self.assertEqual(engine.recheck_competing_contours(*args), (1, 2))
        self.assertEqual(body.count_reason, 'reflected_contour_recheck')
        self.assertEqual(sum(c.counted for c in args[1]), 1)
        self.assertIsNone(fragment.visible_length_px)
        self.assertIsNone(fragment.visible_width_px)
        self.assertIsNone(body.length_px)

    def test_food_review_protects_confident_and_slender_partials(self):
        from instance_detector import hold_feed_fragments
        from measurement import Candidate
        view = np.full((400, 480, 3), (65, 90, 110), np.uint8)
        def box(w, h, confidence):
            contour = np.int32([[10,10],[10+w,10],[10+w,10+h],[10,10+h]])
            return Candidate(contour, None, None, 'fragmented', counted=True,
                             confidence=confidence, visible_length_px=34., visible_width_px=10.)
        peers = [box(200, 45, .85), box(210, 45, .87)]
        for body in [box(32, 18, .9), box(40, 8, .7)]:
            self.assertEqual(hold_feed_fragments(view, peers+[body]), 0)
        crumb = box(32, 18, .7)
        self.assertEqual(hold_feed_fragments(view, peers+[crumb]), 1)
        self.assertIsNone(crumb.visible_length_px)
        self.assertIsNone(crumb.visible_width_px)
        self.assertFalse(crumb.counted)

    def test_crowded_outline_must_be_isolated_and_confirmed_in_both_turns(self):
        from instance_geometry import contour_candidate

        engine = LocalInstanceSegmenter.__new__(LocalInstanceSegmenter)
        view = np.full((240, 480, 3), 170, np.uint8)
        mask = np.ones((32, 122), np.uint8)
        body = contour_candidate(mask, (120, 88))
        seed = dict(mask=mask, offset=(120, 88), score=.79)
        cache = {1: [seed], 2: []}
        self.assertFalse(engine.confirm_crowded_outlines(view, [body], cache))
        self.assertFalse(body.counted)
        cache[2] = [dict(seed, score=.61)]
        neighbor = contour_candidate(mask, (130, 90))
        neighbor.counted = True
        self.assertFalse(engine.confirm_crowded_outlines(view, [body, neighbor], cache))
        body.reason = 'possible_coin_rim'
        self.assertFalse(engine.confirm_crowded_outlines(view, [body], cache))
        body.reason = 'low_confidence'
        self.assertEqual(engine.confirm_crowded_outlines(view, [body], cache), 1)
        self.assertTrue(body.counted)
        self.assertEqual(body.count_reason, 'rotated_body_recheck')
        self.assertIsNone(body.length_px)
        self.assertIsNone(body.width_px)
        self.assertFalse(engine.confirm_crowded_outlines(view, [body], cache))

    def test_dense_group_needs_consensus_no_measurement_and_no_duplicates(self):
        from instance_geometry import contour_candidate
        from measurement import Candidate

        engine = LocalInstanceSegmenter.__new__(LocalInstanceSegmenter)
        view = np.full((320, 640, 3), 170, np.uint8)
        mask = np.ones((16, 90), np.uint8)
        group = [Candidate(np.int32([[40,y],[130,y],[130,y+16],[40,y+16]]), None, None,
                           'overlap', counted=True) for y in range(20, 221, 50)]
        seed = dict(offset=(260, 130), mask=mask, score=.85)
        check = dict(box=(174,260,190,350), mask=np.rot90(mask, 3), score=.8)
        checks = []
        engine.predict = lambda image, *_: [seed] if image.shape == view.shape else checks
        self.assertEqual(engine.recheck_dense_groups(view, group[:4]), (0, 0))
        self.assertEqual(engine.recheck_dense_groups(view, group), (0, 4))
        checks.append(check)
        hold = contour_candidate(mask, seed['offset'], reason='possible_coin_rim')
        group.append(hold)
        self.assertEqual(engine.recheck_dense_groups(view, group), (0, 4))
        hold.reason = 'low_confidence'
        self.assertEqual(engine.recheck_dense_groups(view, group), (1, 4))
        self.assertEqual(len(group), 6)
        self.assertTrue(group[-1].counted)
        self.assertEqual(group[-1].reason, 'dense_group_recheck')
        self.assertIsNone(group[-1].length_px)
        self.assertIsNone(group[-1].width_px)
        self.assertEqual(engine.recheck_dense_groups(view, group), (0, 4))
        del group[-1]
        view[130:146,260:350] = (10, 100, 150)
        self.assertEqual(engine.recheck_dense_groups(view, group), (0, 4))
        view[:] = 170
        self.assertEqual(engine.recheck_dense_groups(view, group), (1, 4))

    def test_dark_supplement_requires_an_existing_group_and_contrast(self):
        from instance_geometry import contour_candidate

        engine = LocalInstanceSegmenter.__new__(LocalInstanceSegmenter)
        mask = np.zeros((18, 80), np.uint8)
        cv2.line(mask, (9,9), (70,9), 1, 12)
        view = np.full((420, 640, 3), 180, np.uint8)
        group = []
        for x in (60,200,360):
            view[140:158,x:x+80][mask>0] = 65
            c = contour_candidate(mask, (x,140))
            c.counted = True
            group.append(c)
        probability = np.full(view.shape[:2], .9, np.float32)
        seed = dict(offset=(360,140), mask=mask, score=.68)
        check = dict(box=(262,360,280,440), mask=np.rot90(mask, 3), score=.69)
        engine.predict = lambda image, *_: [seed] if image.shape == view.shape else [check]
        self.assertEqual(engine.supplement_dark_group(view, probability, group[:1]), ([], 0))
        self.assertEqual(engine.supplement_dark_group(view, probability, group[:2]), ([], 2))
        check['score'] = .8
        self.assertEqual(engine.supplement_dark_group(view, probability, group), ([], 2))
        self.assertEqual(engine.supplement_dark_group(view, probability * 0, group[:2]), ([], 1))
        added, calls = engine.supplement_dark_group(view, probability, group[:2])
        self.assertEqual((len(added), calls), (1, 2))
        self.assertTrue(added[0].counted)
        self.assertIsNone(added[0].length_px)
        view[100:196,300:500] = 75
        self.assertEqual(engine.supplement_dark_group(view, probability, group[:2]), ([], 1))

    def test_large_body_recheck_does_not_duplicate_or_measure(self):
        engine = LocalInstanceSegmenter.__new__(LocalInstanceSegmenter)
        view = np.full((360, 600, 3), 170, np.uint8)
        mask = np.zeros((24, 180), np.uint8)
        cv2.line(mask, (10,12), (169,12), 1, 16)
        seed = dict(offset=(140,100), mask=mask, score=.9)
        rotated = dict(box=(236,140,260,320), score=.81, mask=np.rot90(mask,3))
        checks = []
        engine.predict = lambda image, *_: [seed, seed] if image.shape == view.shape else checks
        candidates = []
        self.assertEqual(engine.recheck_large_bodies(view, candidates), (0, 2))
        checks.append(rotated)
        self.assertEqual(engine.recheck_large_bodies(view, candidates), (1, 2))
        body, = candidates
        self.assertTrue(body.counted)
        self.assertEqual(body.count_reason, 'large_body_recheck')
        self.assertIsNone(body.length_px)
        self.assertEqual(engine.recheck_large_bodies(view, candidates), (0, 1))
        body.counted = False
        body.reason = 'possible_coin_rim'
        self.assertEqual(engine.recheck_large_bodies(view, candidates), (0, 1))
        body.reason = 'low_confidence'
        self.assertEqual(engine.recheck_large_bodies(view, candidates), (1, 2))
        self.assertEqual(len(candidates), 1)
        self.assertTrue(body.counted)

    def test_texture_veto_only_yields_to_a_distinct_confirmed_group(self):
        engine = LocalInstanceSegmenter.__new__(LocalInstanceSegmenter)
        view = np.full((300, 500, 3), (160, 175, 120), np.uint8)
        mask = np.ones((18, 90), np.uint8)
        seeds = [dict(mask=mask, offset=(30,y), score=.92) for y in (40,100,160)]
        cache = {1: [dict(p) for p in seeds]}
        self.assertFalse(engine.recheck_vetoed_group(view, seeds[:2], [], cache))
        self.assertFalse(engine.recheck_vetoed_group(view, seeds[:2]+[seeds[0]], [], cache))
        bodies = engine.recheck_vetoed_group(view, seeds, [], cache)
        self.assertEqual(len(bodies), 3)
        self.assertTrue(all(c.counted and c.length_px is None for c in bodies))
        self.assertFalse(engine.recheck_vetoed_group(view, seeds, bodies[:1], cache))
        cache[1][0]['score'] = .7
        self.assertFalse(engine.recheck_vetoed_group(view, seeds, [], cache))

    def test_touching_feed_on_scaled_capture_is_held_only_for_uncertain_fragments(self):
        from instance_detector import hold_feed_fragments
        from measurement import Candidate

        def box(x, y, confidence):
            pts = np.int32([[x, y], [x+100, y], [x+100, y+30], [x, y+30]])
            return Candidate(pts, None, None, 'fragmented', confidence, counted=True)

        view = np.full((240, 320, 3), (75, 110, 150), np.uint8)
        view[80:111, 120:221] = (180, 170, 165)
        pale, other = box(120, 80, .7), box(10, 160, .95)
        fragment = box(25, 80, .7)
        fragment.visible_length_px = 65.
        group = [fragment, pale, other]
        self.assertEqual(hold_feed_fragments(view, group), 0)
        fragment.confidence = .95
        self.assertEqual(hold_feed_fragments(view, group, scaled_capture=True), 0)
        fragment.confidence = .7
        self.assertEqual(hold_feed_fragments(view, group, scaled_capture=True), 1)
        self.assertFalse(fragment.counted)
        self.assertIsNone(fragment.visible_length_px)
        self.assertEqual(fragment.reason, 'possible_feed_fragment')
        self.assertTrue(pale.counted and other.counted)

    def test_feed_review_preserves_small_larvae_and_measurements(self):
        from instance_detector import hold_feed_fragments
        from measurement import Candidate

        view = np.full((300, 400, 3), (70, 95, 110), np.uint8)

        def box(x, y, w, h):
            contour = np.int32([[x,y], [x+w-1,y], [x+w-1,y+h-1], [x,y+h-1]])
            return Candidate(contour, None, None, 'fragmented', counted=True)

        large = [box(20, 30, 170, 30), box(20, 100, 190, 30)]
        small = box(240, 40, 30, 20)
        self.assertEqual(hold_feed_fragments(view, [small]+large[:1]), 0)
        for protected in [box(220, 120, 30, 5), box(210, 160, 75, 50)]:
            self.assertEqual(hold_feed_fragments(view, large+[protected]), 0)
        small.visible_length_px = 20
        self.assertEqual(hold_feed_fragments(view, large+[small]), 0)
        small.visible_length_px = None
        for color in (210, 30, (40, 100, 45)):
            copy = view.copy()
            copy[40:60, 240:270] = color
            self.assertEqual(hold_feed_fragments(copy, large+[small]), 0)
        self.assertEqual(hold_feed_fragments(view, large+[small]), 1)
        self.assertFalse(small.counted)
        self.assertEqual(small.count_reason, 'possible_feed_fragment')
        self.assertTrue(all(c.counted for c in large))

    def test_flat_border_keeps_the_review_outline_without_measuring_background(self):
        from instance_detector import hold_flat_edge_regions
        from measurement import Candidate
        view = np.full((320, 480, 3), 185, np.uint8)
        pts = np.int32([[0, 50], [140, 50], [140, 70], [30, 70],
                        [30, 130], [0, 130]])
        def fragment():
            return Candidate(pts.copy(), None, None, 'fragmented', counted=True,
                             visible_path=pts.copy(), visible_length_px=97., visible_width_px=17.)

        rejected = fragment()
        self.assertEqual(hold_flat_edge_regions(view, [rejected]), 1)
        self.assertFalse(rejected.counted)
        self.assertEqual(rejected.reason, 'possible_flat_background')
        self.assertIsNone(rejected.visible_length_px)
        self.assertIsNone(rejected.visible_path)
        self.assertIsNone(rejected.visible_width_px)
        np.testing.assert_array_equal(pts, rejected.contour)
        self.assertEqual(hold_flat_edge_regions(view, [rejected]), 0)

        elongated = fragment()
        elongated.contour[:, 1] = elongated.contour[:, 1] * 3 // 5
        pale = view.copy()
        cv2.fillPoly(pale, [elongated.contour], (194, 194, 194))
        self.assertEqual(hold_flat_edge_regions(pale, [elongated]), 0)
        self.assertEqual(hold_flat_edge_regions(view, [elongated]), 1)

        interior, measured, slender = fragment(), fragment(), fragment()
        interior.contour += [50, 0]
        measured.length_px = 90.
        slender.contour[:, 1] //= 4
        self.assertEqual(hold_flat_edge_regions(view, [interior, measured, slender]), 0)
        textured = view.copy()
        textured[::2] = 165
        self.assertEqual(hold_flat_edge_regions(textured, [fragment()]), 0)
        outlined = view.copy()
        cv2.fillPoly(outlined, [pts], (220, 220, 220))
        self.assertEqual(hold_flat_edge_regions(outlined, [fragment()]), 0)

    def test_clipped_silver_rim_only_holds_fragment_tracing_arc(self):
        from instance_detector import hold_rim_fragments
        from measurement import Candidate
        frame = np.full((320, 480, 3), (46, 165, 188), np.uint8)
        cv2.circle(frame, (150, 87), 100, (180, 185, 184), -1)
        arc = cv2.ellipse2Poly((150, 87), (94, 94), 0, 120, 210, 2)
        fragment = Candidate(arc, None, None, 'fragmented', counted=True)
        nearby = Candidate(arc[:5], None, None, 'fragmented', counted=True)
        outside = Candidate(arc + [190, 0], None, None, 'fragmented', counted=True)
        complete = Candidate(arc, arc, 146., 'ok', counted=True)
        candidates = [fragment, nearby, outside, complete]
        self.assertEqual(hold_rim_fragments(frame, candidates), 1)
        self.assertFalse(fragment.counted)
        self.assertEqual(fragment.reason, 'possible_coin_rim')
        self.assertTrue(all(c.counted for c in candidates[1:]))
        self.assertEqual(complete.length_px, 146.)

    def test_recheck_seeds_reject_round_fragmented_and_too_large_objects(self):
        thin=np.zeros((80,70),np.uint8);cv2.line(thin,(10,10),(60,70),1,9)
        round_mask=np.zeros((80,80),np.uint8);cv2.circle(round_mask,(40,40),25,1,-1)
        split=np.zeros((80,70),np.uint8);split[5:25,5:15]=1;split[45:65,45:55]=1
        masks=[thin,round_mask,split,np.ones((220,10),np.uint8)]
        ps=[{'mask':m,'score':.55,'offset':(30,40)} for m in masks]
        self.assertEqual(thin_recheck_seeds(ps),[ps[0]])
        self.assertEqual(thin_recheck_seeds([{**ps[0],'score':.44}]),[])
        self.assertEqual(thin_recheck_seeds([{**ps[0],'score':.65}]),[])
        self.assertEqual(len(thin_recheck_seeds([ps[0]]*10)),2)

    def test_recheck_requires_two_matching_views_and_keeps_source_coordinates(self):
        engine=LocalInstanceSegmenter.__new__(LocalInstanceSegmenter)
        view=np.full((500,600,3),70,np.uint8);prob=np.ones((500,600),np.float32)
        mask=np.zeros((80,30),np.uint8);cv2.line(mask,(15,8),(15,70),1,9)
        seed={'mask':mask,'offset':(230,210),'score':.55}
        def predict(patch,size,confidence):
            self.assertEqual(size,960);self.assertEqual(confidence,.6)
            # The 384px crop has source origin (77,34).
            return [{'mask':mask.copy(),'offset':(153,176),'box':(153,176,183,256),'score':.8}]
        engine.predict=predict
        extras,info=engine.recheck_thin_bodies(view,[seed],prob)
        self.assertEqual(info['thin_recheck_views'],2);self.assertEqual(info['thin_recheck_matches'],1)
        self.assertEqual(len(extras),2);self.assertEqual(extras[0]['offset'],seed['offset'])
        self.assertEqual(extras[0]['full_length_hold'],'rechecked_body')
        cs=measure_proposals(extras,view.shape)
        self.assertEqual(len(cs),1);self.assertTrue(cs[0].counted)
        self.assertIsNone(cs[0].length_px);self.assertEqual(cs[0].count_reason,'detector_recheck')
        calls=[]
        def once(*args):
            calls.append(1);return predict(*args) if len(calls)==1 else []
        engine.predict=once
        self.assertEqual(engine.recheck_thin_bodies(view,[seed],prob)[0],[])
        engine.predict=predict
        self.assertEqual(engine.recheck_thin_bodies(view,[seed],prob*0)[0],[])

    def test_fine_search_rechecks_missed_edge_body_even_when_one_is_counted(self):
        engine = LocalInstanceSegmenter.__new__(LocalInstanceSegmenter)
        engine.device = 'test'
        engine.texture_model = object()
        frame = np.full((360, 380, 3), 120, np.uint8)
        centre = np.zeros((30, 150), np.uint8)
        cv2.line(centre, (12, 15), (138, 15), 1, 14)
        edge = np.zeros((96, 22), np.uint8)
        cv2.line(edge, (3, 8), (3, 86), 1, 10)
        detected = {'mask': centre, 'offset': (165, 80),
                    'box': (165, 80, 315, 110), 'score': .92}
        uncertain = {'mask': edge, 'offset': (0, 170),
                     'box': (0, 170, 22, 266), 'score': .55}

        def predict(view, size=960, confidence=.35):
            if confidence == .35:
                return [dict(detected), dict(uncertain)]
            if confidence == .6:
                return [dict(uncertain, score=.85)]
            return []

        engine.predict = predict
        with patch('silkworm_scratch.predict', return_value=np.ones(frame.shape[:2], np.float32)):
            standard, _ = engine.analyze(frame, Settings())
            self.assertEqual(engine.last_info['estimated_count'], 1)
            self.assertEqual(engine.last_info['thin_recheck_views'], 0)
            standard_length = next(candidate.length_px for candidate in standard if candidate.counted)
            fine, _ = engine.analyze(frame, Settings(ai_search='fine'))
        self.assertEqual(engine.last_info['estimated_count'], 2)
        self.assertEqual(engine.last_info['thin_recheck_views'], 2)
        self.assertEqual(engine.last_info['thin_recheck_matches'], 1)
        self.assertEqual(next(c.length_px for c in fine if c.count_reason == 'detector_consensus'),
                         standard_length)
        recovered = next(c for c in fine if c.count_reason == 'detector_recheck')
        self.assertEqual(recovered.contour[:, :, 0].min(), 0)
        self.assertIsNone(recovered.length_px)

    def test_fine_recheck_does_not_recount_an_overlapping_existing_body(self):
        engine = LocalInstanceSegmenter.__new__(LocalInstanceSegmenter)
        frame = np.full((360, 380, 3), 120, np.uint8)
        mask = np.ones((90, 12), np.uint8)
        accepted = {'mask': mask, 'offset': (40, 80), 'score': .92, 'whole_score': .92}
        duplicate = {'mask': mask, 'offset': (43, 83), 'score': .55, 'whole_score': .55}
        engine.predict = lambda *args: self.fail('rechecked a duplicate of a counted body')
        extras, info = engine.recheck_thin_bodies(frame, [accepted, duplicate],
                                                  np.ones(frame.shape[:2]), detailed=True)
        self.assertEqual(extras, [])
        self.assertEqual(info['thin_recheck_views'], 0)

    def test_single_cut_can_request_confirmation_but_cannot_count_or_measure(self):
        view = np.full((550, 410, 3), (75, 110, 150), np.uint8)
        mask = np.zeros(view.shape[:2], np.uint8)
        cv2.ellipse(mask, (95, 260), (34, 188), 3, 0, 360, 1, -1)
        view[mask > 0] = (180, 170, 165)
        cut = dict(mask=mask[320:410], offset=(0, 320), tile_origin=(0, 320), score=.65)
        self.assertFalse(review_clipped_tiles(view, [cut], [], 320))
        self.assertFalse(review_clipped_tiles(view, [dict(cut, score=.4)], [], 320,
                                              scaled_capture=True))
        review, = review_clipped_tiles(view, [cut], [], 320, scaled_capture=True)
        self.assertFalse(review.counted)
        self.assertIsNone(review.length_px)
        self.assertEqual(review.reason, 'tile_edge_review')
        detector = LocalInstanceSegmenter.__new__(LocalInstanceSegmenter)
        detector.predict = lambda *args: []
        result = detector.recheck_tile_review(view, review, np.ones(mask.shape), [])
        self.assertIsNone(result[0])
        self.assertEqual(result[2], 1)

    def test_clipped_tiles_add_one_review_outline_without_counting_or_measuring(self):
        frame = np.full((896, 512, 3), (85, 135, 162), np.uint8)
        pale = np.zeros(frame.shape[:2], np.uint8)
        cv2.ellipse(pale, (110, 490), (36, 197), 5, 0, 360, 1, -1)
        cv2.circle(pale, (320, 445), 78, 1, -1)
        frame[pale > 0] = (173, 165, 156)
        engine = LocalInstanceSegmenter.__new__(LocalInstanceSegmenter)
        engine.device = 'test'
        engine.texture_model = object()
        tiles = iter((0, 384))
        clipped = []

        def predict(view, size=960, confidence=.35):
            if confidence != .25:
                return []
            y = next(tiles)
            mask = pale[y:y + 512]
            boxes, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            proposals = []
            for contour in boxes:
                x0, y0, width, height = cv2.boundingRect(contour)
                part = mask[y0:y0 + height, x0:x0 + width].copy()
                p = {'mask': part, 'offset': (x0, y0), 'box': (x0, y0, x0 + width, y0 + height),
                     'score': .84, 'source': 'whole'}
                proposals.append(p)
                clipped.append({**p, 'offset': (x0, y0 + y), 'tile_origin': (0, y)})
            return proposals

        engine.predict = predict
        with patch('silkworm_scratch.predict', return_value=np.zeros(frame.shape[:2], np.float32)):
            result, _ = engine.analyze(frame, Settings())
        self.assertEqual(engine.last_info['tile_edge_review_regions'], 1)
        self.assertEqual(engine.last_info['estimated_count'], 0)
        candidate, = result
        self.assertEqual(candidate.reason, 'tile_edge_review')
        self.assertLess(int(candidate.contour[:, :, 0].max()), 200)
        self.assertFalse(candidate.counted)
        self.assertIsNone(candidate.length_px)
        self.assertIsNone(candidate.visible_length_px)
        self.assertIsNone(candidate.width_px)

        # The same tile cannot provide independent evidence for joining the shape.
        repeated = [{**p, 'tile_origin': (0, 0)} for p in clipped]
        self.assertEqual(review_clipped_tiles(frame, repeated, [], 512), [])
        existing = {'mask': pale[:, :200], 'offset': (0, 0)}
        self.assertEqual(review_clipped_tiles(frame, clipped, [existing], 512), [])

    def test_tile_review_confirmation_requires_two_views_and_holds_length(self):
        from instance_geometry import contour_candidate

        view = np.full((480, 400, 3), (85, 135, 162), np.uint8)
        body = np.zeros(view.shape[:2], np.uint8)
        cv2.ellipse(body, (135, 230), (34, 137), 9, 0, 360, 1, -1)
        view[body > 0] = (173, 165, 156)
        review = contour_candidate(body, reason='tile_edge_review')
        heatmap = body.astype(np.float32)
        engine = LocalInstanceSegmenter.__new__(LocalInstanceSegmenter)
        orientations = []

        def predict(view, size, confidence):
            self.assertEqual((size, confidence), (384, .60))
            orientations.append(view.shape[:2])
            mask = (view[:, :, 0] > 150).astype(np.uint8)
            x, y, w, h = cv2.boundingRect(mask)
            return [{'mask': mask[y:y+h, x:x+w], 'box': (x, y, x+w, y+h), 'score': .9}]

        engine.predict = predict
        candidate, proposal, calls = engine.recheck_tile_review(view, review, heatmap, [])
        self.assertEqual(calls, 2)
        self.assertEqual(orientations[0], orientations[1][::-1])
        self.assertTrue(candidate.counted)
        self.assertEqual(candidate.count_reason, 'tile_edge_recheck')
        self.assertEqual(candidate.reason, 'rechecked_body')
        self.assertIsNone(candidate.length_px)
        self.assertIsNone(candidate.visible_length_px)
        self.assertIsNone(candidate.width_px)
        self.assertEqual(cv2.boundingRect(candidate.contour.astype(np.int32)),
                         cv2.boundingRect(review.contour.astype(np.int32)))

        orientations.clear()
        engine.predict = lambda *args: predict(*args) if not orientations else []
        self.assertEqual(engine.recheck_tile_review(view, review, heatmap, []), (None, None, 2))
        engine.predict = predict
        self.assertEqual(engine.recheck_tile_review(view, review, heatmap * 0, []), (None, None, 0))
        self.assertEqual(engine.recheck_tile_review(view, review, heatmap, [proposal]), (None, None, 1))

    def test_wider_tile_needs_both_orientations_and_preserves_coordinates(self):
        from instance_geometry import contour_candidate

        view = np.full((640, 490, 3), (75, 115, 145), np.uint8)
        mask = np.zeros(view.shape[:2], np.uint8)
        cv2.ellipse(mask, (125, 157), (29, 98), 21, 0, 360, 1, -1)
        view[mask > 0] = (195, 185, 179)
        review = contour_candidate(mask, reason='tile_edge_review')
        heatmap = mask.astype(np.float32)
        engine = LocalInstanceSegmenter.__new__(LocalInstanceSegmenter)

        def run(missing):
            calls = []

            def predict(image, size, confidence):
                calls.append(image.shape[:2])
                self.assertEqual(size, 384)
                self.assertEqual(confidence, .60 if len(calls) <= 2 else .70)
                if len(calls) in missing:
                    return []
                body = (image[:, :, 0] > 160).astype(np.uint8)
                x, y, w, h = cv2.boundingRect(body)
                return [dict(mask=body[y:y+h, x:x+w], box=(x, y, x+w, y+h), score=.86)]

            engine.predict = predict
            result = engine.recheck_tile_review(view, review, heatmap, [])
            self.assertEqual(result[2], len(calls))
            return result, calls

        (candidate, placed, calls), shapes = run({2})
        self.assertEqual(calls, 4)
        self.assertGreater(shapes[2][0], shapes[0][0])
        self.assertEqual(shapes[2], shapes[3][::-1])
        self.assertTrue(candidate.counted)
        self.assertIsNone(candidate.length_px)
        self.assertEqual(candidate.count_reason, 'tile_edge_recheck')
        self.assertEqual(placed['offset'], cv2.boundingRect(mask)[:2])
        np.testing.assert_array_equal(candidate.contour, review.contour)
        for missing, expected in [({1}, 1), ({2, 3}, 3), ({2, 4}, 4)]:
            with self.subTest(missing=missing):
                self.assertEqual(run(missing)[0], (None, None, expected))

    def test_worker_routes_instance_model_and_returns_provenance(self):
        class Engine:
            metadata={'model_version':'test-instance','inference_threshold':.35,
                      'texture_veto_sha256':'a'*64}
            model_sha256='test';last_info={'detected_count':1,'measurement_status':'automatic_estimate'}
            runtime_info={'python_version':'3.12','torch_version':'test','gpu_name':None}
            def analyze(self,*args):return [],'test'
        worker=AIWorker(instance_factory=Engine)
        try:
            worker.submit(AIJob(np.zeros((20,20,3),np.uint8),None,Settings(),None,'token',backend='instance'))
            until=time.monotonic()+5;result=None
            while result is None and time.monotonic()<until:time.sleep(.01);result=worker.receive()
            self.assertIsNone(result['error']);self.assertEqual(result['measurement_info']['measurement_status'],'automatic_estimate')
            self.assertEqual(result['model_version'],'test-instance')
            self.assertEqual(result['measurement_info']['texture_veto_sha256'],'a'*64)
            self.assertEqual(result['measurement_info']['runtime']['device'],'test')
            self.assertEqual(result['measurement_info']['runtime']['python_version'],'3.12')
            self.assertGreaterEqual(result['measurement_info']['analysis_seconds'],0)
            self.assertGreaterEqual(result['measurement_info']['worker_seconds'],result['measurement_info']['analysis_seconds'])
        finally:worker.close()

    def test_static_image_automatically_starts_measurement_without_manual_trace(self):
        with tempfile.TemporaryDirectory() as folder:
            app=headless_app(folder);app.ai_engine_choice=FakeValue();app.ai_engine_choice.set('自動計測（1〜5齢）')
            called=[];app.request_ai=lambda *a:called.append(a)
            app.set_static(np.full((200,300,3),200,np.uint8),'real.png')
            self.assertEqual(app.ai_mode,'single');self.assertEqual(len(called),1)
            self.assertFalse(app.csv_path.exists())

    def test_csv_preserves_estimate_method_confidence_and_scale(self):
        with tempfile.TemporaryDirectory() as folder:
            app=headless_app(folder);app.ppmm=None;app.paused=True
            mask=np.zeros((30,200),np.uint8);cv2.line(mask,(10,15),(185,15),1,16)
            app.candidates=measure_proposals([{'mask':mask,'offset':(30,30),'score':.95}],(300,500))
            app.last_model_info={'model_version':'test','measurement_status':'automatic_estimate','detected_count':1}
            app.publish_candidates('auto_instance_estimate',force_record=True)
            row=read_rows(app.csv_path)[0]
            self.assertEqual(row['unit'],'px');self.assertEqual(row['method'],'auto_instance_estimate')
            self.assertIn('automatic_estimate',row['settings']);self.assertIn('推定',app.obs_path.read_text(encoding='utf-8-sig'))
            app.ppmm=10;app.publish_candidates('auto_instance_estimate',force_record=True)
            second=read_rows(app.csv_path)[1]
            self.assertEqual(second['unit'],'mm');self.assertAlmostEqual(float(row['mean'])/10,float(second['mean']))
