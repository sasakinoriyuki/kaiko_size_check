import unittest
import numpy as np
from instance_detector import LocalInstanceSegmenter, contour_candidate, measure_confirmed_segments


class DenseConsensusTest(unittest.TestCase):
    def test_rotation_votes_and_overlap_guard(self):
        view = np.full((400, 400, 3), 150, np.uint8)
        group = []
        for i in range(12):
            body = contour_candidate(np.ones((12, 95), np.uint8), (120, 10+25*i))
            body.counted = True
            body.length_px = 94
            group.append(body)
        engine = LocalInstanceSegmenter.__new__(LocalInstanceSegmenter)
        def fake(turn):
            mask = np.zeros((400,400), np.uint8)
            mask[320:335, 50:145] = 1
            mask = np.rot90(mask, -turn)
            y,x = np.nonzero(mask)
            l,t,r,b = x.min(),y.min(),x.max()+1,y.max()+1
            return [dict(box=(l,t,r,b), mask=mask[t:b,l:r], score=.82)]
        def run(turns):
            responses = iter([fake(t) if t is not None else [] for t in turns])
            engine.predict = lambda *args: next(responses)
            return engine.recover_dense_consensus(view, group, view)[0]
        self.assertEqual(run([0,0,None,None,None,None,None,0]), 0)
        turns = [0,0,2,2,1,1,1,0]
        self.assertEqual(run(turns), 1)
        self.assertEqual(run(turns), 0)
        self.assertIsNone(group[-1].length_px)
        self.assertEqual(measure_confirmed_segments(group), 1)
        self.assertIsNone(group[-1].length_px)

    def test_rim_review_requires_agreement_and_never_counts(self):
        engine = LocalInstanceSegmenter.__new__(LocalInstanceSegmenter)
        view = np.full((720,960,3), 130, np.uint8)
        # Same bottom-edge strip in opposite quarter turns.
        strip = np.ones((140,30), np.uint8)
        cw = dict(box=(0,400,30,540), mask=strip, score=.31)
        ccw = dict(box=(690,420,720,560), mask=strip, score=.29)
        group, regions = [], []
        for second, expected in [([],0), ([ccw],1), ([ccw],1)]:
            replies = iter([[cw], second, [], []])
            engine.predict = lambda *args: next(replies)
            engine.edge_review(view,group,regions,200)
            self.assertEqual(len(group),expected)
        self.assertFalse(group[0].counted)
        self.assertIsNone(group[0].length_px)
        self.assertEqual(group[0].count_reason,'edge_review')

    def test_crossing_review_keeps_separate_pieces_without_counting(self):
        view = np.full((400,400,3),190,np.uint8)
        view[100:300,180:210] = 110
        bar = contour_candidate(np.ones((48,200),np.uint8),(90,176))
        bar.counted = True
        group = [bar]
        check = LocalInstanceSegmenter.review_occlusions
        self.assertEqual(check(view,group,220),1)
        self.assertIsNotNone(group[-1].review_piece)
        self.assertFalse(group[-1].counted)
        self.assertIsNone(group[-1].length_px)
        self.assertIsNone(group[-1].visible_length_px)
        self.assertEqual(check(view,[],220),0)
        self.assertEqual(check(np.full_like(view,180),[bar],220),0)

    def test_dark_corner_veto_is_local(self):
        from instance_detector import hold_dark_corners
        frame = np.full((500,500,3),75,np.uint8)
        frame[:100,:100] = 190
        bodies = [contour_candidate(np.ones((60,20),np.uint8),xy,reason='edge')
                  for xy in [(480,440),(0,0),(0,220),(220,440)]]
        for c in bodies:
            c.counted = True
        hold_dark_corners(frame,bodies)
        self.assertEqual([b.counted for b in bodies],[False,True,True,True])

    def test_crowded_views_only_suggest(self):
        frame = np.full((400,400,3),150,np.uint8)
        bodies = [contour_candidate(np.ones((10,80),np.uint8),(30,15*i))
                  for i in range(12)]
        for c in bodies:
            c.counted = True
        engine = LocalInstanceSegmenter.__new__(LocalInstanceSegmenter)
        predictions = iter([[dict(mask=np.ones((12,80),np.uint8),box=(30,220,110,232),score=.9)],
                            [dict(mask=np.ones((80,12),np.uint8),box=(168,30,180,110),score=.8)]])
        engine.predict = lambda *args: next(predictions,[])
        engine.recover_dense_consensus(frame,bodies,frame)
        self.assertEqual(len(bodies),13)
        self.assertEqual(bodies[-1].count_reason,'crowded_review')
        self.assertFalse(bodies[-1].counted)
        self.assertIsNone(bodies[-1].length_px)

    def test_dim_crowded_body_requires_both_flanks_and_never_gets_length(self):
        frame = np.full((400,400,3),150,np.uint8)
        frame[220:236,30:110] = np.tile([80, 110],40)[None,:,None]
        engine = LocalInstanceSegmenter.__new__(LocalInstanceSegmenter)
        def run():
            bodies = [contour_candidate(np.ones((10,80),np.uint8),(30,15*i))
                      for i in range(12)]
            for c in bodies:
                c.counted = True
            predictions = iter([[dict(mask=np.ones((16,80),np.uint8),box=(30,220,110,236),score=.9)],
                                [dict(mask=np.ones((80,16),np.uint8),box=(164,30,180,110),score=.8)]])
            engine.predict = lambda *args: next(predictions,[])
            added, _ = engine.recover_dense_consensus(frame,bodies,frame)
            measure_confirmed_segments(bodies)
            return added, bodies[-1]
        added, body = run()
        self.assertEqual(added,1)
        self.assertTrue(body.counted)
        self.assertEqual(body.count_reason,'crowded_count_only')
        self.assertIsNone(body.length_px)
        self.assertIsNone(body.visible_length_px)
        frame[236:250,30:110] = frame[220,30:110]
        self.assertEqual(run()[0],0)
        frame[236:250] = 150
        frame[220:236,30:110] = (30,60,110)
        self.assertEqual(run()[0],0)

    def test_bent_dim_body_needs_distinct_scales_and_angles(self):
        from instance_detector import supported_crowded_body
        frame = np.full((240,240,3),165,np.uint8)
        frame[60:150,100:130] = np.tile([80,110],45)[:,None,None]
        contour = contour_candidate(np.ones((90,30),np.uint8),(100,60)).contour
        votes = [(0,640,{}),(1,640,{}),(2,512,{}),(3,512,{})]
        self.assertFalse(supported_crowded_body(frame,contour,votes*3))
        votes.append((0,736,{}))
        self.assertTrue(supported_crowded_body(frame,contour,votes))
        frame[60:150,100:130] += 60
        self.assertFalse(supported_crowded_body(frame,contour,votes))

    def test_partial_length_cannot_jump_to_another_island(self):
        from instance_detector import estimate_inside_contours
        mask = np.zeros((60,140),np.uint8)
        mask[5:14,5:130] = 1
        mask[32:48,20:100] = 1
        body = contour_candidate(mask[32:48,20:100],(45,62))
        body.counted = True
        estimate_inside_contours([dict(offset=(25,30),mask=mask)],[body])
        self.assertIsNotNone(body.visible_path)
        self.assertTrue(np.all(body.visible_path[:,1] >= 62))
        self.assertLess(body.visible_length_px,81)

    def test_cropped_resize_matches_linear_grid(self):
        import cv2
        from instance_detector import resized_mask
        rng = np.random.default_rng(44)
        src = rng.normal(size=(69,92)).astype(np.float32)
        full = cv2.resize(src,(320,180))
        for x,y in [(0,0),(17,54),(280,160)]:
            mask = resized_mask(src,320,180,x,y,x+40,y+20)
            np.testing.assert_array_equal(mask,full[y:y+20,x:x+40]>0)

    def test_prediction_cache_does_not_survive_frame(self):
        from unittest.mock import patch
        engine = LocalInstanceSegmenter.__new__(LocalInstanceSegmenter)
        def analyze(*args,**kwargs):
            self.assertEqual(engine._frame_predictions,{})
            engine._frame_predictions['previous'] = True
            engine.last_info = {}
        with patch.object(engine,'_analyze_frame',side_effect=analyze):
            for i in range(2):
                engine.analyze(None,None)
                self.assertIsNone(engine._frame_predictions)
        with patch.object(engine,'_analyze_frame',side_effect=ValueError):
            with self.assertRaises(ValueError):
                engine.analyze(None,None)
            self.assertIsNone(engine._frame_predictions)

    def test_small_residuals_only_flag_nearby_patches(self):
        from instance_detector import review_small_gaps
        view = np.full((500,500,3),170,np.uint8)
        view[150:180,150:245] = 110
        view[350:380,150:245] = 110
        group = [contour_candidate(np.ones((25,110),np.uint8),(150,95))]
        group[0].counted = True
        review_small_gaps(view,group,100)
        self.assertEqual(len(group),2)
        self.assertFalse(group[-1].counted)
        self.assertIsNone(group[-1].length_px)

    def test_camera_reuse_requires_matching_series_and_pixels(self):
        from unittest.mock import patch
        import torch
        engine = LocalInstanceSegmenter.__new__(LocalInstanceSegmenter)
        engine.device = 'cpu'
        frame = np.zeros((64,64,3),np.uint8)
        class Stub:
            model = [type('Head',(),{'nc':1})()]
            calls = 0
            def __call__(self,tensor):
                self.calls += 1
                values = torch.tensor([32.,32.,20.,20.,.8,1.]).reshape(1,6,1)
                return values,(None,None,torch.ones(1,1,16,16))
        engine.model = Stub()
        def run(image,*args,**kwargs):
            engine.last_info = {}
            result = engine.predict(image,64)
            self.assertTrue(result[0]['mask'].any())
            result[0]['mask'][:] = 0
        with patch.object(engine,'_analyze_frame',side_effect=run):
            engine.analyze(frame,None,camera_token='a')
            engine.analyze(frame,None,camera_token='a')
            self.assertEqual(engine.model.calls,1)
            frame[10,10] = 1
            engine.analyze(frame,None,camera_token='a')
            engine.analyze(frame,None,camera_token='b')
            engine.analyze(frame,None)
            self.assertEqual(engine.model.calls,4)
            self.assertEqual(engine._camera_predictions,{})
