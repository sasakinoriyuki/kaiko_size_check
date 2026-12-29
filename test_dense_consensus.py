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
