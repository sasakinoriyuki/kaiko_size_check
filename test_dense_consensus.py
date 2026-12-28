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
