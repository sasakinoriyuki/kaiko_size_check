"""A clipped or occluded segment must never become a claimed full-body length."""
import csv,tempfile,unittest
from pathlib import Path
import cv2,numpy as np
from instance_geometry import merge_views,measure_proposals
from instance_counting import assign_instance_ids,count_summary
from visible_measurement import estimate_visible_segments,visible_segment_count,_visible_runs
from measurement import polyline_length,summarize
from test_app import headless_app,read_rows


def proposal(points,width=20,shape=(240,300),offset=(0,0),score=.95):
 mask=np.zeros(shape,np.uint8);cv2.polylines(mask,[np.int32(points)],False,1,width)
 return {'mask':mask,'offset':offset,'score':score,'source':'whole'}


def evaluate(ps,shape=(400,500)):
 merged=merge_views(ps,shape);cs=measure_proposals(merged,shape,merged=True)
 estimate_visible_segments(merged,cs);assign_instance_ids(cs);return cs


class VisibleLengthTests(unittest.TestCase):
 def test_frame_cut_has_visible_length_but_no_full_length(self):
  cs=evaluate([proposal([(-40,100),(150,100)])]);c=cs[0]
  self.assertEqual(c.reason,'edge');self.assertIsNone(c.length_px)
  self.assertAlmostEqual(c.visible_length_px,160,delta=4)
  self.assertEqual(summarize(cs)['count'],0);self.assertEqual(visible_segment_count(cs),1)

 def test_overlap_remains_unknown_and_does_not_join_the_two_sides(self):
  a=proposal([(35,120),(255,120)]);b=proposal([(140,25),(140,215)])
  cs=evaluate([a,b])
  self.assertEqual(count_summary(cs)['estimated_count'],2)
  self.assertEqual(visible_segment_count(cs),2)
  for c in cs:
   self.assertIsNone(c.length_px);self.assertLess(c.visible_length_px,130)
   self.assertIn('overlap_excluded',c.visible_note)

 def test_disconnected_pieces_are_not_summed(self):
  p=proposal([(25,100),(105,100)]);q=proposal([(160,100),(220,100)])
  p['mask']|=q['mask'];cs=evaluate([p]);c=cs[0]
  self.assertIsNone(c.length_px);self.assertAlmostEqual(c.visible_length_px,100,delta=4)
  self.assertLess(c.visible_path[:,0].max(),130)

 def test_full_length_is_preserved_and_not_duplicated_as_a_partial(self):
  cs=evaluate([proposal([(40,100),(230,100)])]);c=cs[0]
  self.assertIsNotNone(c.length_px);self.assertIsNone(c.visible_length_px)
  self.assertEqual(visible_segment_count(cs),0)

 def test_weak_unconfirmed_detection_does_not_get_a_size(self):
  cs=evaluate([proposal([(-40,100),(150,100)],score=.4)])
  self.assertFalse(cs[0].counted);self.assertIsNone(cs[0].visible_length_px)

 def test_source_offset_is_retained(self):
  cs=evaluate([proposal([(25,0),(25,110)],shape=(160,100),offset=(120,0))]);c=cs[0]
  self.assertIsNone(c.length_px);self.assertIsNotNone(c.visible_length_px)
  self.assertAlmostEqual(c.visible_path[:,0].mean(),145,delta=2)

 def test_closed_loop_is_not_given_invented_visible_endpoints(self):
  p=proposal([(20,20),(21,20)]);p['mask'][:]=0;cv2.circle(p['mask'],(140,100),50,1,14)
  cs=evaluate([p]);self.assertIsNone(cs[0].length_px);self.assertIsNone(cs[0].visible_length_px)

 def test_a_smoothed_line_may_not_bridge_an_excluded_pixel_region(self):
  excluded=np.zeros((80,200),bool);excluded[:,90:110]=True
  runs=_visible_runs(np.array([[20.,40.],[180.,40.]]),(0,0),excluded)
  self.assertEqual(len(runs),2)
  self.assertLess(max(polyline_length(r) for r in runs),80)

 def test_csv_keeps_unknown_full_length_blank_and_preserves_existing_records(self):
  with tempfile.TemporaryDirectory() as folder:
   app=headless_app(folder);app.ppmm=10;app.paused=True
   app.candidates=evaluate([proposal([(40,100),(230,100)]),proposal([(-40,100),(150,100)],offset=(0,180))])
   app.publish_candidates('auto_instance_estimate',force_record=True)
   self.assertEqual(read_rows(app.csv_path)[0]['count'],'1')
   path=Path(folder)/'individual_sizes.csv'
   with path.open(encoding='utf-8-sig',newline='') as f:rows=list(csv.DictReader(f))
   full=next(r for r in rows if r['length_status']=='full_estimate')
   part=next(r for r in rows if r['length_status']=='visible_segment_estimate')
   self.assertEqual(full['visible_segment_length'],'');self.assertEqual(part['full_length'],'')
   self.assertEqual(part['unit'],'mm');self.assertAlmostEqual(float(part['visible_segment_length']),16,delta=.4)
   original=path.read_bytes();app.publish_candidates('auto_instance_estimate',force_record=True)
   self.assertTrue(path.read_bytes().startswith(original))
   self.assertIn('可視部 1',app.result.get())


class ConfirmedSegmentTests(unittest.TestCase):
    def pair(self, offset=35):
        from instance_geometry import contour_candidate
        first = proposal([(10, 20), (210, 20)], 14, (42, 230), (10, 80))
        second = dict(first, offset=(offset, 80))
        c = contour_candidate(first['mask'], first['offset'], 'dense_group_recheck')
        c._visible_pair = (first, second)
        c.counted = True
        return c

    def test_only_common_pixels(self):
        from instance_detector import measure_confirmed_segments
        c = self.pair()
        self.assertEqual(measure_confirmed_segments([c]), 1)
        self.assertIsNone(c.length_px)
        self.assertIsNone(c.width_px)
        self.assertGreater(c.visible_length_px, 155)
        self.assertLess(c.visible_length_px, 200)
        self.assertGreaterEqual(c.visible_path[:, 0].min(), 37.5)
        self.assertLessEqual(c.visible_path[:, 0].max(), 227.5)
        self.assertEqual(measure_confirmed_segments([c]), 0)

    def test_neighbor_is_not_bridged(self):
        from instance_detector import measure_confirmed_segments
        from instance_geometry import contour_candidate
        c = self.pair(10)
        neighbor = contour_candidate(np.ones((65, 18), np.uint8), (165, 65))
        neighbor.counted = True
        self.assertEqual(measure_confirmed_segments([c, neighbor]), 1)
        self.assertLess(c.visible_path[:, 0].max(), 165)
        self.assertLess(c.visible_length_px, 155)
        self.assertGreater(c.visible_length_px, 120)

    def test_disagreement_or_uncounted_stays_blank(self):
        from instance_detector import measure_confirmed_segments
        a, b = self.pair(135), self.pair(10)
        b.counted = False
        self.assertEqual(measure_confirmed_segments([a, b]), 0)
        self.assertIsNone(a.visible_length_px)
        self.assertIsNone(b.visible_length_px)

    def test_display_and_csv_keep_partial_out_of_full_mean(self):
        from instance_detector import measure_confirmed_segments
        with tempfile.TemporaryDirectory() as folder:
            c = self.pair()
            measure_confirmed_segments([c])
            assign_instance_ids([c])
            app = headless_app(folder)
            app.paused = True
            app.candidates = [c]
            items = []
            app.items.insert = lambda _, text: items.append(text)
            app.ppmm = 10
            app.publish_candidates('auto_instance_estimate', force_record=True)
            self.assertIn('全長不明', items[-1])
            self.assertIn('mm', items[-1])
            self.assertIn('全長平均 --', app.result.get())
            with (Path(folder) / 'individual_sizes.csv').open(encoding='utf-8-sig') as f:
                row = next(csv.DictReader(f))
            self.assertEqual(row['full_length'], '')
            self.assertAlmostEqual(float(row['visible_segment_length']), c.visible_length_px/10, places=2)
            app.ppmm = None
            app.publish_candidates('auto_instance_estimate')
            self.assertNotIn('mm', items[-1])
            self.assertIn('px', items[-1])
