"""Optional local MobileSAM proposals. Geometry checks do not confirm silkworm identity."""
from dataclasses import dataclass
import hashlib
from pathlib import Path
import queue
import threading
import time

import cv2
import numpy as np

from measurement import Candidate, centerline, polyline_length

MODEL_COMMIT = "f706ad9c4eb7f219c00d9050e46328518ffb65d2"
MODEL_SHA256 = "6dbb90523a35330fedd7f1d3dfc66f995213d81b29a5ca8108dbcdd4e37d6c2f"
MODEL_URL = f"https://raw.githubusercontent.com/ChaoningZhang/MobileSAM/{MODEL_COMMIT}/weights/mobile_sam.pt"


def content_view(frame, roi=None):
    """Trim black letterboxing while retaining source-image coordinates."""
    h, w = frame.shape[:2]
    x0, y0, x1, y1 = roi or (0, 0, w, h)
    x0, y0, x1, y1 = max(0, x0), max(0, y0), min(w, x1), min(h, y1)
    if x1 <= x0 or y1 <= y0:
        raise ValueError("測定範囲が空です。")
    view = frame[y0:y1, x0:x1]
    dark = view.max(axis=2) <= 8
    rows = np.flatnonzero(np.any(~dark, axis=1))
    cols = np.flatnonzero(np.any(~dark, axis=0))
    if not len(rows) or not len(cols):
        return None, (x0, y0)
    left, right = int(cols[0]), int(cols[-1]) + 1
    top, bottom = int(rows[0]), int(rows[-1]) + 1
    return view[top:bottom, left:right], (x0 + left, y0 + top)


def mask_geometry(mask, settings, offset=(0, 0), guided=False):
    """Measure one mask; a prompt or model score never establishes a complete body."""
    mask = np.asarray(mask, dtype=np.uint8)
    area = int(np.count_nonzero(mask))
    if not settings.min_area <= area <= settings.max_area:
        return None
    ys, xs = np.nonzero(mask)
    if not len(xs):
        return None
    x, y, x1, y1 = int(xs.min()), int(ys.min()), int(xs.max())+1, int(ys.max())+1
    part = mask[y:y1, x:x1]
    contours, _ = cv2.findContours(part, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contour = max(contours, key=cv2.contourArea) + np.array([x+offset[0], y+offset[1]])
    path, length, reason = None, None, "edge"
    h, w = mask.shape
    if len(contours) != 1:
        reason = "disconnected"
    elif x > 2 and y > 2 and x1 < w-2 and y1 < h-2:
        path, reason = centerline(np.pad(part, 2), prune_short_spurs=guided)
        if path is not None:
            length = polyline_length(path)
            if length*length/area < settings.min_aspect:
                path, length, reason = None, None, "shape"
            else:
                path += np.array([x+offset[0]-2, y+offset[1]-2])
    return {"candidate": Candidate(contour, path, length, reason),
            "mask": part.astype(bool), "area": area, "box": (x, y, x1, y1)}


def prompted_candidates(view, masks, scores, points, labels, settings, offset=(0, 0)):
    """Keep alternatives separate; require that every user constraint is respected."""
    settings.validate()
    points = np.asarray(points, dtype=float)
    labels = np.asarray(labels, dtype=int)
    if (points.ndim != 2 or points.shape[1] != 2 or len(points) != len(labels)
            or not np.isfinite(points).all() or not np.isin(labels, [0, 1]).all()
            or not np.any(labels == 1)):
        raise ValueError("体の上を少なくとも1点指定してください。")
    h, w = view.shape[:2]
    local = points - np.asarray(offset)
    if np.any(local < 0) or np.any(local[:, 0] >= w) or np.any(local[:, 1] >= h):
        raise ValueError("点は測定範囲の映像内に置いてください。")
    indices = local.astype(int)
    candidates = []
    for i in np.argsort(scores)[::-1]:
        mask = np.asarray(masks[i], dtype=bool)
        if mask.shape != (h, w):
            raise ValueError("AIの領域と入力画像のサイズが一致しません。")
        if not np.array_equal(mask[indices[:, 1], indices[:, 0]], labels.astype(bool)):
            continue
        # Keep only the connected body containing all positive points. Unrelated
        # islands are not part of that body; never bridge two disconnected pieces.
        _, components = cv2.connectedComponents(mask.astype(np.uint8), connectivity=8)
        positive = indices[labels == 1]
        target = components[positive[0, 1], positive[0, 0]]
        if not np.all(components[positive[:, 1], positive[:, 0]] == target):
            continue
        selected = (components == target).astype(np.uint8)
        # Match the automatic generator's small-hole cleanup, preserving holes
        # explicitly marked as background by the user.
        count, holes, stats, _ = cv2.connectedComponentsWithStats(1-selected, connectivity=8)
        protected = set(holes[indices[labels == 0, 1], indices[labels == 0, 0]])
        protected.update(holes[0, :]); protected.update(holes[-1, :])
        protected.update(holes[:, 0]); protected.update(holes[:, -1])
        for component in range(1, count):
            if component not in protected and stats[component, cv2.CC_STAT_AREA] < 250:
                selected[holes == component] = 1
        proposal = mask_geometry(selected, settings, offset, guided=True)
        if proposal is not None:
            candidates.append(proposal["candidate"])
    return candidates


def candidates_from_masks(view, regions, settings, offset=(0, 0)):
    """Use independent masks instead of merging every white pixel into one region."""
    settings.validate()
    hsv = cv2.cvtColor(view, cv2.COLOR_BGR2HSV)
    proposals = []
    h, w = view.shape[:2]
    for region in regions:
        if region.get("predicted_iou", 0) < .88 or region.get("stability_score", 0) < .92:
            continue
        mask = np.asarray(region["segmentation"], dtype=np.uint8)
        if mask.shape != (h, w):
            raise ValueError("AIの領域と入力画像のサイズが一致しません。")
        area = int(mask.sum())
        if not settings.min_area <= area <= settings.max_area:
            continue
        ys, xs = np.nonzero(mask)
        if not len(xs):
            continue
        x, y, x1, y1 = int(xs.min()), int(ys.min()), int(xs.max())+1, int(ys.max())+1
        part = mask[y:y1, x:x1]
        selected = hsv[y:y1, x:x1][part > 0]
        median_s, median_v = np.median(selected[:, 1:], axis=0)
        if median_s > settings.saturation:
            continue
        if settings.appearance == "light" and median_v < settings.brightness:
            continue
        if settings.appearance == "dark" and median_v > settings.brightness:
            continue
        proposal = mask_geometry(mask, settings, offset)
        if proposal is not None:
            proposals.append(proposal)

    # A fragment inside a complete accepted mask must not be counted twice.
    accepted = []
    for p in sorted(proposals, key=lambda v: v["area"], reverse=True):
        c = p["candidate"]
        if c.length_px is None:
            continue
        for q in accepted:
            ax, ay, ax1, ay1 = p["box"]
            bx, by, bx1, by1 = q["box"]
            left, top, right, bottom = max(ax, bx), max(ay, by), min(ax1, bx1), min(ay1, by1)
            if left >= right or top >= bottom:
                continue
            intersection = np.count_nonzero(
                p["mask"][top-ay:bottom-ay, left-ax:right-ax] &
                q["mask"][top-by:bottom-by, left-bx:right-bx])
            if intersection / min(p["area"], q["area"]) >= .90:
                c.path, c.length_px, c.reason = None, None, "duplicate_or_part"
                break
        if c.length_px is not None:
            accepted.append(p)

    # Reject much thinner proposals when enough similarly sized bodies provide a scale.
    # This is a heuristic for a single cohort, not a species classifier.
    if len(accepted) >= 5:
        width = float(np.median([p["area"]/p["candidate"].length_px for p in accepted]))
        for p in accepted:
            c = p["candidate"]
            if p["area"]/c.length_px < .5*width:
                c.path, c.length_px, c.reason = None, None, "relative_scale"
    return [p["candidate"] for p in proposals]


class LocalSegmenter:
    def __init__(self, checkpoint=None):
        checkpoint = Path(checkpoint or Path(__file__).resolve().parent / "models/mobile_sam.pt")
        if not checkpoint.is_file():
            raise RuntimeError("AI追加セットアップが必要です。アプリを閉じて setup_ai_windows.bat を実行してください。")
        if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != MODEL_SHA256:
            raise RuntimeError("AIモデルの内容が一致しません。setup_ai_windows.bat で取得し直してください。")
        try:
            import torch
            from mobile_sam import sam_model_registry, SamAutomaticMaskGenerator, SamPredictor
        except (ImportError, OSError) as exc:
            raise RuntimeError("AIライブラリを読み込めません。setup_ai_windows.bat を実行し、アプリを再起動してください。") from exc
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        torch.set_num_threads(3)
        model = sam_model_registry["vit_t"]()
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        model.load_state_dict(state)
        model.to(self.device).eval()
        self.generator = SamAutomaticMaskGenerator(
            model, points_per_side=16, points_per_batch=8,
            pred_iou_thresh=.88, stability_score_thresh=.92, min_mask_region_area=250)
        self.fine_generator = SamAutomaticMaskGenerator(
            model, points_per_side=32, points_per_batch=8,
            pred_iou_thresh=.88, stability_score_thresh=.92, min_mask_region_area=50)
        self.predictor = SamPredictor(model)
        self.prompt_image_key = None

    def analyze(self, frame, settings, roi=None):
        settings.validate()
        view, offset = content_view(frame, roi)
        if view is None:
            return [], self.device
        rgb = cv2.cvtColor(view, cv2.COLOR_BGR2RGB)
        generator = self.fine_generator if settings.ai_search == "fine" else self.generator
        regions = generator.generate(rgb)
        return candidates_from_masks(view, regions, settings, offset), self.device

    def prompt(self, frame, settings, roi, points, labels):
        view, offset = content_view(frame, roi)
        if view is None:
            return [], self.device
        # Same still image: reuse the embedding when the user adds another point.
        key = (view.shape, hashlib.sha256(view.tobytes()).digest())
        if key != self.prompt_image_key:
            self.predictor.set_image(cv2.cvtColor(view, cv2.COLOR_BGR2RGB))
            self.prompt_image_key = key
        masks, scores, _ = self.predictor.predict(
            point_coords=np.asarray(points, dtype=np.float32)-np.asarray(offset),
            point_labels=np.asarray(labels, dtype=np.int32), multimask_output=True)
        return prompted_candidates(view, masks, scores, points, labels, settings, offset), self.device


@dataclass
class AIJob:
    frame: np.ndarray
    position: float | None
    settings: object
    roi: tuple | None
    token: object
    prompt_points: tuple | None = None
    prompt_labels: tuple | None = None
    backend: str = "mobile_sam"
    adaptive_tiles: bool = False
    live_camera: bool = False
    motion: dict | None = None


class AIWorker:
    """One job at a time. Never run Torch or touch Tk widgets on the UI thread."""
    def __init__(self, factory=LocalSegmenter, scratch_factory=None, texture_factory=None, texture_previous_factory=None, instance_factory=None):
        self.factory = factory
        self.engine = None
        self.scratch_factory = scratch_factory
        self.scratch_engine = None
        self.texture_factory = texture_factory
        self.texture_engine = None
        self.texture_previous_factory = texture_previous_factory
        self.texture_previous_engine = None
        self.instance_factory = instance_factory
        self.instance_engine = None
        self.jobs = queue.Queue(maxsize=1)
        self.results = queue.Queue(maxsize=1)
        self.stopped = threading.Event()
        self.busy = False
        # Finish the current Torch call before interpreter teardown. A daemon
        # thread can abort in C++ when the window closes during inference.
        self.thread = threading.Thread(target=self.run, daemon=False)
        self.thread.start()

    def submit(self, job):
        if self.busy or self.stopped.is_set():
            return False
        self.busy = True
        self.jobs.put_nowait(job)
        return True

    def receive(self):
        try:
            result = self.results.get_nowait()
        except queue.Empty:
            return None
        self.busy = False
        return result

    def run(self):
        while not self.stopped.is_set():
            try:
                job = self.jobs.get(timeout=.1)
            except queue.Empty:
                continue
            start = time.monotonic()
            try:
                if job.backend not in {"instance", "mobile_sam", "scratch", "scratch_preview", "scratch_preview_v6"}:
                    raise ValueError("不明な解析方式です。")
                if job.backend == "instance":
                    if job.prompt_points is not None:
                        raise ValueError("自動計測は点の指定を使いません。画像・カメラを開いてください。")
                    if self.instance_engine is None:
                        if self.instance_factory is None:
                            from instance_detector import LocalInstanceSegmenter
                            self.instance_factory = LocalInstanceSegmenter
                        self.instance_engine = self.instance_factory()
                    engine = self.instance_engine
                elif job.backend.startswith("scratch_preview"):
                    if job.prompt_points is not None:
                        raise ValueError("輪郭確認モデルは手動の点解析には対応していません。")
                    if job.backend == "scratch_preview_v6":
                        if self.texture_previous_engine is None:
                            if self.texture_previous_factory is None:
                                from scratch_measurement import LocalTexturePreviewSegmenter
                                self.texture_previous_engine = LocalTexturePreviewSegmenter(
                                    Path(__file__).parent/'models/kaiko_texture_v6.pt')
                            else:
                                self.texture_previous_engine = self.texture_previous_factory()
                        engine = self.texture_previous_engine
                    else:
                        if self.texture_engine is None:
                            if self.texture_factory is None:
                                from scratch_measurement import LocalTexturePreviewSegmenter
                                self.texture_factory = LocalTexturePreviewSegmenter
                            self.texture_engine = self.texture_factory()
                        engine = self.texture_engine
                elif job.backend == "scratch":
                    if job.prompt_points is not None:
                        raise ValueError("自作モデルは点の指定による解析には対応していません。")
                    if self.scratch_engine is None:
                        if self.scratch_factory is None:
                            from scratch_measurement import LocalScratchSegmenter
                            self.scratch_factory = LocalScratchSegmenter
                        self.scratch_engine = self.scratch_factory()
                    engine = self.scratch_engine
                else:
                    if self.engine is None:
                        self.engine = self.factory()
                    engine = self.engine
                analysis_start = time.monotonic()
                if job.backend == 'instance' and job.live_camera:
                    candidates, device = engine.analyze(job.frame, job.settings, job.roi,
                                                        adaptive_tiles=job.adaptive_tiles, camera_token=job.token)
                elif job.backend == 'instance' and job.adaptive_tiles:
                    candidates, device = engine.analyze(job.frame, job.settings, job.roi, adaptive_tiles=True)
                elif job.prompt_points is None:
                    candidates, device = engine.analyze(job.frame, job.settings, job.roi)
                else:
                    candidates, device = engine.prompt(
                        job.frame, job.settings, job.roi, job.prompt_points, job.prompt_labels)
                analysis_seconds = time.monotonic()-analysis_start
                result = {"job": job, "candidates": candidates, "device": device,
                          "seconds": time.monotonic()-start, "error": None}
                if job.backend.startswith("scratch_preview"):
                    result["preview_mask"] = getattr(engine, 'last_preview_mask', None)
                if job.backend.startswith("scratch") or job.backend == "instance":
                    result["model_version"] = getattr(engine, "metadata", {}).get("model_version")
                    result["inference_threshold"] = getattr(engine, "metadata", {}).get("inference_threshold", .5)
                    result["model_sha256"] = getattr(engine, "model_sha256", None)
                if job.backend == "instance":
                    result['measurement_info'] = {**getattr(engine,'metadata',{}),
                                                  **getattr(engine,'last_info',{}),
                                                  'runtime':{**getattr(engine,'runtime_info',{}),'device':device},
                                                  'analysis_seconds':analysis_seconds,
                                                  'worker_seconds':result['seconds']}
            except Exception as exc:
                result = {"job": job, "error": str(exc) or type(exc).__name__}
            if not self.stopped.is_set():
                self.results.put_nowait(result)

    def close(self):
        self.stopped.set()

@dataclass
class _Track:
    center: np.ndarray
    velocity: np.ndarray
    span: float
    area: float
    length: float | None
    angle: float
    misses: int = 0


class LiveTracker:
    """Session-local IDs. Flow predicts locations only; only the detector counts."""
    MAX_MISSES = 5

    def __init__(self):
        self.tracks = {}
        self.next_id = 1
        self.space = self.position = None
        self.gray = None
        self.landmarks = {}
        self.locations = {}

    def _seed(self, frame, bodies):
        # One small gray image and at most 10 interior points per visible body.
        h, w = frame.shape[:2]
        self.scale = min(1., 768 / max(h, w))
        self.gray = self._gray(frame)
        self.landmarks = {}
        self.locations = {}
        for body in bodies:
            key = body.instance_id
            outline = np.rint(body.contour.reshape(-1, 2) * self.scale).astype(np.int32)
            x, y, width, height = cv2.boundingRect(outline)
            if min(width, height) < 3 or x < 0 or y < 0:
                continue
            patch = self.gray[y:y+height, x:x+width]
            if not patch.size:
                continue
            mask = cv2.fillPoly(np.zeros_like(patch), [outline - (x, y)], 255)
            points = cv2.goodFeaturesToTrack(patch, 10, .015, 3, mask=mask)
            if points is not None and len(points) >= 3:
                self.landmarks[key] = points.reshape(-1, 2) + np.float32([x, y])
                self.locations[key] = self.tracks[key].center.copy()

    def _gray(self, frame):
        if self.scale < 1:
            h, w = frame.shape[:2]
            frame = cv2.resize(frame, (max(1, round(w*self.scale)), max(1, round(h*self.scale))))
        return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    def advance(self, frame):
        """Bridge slow AI calls with forward/backward checked optical flow."""
        if not self.landmarks or frame.shape[:2] != self.space[0]:
            return {}
        new = self._gray(frame)
        if np.array_equal(self.gray, new):
            return {key: (center, self.landmarks[key]) for key, center in self.locations.items()}
        points = np.concatenate(list(self.landmarks.values()))
        options = dict(winSize=(15, 15), maxLevel=2)
        moved, ok, err = cv2.calcOpticalFlowPyrLK(self.gray, new, points, None, **options)
        back, reverse, _ = cv2.calcOpticalFlowPyrLK(new, self.gray, moved, None, **options)
        valid = (ok.ravel() > 0) & (reverse.ravel() > 0) & (err.ravel() < 15)
        valid &= np.linalg.norm(back - points, axis=1) < 1.25
        valid &= ((moved >= 0) & (moved < new.shape[::-1])).all(axis=1)
        start = 0
        landmarks, locations = {}, {}
        for key, group in self.landmarks.items():
            sl = slice(start, start + len(group))
            start += len(group)
            keep = valid[sl]
            if keep.sum() < max(3, .5 * len(group)):
                continue
            offsets = moved[sl] - group
            delta = np.median(offsets[keep], axis=0)
            keep &= np.linalg.norm(offsets - delta, axis=1) < 2.5
            if keep.sum() < max(3, .5 * len(group)):
                continue
            center = self.locations[key] + delta / self.scale
            if np.linalg.norm(center - self.tracks[key].center) > self.tracks[key].span:
                continue
            landmarks[key] = moved[sl][keep]
            locations[key] = center
        self.gray, self.landmarks, self.locations = new, landmarks, locations
        # A submitted AI job keeps this snapshot, even as later frames arrive.
        return {key: (center, landmarks[key]) for key, center in locations.items()}

    @staticmethod
    def _observe(body):
        center, sides, angle = cv2.minAreaRect(body.contour.astype(np.float32))
        if sides[0] < sides[1]:
            angle += 90
        return _Track(np.asarray(center), np.zeros(2), max(8., *sides),
                      max(1., cv2.contourArea(body.contour)), body.length_px, np.deg2rad(angle))

    def _match(self, observations, predicted):
        if not self.tracks or not observations:
            return {}
        from scipy.optimize import linear_sum_assignment
        keys = list(self.tracks)
        # Dummy columns allow any track to stay unmatched during occlusion.
        n = len(observations)
        costs = np.ones((len(keys), n + len(keys)))
        centers = np.array([o.center for o in observations])
        spans = np.array([o.span for o in observations])
        areas = np.array([o.area for o in observations])
        lengths = np.array([o.length or 0 for o in observations])
        angles = np.array([o.angle for o in observations])
        for row, key in enumerate(keys):
            t = self.tracks[key]
            expected = predicted.get(key, t.center + t.velocity * min(2, t.misses+1))
            distance = np.linalg.norm(centers - expected, axis=1) / t.span
            drift = np.linalg.norm(centers - t.center, axis=1) / t.span
            size = np.abs(np.log(spans / t.span))
            area = np.abs(np.log(areas / t.area))
            # A visible segment is never a new whole-body reference.
            length = np.zeros(n)
            if t.length:
                length = np.abs(np.log(np.where(lengths > 0, lengths, t.length) / t.length))
            # Both ends of a contour can swap without the body turning.
            direction = np.abs(np.sin(angles - t.angle))
            score = (1.25*distance + .15*drift + .25*size + .16*area
                     + 1.5*length + .12*direction + .045*t.misses)
            invalid = (length > .4) | (area > 1.15) | (size > .85)
            costs[row, :n] = np.where(invalid, 2., score)
        rows, cols = linear_sum_assignment(costs)
        return {int(j): keys[i] for i, j in zip(rows, cols) if j < n and costs[i, j] < 1}

    def update(self, frame, candidates, roi=None, position=None, predicted=None):
        space = (frame.shape[:2], tuple(roi) if roi is not None else None)
        if space != self.space or (position is not None and self.position is not None
                                   and position < self.position):
            self.tracks.clear()
            predicted = {}
        self.space, self.position = space, position
        bodies = [c for c in candidates if c.counted]
        observations = [self._observe(c) for c in bodies]
        motion = predicted or {}
        assigned = self._match(observations, {k: p[0] for k, p in motion.items()})
        recovered = 0
        active = {}
        for i, (body, obs) in enumerate(zip(bodies, observations)):
            key = assigned.get(i)
            if key is None:
                key = self.next_id
                self.next_id += 1
            else:
                t = self.tracks[key]
                recovered += int(t.misses > 0)
                obs.velocity = .9*(obs.center-t.center)/(1+t.misses) + .1*t.velocity
                obs.span = .8*t.span + .2*obs.span
                obs.area = .8*t.area + .2*obs.area
                if t.length:
                    obs.length = .9*t.length + .1*obs.length if obs.length else t.length
            body.instance_id = key
            active[key] = obs
        for key, t in self.tracks.items():
            if key not in active and t.misses < self.MAX_MISSES:
                t.misses += 1
                active[key] = t
        self.tracks = active
        self._seed(frame, bodies)
        # A missed body may still have coherent motion. Show its position
        # briefly in the live pane only, never create a measurement or count.
        for key, (center, points) in motion.items():
            t = active.get(key)
            if t is None or not 1 <= t.misses <= 2:
                continue
            if any(cv2.pointPolygonTest(c.contour.astype(np.float32), tuple(center), True)
                   >= -.12*t.span for c in bodies):
                continue
            self.locations[key] = center
            self.landmarks[key] = points
        return dict(continued=len(assigned), recovered=recovered, waiting=len(active)-len(bodies))

