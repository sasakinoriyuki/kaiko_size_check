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
