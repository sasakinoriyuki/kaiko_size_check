"""Optional outlines for manual review. Never use these as counts or measurements."""
import cv2
import numpy as np

from ai_measurement import content_view
from instance_detector import automatic_camera_roi
from instance_geometry import contour_candidate, intersection
from review_learning import polygon_crop


def _enhanced_views(view, dark):
    b, g, r = cv2.split(view.astype(np.float32))
    if dark:
        foliage = np.mean((g - b > 20) & (g - r > 10)) >= .1
        short = min(view.shape[:2])
        size = min(51, round(short / (40 if foliage else 24)) | 1)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
        gray = cv2.cvtColor(view, cv2.COLOR_BGR2GRAY)
        sources = (2*g - b, 3*g - b - r) if foliage else (gray, gray)
        for src in sources:
            yield cv2.morphologyEx(src, cv2.MORPH_BLACKHAT, kernel), 640
    else:
        # Neutral bodies contrast with the coloured tray and feed.
        yield b - np.abs(g - b) - np.abs(r - b), 512
        yield b, 768
        yield b - np.abs(g - b) - np.abs(r - b), 768


def _regions(detector, view, dark):
    for turn, (source, size) in enumerate(_enhanced_views(view, dark)):
        if np.ptp(source) < 30:
            yield []
            continue
        image = cv2.normalize(source, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)
        if turn:
            image = cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE)
        regions = []
        for p in detector.predict(cv2.cvtColor(image, cv2.COLOR_GRAY2BGR), size, .5):
            mask, (x, y) = p['mask'], p['offset']
            if turn:
                x, y = y, view.shape[0] - p['box'][2]
                mask = np.ascontiguousarray(np.rot90(mask))
            area = int(np.count_nonzero(mask))
            if area:
                regions.append(dict(mask=mask, offset=(x, y), area=area, score=p['score']))
        yield regions


def suggest_outlines(detector, frame, existing, instar, limit=8):
    """Return optional source-pixel polygons, separate from the original predictions."""
    if instar not in (1, 2, 3) or limit <= 0:
        return []
    view, (dx, dy) = content_view(frame, automatic_camera_roi(frame))
    if view is None or min(view.shape[:2]) < 160:
        return []
    dark = instar == 1
    protected = []
    for obj in existing:
        mask, (x, y) = polygon_crop(obj)
        protected.append(dict(mask=mask, offset=(x-dx, y-dy), area=int(mask.sum())))
    seeds, *others = _regions(detector, view, dark)
    peers = [p for group in others for p in group]
    height, width = view.shape[:2]
    short = min(height, width)
    result = []
    for seed in sorted(seeds, key=lambda p: -p['score']):
        mask, (x, y) = seed['mask'], seed['offset']
        h, w = mask.shape
        if min(x, y, width-x-w, height-y-h) < 3:
            continue
        minor, major = sorted(cv2.minAreaRect(cv2.findNonZero(mask))[1])
        if minor < .012*short or major < 2.2*minor or (dark and major > .23*short):
            continue
        hsv = cv2.cvtColor(view[y:y+h, x:x+w], cv2.COLOR_BGR2HSV)[mask > 0]
        sat, level = np.median(hsv[:, 1:], axis=0)
        if sat > (100 if dark else 80) or (level > 130 if dark else level < 85):
            continue
        if any(intersection(seed, p) > .25*min(seed['area'], p['area']) for p in protected):
            continue
        for p in peers:
            common = intersection(seed, p)
            if common < .65*(seed['area'] + p['area'] - common):
                continue
            if max(seed['score'], p['score']) < .65:
                continue
            body = contour_candidate(mask, (x+dx, y+dy))
            if body is not None and cv2.contourArea(body.contour.astype(np.float32)) >= 1:
                result.append(body.contour.reshape(-1, 2).astype(int).tolist())
                protected.append(seed)
            break
        if len(result) == limit:
            break
    return result
