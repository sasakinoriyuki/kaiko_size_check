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


def _regions(detector, view, dark, *, extended=False):
    sources = [(bool(i), src, size) for i, (src, size) in enumerate(_enhanced_views(view, dark))]
    if extended:
        # Re-use the two rotated views for independent confirmation of
        # truncated or curved bodies, including those at the frame boundary.
        sources.extend((False, src, size) for _, src, size in sources[1:])
    for turn, source, size in sources:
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


def _agrees(seed, other, peak):
    common = intersection(seed, other)
    union = seed['area'] + other['area'] - common
    return common >= .65 * union and max(seed['score'], other['score']) >= peak


def suggest_outlines(detector, frame, existing, instar, limit=16):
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
    extended = instar == 3 and len(existing) >= 2
    seeds, *others = _regions(detector, view, dark, extended=extended)
    rotations = others[:2]
    height, width = view.shape[:2]
    short = min(height, width)
    result = []

    def collect(proposals, *, second_pass):
        # In the extra pass include compact and clipped bodies, but only
        # when both rotated images agree and the colours are neutral.
        cap = limit if second_pass else min(limit, 8)
        for seed in sorted(proposals, key=lambda p: -p['score']):
            if len(result) >= cap or (second_pass and seed['score'] < .55):
                break
            mask, (x, y) = seed['mask'], seed['offset']
            h, w = mask.shape
            if not second_pass and min(x, y, width-x-w, height-y-h) < 3:
                continue
            minor, major = sorted(cv2.minAreaRect(cv2.findNonZero(mask))[1])
            if second_pass:
                if minor < .02*short or major < 1.8*minor:
                    continue
            elif minor < .012*short or major < 2.2*minor or (dark and major > .23*short):
                continue
            hsv = cv2.cvtColor(view[y:y+h, x:x+w], cv2.COLOR_BGR2HSV)[mask > 0]
            sat, level = np.median(hsv[:, 1:], axis=0)
            max_sat = 60 if second_pass else (100 if dark else 80)
            if sat > max_sat or (level > 130 if dark else level < 85):
                continue
            if any(intersection(seed, p) > .25*min(seed['area'], p['area']) for p in protected):
                continue
            peak = .7 if second_pass else .65
            support = (any(_agrees(seed, p, peak) for p in group) for group in rotations)
            if not (all(support) if second_pass else any(support)):
                continue
            body = contour_candidate(mask, (x+dx, y+dy))
            if body is not None and cv2.contourArea(body.contour.astype(np.float32)) >= 1:
                result.append(body.contour.reshape(-1, 2).astype(int).tolist())
                protected.append(seed)

    collect(seeds, second_pass=False)
    if extended and len(result) < limit:
        collect(seeds + [p for group in others[2:] for p in group], second_pass=True)
    return result
