"""Local, per-silkworm segmentation and conservative visible-length estimates."""
import hashlib
import importlib
import os
from pathlib import Path
import platform
import tempfile

import cv2
import numpy as np

from ai_measurement import content_view
from instance_geometry import measure_mask, merge_views, measure_proposals, intersection, counting_evidence, contour_candidate
from instance_counting import assign_instance_ids
from visible_measurement import estimate_visible_segments,visible_segment_count
from body_dimensions import populate_body_widths,WIDTH_METHOD

MODEL_URL='https://raw.githubusercontent.com/BillTheDing/YOLOv8-DSRI/18085596e7e950cac86b377807f05046c6b9a2cf/yolov8-main/YOLOv8-DSRI.pt'
MODEL_SHA256='ddd6e7d9fb2911588f4e6d13fc78a2680f585c95ec13c1e651ba6b3197a8e217'
MODEL_BYTES=7295538
MODEL_FILE='silkworm_dsri.pt'


def ensure_instance_model(path=None,fetch=None):
    from secure_updates import download
    from update_and_start import is_link
    path=Path(path) if path else Path(__file__).parent/'models'/MODEL_FILE
    if any(is_link(p) for p in [path,*path.parents]):
        raise ValueError('モデル保存先にリンクされたフォルダがあります。')
    if path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest()==MODEL_SHA256:return path
    raw=(fetch or download)(MODEL_URL,MODEL_BYTES,timeout=60)
    if len(raw)!=MODEL_BYTES or hashlib.sha256(raw).hexdigest()!=MODEL_SHA256:
        raise ValueError('蚕検出モデルの取得内容が一致しません。')
    path.parent.mkdir(parents=True,exist_ok=True)
    handle,name=tempfile.mkstemp(prefix='.silkworm-model-',dir=path.parent)
    try:
        with os.fdopen(handle,'wb') as f:f.write(raw)
        os.replace(name,path)
    finally:Path(name).unlink(missing_ok=True)
    return path


def load_detector(path,device='cpu'):
    """Accept the pinned checkpoint with a narrow, explicit safe-global mapping."""
    import torch
    from kaiko_dsri.nn.modules.head import Detect
    path=Path(path)
    if hashlib.sha256(path.read_bytes()).hexdigest()!=MODEL_SHA256:
        raise ValueError('蚕検出モデルが破損しています。')
    def guarded_getattr(obj,name):
        if obj is Detect and name=='forward':return Detect.forward
        raise ValueError('Unexpected checkpoint attribute')
    allowed=[]
    for name in torch.serialization.get_unsafe_globals_in_checkpoint(path):
        if name=='builtins.getattr':allowed.append((guarded_getattr,name));continue
        if not name.startswith(('torch.nn.modules.','ultralytics.')) and name not in {'numpy.dtype','numpy.core.multiarray.scalar'}:
            raise ValueError('Unexpected checkpoint global: '+name)
        module,attribute=name.rsplit('.',1)
        if module=='numpy.core.multiarray':module='numpy._core.multiarray'
        module=module.replace('ultralytics.','kaiko_dsri.',1)
        allowed.append((getattr(importlib.import_module(module),attribute),name))
    allowed.extend([np.dtypes.Float16DType,np.dtypes.Float32DType,np.dtypes.Float64DType])
    with torch.serialization.safe_globals(allowed):checkpoint=torch.load(path,map_location='cpu',weights_only=True)
    model=checkpoint['model'].float().eval().to(device)
    if str(device) == 'cpu':
        # Fold evaluation-only batch normalization into the pinned DSRI Conv.
        from kaiko_dsri.nn.modules.conv import Conv
        for layer in model.modules():
            if type(layer) is Conv and hasattr(layer, 'bn'):
                layer.conv = torch.nn.utils.fuse_conv_bn_eval(layer.conv,layer.bn)
                del layer.bn
                layer.forward = layer.forward_fuse
    head=model.model[-1];head.export=False;head.dynamic=True;head.stride=head.stride.to(device)
    return model


def neutral_boost(frame):
    """Improve dark grey body contrast without resizing or changing coordinates."""
    a=frame.astype(np.float32);s=cv2.cvtColor(frame,cv2.COLOR_BGR2HSV)[:,:,1].astype(np.float32)
    neutral=np.clip((115-s)/100,0,1)*np.clip((np.maximum(a[:,:,0],a[:,:,2])-a[:,:,1]+30)/55,0,1)
    return np.clip(a+neutral[:,:,None]*125,0,255).astype(np.uint8)


def detector_input(frame, size):
    height, width = frame.shape[:2]
    scale = min(size / width, size / height)
    resized_width = max(1, round(width * scale))
    resized_height = max(1, round(height * scale))
    x = (size - resized_width) // 2
    y = (size - resized_height) // 2
    image = np.full((size, size, 3), 114, np.uint8)
    image[y:y + resized_height, x:x + resized_width] = cv2.resize(
        frame, (resized_width, resized_height)
    )
    return image, scale, (x, y, x + resized_width, y + resized_height)


def tile_positions(extent,size):
    if extent<=size:return [0]
    result=list(range(0,extent-size+1,max(1,int(size*.75))))
    if result[-1]!=extent-size:result.append(extent-size)
    return result


def contour_region(c):
    pts = c.contour.astype(np.int32)
    x, y, w, h = cv2.boundingRect(pts)
    mask = np.zeros((h, w), np.uint8)
    cv2.fillPoly(mask, [pts - np.int32([x, y])], 1)
    return dict(mask=mask, offset=(x, y))

def _pixels_in_region(source, region):
    """Project a cropped source mask onto another crop without resizing."""
    x, y = region['offset']
    h, w = region['mask'].shape
    sx, sy = source['offset']
    mask = source['mask']
    sh, sw = mask.shape
    left, top = max(x, sx), max(y, sy)
    right, bottom = min(x+w, sx+sw), min(y+h, sy+sh)
    result = np.zeros((h, w), bool)
    if left < right and top < bottom:
        result[top-y:bottom-y, left-x:right-x] = mask[top-sy:bottom-sy, left-sx:right-sx] > 0
    return result


def estimate_inside_contours(proposals, candidates):
    """A disconnected detector mask may include a different animal."""
    from visible_measurement import _visible_runs
    from measurement import polyline_length

    aligned = []
    for p,c in zip(proposals, candidates, strict=True):
        mask = _pixels_in_region(contour_region(c), p) & (p['mask'] > 0)
        aligned.append(dict(offset=p['offset'], mask=mask))
    estimate_visible_segments(aligned, candidates)
    for p,c in zip(aligned,candidates):
        if (c.counted and c.reason == 'fragmented' and c.length_px is None
                and c.visible_path is None):
            # Remove narrow spurs only inside the retained island.
            clean = p['mask'].copy()
            for other,neighbor in zip(aligned,candidates):
                if neighbor is not c and neighbor.counted and intersection(p,other):
                    clean &= ~_pixels_in_region(other,p)
            for radius in (1,2,3):
                inner = cv2.erode(clean.astype(np.uint8),np.ones((3,3),np.uint8),
                                  iterations=radius,borderType=cv2.BORDER_CONSTANT,borderValue=0)
                if inner.sum() < .65*p['mask'].sum():
                    break
                piece = measure_mask(inner,p['offset'])
                if piece is not None and piece.length_px is not None:
                    runs = _visible_runs(piece.path,p['offset'],~clean)
                    if runs:
                        c.visible_path = max(runs,key=polyline_length)
                        c.visible_note = 'longest_visible_segment_overlap_excluded'
                        break
        if c.visible_path is None:
            continue
        # Quantisation repair in skeleton extraction may span a gap.
        runs = _visible_runs(c.visible_path,p['offset'],~p['mask'])
        if not runs:
            c.visible_path = c.visible_length_px = None
            c.visible_note = ''
        else:
            c.visible_path = max(runs,key=polyline_length)
            c.visible_length_px = polyline_length(c.visible_path)


def measure_confirmed_segments(candidates):
    """Report one visible segment inside both detections, never a full size."""
    from visible_measurement import _visible_runs
    from measurement import polyline_length

    regions = {}
    found = 0
    for i, c in enumerate(candidates):
        pair = getattr(c, '_visible_pair', None)
        if pair is None:
            continue
        del c._visible_pair
        if not c.counted or c.length_px is not None or c.visible_length_px is not None:
            continue
        region = contour_region(c)
        body = region['mask'] > 0
        common = body & _pixels_in_region(pair[0], region) & _pixels_in_region(pair[1], region)
        area = int(body.sum())
        if common.sum() < .65 * area:
            continue
        for j, neighbor in enumerate(candidates):
            if i == j or not neighbor.counted:
                continue
            if j not in regions:
                regions[j] = contour_region(neighbor)
            if intersection(region, regions[j]):
                common &= ~_pixels_in_region(regions[j], region)
        # Never sum pieces or bridge a gap filled by centreline smoothing.
        x, y = region['offset']
        minimum = max(8., .5 * max(common.shape))
        pieces = []
        count, labels, stats, _ = cv2.connectedComponentsWithStats(common.astype(np.uint8), 8)
        for label in range(1, count):
            if stats[label, cv2.CC_STAT_AREA] < max(20, area * .25):
                continue
            component = labels == label
            part = measure_mask(component, (x, y))
            # A jagged perimeter can leave a tiny loop in the skeleton.
            # Retry inside the shared pixels only, without filling gaps.
            if part is not None and part.reason == 'loop' and c.reason in ('dense_group_recheck', 'overlap', 'overlap_at_end', 'rotated_body_recheck'):
                for radius in (1, 2, 3):
                    inner = cv2.erode(component.astype(np.uint8), np.ones((3,3), np.uint8),
                                      iterations=radius, borderType=cv2.BORDER_CONSTANT, borderValue=0)
                    if inner.sum() < .65 * component.sum():
                        break
                    retry = measure_mask(inner, (x, y))
                    if retry is not None and retry.length_px is not None:
                        part = retry
                        break
            if part is None or part.length_px is None:
                continue
            for path in _visible_runs(part.path, (x, y), ~component):
                length = polyline_length(path)
                if length >= minimum:
                    pieces.append((length, path))
        if pieces:
            c.visible_length_px, c.visible_path = max(pieces, key=lambda item: item[0])
            c.visible_note = 'two_view_visible_segment_overlap_excluded'
            c.visible_width_px = None
            c.width_evaluated = True
            found += 1
    return found


def supported_crowded_body(view, contour, matches):
    """Check both flanks in the original pixels before counting a crowded mask."""
    (cx, cy), (width, height), angle = cv2.minAreaRect(contour.astype(np.float32))
    if width < height:
        angle += 90
        width, height = height, width
    if height < 6 or not 2.5 * height <= width <= 7 * height:
        return False
    x, y, w, h = cv2.boundingRect(contour)
    if min(x, y, view.shape[1]-x-w, view.shape[0]-y-h) < .25 * height:
        return False
    turns = {turn for turn, _, _ in matches}
    scales = {size for _, size, _ in matches}
    views = {(turn, size) for turn, size, _ in matches}
    strong = len(turns) >= 3 and len(scales) >= 3 and len(views) >= 5
    if len(turns) < 2 or (not strong and width < 4 * height):
        return False

    # Rotate just the local patch. Sample outside each side at a fraction
    # of the body's width, ignoring empty columns and narrow protrusions.
    matrix = cv2.getRotationMatrix2D((cx, cy), angle, 1)
    matrix[:, 2] += [width/2-cx, height-cy]
    patch = cv2.warpAffine(view, matrix, (int(width), int(2*height)),
                           borderMode=cv2.BORDER_REPLICATE)
    outline = cv2.transform(contour.astype(np.float32), matrix).astype(np.int32)
    mask = cv2.fillPoly(np.zeros(patch.shape[:2], np.uint8), [outline], 1)
    valid = mask.sum(axis=0) > .35 * height
    if not valid.any():
        return False
    hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)[mask > 0]
    # Limit recovery to dim bodies. Bright gaps between neighbours can
    # also have two strong edges and recurring segmentation votes.
    if np.median(hsv[:, 2]) > 120:
        return False
    if np.median(hsv[:, 1]) > (32 if strong else 18) or np.std(hsv[:, 2]) < 8:
        return False
    gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY).astype(np.int16)
    top = mask.argmax(axis=0)
    bottom = len(mask)-1-mask[::-1].argmax(axis=0)
    cols = np.arange(len(top))
    margin = max(2, int(.25 * height))
    middle = gray[(top+bottom)//2, cols]
    above = gray[np.maximum(top-margin, 0), cols]
    below = gray[np.minimum(bottom+margin, len(mask)-1), cols]
    supported = valid & (abs(above-middle) > 12) & (abs(below-middle) > 12)
    return bool(supported.mean() >= (.40 if strong else .55))


def hold_crowded_lengths(candidates):
    """Keep the count when a body overlaps one neighbour and ends beside another."""
    counted = [c for c in candidates if c.counted]
    if len(counted) < 3:
        return 0
    regions = {}
    held = 0
    for i, body in enumerate(counted):
        if body.length_px is None or body.path is None or not body.width_px:
            continue
        if i not in regions:
            regions[i] = contour_region(body)
        region = regions[i]
        area = cv2.countNonZero(region['mask'])
        if not area:
            continue
        # A contact along one side alone can be a pair of fully visible bodies.
        # Require a different neighbour close to a tip, at the animal's scale.
        tips = [tuple(map(float, p)) for p in body.path[[0, -1]]]
        contacts, near = set(), set()
        for j, other in enumerate(counted):
            if i == j:
                continue
            if j not in regions:
                regions[j] = contour_region(other)
            if intersection(region, regions[j]) >= .01 * area:
                contacts.add(j)
            if any(cv2.pointPolygonTest(other.contour.astype(np.float32), tip, True)
                   >= -.25 * body.width_px for tip in tips):
                near.add(j)
        if contacts and near and len(contacts | near) >= 2:
            body.path = body.length_px = body.width_px = None
            body.reason = 'overlap_at_end'
            held += 1
    return held


def strong_edge_seed(view, proposal, values):
    """Screen texture-vetoed whole-frame masks before a rotated second pass."""
    if proposal.get('source') != 'whole' or proposal['score'] < .9 or np.mean(values >= .5) < .35:
        return False
    h, w = view.shape[:2]
    l, t, r, b = proposal['box']
    horizontal = min(l, w-r) <= 3
    vertical = min(t, h-b) <= 3
    if horizontal == vertical:
        return False
    along, across = (r-l, b-t) if horizontal else (b-t, r-l)
    mask = proposal['mask']
    if not 2.5 * across <= along <= 12 * across or np.mean(mask > 0) < .45:
        return False
    geometry = measure_mask(mask, (l, t), view.shape)
    if geometry is None or geometry.reason != 'edge':
        return False
    hsv = cv2.cvtColor(view[t:b, l:r], cv2.COLOR_BGR2HSV)[mask > 0]
    return np.median(hsv[:, 1]) < 45 and np.median(hsv[:, 2]) >= 125


def _hold_feed(candidate):
    candidate.counted = False
    candidate.visible_length_px = candidate.visible_path = candidate.visible_width_px = None
    candidate.visible_note = ''
    candidate.reason = candidate.count_reason = 'possible_feed_fragment'


def hold_feed_fragments(view, candidates, *, scaled_capture=False):
    """Move likely feed fragments to review without erasing their contours."""
    counted = [c for c in candidates if c.counted]
    if len(counted) < 3:
        return 0
    boxes = [cv2.boundingRect(c.contour.astype(np.int32)) for c in counted]
    sizes = sorted(max(w, h) for _, _, w, h in boxes)
    typical = np.median(sizes)
    # Only small outliers can qualify. Compare each to the median of
    # its peers so that a crumb cannot depress its own reference size.
    other_size = np.median(sizes[1:])
    # Compare touching fragments against the colour of their neighbours.
    # The same brown feed can otherwise be split into a second apparent
    # animal beside a partially visible pale body after resizing.
    regions = []
    if scaled_capture:
        yellow = cv2.cvtColor(view, cv2.COLOR_BGR2LAB)[:, :, 2]
        for c in counted:
            region = contour_region(c)
            x, y = region['offset']
            h, w = region['mask'].shape
            neutral = np.mean(yellow[y:y+h, x:x+w][region['mask'] > 0] <= 128)
            regions.append((region, neutral))
    held = 0
    for i, (c, (x, y, w, h)) in enumerate(zip(counted, boxes)):
        partial = c.visible_length_px is not None
        if (c.reason != 'fragmented' or c.length_px is not None
                or c.width_px is not None):
            continue
        if scaled_capture and c.confidence is not None and c.confidence < .8:
            region, neutral = regions[i]
            if neutral < .2 and any(other >= .65 and intersection(region, neighbour)
                                    for neighbour, other in regions):
                _hold_feed(c)
                held += 1
                continue
        factor = 3 if scaled_capture and partial else 4
        if max(w, h) * factor > (other_size if partial else typical):
            continue
        points = c.contour.astype(np.int32)
        if partial:
            # A skeleton through a food crumb can look like a visible
            # segment. Protect confident or slender bodies at every angle.
            short, long = sorted(cv2.minAreaRect(points)[1])
            if (c.confidence is None or c.confidence >= .8 or short <= 0
                    or long >= 3 * short or cv2.contourArea(points) < .5 * short * long):
                continue
        elif cv2.contourArea(points) < .25 * max(w, h)**2:
            continue
        mask = np.zeros((h, w), np.uint8)
        cv2.fillPoly(mask, [points - np.int32([x, y])], 1)
        hsv = cv2.cvtColor(view[y:y+h, x:x+w], cv2.COLOR_BGR2HSV)
        hue, sat, value = hsv[mask > 0].T
        brown = (hue >= 5) & (hue <= 30) & (sat >= 45) & (value < 160)
        if np.mean(brown) < (.8 if partial else .65):
            continue
        _hold_feed(c)
        held += 1
    return held


def hold_dark_corners(view, candidates):
    """Exclude very dark unmeasured corner fragments such as tray fasteners."""
    height, width = view.shape[:2]
    margin = .015 * min(height, width)
    for c in candidates:
        if not c.counted or c.reason != 'edge' or c.length_px is not None:
            continue
        region = contour_region(c)
        x,y = region['offset']
        h,w = region['mask'].shape
        if max(min(x,width-x-w),min(y,height-y-h)) > margin:
            continue
        values = view[y:y+h,x:x+w].max(2)[region['mask'] > 0]
        if values.size and np.percentile(values,90) < 110:
            c.counted = False
            c.count_reason = 'dark_corner'
            c.visible_length_px = c.visible_path = c.visible_width_px = None


def hold_flat_edge_regions(view, candidates):
    """Retain broad broken masks over a smooth pale border for manual review."""
    height, width = view.shape[:2]
    short = min(width, height)
    radius = max(2, min(12, round(short / 200)))
    kernel = np.ones((2*radius+1, 2*radius+1), np.uint8)
    held = 0
    for c in candidates:
        if (not c.counted or c.reason != 'fragmented' or c.length_px is not None
                or c.width_px is not None):
            continue
        pts = c.contour.astype(np.int32)
        x, y, w, h = cv2.boundingRect(pts)
        if min(x, y, width-x-w, height-y-h) > .01 * short:
            continue
        # Protect slender bodies, regular contours and small edge fragments.
        minor, major = sorted(cv2.minAreaRect(pts)[1])
        if (minor < .1 * short or major > 3.5 * minor
                or cv2.contourArea(pts) >= .75 * cv2.contourArea(cv2.convexHull(pts))):
            continue
        left, top = max(0, x-radius-1), max(0, y-radius-1)
        patch = view[top:y+h+radius+1, left:x+w+radius+1]
        mask = np.zeros(patch.shape[:2], np.uint8)
        cv2.fillPoly(mask, [pts - np.int32([left, top])], 1)
        gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
        if np.median(gray[mask > 0]) < 140:
            continue
        # A real pale body may have little internal texture but still has
        # a distinct boundary. Only hold regions lacking both signals.
        contrast = cv2.morphologyEx(gray, cv2.MORPH_GRADIENT, kernel)
        boundary = cv2.morphologyEx(mask, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
        # Resizing can spread a background mask along the frame edge.
        # Require even weaker boundary evidence for an elongated mask.
        boundary_limit = 8 if major > 2.5 * minor else 12
        if (np.median(contrast[mask > 0]) >= 5 or not boundary.any()
                or np.median(contrast[boundary > 0]) > boundary_limit):
            continue
        c.counted = False
        c.visible_length_px = c.visible_path = c.visible_width_px = None
        c.visible_note = ''
        c.reason = c.count_reason = 'possible_flat_background'
        held += 1
    return held


def hold_rim_fragments(view, candidates):
    """Keep broken detections tracing a silver disc's rim available for review."""
    fragments = [c for c in candidates if c.counted and c.reason == 'fragmented']
    if not fragments:
        return 0
    hsv = cv2.cvtColor(view, cv2.COLOR_BGR2HSV)
    silver = ((hsv[:, :, 1] < 45) & (hsv[:, :, 2] > 100)).astype(np.uint8)
    outlines, _ = cv2.findContours(silver, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    held = 0
    for outline in outlines:
        if len(outline) < 80:
            continue
        center, radius = cv2.minEnclosingCircle(outline)
        if radius < 24 or cv2.contourArea(outline) < .85 * np.pi * radius**2:
            continue
        # A partially cropped rim can still form a long circular arc.
        distances = np.linalg.norm(outline[:, 0] - center, axis=1)
        if np.mean(np.abs(distances - radius) < .06 * radius) < .65:
            continue
        for candidate in fragments:
            if not candidate.counted:
                continue
            offsets = candidate.contour.reshape(-1, 2) - center
            distances = np.linalg.norm(offsets, axis=1)
            if np.mean((distances > .75 * radius) & (distances < 1.05 * radius)) < .95:
                continue
            # Require a substantial arc, so a small body near the coin survives.
            if np.max(np.ptp(offsets, axis=0)) < .65 * radius or np.median(distances) < .8 * radius:
                continue
            candidate.counted = False
            candidate.reason = candidate.count_reason = 'possible_coin_rim'
            held += 1
    return held


def review_clipped_tiles(view, clipped, existing, tile_size, *, scaled_capture=False):
    """Suggest outlines for rechecking. A cut mask alone cannot count a body."""
    if not clipped or (len(clipped) < 2 and not scaled_capture):
        return []
    light, _, yellow = cv2.split(cv2.cvtColor(view, cv2.COLOR_BGR2LAB))
    saturation = cv2.cvtColor(view, cv2.COLOR_BGR2HSV)[:, :, 1]
    visible = (light > 75) & (light < 226) & (saturation < 100)
    kernel_side = min(11, max(3, (tile_size // 40) | 1))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_side, kernel_side))
    neutral = cv2.morphologyEx((visible & (yellow <= 132)).astype(np.uint8), cv2.MORPH_CLOSE, kernel)
    stricter = cv2.morphologyEx((visible & (yellow <= 128)).astype(np.uint8), cv2.MORPH_CLOSE, kernel)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(neutral, connectivity=8)
    height, width = view.shape[:2]
    result = []
    for label, (x, y, w, h, area) in enumerate(stats[1:], 1):
        if (min(w, h) < 12 or max(w, h) < tile_size // 2 or not .30 <= area / (w * h) <= .85
                or x <= 1 or y <= 1 or x + w >= width - 1 or y + h >= height - 1):
            continue
        mask = labels[y:y+h, x:x+w] == label
        _, _, strict_stats, _ = cv2.connectedComponentsWithStats(
            (stricter[y:y+h, x:x+w] & mask).astype(np.uint8), connectivity=8
        )
        if len(strict_stats) < 2 or strict_stats[1:, cv2.CC_STAT_AREA].max() < .65 * area:
            continue
        axes = np.linalg.eigvalsh(np.cov(np.nonzero(mask)))
        if axes[-1] < 9 * max(1., axes[0]):
            continue
        region = {'mask': mask, 'offset': (x, y)}
        if any(intersection(region, p) > .25 * min(area, np.count_nonzero(p['mask'])) for p in existing):
            continue

        origins = set()
        coverage = np.zeros(mask.shape, dtype=bool)
        score = 0.
        for p in clipped:
            if intersection(region, p) < .08 * area:
                continue
            px, py = p['offset']
            ph, pw = p['mask'].shape
            left, top = max(px, x), max(py, y)
            right, bottom = min(px + pw, x + w), min(py + ph, y + h)
            coverage[top-y:bottom-y, left-x:right-x] |= p['mask'][top-py:bottom-py, left-px:right-px] > 0
            origins.add(p['tile_origin'])
            score = max(score, p['score'])
        covered = np.count_nonzero(coverage & mask)
        # Resampling may erase one of two cuts. For an elongated component
        # spanning a tile, let one cut request the two-view confirmation.
        single = (scaled_capture and len(origins) == 1 and score >= .5
                  and max(w, h) >= tile_size and covered >= .15 * area)
        if not single and (len(origins) < 2 or covered < .60 * area):
            continue
        candidate = contour_candidate(mask, (x, y), reason='tile_edge_review')
        candidate.confidence = min(.59, score)
        result.append(candidate)
    return result


def thin_recheck_seeds(proposals,limit=2):
    """Revisit thin, nearly connected uncertain bodies, not every pale object."""
    result=[]
    for p in sorted(proposals,key=lambda p:p['score'],reverse=True):
        if not .45<=p['score']<.6 or not 16<=max(p['mask'].shape)<=192:continue
        binary=(p['mask']>0).astype(np.uint8)
        _,_,stats,_=cv2.connectedComponentsWithStats(binary,8)
        area=int(binary.sum())
        if len(stats)<2 or stats[1:,cv2.CC_STAT_AREA].max()/max(1,area)<.97:continue
        ys,xs=np.nonzero(binary)
        eigenvalues=np.linalg.eigvalsh(np.cov(np.asarray([xs,ys],dtype=float)))
        if np.sqrt(eigenvalues[-1]/max(1.,eigenvalues[0]))<3:continue
        result.append(p)
        if len(result)>=limit:break
    return result


def use_capture_scale(view, proposals):
    """Limit automatic tile resizing to pale groups on brown feed in OBS captures."""
    if len(proposals) < 2:
        return False
    short = min(view.shape[:2])
    hsv = cv2.cvtColor(view, cv2.COLOR_BGR2HSV)
    hue, sat, val = cv2.split(hsv)
    feed = (hue >= 5) & (hue < 25) & (sat >= 50) & (val < 175)
    grid = (hue >= 20) & (hue <= 36) & (sat >= 50) & (val >= 140)
    if np.mean(feed) < .2 or np.mean(grid) >= .2:
        return False
    pale = 0
    for proposal in proposals:
        mask = proposal['mask']
        h, w = mask.shape
        if (proposal['score'] < .7 or not .18 * short <= max(w, h) <= .5 * short
                or not mask.any()):
            continue
        x, y = proposal['offset']
        saturation, brightness = np.median(hsv[y:y+h, x:x+w][mask > 0, 1:], axis=0)
        if saturation < 55 and brightness >= 100:
            pale += 1
            if pale >= 2:
                return True
    return False


def automatic_camera_roi(frame):
    """Recognise a dark, neutral OBS sidebar; keep plain camera inputs whole."""
    h,w=frame.shape[:2]
    if w<300:return (0,0,w,h)
    mx=frame.max(2);mn=frame.min(2)
    neutral=(mx<=60)&((mx.astype(np.int16)-mn)<=6)
    if neutral[:,:w//2].mean()>.3:return (0,0,w,h)
    profile=cv2.GaussianBlur(neutral.mean(0).astype(np.float32)[None],(31,1),0)[0]
    for x in range(int(w*.58),int(w*.88)):
        if profile[x:x+max(10,w//80)].mean()>.62 and neutral[:,x:].mean()>.50:
            return (0,0,max(1,x-4),h)
    return (0,0,w,h)


def resized_mask(logits, width, height, left, top, right, bottom):
    """Sample the box on the same half-pixel grid as a full linear resize."""
    if (right-left)*(bottom-top) > width*height//8:
        return cv2.resize(logits,(width,height))[top:bottom,left:right] > 0

    def axis(start, stop, source, target):
        pos = ((np.arange(start,stop)+.5)*(source/target)-.5).astype(np.float32)
        np.clip(pos,0,source-1,out=pos)
        lo = pos.astype(np.int32)
        return lo, np.minimum(lo+1,source-1), pos-lo.astype(np.float32)

    x,x1,fx = axis(left,right,logits.shape[1],width)
    y,y1,fy = axis(top,bottom,logits.shape[0],height)
    rows = logits[y[0]:y1[-1]+1]
    horizontal = rows[:,x]*(1-fx) + rows[:,x1]*fx
    values = horizontal[y-y[0]]*(1-fy[:,None]) + horizontal[y1-y[0]]*fy[:,None]
    return values > 0


def review_small_gaps(view, candidates, typical):
    """Only suggest residual patches near known bodies, never count or measure."""
    gray = cv2.cvtColor(view, cv2.COLOR_BGR2GRAY)
    occupied = np.zeros_like(gray)
    for c in candidates:
        if c.counted or c.count_reason == 'crowded_review':
            cv2.fillPoly(occupied,[c.contour.astype(np.int32)],1)
    def disk(fraction):
        side = 2*round(fraction*typical)+1
        return cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(side,side))
    background = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, disk(.275))
    residual = ((background-gray > 8) & (gray > 72) & (view.max(2)-view.min(2)<35)
                & (occupied == 0)).astype(np.uint8)
    opened = cv2.morphologyEx(residual,cv2.MORPH_OPEN,disk(.07))
    near = cv2.distanceTransform(1-occupied,cv2.DIST_L2,3)
    for contour in cv2.findContours(opened,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]:
        x,y,w,h = cv2.boundingRect(contour)
        if not .55*typical <= max(w,h) <= 1.75*typical:
            continue
        area = cv2.contourArea(contour)
        if not .075*typical**2 < area < .75*typical**2:
            continue
        if min(x,y,gray.shape[1]-x-w,gray.shape[0]-y-h) < .08*typical:
            continue
        if np.min(near[contour[:,0,1],contour[:,0,0]]) > .8*typical:
            continue
        from measurement import Candidate
        item = Candidate(contour,None,None,'low_confidence')
        item.count_reason = 'crowded_review'
        candidates.append(item)


class LocalInstanceSegmenter:
    def __init__(self,model_path=None,texture_model_path=None):
        import torch
        torch.set_num_threads(3)
        self.device='cuda' if torch.cuda.is_available() else 'cpu'
        self.model=load_detector(ensure_instance_model(model_path),self.device)
        self.model_sha256=MODEL_SHA256
        self.metadata={'model_version':'DSRI instances + group and border review v10',
                       'inference_threshold':.35,'pretrained':True,'model_source':'YOLOv8-DSRI / AGPL-3.0',
                       'measurement_status':'automatic_estimate','stages':'1-5; hatchling validation pending'}
        self.metadata['body_width_method']=WIDTH_METHOD
        self.last_info={}
        self.runtime_info={'device':self.device,'python_version':platform.python_version(),
                           'torch_version':str(torch.__version__),
                           'cuda_runtime_version':torch.version.cuda,
                           'gpu_name':torch.cuda.get_device_name() if self.device=='cuda' else None}
        self.texture_model_path=Path(texture_model_path) if texture_model_path else Path(__file__).parent/'models/kaiko_texture.pt'
        self.texture_model=None
        self.metadata['texture_veto_sha256']=(hashlib.sha256(self.texture_model_path.read_bytes()).hexdigest()
                                              if self.texture_model_path.is_file() else None)

    def predict(self,frame,size=960,confidence=.35):
        import torch
        h,w=frame.shape[:2]
        image,scale,(dx,dy,right_edge,bottom_edge)=detector_input(frame,size)
        # Reuse only identical model inputs. Identical padded pixels can still
        # have different source coordinates, so include the mapping as well.
        cache = getattr(self, '_frame_predictions', None)
        if cache is not None:
            key = (h,w,size,dx,dy,right_edge,bottom_edge,hashlib.sha256(image).digest())
            entry = cache.get(key)
            if entry is None:
                previous = getattr(self, '_previous', {}).get(key)
                if previous is not None and previous[0] <= confidence:
                    self._camera_hits += 1
                    entry = previous
                    cost = sum(p['mask'].nbytes for p in entry[1])
                    if self._cache_bytes + cost <= 32*1024*1024:
                        cache[key] = entry
                        self._cache_bytes += cost
            if entry is not None and entry[0] <= confidence:
                self._reused += 1
                return [dict(p,mask=p['mask'].copy()) for p in entry[1] if p['score'] > confidence]
            requested = confidence
            confidence = min(confidence, .25 if size in (416,512) else .35)
        tensor=torch.from_numpy(image[:,:,::-1].copy().transpose(2,0,1)[None]).to(self.device).float()/255
        with torch.inference_mode():
            output=self.model(tensor)
            prediction=output[0][0].T;proto=output[1][2][0]
            nc=self.model.model[-1].nc
            values=prediction.detach().cpu().numpy();scores=values[:,4:4+nc].max(1)
            selected=np.flatnonzero(scores>=confidence)
            if not len(selected):return []
            values=values[selected];scores=scores[selected]
            boxes=values[:,:4].copy();boxes[:,:2]-=boxes[:,2:]/2
            keep=np.asarray(cv2.dnn.NMSBoxes(boxes.tolist(),scores.tolist(),confidence,.65),dtype=int).reshape(-1)
            result=[]
            for i in keep:
                bx,by,bw,bh=boxes[i]
                x0,y0,x1,y1=np.asarray([bx-dx,by-dy,bx+bw-dx,by+bh-dy])/scale
                left,top=max(0,int(np.floor(x0))),max(0,int(np.floor(y0)))
                right,bottom=min(w,int(np.ceil(x1))),min(h,int(np.ceil(y1)))
                if right<=left or bottom<=top:continue
                coefficients=prediction[int(selected[i]),4+nc:]
                logits=(coefficients@proto.reshape(proto.shape[0],-1)).reshape(proto.shape[1:]).cpu().numpy()
                logits=cv2.resize(logits,(size,size))[dy:bottom_edge,dx:right_edge]
                mask=resized_mask(logits,w,h,left,top,right,bottom).astype(np.uint8)
                if mask.sum()<10:continue
                result.append({'mask':mask,'offset':(left,top),'score':float(scores[i]),
                               'box':(left,top,right,bottom),'source':'whole'})
            if cache is not None:
                cost = sum(p['mask'].nbytes for p in result)
                if cost + self._cache_bytes <= 32*1024*1024:
                    cache[key] = (confidence,result)
                    self._cache_bytes += cost
                    return [dict(p,mask=p['mask'].copy()) for p in result if p['score'] > requested]
                return [p for p in result if p['score'] > requested]
            return result

    def recheck_thin_bodies(self,view,proposals,probability,*,detailed=False):
        """Two matching contrast views may support a count; full length stays held.

        The original texture probabilities veto both views. Crops never move
        source coordinates, and additional objects in a crop are not accepted.
        """
        accepted = [p for p in proposals if counting_evidence(p)] if detailed else []
        pool = [p for p in proposals if not counting_evidence(p)] if detailed else proposals
        extras = []
        calls = 0
        seeds = thin_recheck_seeds(pool, limit=6 if detailed else 2)

        def shares_body(candidate, other):
            common = intersection(candidate, other)
            return common > .35 * min(np.count_nonzero(candidate['mask']),
                                      np.count_nonzero(other['mask']))
        height,width=view.shape[:2]
        for seed in seeds:
            sx,sy=seed['offset'];sh,sw=seed['mask'].shape
            if detailed:
                if any(shares_body(seed, p) for p in accepted + extras):
                    continue
            elif sx < 3 or sy < 3 or sx + sw > width - 3 or sy + sh > height - 3:
                continue
            side=384;cw,ch=min(side,width),min(side,height)
            left=int(np.clip(sx+sw/2-cw/2+cw/16,0,width-cw))
            top=int(np.clip(sy+sh/2-ch/2-ch/16,0,height-ch))
            original=view[top:top+ch,left:left+cw]
            boosted=neutral_boost(original)
            stronger=np.clip(original.astype(np.float32)+(boosted.astype(np.float32)-original)*1.5,0,255).astype(np.uint8)
            alternatives=[]
            for search in (boosted,stronger):
                calls+=1;matches=[]
                for p in self.predict(search,960,.6):
                    x0,y0,x1,y1=p['box']
                    if detailed:
                        # Reject artificial crop cuts while preserving real view edges.
                        if ((x0 < 2 and left > 0) or (y0 < 2 and top > 0)
                                or (x1 > cw - 2 and left + cw < width)
                                or (y1 > ch - 2 and top + ch < height)):
                            continue
                    elif x0 < 2 or y0 < 2 or x1 > cw - 2 or y1 > ch - 2:
                        continue
                    p={**p,'offset':(p['offset'][0]+left,p['offset'][1]+top)}
                    if detailed and any(shares_body(p, other) for other in accepted + extras):
                        continue
                    common=intersection(seed,p)
                    area=int(np.count_nonzero(p['mask']));seed_area=int(np.count_nonzero(seed['mask']))
                    if common/max(1,seed_area)<.7 or common/max(1,area+seed_area-common)<.65:continue
                    x,y=p['offset'];h,w=p['mask'].shape
                    if np.median(probability[y:y+h,x:x+w][p['mask']>0])<.5:continue
                    sat=cv2.cvtColor(view[y:y+h,x:x+w],cv2.COLOR_BGR2HSV)[:,:,1]
                    if (sat[p['mask']>0]<110).mean()<.65:continue
                    matches.append(p)
                alternatives.append(max(matches,key=lambda p:p['score']) if matches else None)
            a,b=alternatives
            if a is None or b is None:continue
            common=intersection(a,b)
            if common/max(1,int(np.count_nonzero(a['mask']))+int(np.count_nonzero(b['mask']))-common)<.8:continue
            for p in alternatives:
                extras.append({**p,'source':'small_tile','full_length_hold':'rechecked_body',
                               'count_evidence':'two_contrast_views_and_original_texture'})
        return extras,{'thin_recheck_seeds':len(seeds),'thin_recheck_views':calls,
                       'thin_recheck_matches':len(extras)//2}

    def recheck_tile_review(self, view, review, probability, existing):
        """Ask the detector to confirm a recovered outline without estimating length."""
        x, y, w, h = cv2.boundingRect(review.contour.astype(np.int32))
        mask = np.zeros((h, w), np.uint8)
        cv2.fillPoly(mask, [review.contour.astype(np.int32) - [x, y]], 1)
        if np.median(probability[y:y+h, x:x+w][mask > 0]) < .5:
            return None, None, 0
        seed = {'mask': mask, 'offset': (x, y)}
        height, width = view.shape[:2]
        margin_x, margin_y = round(.85 * w), round(.22 * h)
        left, top = max(0, x - margin_x), max(0, y - margin_y)
        right, bottom = min(width, x + w + margin_x), min(height, y + h + margin_y)
        seed_area = np.count_nonzero(mask)

        def render(start, stop, muted=False):
            crop = view[start:stop, left:right]
            yellow = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB)[:, :, 2].astype(np.float32)
            strength = np.clip((140 - yellow) / 12, 0, 1)[:, :, None]
            source = crop.astype(np.float32)
            pixels = (100 + (source - 100) * strength if muted
                      else source * (.33 + .67 * strength))
            return np.rint(pixels).astype(np.uint8)

        def confirm(image, start, stop, turn, *, wide=False):
            if turn:
                image = np.ascontiguousarray(np.rot90(image, 3))
            matches = []
            for proposal in self.predict(image, 384, .70 if wide else .60):
                x0, y0, x1, y1 = proposal['box']
                ih, iw = image.shape[:2]
                if x0 < 2 or y0 < 2 or x1 > iw - 2 or y1 > ih - 2:
                    continue
                if turn:
                    body = np.rot90(proposal['mask'])
                    offset = (left + y0, stop - x1)
                else:
                    body = proposal['mask']
                    offset = (left + x0, start + y0)
                area = np.count_nonzero(body)
                placed = {'mask': body, 'offset': offset, 'score': proposal['score']}
                common = intersection(placed, seed)
                agreement = common / (seed_area + area - common)
                if agreement < (.80 if wide else .70):
                    continue
                if any(intersection(placed, p) > .25 * min(area, np.count_nonzero(p['mask']))
                       for p in existing):
                    continue
                matches.append((agreement, placed))
            if matches:
                return max(matches, key=lambda item: (item[0], item[1]['score']))[1]

        def agrees(a, b):
            common = intersection(a, b)
            union = np.count_nonzero(a['mask']) + np.count_nonzero(b['mask']) - common
            return common >= .80 * union

        first = confirm(render(top, bottom), top, bottom, False)
        if first is None:
            return None, None, 1
        second = confirm(render(top, bottom, muted=True), top, bottom, True)
        calls = 2
        if second is None:
            # A tight crop can lose context after rotation. Retry only if the
            # larger window adds context and both orientations support the seed.
            margin = round(.85 * h)
            start, stop = max(0, y - margin), min(height, y + h + margin)
            if stop - start < 1.25 * (bottom - top) or first['score'] < .70:
                return None, None, calls
            wide = render(start, stop)
            straight = confirm(wide, start, stop, False, wide=True)
            if straight is None or not agrees(first, straight):
                return None, None, 3
            second = confirm(wide, start, stop, True, wide=True)
            if second is None or not agrees(first, second):
                return None, None, 4
            first = straight
            calls = 4
        if not agrees(first, second):
            return None, None, calls
        candidate = contour_candidate(first['mask'], first['offset'], reason='rechecked_body')
        candidate.confidence = min(first['score'], second['score'])
        candidate.counted = True
        candidate.count_reason = 'tile_edge_recheck'
        return candidate, first, calls

    def recheck_dark_bodies(self, view, probability, existing):
        """Look for small dark larvae on light, neutral surfaces."""
        gray = cv2.cvtColor(view, cv2.COLOR_BGR2GRAY)
        saturation = cv2.cvtColor(view, cv2.COLOR_BGR2HSV)[:, :, 1]
        if np.mean((gray >= 120) & (saturation < 55)) < .5 or not np.any(gray < 110):
            return [], 0

        inverted = cv2.cvtColor(255 - gray, cv2.COLOR_GRAY2BGR)
        seeds = []
        for proposal in self.predict(inverted, 960, .6):
            mask = proposal['mask']
            x, y = proposal['offset']
            h, w = mask.shape
            if max(w, h) > .22 * min(gray.shape) or not mask.any():
                continue
            body = mask > 0
            if (np.median(gray[y:y+h, x:x+w][body]) >= 110
                    or np.median(saturation[y:y+h, x:x+w][body]) >= 55
                    or np.median(probability[y:y+h, x:x+w][body]) < .8):
                continue
            geometry = measure_mask(mask, (x, y), view.shape, minimum_aspect=4.)
            if geometry is not None and geometry.length_px is not None:
                seeds.append(proposal)
        if not seeds:
            return [], 1

        return self.confirm_rotated_masks(inverted, seeds, existing, 'dark_body_recheck')

    def supplement_dark_group(self, view, probability, candidates):
        # Two dark animals establish the presence of a group. The additional
        # search cannot promote a food/rim hold or duplicate any review region.
        protected = []
        dark = 0
        for c in candidates:
            region = contour_region(c)
            protected.append(region)
            if not c.counted:
                continue
            x, y = region['offset']
            h, w = region['mask'].shape
            if max(h, w) > .22 * min(view.shape[:2]):
                continue
            values = cv2.cvtColor(view[y:y+h, x:x+w], cv2.COLOR_BGR2GRAY)
            if np.median(values[region['mask'] > 0]) < 110:
                dark += 1
        if dark < 2:
            return [], 0
        return self.recheck_local_contrast(view, probability, protected, supplement=True)

    def recheck_local_contrast(self, view, probability, existing, *, supplement=False):
        """Look for small dark larvae, with stronger local evidence in mixed scenes."""
        gray = cv2.cvtColor(view, cv2.COLOR_BGR2GRAY)
        saturation = cv2.cvtColor(view, cv2.COLOR_BGR2HSV)[:, :, 1]
        short = min(gray.shape)
        if short < 160 or not np.any(gray < 90):
            return [], 0
        neutral = np.mean((gray >= 120) & (saturation < 55)) >= .5
        if neutral:
            source = gray
            size = round(short / 24) | 1
        else:
            # Emphasize cool dark bodies against green leaves. Use
            # signed differences so blue highlights cannot wrap around.
            blue, green, red = cv2.split(view.astype(np.float32))
            foliage = (green - blue > 20) & (green - red > 10)
            if np.mean(foliage) < .1:
                return [], 0
            source = 2 * green - blue
            size = round(short / 40) | 1
        if supplement:
            # A narrower background filter suppresses broad shadows and food.
            size = round(short / 31) | 1
        # Bound the cost of the elliptical filter for high-resolution stills.
        size = min(size, 51)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
        contrast = cv2.morphologyEx(source, cv2.MORPH_BLACKHAT, kernel)
        if contrast.max() < 30:
            return [], 0
        enhanced = cv2.normalize(contrast, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)
        image = cv2.cvtColor(enhanced, cv2.COLOR_GRAY2BGR)
        seeds = []
        threshold = .6 if supplement else .8
        for proposal in self.predict(image, 960, threshold):
            mask = proposal['mask']
            x, y = proposal['offset']
            h, w = mask.shape
            if max(w, h) > .22 * short or not mask.any():
                continue
            body = mask > 0
            level = np.median(gray[y:y+h, x:x+w][body])
            if supplement:
                if (level >= 110 or np.median(probability[y:y+h, x:x+w][body]) < .8
                        or max(w,h) < .04 * short):
                    continue
                pad = size // 2
                x0, y0 = max(0, x-pad), max(0, y-pad)
                patch = gray[y0:y+h+pad, x0:x+w+pad]
                local = np.zeros_like(patch)
                local[y-y0:y-y0+h, x-x0:x-x0+w] = body
                ring = cv2.dilate(local, kernel) > local
                if not ring.any() or np.median(patch[ring]) - level < (40 if neutral else 20):
                    continue
                rect = cv2.minAreaRect(cv2.findNonZero(mask.astype(np.uint8)))
                width, length = sorted(rect[1])
                if width <= 0 or length < (3. if neutral else 2.5) * width:
                    continue
            elif level >= 90:
                continue
            if neutral:
                if (np.median(saturation[y:y+h, x:x+w][body]) >= (65 if supplement else 55)
                        or np.median(probability[y:y+h, x:x+w][body]) < .8):
                    continue
            else:
                # Check the immediate surroundings in the original image.
                # Leaf veins, holes and shadows also respond to black-hat.
                if np.median(saturation[y:y+h, x:x+w][body]) >= 100:
                    continue
                pad = size // 2
                x0, y0 = max(0, x-pad), max(0, y-pad)
                region = view[y0:y+h+pad, x0:x+w+pad]
                local = np.zeros(region.shape[:2], np.uint8)
                local[y-y0:y-y0+h, x-x0:x-x0+w] = body
                ring = cv2.dilate(local, kernel) > local
                if not ring.any():
                    continue
                b, g, r = np.median(region[ring], axis=0)
                db, dg, _ = np.median(region[local > 0], axis=0)
                if g - b < 20 or g - r < 10 or g - dg < 25 or (g - b) - (dg - db) < 15:
                    continue
            geometry = measure_mask(mask, (x, y), view.shape, minimum_aspect=4.)
            if geometry is not None and geometry.length_px is not None:
                seeds.append(proposal)

        if not seeds:
            return [], 1
        added, calls = self.confirm_rotated_masks(image, seeds, existing, 'local_contrast_recheck',
                                               confidence=threshold, min_iou=.85 if neutral or not supplement else .8)
        # The texture model is unreliable on leaves. Require a second
        # separate body with its own rotated confirmation on that background.
        if not neutral and not supplement and len(added) < 2:
            return [], calls
        return added, calls

    def confirm_rotated_masks(self, image, seeds, existing, reason, confidence=.6, min_iou=.75):
        rotated = cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE)
        confirmations = []
        for proposal in self.predict(rotated, 960, confidence):
            _, y, right, _ = proposal['box']
            confirmations.append({'mask': np.rot90(proposal['mask']),
                                  'offset': (y, image.shape[0] - right), 'score': proposal['score']})

        # Shadows and food can look like larvae after enhancement. Keep only
        # stable masks, and never infer head or tail from the enhanced image.
        added = []
        protected = list(existing)
        for seed in seeds:
            area = np.count_nonzero(seed['mask'])
            if any(intersection(seed, p) > .25 * min(area, np.count_nonzero(p['mask']))
                   for p in protected):
                continue
            for other in confirmations:
                common = intersection(seed, other)
                union = area + np.count_nonzero(other['mask']) - common
                if common < min_iou * union or max(seed['score'], other['score']) < .75:
                    continue
                candidate = contour_candidate(seed['mask'], seed['offset'], reason=reason)
                candidate.confidence = min(seed['score'], other['score'])
                candidate.counted = True
                candidate.count_reason = reason
                added.append(candidate)
                protected.append(seed)
                break
        return added, 2

    def rotated_proposals(self, view, turn, cache):
        """Share whole-image quarter/half turns within this frame only."""
        if turn not in cache:
            height, width = view.shape[:2]
            rotated = np.ascontiguousarray(np.rot90(view, -turn))
            placed = []
            for p in self.predict(rotated, 960, .5):
                _, top, right, bottom = p['box']
                offset = (top, height-right) if turn == 1 else (width-right, height-bottom)
                placed.append(dict(offset=offset, mask=np.rot90(p['mask'], turn), score=p['score']))
            cache[turn] = placed
        return cache[turn]

    def recheck_large_bodies(self, view, candidates):
        """Fit large larvae into a smaller input and verify with a rotated view."""
        protected = [(c, contour_region(c)) for c in candidates]
        seeds = []
        for seed in self.predict(view, 640, .65):
            mask = seed['mask']
            area = np.count_nonzero(mask)
            if not area:
                continue
            x, y = seed['offset']
            h, w = mask.shape
            if max(w, h) < .1 * min(view.shape[:2]):
                continue
            overlaps = []
            for prior, region in protected:
                common = intersection(seed, region)
                other_area = np.count_nonzero(region['mask'])
                if common > .2 * min(area, other_area):
                    overlaps.append((prior, common / (area + other_area - common)))
            if len(overlaps) > 1:
                continue
            review = None
            if overlaps:
                review, agreement = overlaps[0]
                if review.counted or review.reason != 'low_confidence' or agreement < .65:
                    continue
            hsv = cv2.cvtColor(view[y:y+h, x:x+w], cv2.COLOR_BGR2HSV)[mask > 0]
            if np.median(hsv[:, 1]) >= 85 or np.median(hsv[:, 2]) < 85:
                continue
            geometry = measure_mask(mask, (x, y), view.shape, minimum_aspect=3.5)
            if geometry is not None and geometry.length_px is not None:
                seeds.append((seed, review))
        if not seeds:
            return 0, 1

        check = cv2.rotate(neutral_boost(view), cv2.ROTATE_90_CLOCKWISE)
        confirmations = []
        for p in self.predict(check, 640, .65):
            _, top, right, _ = p['box']
            confirmations.append(dict(offset=(top, view.shape[0]-right),
                                      mask=np.rot90(p['mask']), score=p['score']))
        accepted = []
        for seed, review in seeds:
            area = np.count_nonzero(seed['mask'])
            if (review is not None and review.counted) or any(
                    intersection(seed, p) > .2 * min(area, np.count_nonzero(p['mask']))
                    for p in accepted):
                continue
            for other in confirmations:
                common = intersection(seed, other)
                union = area + np.count_nonzero(other['mask']) - common
                if common < .75 * union or max(seed['score'], other['score']) < .8:
                    continue
                candidate = contour_candidate(seed['mask'], seed['offset'], reason='large_body_recheck')
                candidate.counted = True
                candidate.confidence = min(seed['score'], other['score'])
                candidate.count_reason = candidate.reason
                if review is None:
                    candidates.append(candidate)
                else:
                    review.contour = candidate.contour
                    review.confidence = candidate.confidence
                    review.reason = review.count_reason = candidate.reason
                    review.counted = True
                accepted.append(seed)
                break
        return len(accepted), 2

    @staticmethod
    def _contrast_views(view, hsv, counted):
        """Select a search from observed colours and sizes, without assuming an instar."""
        height, width = view.shape[:2]
        short = min(height, width)
        pale = dark = 0
        for c in counted:
            region = contour_region(c)
            x, y = region['offset']
            mask = region['mask']
            h, w = mask.shape
            if x < 0 or y < 0 or y+h > height or x+w > width:
                continue
            colors = hsv[y:y+h, x:x+w][mask > 0]
            saturation, value = np.median(colors[:, 1:], axis=0)
            if .09 * short <= max(w, h) <= .5 * short and saturation < 80 and value >= 85:
                pale += 1
            if max(w, h) <= .22 * short and value < 120:
                dark += 1

        hue, sat, val = cv2.split(hsv)
        yellow = np.mean((hue >= 20) & (hue <= 36) & (sat >= 50) & (val >= 140))
        foliage = np.mean((hue >= 35) & (hue <= 90) & (sat >= 45)) >= .25
        small = dark >= 2 and dark >= .6 * len(counted)
        if small:
            gray = cv2.cvtColor(view, cv2.COLOR_BGR2GRAY)
            if not foliage and np.mean((gray >= 120) & (sat < 55)) < .5:
                return [], None, False
            blue, green, red = cv2.split(view.astype(np.float32))
            size = min(51, round(short / (40 if foliage else 24)) | 1)
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
            sources = (2*green - blue, 3*green - blue - red) if foliage else (gray, blue)
            images = [cv2.morphologyEx(src, cv2.MORPH_BLACKHAT, kernel) for src in sources]
            views = [(src, 640 if foliage or i == 0 else 768, turn)
                     for i, src in enumerate(images) for turn in (False, True)]
        elif yellow >= .2 and 3 <= pale <= 10 and pale >= .6 * len(counted):
            gray = None
            # Suppress the yellow rearing grid without saturating the pale bodies.
            blue, green, red = cv2.split(view.astype(np.float32))
            neutral = blue - np.abs(green - blue) - np.abs(red - blue)
            views = [(neutral, 512, False), (blue, 768, True),
                     (neutral, 768, False), (2*blue - green, 640, True)]
        else:
            return [], None, False
        return views, gray, foliage

    @staticmethod
    def _contrast_shape(seed, hsv, gray, foliage, *, paired=False):
        height, width = hsv.shape[:2]
        short = min(height, width)
        x, y = seed['offset']
        mask = seed['mask']
        h, w = mask.shape
        margin = min(x, y, width-x-w, height-y-h)
        # Near a tray wall require stronger support and keep the body count-only.
        if margin < 0 or (margin < 4 and (gray is not None or (not paired and seed['score'] < .9))):
            return False
        minor, major = sorted(cv2.minAreaRect(cv2.findNonZero(mask))[1])
        if minor < .01 * short:
            return False
        saturation, value = np.median(hsv[y:y+h, x:x+w][mask > 0, 1:], axis=0)
        if gray is not None:
            if (major < (2.8 if foliage else 4.) * minor or major > .2 * short
                    or saturation > 100 or value > (170 if foliage else 110)):
                return False
            radius = max(2, round(short / 80))
            kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*radius+1, 2*radius+1))
            x0, y0 = max(0, x-radius), max(0, y-radius)
            patch = gray[y0:y+h+radius, x0:x+w+radius]
            body = np.zeros_like(patch)
            body[y-y0:y-y0+h, x-x0:x-x0+w] = mask
            ring = cv2.dilate(body, kernel) > body
            if not ring.any() or np.median(patch[ring]) - np.median(patch[body > 0]) < 20:
                return False
        elif (minor < .02 * short or major < (1.8 if paired else 2) * minor
              or major < (.15 if paired else .12) * short
              or saturation > 60 or value < 90):
            return False
        return True

    def recheck_contrast_group(self, view, candidates):
        """Check the original four views first and preserve their decisions."""
        height, width = view.shape[:2]
        short = min(height, width)
        counted = [c for c in candidates if c.counted]
        if short < 320 or len(counted) < 2:
            return 0, 0
        hsv = cv2.cvtColor(view, cv2.COLOR_BGR2HSV)
        views, gray, foliage = self._contrast_views(view, hsv, counted)
        if not views:
            return 0, 0
        evidence = []
        calls = self._collect_contrast_views(views, height, evidence)
        if calls < len(views):
            return 0, calls
        found = self._accept_contrast(evidence, views, hsv, gray, foliage, candidates)
        if gray is None and len(counted) + found >= 5:
            extra = [(src, size, not turn) for src, size, turn in views]
            calls += self._collect_contrast_views(extra, height, evidence, start=len(views))
            if calls == len(views) + len(extra):
                found += self._accept_contrast(evidence, views + extra, hsv, gray, foliage,
                                               candidates, paired=True)
        return found, calls

    def _collect_contrast_views(self, views, height, evidence, start=0):
        for index, (source, size, turn) in enumerate(views, start):
            if np.ptp(source) < 30:
                return index - start
            image = cv2.normalize(source, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)
            if turn:
                image = cv2.rotate(image, cv2.ROTATE_90_CLOCKWISE)
            proposals = self.predict(cv2.cvtColor(image, cv2.COLOR_GRAY2BGR), size, .55)
            if not proposals and not start:
                return index + 1
            for p in proposals:
                if turn:
                    _, top, right, _ = p['box']
                    p = dict(mask=np.ascontiguousarray(np.rot90(p['mask'])),
                             offset=(top, height-right), score=p['score'])
                # Compare the same outer contour that will be drawn and counted.
                candidate = contour_candidate(p['mask'], p['offset'])
                if candidate is None:
                    continue
                region = contour_region(candidate)
                area = cv2.countNonZero(region['mask'])
                if area < .8 * np.count_nonzero(p['mask']):
                    continue
                region['score'] = p['score']
                region['source_mask'] = dict(mask=p['mask'], offset=p['offset'])
                evidence.append((index, region, area))

        return len(views)

    def _accept_contrast(self, evidence, views, hsv, gray, foliage, candidates, *, paired=False):
        height, width = hsv.shape[:2]
        short = min(height, width)
        protected = [(c, contour_region(c)) for c in candidates]
        found = 0
        for origin, seed, area in sorted(evidence, key=lambda item: -item[1]['score']):
            if seed['score'] < (.7 if gray is not None else .85):
                break
            if not self._contrast_shape(seed, hsv, gray, foliage, paired=paired):
                continue
            if paired:
                # The complementary search checks long, neutral bodies on yellow grids.
                x, y = seed['offset']
                h, w = seed['mask'].shape
                major = max(cv2.minAreaRect(cv2.findNonZero(seed['mask']))[1])
                near_edge = min(x, y, width-x-w, height-y-h) < max(4, .02 * major)
            votes = {}
            partner = None
            for index, p, other_area in evidence:
                common = intersection(seed, p)
                if common >= (.65 if paired else .70) * (area + other_area - common):
                    votes[index] = max(votes.get(index, 0.), p['score'])
                    if (views[index][2] != views[origin][2]
                            and (partner is None or p['score'] > partner['score'])):
                        partner = p
            if paired:
                # Each transformation votes once. Require support at both angles,
                # including a matching pair for the same channel and resolution.
                turns = sum(views[k][2] for k in votes)
                if (len(votes) < 5 or min(turns, len(votes)-turns) < 2
                        or sum(score >= .75 for score in votes.values()) < 2
                        or not any(k in votes and k+4 in votes for k in range(4))):
                    continue
            elif len(votes) != len(views):
                continue

            review = None
            for prior, region in protected:
                common = intersection(seed, region)
                if not common:
                    continue
                other_area = np.count_nonzero(region['mask'])
                if common <= .25 * min(area, other_area):
                    continue
                if (prior.counted or prior.reason != 'low_confidence' or review is not None
                        or prior.length_px is not None or prior.visible_length_px is not None
                        or prior.width_px is not None or prior.visible_width_px is not None
                        or common < .5 * (area + other_area - common)):
                    break
                review = prior
            else:
                if paired and review is None and (near_edge or major < .30 * short):
                    continue
                body = contour_candidate(seed['mask'], seed['offset'], reason='local_contrast_recheck')
                body.counted = True
                body.count_reason = 'contrast_group_recheck'
                if partner is not None:
                    body._visible_pair = seed['source_mask'], partner['source_mask']
                body.confidence = min(votes.values())
                if review is None:
                    candidates.append(body)
                else:
                    candidates[next(i for i, c in enumerate(candidates) if c is review)] = body
                    protected = [(c, r) for c, r in protected if c is not review]
                protected.append((body, seed))
                found += 1
        return found

    def recover_dense_consensus(self, view, candidates, context):
        """Recover crowded bodies by independent scale and orientation votes."""
        counted = [c for c in candidates if c.counted]
        height, width = view.shape[:2]
        short = min(height, width)
        # In badly occluded groups, several views can repeat the same merged mask.
        crowded = sum(c.length_px is not None for c in counted)*2 < len(counted)
        if len(counted) < 12:
            return 0, 0
        typical = np.median([max(cv2.boundingRect(c.contour)[2:]) for c in counted])
        if typical < (.08 if crowded else .12) * short:
            return 0, 0
        regions = [(c, contour_region(c)) for c in candidates]
        votes = []
        outlines = []
        modes = [(512, 0), (640, 0), (416, 2), (512, 2), (768, 1), (960, 1), (416, 1), (960, 0)]
        # Retain letterbox context for a second alignment of the detector grid.
        passes = [(view, size, turn) for size,turn in modes]
        if context.shape != view.shape:
            passes = [(context if (size,turn) in ((416,2),(768,1)) else view,size,turn)
                      for size,turn in modes]
            passes.append((context,960,1))
        if crowded:
            # Recheck low-contrast larvae under local changes in illumination.
            light = cv2.createCLAHE(clipLimit=2.,tileGridSize=(8,8)).apply(cv2.cvtColor(view,cv2.COLOR_BGR2GRAY))
            enhanced = cv2.cvtColor(light,cv2.COLOR_GRAY2BGR)
            base = 960 if typical < .14*short else 640
            bright = np.clip((view.astype(np.float32)-110)*1.35+155,0,255).astype(np.uint8)
            passes = [(src, size, turn) for src in (view, enhanced)
                      for size,turn in ((base,0),(base,1),(base-128,2),(base-128,3))]
            passes.extend((bright,base+96,turn) for turn in range(4))
            if typical >= .14*short:
                passes.extend((view,size,turn) for size,turn in
                              ((416,1),(416,3),(640,2),(768,2),(416,0)))
        for source, size, turn in passes:
            height, width = source.shape[:2]
            image = np.ascontiguousarray(np.rot90(source, -turn))
            for pred in self.predict(image, size, .35):
                left, top, right, bottom = pred['box']
                x, y = [(left, top), (top, height-right), (width-right, height-bottom), (width-bottom,left)][turn]
                mask = np.ascontiguousarray(np.rot90(pred['mask'], turn))
                h, w = mask.shape
                if y+h > view.shape[0] or x+w > view.shape[1]:
                    continue
                area = np.count_nonzero(mask)
                if not (.5*typical <= max(w,h) <= (1.85 if crowded else 1.65)*typical and area > 0):
                    continue
                thickness = area / max(w,h)
                if not .013*short <= thickness <= (.52 if crowded else .42)*max(w,h):
                    continue
                minor, major = sorted(cv2.minAreaRect(cv2.findNonZero(mask.astype(np.uint8)))[1])
                if minor < .012*short or major < (1.6 if crowded else 2.5)*minor:
                    continue
                p = dict(mask=mask, offset=(x,y), score=pred['score'])
                if pred['score'] >= .7:
                    outlines.append((turn, p, area))
                if any(intersection(p,r) > .20*min(area,np.count_nonzero(r['mask']))
                       for c,r in regions if c.counted or c.reason != 'low_confidence'):
                    continue
                colors = cv2.cvtColor(view[y:y+h,x:x+w], cv2.COLOR_BGR2HSV)[mask>0]
                if np.median(colors[:,1]) > 60 or np.median(colors[:,2]) < (60 if crowded else 90):
                    continue
                votes.append((turn, size, p, area))

        added = 0
        for turn, size, seed, area in sorted(votes, key=lambda v:-v[2]['score']):
            x,y = seed['offset']
            h,w = seed['mask'].shape
            if crowded and max(min(x,view.shape[1]-x-w),min(y,view.shape[0]-y-h)) < .02*short:
                patch = view[y:y+h,x:x+w][seed['mask']>0]
                if typical < .14*short or np.median(patch) < 105 or max(w,h) < 2*min(w,h):
                    continue
            if seed['score'] < .55:
                break
            matches = []
            for angle, scale, other, mass in votes:
                common = intersection(seed, other)
                if common >= (.52 if crowded else .62)*(area+mass-common):
                    matches.append((angle,scale,other))
            if len(set((a,b) for a,b,_ in matches)) < (2 if crowded else 3) or len({a for a,b,p in matches}) < 2:
                continue
            review = None
            duplicates = []
            for c,r in regions:
                common = intersection(seed,r)
                mass = np.count_nonzero(r['mask'])
                if common <= .20*min(area,mass):
                    continue
                if (crowded and review is not None and not c.counted and c.reason == 'low_confidence'
                        and common >= .45*(area+mass-common)):
                    duplicates.append(c)
                    continue
                if (c.counted or c.reason != 'low_confidence' or review is not None
                        or (common < .45*(area+mass-common) and not (crowded and common >= .85*mass and common >= .30*area and seed['score'] >= .75))):
                    break
                review = c
            else:
                if sum(p['score'] >= (.36 if crowded else .5) for _,_,p in matches) < 2:
                    continue
                body = contour_candidate(seed['mask'], seed['offset'], reason='dense_group_recheck')
                def agreement(p):
                    common = intersection(seed,p)
                    return common / (area + np.count_nonzero(p['mask']) - common)
                body._visible_pair = seed, max((p for a,b,p in matches if a != turn), key=agreement)
                body.counted = not crowded or (
                    max(w, h) >= .8 * typical and supported_crowded_body(view, body.contour, matches)
                )
                body.count_reason = body.reason if body.counted else 'crowded_review'
                if crowded and body.counted:
                    # The flanks confirm presence only, never a path through a crossing.
                    body.count_reason = 'crowded_count_only'
                    del body._visible_pair
                body.confidence = seed['score']
                if review is not None:
                    for duplicate in duplicates:
                        candidates[:] = [c for c in candidates if c is not duplicate]
                        regions = [(c,r) for c,r in regions if c is not duplicate]
                    candidates[next(i for i,c in enumerate(candidates) if c is review)] = body
                    regions = [(c,r) for c,r in regions if c is not review]
                else:
                    candidates.append(body)
                regions.append((body,seed))
                added += int(body.counted)
        # Reuse independent detections even when the original length is
        # vetoed later for contact with another animal. Never restore a full length.
        for c, region in regions:
            if not c.counted or c.visible_length_px is not None or c.count_reason == 'crowded_count_only':
                continue
            area = np.count_nonzero(region['mask'])
            support = {}
            for turn, p, mass in outlines:
                common = intersection(p, region)
                iou = common / (mass + area - common)
                if iou >= .72 and (turn not in support or iou > support[turn][0]):
                    support[turn] = (iou, p)
            if len(support) >= 2:
                best = sorted(support.values(), key=lambda item: -item[0])
                c._visible_pair = best[0][1], best[1][1]
        # Weak rim detections are review-only. Two different views must
        # agree even for review, and a counted mask always has priority.
        if crowded:
            if typical < .14*short:
                review_small_gaps(view,candidates,typical)
            return added, len(passes)
        edge_views = self.edge_review(view, candidates, regions, typical)
        self.review_occlusions(view, candidates, typical)
        return added, len(passes) + edge_views

    @staticmethod
    def review_occlusions(view, candidates, typical):
        """Flag exposed pieces around crossings. Do not infer a hidden path."""
        if typical < 100:
            return 0
        occupied = np.zeros(view.shape[:2], np.uint8)
        for c in candidates:
            cv2.fillPoly(occupied, [c.contour.astype(np.int32)], 1)
        gray = cv2.cvtColor(view, cv2.COLOR_BGR2GRAY)
        radius = max(3, round(.24*typical))
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*radius+1,)*2)
        background = cv2.dilate(gray, kernel)
        residual = ((background-gray > 30) & (gray > 70)
                    & (view.max(2)-view.min(2) < 30) & (occupied == 0))
        size = 2*max(2, round(.024*typical))+1
        clean = cv2.morphologyEx(residual.astype(np.uint8), cv2.MORPH_OPEN,
                                 cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size,size)))
        parts = []
        for contour in cv2.findContours(clean, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]:
            area = cv2.contourArea(contour)
            if not .019*typical**2 < area < .14*typical**2:
                continue
            x,y,w,h = cv2.boundingRect(contour)
            if not .20*typical < max(w,h) < .9*typical:
                continue
            center, axes = cv2.PCACompute(contour[:,0].astype(np.float32), mean=None)
            parts.append((contour, center[0], axes[0], area))
        if len(parts) > 60:
            return 0

        def flag(contour, second=None):
            from measurement import Candidate
            item = Candidate(contour, None, None, 'low_confidence')
            item.count_reason = 'occlusion_review'
            item.review_piece = second
            candidates.append(item)

        used = set()
        found = 0
        for i,(a, start, axis, area) in enumerate(parts):
            if i in used:
                continue
            for j in range(i+1,len(parts)):
                b, end, direction, mass = parts[j]
                delta = end-start
                distance = np.linalg.norm(delta)
                if j in used or not .35*typical < distance < .86*typical:
                    continue
                if min(area,mass) < .45*max(area,mass):
                    continue
                if min(abs(axis@delta),abs(direction@delta)) < .88*distance:
                    continue
                # Both fragments must point across an existing silhouette.
                xx,yy = np.rint(np.linspace(start,end,50)).astype(int).T
                if not .10 <= occupied[yy,xx].mean() <= .65:
                    continue
                flag(a,b)
                used.update((i,j))
                found += 1
                break
        for i,(contour, center, axis, area) in enumerate(parts):
            if i in used:
                continue
            minor,major = sorted(cv2.minAreaRect(contour)[1])
            if major < .40*typical or major < 2*minor or area < .04*typical**2:
                continue
            # A single stub must touch an existing outline near a tip.
            projection = (contour[:,0]-center) @ axis
            for tip in (projection.argmin(),projection.argmax()):
                x,y = contour[tip,0]
                r = max(3,round(.045*typical))
                if occupied[max(0,y-r):y+r+1,max(0,x-r):x+r+1].any():
                    flag(contour)
                    found += 1
                    break
        return found

    def edge_review(self, view, candidates, regions, typical):
        height, width = view.shape[:2]
        short = min(height, width)
        if short < 640:
            return 0
        seen = []
        modes = [(1,512), (-1,512), (0,416), (0,352)]
        for turn, size in modes:
            image = np.ascontiguousarray(np.rot90(view, -turn))
            for pred in self.predict(image, size, .25):
                l,t,r,b = pred['box']
                x,y = {1:(t,height-r), -1:(width-b,l), 0:(l,t)}[turn]
                mask = np.ascontiguousarray(np.rot90(pred['mask'], turn))
                h,w = mask.shape
                if not 0 <= min(x,y,width-x-w,height-y-h) <= .025*short:
                    continue
                area = np.count_nonzero(mask)
                span = max(w,h)
                if not (.40*typical <= span <= 1.35*typical and .012*short <= area/span <= .40*span):
                    continue
                proposal = dict(mask=mask, offset=(x,y))
                if any(intersection(proposal,other) > .15*min(area,np.count_nonzero(other['mask']))
                       for _,other in regions):
                    continue
                score = pred['score']
                for mode, other, previous, mass in seen:
                    if mode == (turn,size) or (mode[0] == turn and max(previous,score) < .75):
                        continue
                    common = intersection(proposal,other)
                    if common < .66*(area+mass-common):
                        continue
                    review = contour_candidate(mask,(x,y),reason='low_confidence')
                    review.counted = False
                    review.confidence = max(previous,score)
                    review.count_reason = 'edge_review'
                    candidates.append(review)
                    regions.append((review,proposal))
                    break
                seen.append(((turn,size),proposal,score,area))
        return len(modes)

    def recheck_dense_groups(self, view, candidates):
        """Compare wide views at different scales when many animals share a frame."""
        if sum(c.counted for c in candidates) < 5:
            return 0, 0
        height, width = view.shape[:2]
        short = min(height, width)
        regions = [(c, contour_region(c)) for c in candidates]
        lab = cv2.cvtColor(view, cv2.COLOR_BGR2LAB)
        lab[:, :, 0] = cv2.createCLAHE(clipLimit=2., tileGridSize=(8, 8)).apply(lab[:, :, 0])
        enhanced = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
        proposals = []
        for source, size, rotate in ((view, 416, False), (view, 512, True),
                                     (enhanced, 640, False), (enhanced, 640, True)):
            image = cv2.rotate(source, cv2.ROTATE_90_CLOCKWISE) if rotate else source
            for p in self.predict(image, size, .6):
                if rotate:
                    _, top, right, _ = p['box']
                    p = dict(mask=np.rot90(p['mask']), offset=(top, height-right), score=p['score'])
                mask = p['mask']
                x, y = p['offset']
                h, w = mask.shape
                if max(w, h) < .1 * short or not mask.any():
                    continue
                minor, major = sorted(cv2.minAreaRect(cv2.findNonZero(mask.astype(np.uint8)))[1])
                if minor < .015 * short or major < 2.15 * minor:
                    continue
                colors = cv2.cvtColor(view[y:y+h, x:x+w], cv2.COLOR_BGR2HSV)[mask > 0]
                if np.median(colors[:, 1]) >= 85 or np.median(colors[:, 2]) < 85:
                    continue
                proposals.append((rotate, p, int(np.count_nonzero(mask))))

        confirmed = 0
        for rotated, seed, area in sorted(proposals, key=lambda item: -item[1]['score']):
            if seed['score'] < .8:
                break
            review = None
            for prior, region in regions:
                common = intersection(seed, region)
                other_area = np.count_nonzero(region['mask'])
                if common <= .25 * min(area, other_area):
                    continue
                if (review is not None or prior.counted or prior.reason != 'low_confidence'
                        or prior.length_px is not None or prior.visible_length_px is not None
                        or prior.width_px is not None or prior.visible_width_px is not None
                        or common < .5 * (area + other_area - common)):
                    break
                review = prior
            else:
                # A new frame-edge proposal can be a tray wall or an overlay.
                # Only promote one already seen in the original search.
                x, y = seed['offset']
                h, w = seed['mask'].shape
                if review is None and min(x, y, width-x-w, height-y-h) < 6:
                    continue
                for turn, other, other_area in proposals:
                    if turn == rotated:
                        continue
                    common = intersection(seed, other)
                    if common < .7 * (area + other_area - common):
                        continue
                    body = contour_candidate(seed['mask'], seed['offset'], reason='dense_group_recheck')
                    body._visible_pair = seed, other
                    body.counted = True
                    body.count_reason = body.reason
                    body.confidence = min(seed['score'], other['score'])
                    if review is None:
                        candidates.append(body)
                    else:
                        candidates[next(i for i, c in enumerate(candidates) if c is review)] = body
                    regions = [(c, region) for c, region in regions if c is not review]
                    regions.append((body, seed))
                    confirmed += 1
                    break
        return confirmed, 4

    def confirm_crowded_outlines(self, view, candidates, cache):
        """Promote isolated review contours agreed on in two additional views."""
        regions = [(c, contour_region(c)) for c in candidates]
        confirmed = 0
        for c, region in regions:
            if (c.counted or c.reason != 'low_confidence' or c.length_px is not None
                    or c.visible_length_px is not None or c.width_px is not None):
                continue
            x, y = region['offset']
            mask = region['mask']
            h, w = mask.shape
            if max(w, h) < .1 * min(view.shape[:2]):
                continue
            short, long = sorted(cv2.minAreaRect(c.contour.astype(np.float32))[1])
            if short <= 0 or long < 1.9 * short:
                continue
            area = np.count_nonzero(mask)
            if any(intersection(region, other) > .15 * min(area, np.count_nonzero(other['mask']))
                   for prior, other in regions if c is not prior):
                continue
            hsv = cv2.cvtColor(view[y:y+h, x:x+w], cv2.COLOR_BGR2HSV)[mask > 0]
            if np.median(hsv[:, 1]) >= 85 or np.median(hsv[:, 2]) < 85:
                continue
            scores = []
            for turn in (1, 2):
                best = (0., 0.)
                for other in self.rotated_proposals(view, turn, cache):
                    common = intersection(region, other)
                    union = area + np.count_nonzero(other['mask']) - common
                    best = max(best, (common / union, other['score']))
                if best[0] < .72:
                    break
                scores.append(best[1])
            if len(scores) == 2 and max(scores) >= .75:
                c.counted = True
                c.reason = c.count_reason = 'rotated_body_recheck'
                c.confidence = min(scores)
                confirmed += 1
        return confirmed

    def recheck_vetoed_group(self, view, seeds, candidates, cache):
        """A colour cast can suppress a whole group in the texture model.

        Require distinct, elongated whole-frame masks, each independently
        reproduced under rotation. Never infer endpoints from this fallback.
        """
        if len(seeds) < 3:
            return []
        protected = [contour_region(c) for c in candidates]
        added = []
        for seed in seeds:
            mask = seed['mask']
            area = np.count_nonzero(mask)
            h, w = mask.shape
            if not area or max(w, h)**2 < 2 * area:
                continue
            if any(intersection(seed, q) > .15 * min(area, np.count_nonzero(q['mask']))
                   for q in protected):
                continue
            x, y = seed['offset']
            hsv = cv2.cvtColor(view[y:y+h, x:x+w], cv2.COLOR_BGR2HSV)[mask > 0]
            if np.median(hsv[:, 1]) >= 120 or np.median(hsv[:, 2]) < 95:
                continue
            for other in self.rotated_proposals(view, 1, cache):
                if other['score'] < .85:
                    continue
                common = intersection(seed, other)
                union = area + np.count_nonzero(other['mask']) - common
                if common < .9 * union:
                    continue
                candidate = contour_candidate(mask, (x, y), reason='group_texture_recheck')
                candidate.counted = True
                candidate.confidence = min(seed['score'], other['score'])
                candidate.count_reason = candidate.reason
                added.append(candidate)
                protected.append(seed)
                break
        return added if len(added) >= 3 else []

    def recover_rotated_bodies(self, view, candidates, probability, cache):
        """Look for distinct pale bodies in sparse scenes with broken outlines."""
        counted = [c for c in candidates if c.counted]
        # Replacing an ambiguous contour must not erase evidence that
        # this is a scene with broken outlines.
        fragmented = any(c.reason == 'fragmented' and (c.counted or c.count_reason == 'competing_fragment')
                         for c in candidates)
        if len(counted) >= 8 or not fragmented:
            return []
        protected = [(c, contour_region(c)) for c in candidates]
        added = []
        for seed in self.rotated_proposals(view, 1, cache):
            if seed['score'] < .75:
                continue
            mask = seed['mask']
            area = np.count_nonzero(mask)
            # A matching review outline can be promoted in place. Never
            # duplicate a counted body or override a coin/feed hold.
            overlaps = []
            for prior, region in protected:
                common = intersection(seed, region)
                prior_area = np.count_nonzero(region['mask'])
                if common > .15 * min(area, prior_area):
                    overlaps.append((prior, common / (area + prior_area - common)))
            if len(overlaps) > 1:
                continue
            review = None
            if overlaps:
                review, agreement = overlaps[0]
                if review.counted or review.reason != 'low_confidence' or agreement < .8:
                    continue
            x, y = seed['offset']
            h, w = mask.shape
            body = mask > 0
            hsv = cv2.cvtColor(view[y:y+h, x:x+w], cv2.COLOR_BGR2HSV)
            if (np.median(hsv[:, :, 1][body]) >= 55
                    or np.median(probability[y:y+h, x:x+w][body]) < .6):
                continue
            geometry = measure_mask(mask, (x, y), view.shape, minimum_aspect=4.)
            if geometry is None or geometry.length_px is None:
                continue
            for other in self.rotated_proposals(view, 2, cache):
                if other['score'] < .75 or seed['score'] + other['score'] < 1.6:
                    continue
                common = intersection(seed, other)
                union = area + np.count_nonzero(other['mask']) - common
                if common < .8 * union:
                    continue
                # Agreement cannot establish full length. The two masks can
                # disagree on the endpoints even with high overlap.
                candidate = contour_candidate(mask, (x, y), reason='rotated_body_recheck')
                candidate.confidence = min(seed['score'], other['score'])
                candidate.counted = True
                candidate.count_reason = candidate.reason
                if review is None:
                    candidate._visible_pair = seed, other
                    added.append(candidate)
                    protected.append((candidate, seed))
                else:
                    review.counted = True
                    review.reason = review.count_reason = candidate.reason
                    review.confidence = candidate.confidence
                break
        return added

    def recheck_competing_contours(self, view, candidates, cache=None):
        """Resolve one ambiguous overlap without adding a head or inferring length."""
        if cache is None:
            cache = {}
        def unmeasured(c):
            return c.length_px is None and c.visible_length_px is None and c.width_px is None

        fragments = [c for c in candidates if c.counted and c.reason == 'fragmented'
                     and c.length_px is None and c.width_px is None and .6 <= c.confidence < .8]
        if not fragments:
            return 0, 0
        pairs = []
        for other in candidates:
            if (other.counted or other.reason != 'low_confidence' or not unmeasured(other)
                    or not .5 <= other.confidence < .6):
                continue
            x, y, w, h = cv2.boundingRect(other.contour.astype(np.int32))
            if max(w, h) < 2 * min(w, h):
                continue
            body = contour_region(other)
            hsv = cv2.cvtColor(view[y:y+h, x:x+w], cv2.COLOR_BGR2HSV)
            if np.median(hsv[:, :, 1][body['mask'] > 0]) >= 45:
                continue
            overlaps = []
            for c in candidates:
                if not c.counted:
                    continue
                region = contour_region(c)
                common = intersection(body, region)
                if common >= .15 * min(np.count_nonzero(body['mask']), np.count_nonzero(region['mask'])):
                    overlaps.append((c, region))
            if len(overlaps) == 1 and any(overlaps[0][0] is f for f in fragments):
                pairs.append((*overlaps[0], other, body))
        if len(pairs) != 1:
            return 0, 0
        prior, fragment, alternate, body = pairs[0]

        def agreement(a, b):
            common = intersection(a, b)
            return common / (np.count_nonzero(a['mask']) + np.count_nonzero(b['mask']) - common)

        # A partial centreline is not evidence that the fragmented
        # outline belongs to an animal. Only the stronger reflection and
        # resolution check may replace a measured partial.
        partial = prior.visible_length_px is not None
        matches = []
        turn = 0
        for turn in (() if partial else (1, 2)):
            best = (0., 0.)
            for placed in self.rotated_proposals(view, turn, cache):
                # A second plausible body must stay available for inspection.
                if placed['score'] >= .6 and agreement(placed, fragment) >= .5:
                    return 0, turn
                best = max(best, (agreement(placed, body), placed['score']))
            if best[0] < .55:
                break
            matches.append(best)
        reason = 'rotated_contour_recheck'
        if len(matches) < 2:
            # A quarter-turn may merge the pale body into adjacent food.
            # Keep the original outline, requiring independent agreement
            # after reflection and at a second network input resolution.
            reason = 'reflected_contour_recheck'
            extra = 0
            for mirror, size, threshold in ((True, 960, .85), (False, 1024, .7)):
                frame = cv2.flip(view, 1) if mirror else view
                extra += 1
                supported = False
                for p in self.predict(frame, size, threshold):
                    placed = p
                    if mirror:
                        _, top, right, _ = p['box']
                        placed = dict(offset=(view.shape[1]-right, top), mask=p['mask'][:, ::-1])
                    if agreement(placed, fragment) >= .5 and p['score'] >= .8:
                        return 0, turn + extra
                    if p['score'] >= threshold and agreement(placed, body) >= .65:
                        supported = True
                if not supported:
                    return 0, turn + extra
            turn += extra
        elif max(iou for iou, _ in matches) < .75 or max(score for _, score in matches) < .6:
            return 0, 2
        prior.counted = False
        prior.count_reason = 'competing_fragment'
        prior.visible_path = prior.visible_length_px = prior.visible_width_px = None
        prior.visible_note = ''
        alternate.counted = True
        alternate.reason = alternate.count_reason = reason
        return 1, turn

    def analyze(self,frame,settings,roi=None,*,adaptive_tiles=False,camera_token=None):
        # Never retain camera frames or carry measurements between frames.
        self._previous = {}
        identity = (camera_token, frame.shape, roi, adaptive_tiles) if camera_token is not None else None
        if identity is not None and identity == getattr(self,'_camera_identity',None):
            self._previous = self._camera_predictions
        self._camera_identity = None
        self._camera_predictions = {}
        self._camera_hits = 0
        self._frame_predictions = {}
        self._reused = self._cache_bytes = 0
        try:
            result = self._analyze_frame(frame,settings,roi,adaptive_tiles=adaptive_tiles)
            self.last_info['reused_views'] = self._reused
            self.last_info['camera_reused_views'] = self._camera_hits
            if identity is not None:
                self._camera_predictions = self._frame_predictions
                self._camera_identity = identity
            return result
        finally:
            self._previous = {}
            self._frame_predictions = None

    def _analyze_frame(self,frame,settings,roi=None,*,adaptive_tiles=False):
        settings.validate()
        effective=roi or automatic_camera_roi(frame)
        # Empty/dark inputs must not inherit the preceding frame's headcount,
        # measurements or recheck evidence in GUI ZIPs and archive CSVs.
        self.last_info={'effective_roi':list(effective),'small_body_search':False,'tile_side_px':None,
                        'contrast_group_matches':0,'contrast_group_views':0,
                        'crowded_length_holds':0,
                        'measurement_status':'automatic_estimate','detected_count':0,
                        'measurable_count':0,'confidence_threshold':.35,'inference_views':0,
                        'automatic_capture_scale':False,
                        'count_thresholds':{'whole':.6,'small_with_texture_guard':.6,'detail_only':.85,
                                            'local_contrast_each_view':.8, 'dark_group_each_view':.6, 'dark_group_peak':.75,
                                            'dense_group_each_view':.6, 'dense_group_peak':.8},
                        'visible_segment_count':0,
                        'visible_segment_policy':'longest_continuous_piece; full-length means exclude partials',
                        'thin_recheck_seeds':0,'thin_recheck_views':0,'thin_recheck_matches':0,
                        'rotated_body_matches':0,'rotated_body_extra_views':0,
                        'large_recheck_matches':0,'large_recheck_views':0,
                        'group_recheck_matches':0,'group_recheck_views':0,
                        'contour_recheck_views':0,'contour_replacements':0,
                        'edge_texture_views':0,'edge_texture_matches':0,
                        'local_contrast_views':0,'local_contrast_matches':0,
                        'dense_group_matches':0, 'dense_group_views':0,
                        'dark_group_matches':0,'dark_group_views':0,
                        'possible_flat_backgrounds':0,'possible_feed_fragments':0,'possible_coin_rims':0,'dark_recheck_views':0,'dark_recheck_matches':0,
                        'tile_edge_review_regions':0,'tile_edge_recheck_views':0,'tile_edge_recheck_matches':0,
                        **assign_instance_ids([])}
        view,offset=content_view(frame,effective)
        if view is None:return [],self.device
        proposals=self.predict(view)
        sizes=[max(p['mask'].shape) for p in proposals]
        small=len(proposals)<8 or (sizes and np.median(sizes)<150)
        detailed=getattr(settings,'ai_search','standard')=='fine'
        views=1
        side=None
        scaled_capture=False
        clipped=[]
        edge_seeds=[]
        vetoed=[]
        if small or detailed or max(view.shape[:2])>1152:
            side=(384 if detailed else 512) if small else (896 if detailed else 1152)
            scaled_capture = (small and not detailed and roi is None
                              and effective[2] < frame.shape[1]
                              and 1120 <= frame.shape[1] < 2560
                              and use_capture_scale(view, proposals))
            if (adaptive_tiles or scaled_capture) and small and not detailed:
                # Match the original capture scale, independent of sidebar cropping.
                side = min(512, round(frame.shape[1] / 5))
                if not scaled_capture:
                    side = max(320, side)
            search=neutral_boost(view) if small else view
            for y in tile_positions(view.shape[0],side):
                for x in tile_positions(view.shape[1],side):
                    patch=search[y:y+side,x:x+side]
                    original=view[y:y+side,x:x+side]
                    views+=1
                    for p in self.predict(patch,640 if small else 960,.25 if small else .35):
                        left,top,right,bottom=p['box']
                        # Keep real frame-edge animals for counting; reject only
                        # masks cut by an artificial interior tile boundary.
                        h,w=patch.shape[:2]
                        if ((left<2 and x>0) or (top<2 and y>0)
                            or (right>w-2 and x+w<view.shape[1])
                            or (bottom>h-2 and y+h<view.shape[0])):
                            if small:
                                clipped.append({**p,'offset':(p['offset'][0]+x,p['offset'][1]+y),
                                                'tile_origin':(x,y)})
                            continue
                        if small:
                            sat=cv2.cvtColor(original[top:bottom,left:right],cv2.COLOR_BGR2HSV)[:,:,1]
                            if (sat[p['mask']>0]<110).mean()<.65:continue
                        p['offset']=(p['offset'][0]+x,p['offset'][1]+y)
                        p['source']='small_tile' if small else 'detail_tile'
                        proposals.append(p)
        if small:
            # The grey-body enhancement also brightens leaf veins. The
            # channel's own texture model acts only as a foreground veto;
            # it never joins masks or invents an individual body.
            from silkworm_scratch import load_model,predict
            if self.texture_model is None:
                self.texture_model,_=load_model(self.texture_model_path)
            probability=predict(self.texture_model,cv2.cvtColor(view,cv2.COLOR_BGR2RGB))
            guarded=[]
            for p in proposals:
                x,y=p['offset'];h,w=p['mask'].shape
                values=probability[y:y+h,x:x+w][p['mask']>0]
                if len(values) and np.median(values)>=.5:guarded.append(p)
                elif len(values):
                    if strong_edge_seed(view, p, values):
                        edge_seeds.append(p)
                    if p.get('source') == 'whole' and p['score'] >= .85:
                        vetoed.append(p)
            proposals=guarded
        filtered=merge_views(proposals,view.shape)
        candidates=measure_proposals(filtered,view.shape,merged=True)
        recheck={'thin_recheck_seeds':0,'thin_recheck_views':0,'thin_recheck_matches':0}
        if small and (detailed or not any(c.counted for c in candidates)):
            extras,recheck=self.recheck_thin_bodies(view,filtered,probability,detailed=detailed)
            views+=recheck['thin_recheck_views']
            if extras:
                filtered=merge_views(proposals+extras,view.shape)
                candidates=measure_proposals(filtered,view.shape,merged=True)
        rim_holds = hold_rim_fragments(view, candidates)
        estimate_inside_contours(filtered,candidates)
        populate_body_widths(candidates,view.shape)
        edge_reviews = review_clipped_tiles(view, clipped, filtered, side,
                                            scaled_capture=scaled_capture) if clipped else []
        checked, confirmed = 0, 0
        protected = list(filtered)
        for index, review in enumerate(sorted(edge_reviews, key=lambda item: item.confidence, reverse=True)):
            candidate, mask, calls = (self.recheck_tile_review(view, review, probability, protected)
                                      if index < 2 else (None, None, 0))
            checked += calls
            if candidate is None:
                candidates.append(review)
                continue
            confirmed += 1
            protected.append(mask)
            candidates.append(candidate)
        recovered, edge_views = [], 0
        if edge_seeds:
            recovered, edge_views = self.confirm_rotated_masks(
                view, edge_seeds, protected, 'edge_texture_recheck', confidence=.9, min_iou=.9)
            candidates.extend(recovered)
            views += edge_views
        dark, dark_views = self.recheck_dark_bodies(view, probability, protected) if small else ([], 0)
        candidates.extend(dark)
        contrast, contrast_views = [], 0
        if small and not any(c.counted for c in candidates):
            contrast, contrast_views = self.recheck_local_contrast(view, probability, protected)
            candidates.extend(contrast)
        feed_holds = hold_feed_fragments(view, candidates, scaled_capture=scaled_capture)
        large_matches, large_views = (0, 0) if small else self.recheck_large_bodies(view, candidates)
        views += large_views
        rotations = {}
        swaps, swap_views = self.recheck_competing_contours(view, candidates, rotations)
        reused_rotations = len(rotations)
        rotated = self.recover_rotated_bodies(view, candidates, probability, rotations) if small else []
        candidates.extend(rotated)
        if not small:
            self.confirm_crowded_outlines(view, candidates, rotations)
        extra_rotations = len(rotations) - reused_rotations
        group = self.recheck_vetoed_group(view, vetoed, candidates, rotations)
        candidates.extend(group)
        group_views = len(rotations) - reused_rotations - extra_rotations
        supplement, supplement_views = self.supplement_dark_group(view, probability, candidates) if small else ([], 0)
        candidates.extend(supplement)
        dense, dense_views = (0, 0) if small else self.recheck_dense_groups(view, candidates)
        views += dense_views + supplement_views
        views += checked + dark_views + contrast_views + swap_views + extra_rotations + group_views
        hold_dark_corners(view, candidates)
        flat_holds = hold_flat_edge_regions(view, candidates)
        contrast_matches, contrast_calls = self.recheck_contrast_group(view, candidates)
        views += contrast_calls
        ox, oy = offset
        context = frame[oy:effective[3], ox:effective[2]]
        def needs_review():
            counted = [c for c in candidates if c.counted]
            return len(counted) >= 12 and 2*sum(c.length_px is not None for c in counted) < len(counted)

        initial_review = needs_review()
        recovered_dense, consensus_views = self.recover_dense_consensus(view, candidates, context)
        views += consensus_views
        crowded_holds = hold_crowded_lengths(candidates)
        # Newly found neighbours can invalidate lengths and expose crowding.
        if not initial_review and needs_review():
            more_bodies, more_views = self.recover_dense_consensus(view, candidates, context)
            recovered_dense += more_bodies
            if more_bodies:
                crowded_holds += hold_crowded_lengths(candidates)
            consensus_views += more_views
            views += more_views
        confirmed_segments = measure_confirmed_segments(candidates)
        for c in candidates:
            if getattr(c, "review_piece", None) is not None:
                c.review_piece = c.review_piece + np.asarray(offset)
            c.contour=c.contour+np.asarray(offset)
            if c.path is not None:c.path=c.path+np.asarray(offset)
            if c.visible_path is not None:c.visible_path=c.visible_path+np.asarray(offset)
        counts=assign_instance_ids(candidates)
        self.last_info={'effective_roi':list(effective),'small_body_search':bool(small),'tile_side_px':side,
                        'measurement_status':'automatic_estimate','detected_count':len(candidates),
                        'measurable_count':sum(c.length_px is not None for c in candidates),
                        'confidence_threshold':.35,'inference_views':views,
                        'automatic_capture_scale':bool(scaled_capture and not adaptive_tiles),
                        'count_thresholds':{'whole':.6,'small_with_texture_guard':.6,'detail_only':.85,
                                            'local_contrast_each_view':.8, 'dark_group_each_view':.6, 'dark_group_peak':.75,
                                            'dense_group_each_view':.6, 'dense_group_peak':.8},
                        'visible_segment_count':visible_segment_count(candidates),
                        'visible_segment_policy':'longest_continuous_piece; full-length means exclude partials',
                        'rotated_body_matches':sum(c.count_reason == 'rotated_body_recheck' for c in candidates),'rotated_body_extra_views':extra_rotations,
                        'large_recheck_matches':large_matches,'large_recheck_views':large_views,
                        'group_recheck_matches':len(group),'group_recheck_views':group_views,
                        'contour_recheck_views':swap_views,'contour_replacements':swaps,
                        'edge_texture_views':edge_views,'edge_texture_matches':len(recovered),
                        'local_contrast_views':contrast_views,'local_contrast_matches':len(contrast),
                        'dense_group_matches':dense+recovered_dense, 'dense_group_views':dense_views+consensus_views,
                        'dark_group_matches':len(supplement),'dark_group_views':supplement_views,
                        'contrast_group_matches':contrast_matches,'contrast_group_views':contrast_calls,
                        'crowded_length_holds':crowded_holds,
                        'confirmed_visible_segments':confirmed_segments,
                        'possible_flat_backgrounds':flat_holds,'possible_feed_fragments':feed_holds,'possible_coin_rims':rim_holds,'dark_recheck_views':dark_views,'dark_recheck_matches':len(dark),
                        'tile_edge_review_regions':len(edge_reviews)-confirmed,
                        'tile_edge_recheck_views':checked,'tile_edge_recheck_matches':confirmed,
                        **recheck,
                        **counts}
        return candidates,self.device
