"""Find a circular rim near an operator's click in source-image pixels."""
from dataclasses import dataclass

import cv2
import numpy as np


ONE_YEN_DIAMETER_MM = 20.0
PATTERN_SIZE = 48
_rows, _cols = np.ogrid[:PATTERN_SIZE, :PATTERN_SIZE]
PATTERN_INTERIOR = (_rows - 23.5)**2 + (_cols - 23.5)**2 < 18.5**2


@dataclass(frozen=True)
class CoinRim:
    x: float
    y: float
    radius: float

    @property
    def diameter_points(self):
        return [(self.x - self.radius, self.y), (self.x + self.radius, self.y)]


def coin_pattern(frame, rim):
    step = 2 * rim.radius / PATTERN_SIZE
    start = (PATTERN_SIZE - 1) * step / 2
    transform = np.float32([[step, 0, rim.x - start], [0, step, rim.y - start]])
    patch = cv2.warpAffine(frame, transform, (PATTERN_SIZE, PATTERN_SIZE),
                           flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
    values = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)[PATTERN_INTERIOR].astype(np.float32)
    values -= values.mean()
    contrast = np.linalg.norm(values)
    if contrast < 3 * np.sqrt(values.size):
        return None
    return values / contrast


@dataclass(frozen=True)
class CoinReference:
    """A user-confirmed scale and the appearance used to validate later frames."""
    rim: CoinRim
    pattern: np.ndarray | None

    def is_visible(self, frame):
        if self.pattern is None:
            return False
        rim = self.rim
        x, y = round(rim.x), round(rim.y)
        margin = round(1.35 * rim.radius)
        left, top = max(0, x - margin), max(0, y - margin)
        crop = frame[top:y + margin + 1, left:x + margin + 1]
        candidate = find_coin_rim(crop, (rim.x - left, rim.y - top))
        if candidate is None:
            return False
        candidate = CoinRim(candidate.x + left, candidate.y + top, candidate.radius)
        if (abs(candidate.radius - rim.radius) > max(1.5, .04 * rim.radius)
                or np.hypot(candidate.x - rim.x, candidate.y - rim.y) > max(2., .10 * rim.radius)):
            return False
        pattern = coin_pattern(frame, candidate)
        return pattern is not None and float(pattern @ self.pattern) >= .80


def circular_outline(contour, point, shape):
    if len(contour) < 45:
        return None
    height, width = shape
    left, top, span_x, span_y = cv2.boundingRect(contour)
    if left == 0 or top == 0 or left + span_x == width or top + span_y == height:
        return None
    (x, y), (axis_x, axis_y), angle = cv2.fitEllipse(contour)
    # Average the axes only for an almost circular projection.
    radius = (axis_x + axis_y) / 4
    if (not 11 <= radius <= min(shape) / 2
            or min(axis_x, axis_y) < .94 * max(axis_x, axis_y)
            or np.hypot(x - point[0], y - point[1]) > .27 * radius):
        return None
    ellipse_area = np.pi * axis_x * axis_y / 4
    if cv2.contourArea(contour) < .85 * ellipse_area:
        return None

    offsets = contour[:, 0] - (x, y)
    angles = np.arctan2(offsets[:, 1], offsets[:, 0]) % (2 * np.pi)
    sectors = np.bincount((angles * (36 / (2 * np.pi))).astype(np.intp))
    if np.count_nonzero(sectors) < 34:
        return None
    rotation = cv2.getRotationMatrix2D((0, 0), angle, 1)[:, :2]
    radial = np.linalg.norm((offsets @ rotation.T) / (axis_x / 2, axis_y / 2), axis=1)
    if np.mean(np.abs(radial - 1) < .025) < .85:
        return None
    return CoinRim(x, y, radius)


def native_rim(frame, point):
    """Recover a small bright rim lost to downsampling or a joined shadow."""
    px, py = point
    half = 160
    left, top = max(0, round(px) - half), max(0, round(py) - half)
    patch = frame[top:round(py) + half, left:round(px) + half]
    gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
    click = (px - left, py - top)
    kernel = np.ones((3, 3), np.uint8)
    candidates = []
    for sigma in (1., 1.1, 1.35, 1.5, 1.7):
        blurred = cv2.GaussianBlur(gray, (0, 0), sigma)
        edges = cv2.Canny(blurred, 10, 35)
        for binary in (edges, cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)):
            contours, _ = cv2.findContours(binary, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
            for contour in contours:
                rim = circular_outline(contour, click, gray.shape)
                if rim is not None:
                    candidates.append(rim)
    if not candidates:
        return None
    rim = max(candidates, key=lambda item: item.radius)
    return CoinRim(rim.x + left, rim.y + top, rim.radius)


def find_coin_rim(frame, point):
    """Suggest a rim. The operator confirms the denomination and the outline."""
    height, width = frame.shape[:2]
    px, py = point
    if not (0 <= px < width and 0 <= py < height):
        return None
    half = round(min(height, width) * .55)
    left, top = max(0, round(px) - half), max(0, round(py) - half)
    right, bottom = min(width, round(px) + half), min(height, round(py) + half)
    crop = frame[top:bottom, left:right]
    scale = min(1., 660 / max(crop.shape[:2])) if crop.size else 1.
    if scale < 1:
        crop = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    if min(crop.shape[:2]) < 24:
        return None

    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    yellow = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB)[:, :, 2].astype(np.int16)
    color = np.clip(128 + 3 * (yellow - 128), 0, 255).astype(np.uint8)
    click = ((px - left) * scale, (py - top) * scale)
    kernel = np.ones((3, 3), np.uint8)
    candidates = []
    for channel in (gray, color):
        blurred = cv2.GaussianBlur(channel, (5, 5), 1)
        for low, high in ((24, 65), (12, 40)):
            edges = cv2.Canny(blurred, low, high)
            edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, kernel)
            contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
            for contour in contours:
                rim = circular_outline(contour, click, edges.shape)
                if rim is not None:
                    candidates.append(rim)
    if not candidates:
        return native_rim(frame, point)
    # The inscription and inner rim can form closed circles too.
    outer = max(candidates, key=lambda item: item.radius)
    return CoinRim(outer.x / scale + left, outer.y / scale + top, outer.radius / scale)
