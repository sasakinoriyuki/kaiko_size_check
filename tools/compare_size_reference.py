"""Compare a 1-yen calibration and YOLO sizes to a ruler on the same frame."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from zipfile import BadZipFile

import cv2
import numpy as np

from body_dimensions import dimension_record
from coin_scale import ONE_YEN_DIAMETER_MM, find_coin_rim
from improvement_review import atomic, read_source
from measurement import Settings, calibrate, polyline_length
from review_learning import match_contours


def points(value, shape, name, minimum, exact=None):
    xy = np.asarray(value, dtype=float)
    height, width = shape[:2]
    if (xy.ndim != 2 or xy.shape[1] != 2 or len(xy) < minimum
            or (exact is not None and len(xy) != exact)
            or not np.isfinite(xy).all() or (xy < 0).any() or (xy >= [width, height]).any()):
        raise ValueError(f"{name} の座標を元PNGの画像内で指定してください。")
    return xy


def scale_comparison(frame, ruler, coin_center_xy):
    ruler_px = known_mm = ruler_scale = None
    if ruler is not None:
        endpoints = points(ruler["points_xy"], frame.shape, "定規", 2, exact=2)
        ruler_px = polyline_length(endpoints)
        known_mm = float(ruler["length_mm"])
        ruler_scale = calibrate(endpoints, known_mm)
    rim = None
    if coin_center_xy is not None:
        click, = points([coin_center_xy], frame.shape, "1円玉", 1)
        rim = find_coin_rim(frame, click)
    coin_scale = calibrate(rim.diameter_points, ONE_YEN_DIAMETER_MM) if rim else None
    estimate = None if coin_scale is None or ruler_px is None else ruler_px / coin_scale
    coin_status = "not_requested" if coin_center_xy is None else "no_rim"
    return {
        "ruler_length_mm": known_mm,
        "ruler_pixels_per_mm": ruler_scale,
        "coin_status": "operator_review_required" if rim else coin_status,
        "coin_rim_candidate": None if rim is None else {
            "center_xy": [rim.x, rim.y], "diameter_px": 2 * rim.radius,
        },
        "coin_pixels_per_mm": coin_scale,
        "ruler_length_at_coin_scale_mm": estimate,
        "ruler_error_mm": None if estimate is None else estimate - known_mm,
        "ruler_error_percent": None if estimate is None else 100 * (estimate - known_mm) / known_mm,
    }


def trace_length(xy):
    length = polyline_length(xy)
    if length <= 0:
        raise ValueError("長さのある線を指定してください。")
    return length


def animal_reference(obj, shape):
    polygon = points(obj["polygon"], shape, "蚕の輪郭", 3)
    if cv2.contourArea(polygon.astype(np.float32)) == 0:
        raise ValueError("蚕の輪郭には面積が必要です。")
    lengths = {}
    if "centerline_xy" in obj:
        lengths["full_length_px"] = trace_length(points(obj["centerline_xy"], shape, "体長の中心線", 2))
    if "width_segments_xy" in obj:
        widths = [trace_length(points(s, shape, "体幅の線", 2, exact=2))
                  for s in obj["width_segments_xy"]]
        if not widths:
            raise ValueError("体幅の横断線を指定するか、width_segments_xy を省略してください。")
        lengths["body_width_px"] = float(np.median(widths))
    return {"id": obj["id"], "polygon": polygon, "lengths": lengths}


def compare_dimension(manual_px, yolo_px, ruler_scale, coin_scale):
    manual_mm = None if ruler_scale is None else manual_px / ruler_scale
    geometry_mm = None if yolo_px is None or ruler_scale is None else float(yolo_px) / ruler_scale
    combined_mm = None if yolo_px is None or coin_scale is None else float(yolo_px) / coin_scale
    return {
        "manual_px": manual_px, "yolo_px": None if yolo_px is None else float(yolo_px),
        "geometry_error_px": None if yolo_px is None else float(yolo_px) - manual_px,
        "manual_at_ruler_scale_mm": manual_mm, "yolo_at_ruler_scale_mm": geometry_mm,
        "yolo_at_coin_scale_mm": combined_mm,
        "geometry_error_mm": None if geometry_mm is None else geometry_mm - manual_mm,
        "combined_error_mm": None if combined_mm is None or manual_mm is None else combined_mm - manual_mm,
    }


def compare_animals(animals, candidates, scales):
    counted = [c for c in candidates if c.counted]
    outlines = [{"polygon": c.contour.reshape(-1, 2)} for c in counted]
    matches = {j: (counted[i], iou) for i, j, iou in match_contours(outlines, animals)}
    rows = []
    for index, animal in enumerate(animals):
        candidate, iou = matches.get(index, (None, None))
        dimensions = dimension_record(candidate) if candidate is not None else {}
        status = ("unmatched" if candidate is None else
                  "full_length_held" if candidate.length_px is None else "full_length_measured")
        rows.append({"id": animal["id"], "status": status, "iou": iou,
                     "dimensions": {key: compare_dimension(px, dimensions.get(key),
                                                          scales["ruler_pixels_per_mm"],
                                                          scales["coin_pixels_per_mm"])
                                    for key, px in animal["lengths"].items()}})
    return {"reviewed_count": len(animals), "yolo_count": len(counted),
            "matched_count": len(matches), "animals": rows}


def evaluate(sample, reference, models=None, mode="standard"):
    raw, frame, info = read_source(sample)
    digest = sha256(raw).hexdigest()
    if reference.get("source_sha256", digest) != digest:
        raise ValueError("基準点を記録した画像と元PNGが一致しません。")
    scales = scale_comparison(frame, reference.get("ruler"), reference.get("coin_center_xy"))
    animals = [animal_reference(obj, frame.shape) for obj in reference.get("animals", [])]
    report = {"source_sha256": digest, "scale": scales, "recognition": None}
    if animals:
        from instance_detector import MODEL_FILE, MODEL_SHA256, LocalInstanceSegmenter

        if models is None:
            raise ValueError("蚕を照合するときは --models に既存の models フォルダを指定してください。")
        checkpoint, texture = models / MODEL_FILE, models / "kaiko_texture.pt"
        if not checkpoint.is_file() or sha256(checkpoint.read_bytes()).hexdigest() != MODEL_SHA256:
            raise ValueError("ローカルの蚕検出モデルが見つからないか、内容が一致しません。")
        if not texture.is_file():
            raise ValueError("ローカルの kaiko_texture.pt が見つかりません。")
        engine = LocalInstanceSegmenter(checkpoint, texture)
        height, width = frame.shape[:2]
        original = info.get("source_resolution") or [width, height]
        bounds = [0, 0, *original]
        explicit_crop = (info.get("crop_xyxy") or bounds) != bounds
        # An exported explicit crop already contains only the original ROI.
        roi = (0, 0, width, height) if explicit_crop else None
        candidates, _ = engine.analyze(frame, Settings(ai_search=mode), roi)
        report["recognition"] = compare_animals(animals, candidates, scales)
        report["recognition"].update(search_mode=mode, detector_sha256=engine.model_sha256,
                                     texture_sha256=engine.metadata["texture_veto_sha256"])
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sample", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("report", type=Path)
    parser.add_argument("--models", type=Path)
    parser.add_argument("--mode", choices=["standard", "fine"], default="standard")
    args = parser.parse_args()
    try:
        if args.report.exists():
            raise ValueError("既存ファイルを上書きしないよう、新しい出力先を指定してください。")
        reference = json.loads(args.reference.read_text(encoding="utf-8-sig"))
        if not isinstance(reference, dict):
            raise ValueError("基準のJSONはオブジェクト形式で指定してください。")
        atomic(args.report, evaluate(args.sample, reference, args.models, args.mode))
    except (OSError, ValueError, KeyError, TypeError, BadZipFile) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
