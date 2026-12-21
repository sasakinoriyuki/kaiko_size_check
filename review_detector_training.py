"""Fine-tune the DSRI instance detector's classifier on local reviewed images."""
import argparse
import collections
import functools
from hashlib import sha256
import json
from pathlib import Path
import tempfile

import cv2
import numpy as np

from ai_measurement import content_view
from improvement_review import atomic
from instance_detector import MODEL_SHA256, automatic_camera_roi, detector_input, load_detector, neutral_boost
from review_learning import instar_coverage, load_frame


def read_reviews(dataset):
    folder = Path(dataset).resolve()
    raw = (folder / 'dataset.json').read_bytes()
    config = json.loads(raw)
    if config.get('annotation_origin') not in {'completed_human_reviews', 'public_manual_polygons'}:
        raise ValueError('確認済みの個体輪郭があるデータセットを指定してください。')
    annotations = {row['source_sha256']: row['objects'] for row in config['instance_annotations']}
    groups = {split: [{**frame, 'reviewed_animals': len(annotations[frame['image_sha256']])}
                      for frame in config['frames'] if frame['split'] == split]
              for split in ('train', 'validation')}
    for field, keys in (
        ('image_sha256', lambda f: [f['image_sha256']]),
        ('source_keys', lambda f: f['source_keys']),
    ):
        train, validation = ({value for frame in frames for value in keys(frame)}
                             for frames in groups.values())
        if train & validation:
            raise ValueError(f'学習用と検証用の出所が重複しています ({field})。')
    for frames in groups.values():
        if any(not frame['source_keys'] or 'unknown_source' in frame['source_keys'] for frame in frames):
            raise ValueError('学習用・検証用の撮影元を記録してください。')
        if any(obj.get('review_status') != 'human_confirmed' for frame in frames
               for obj in annotations[frame['image_sha256']]):
            raise ValueError('確認済みの個体輪郭だけを使えます。')
    return folder, sha256(raw).hexdigest(), groups, annotations


def training_view(rgb, labels, objects, size, rng):
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    view, (x, y) = content_view(bgr, automatic_camera_roi(bgr))
    if view is None:
        raise ValueError('学習画像に撮影範囲がありません。')
    height, width = view.shape[:2]
    labels = labels[y:y + height, x:x + width]
    boxes = np.empty((len(objects), 4), np.float32)
    for i, obj in enumerate(objects):
        left, top, box_width, box_height = cv2.boundingRect(np.asarray(obj['polygon'], np.float32))
        boxes[i] = [left - x, top - y, left + box_width - x, top + box_height - y]
    left, top, right, bottom = 0, 0, width, height
    if len(boxes) and rng.random() < .65:
        l, t, r, b = boxes[rng.integers(len(boxes))]
        side = max(128, int(rng.uniform(2.0, 4.0) * max(r - l, b - t)))
        crop_w, crop_h = min(width, side), min(height, side)
        left = int(np.clip((l + r - crop_w) / 2 + rng.uniform(-.15, .15) * crop_w, 0, width - crop_w))
        top = int(np.clip((t + b - crop_h) / 2 + rng.uniform(-.15, .15) * crop_h, 0, height - crop_h))
        right, bottom = left + crop_w, top + crop_h
    # Partial animals outlined in the source are usable. Crops should only
    # learn from complete annotations that still fit inside the new window.
    boxes = boxes[(boxes[:, 0] >= left) & (boxes[:, 1] >= top)
                  & (boxes[:, 2] <= right) & (boxes[:, 3] <= bottom)]
    boxes -= [left, top, left, top]
    pixels = view[top:bottom, left:right]
    labels = labels[top:bottom, left:right]
    if rng.random() < .5:
        pixels, labels = pixels[:, ::-1], labels[:, ::-1]
        boxes[:, [0, 2]] = pixels.shape[1] - boxes[:, [2, 0]]
    pixels = np.clip(pixels * rng.uniform(.75, 1.15), 0, 255).astype(np.uint8)
    if rng.random() < .25:
        pixels = neutral_boost(pixels)
    image, scale, (x, y, end_x, end_y) = detector_input(pixels, size)
    boxes = boxes * scale + [x, y, x, y]
    negatives = np.zeros((size, size), dtype=bool)
    negatives[y:end_y, x:end_x] = cv2.resize(
        labels, (end_x - x, end_y - y), interpolation=cv2.INTER_NEAREST
    ) == 0
    return image, boxes, negatives


def classifier_loss(model, image, boxes, negatives, device):
    import torch
    from torch.nn import functional as F

    pixels = torch.from_numpy(image[:, :, ::-1].copy()).permute(2, 0, 1)[None].to(device).float() / 255
    predictions, (layers, _, _) = model(pixels)
    head = model.model[-1]
    logits = torch.cat([layer[0, -1].reshape(-1) for layer in layers])
    with torch.no_grad():
        anchors = (head.anchors * head.strides).T
        center, span = predictions[0, :4].T.detach().split(2, dim=1)
        offsets = center - span / 2
        ends = center + span / 2
        truth = torch.as_tensor(boxes, dtype=center.dtype, device=device)
        targets = torch.zeros_like(logits)
        if len(truth):
            overlap = (torch.minimum(ends[:, None], truth[:, 2:])
                       - torch.maximum(offsets[:, None], truth[:, :2])).clamp(min=0).prod(2)
            area = (truth[:, 2:] - truth[:, :2]).prod(1)
            iou = overlap / (span.prod(1)[:, None] + area - overlap).clamp(min=1)
            in_box = ((anchors[:, None] >= truth[:, :2]) & (anchors[:, None] < truth[:, 2:])).all(2)
            best, indices = iou.masked_fill(~in_box, -1).topk(min(8, len(logits)), dim=0)
            valid = best >= .20
            # Do not teach a poorly aligned box to outrank well-aligned boxes in NMS.
            targets.scatter_reduce_(0, indices[valid], best[valid], reduce='amax')
            separate = iou.max(dim=1).values < .10
        else:
            separate = torch.ones_like(logits, dtype=torch.bool)
        known_background = torch.as_tensor(negatives, device=device)
        col, row = anchors.long().T
        positive = targets > 0
        negative = separate & known_background[row, col] & ~positive
        hard = logits.detach().masked_fill(~negative, -torch.inf)
        scores, indices = hard.topk(min(64, hard.numel()))
        negative_ids = indices[scores.isfinite()]
    parts = []
    if positive.any():
        parts.append(F.binary_cross_entropy_with_logits(logits[positive], targets[positive]))
    if len(negative_ids):
        parts.append(F.softplus(logits[negative_ids]).mean())
    return sum(parts) if parts else None, int(positive.sum()), len(negative_ids)


def fit_detector(dataset, base_detector, output, *, steps=300, size=640, device='cpu', seed=42):
    import torch

    if steps < 1 or size < 128 or size % 32:
        raise ValueError('学習回数は1以上、入力サイズは128以上の32の倍数を指定してください。')
    folder, fingerprint, groups, annotations = read_reviews(dataset)
    stages = collections.defaultdict(list)
    for frame in groups['train']:
        stage = frame.get('instar')
        if stage is not None and (type(stage) is not int or stage not in range(1, 6)):
            raise ValueError('齢は1〜5または未確認です。')
        stages[stage].append(frame)
    if not stages:
        raise ValueError('確認済みの学習用画像がありません。')
    output = Path(output).resolve()
    if output.exists():
        raise FileExistsError(output)

    model = load_detector(base_detector, device).requires_grad_(False)
    classifier = model.model[-1].cv3
    # Small review sets do not support retuning the feature extractors.
    # Only adapt each scale's final class projection, leaving geometry frozen.
    for branch in classifier:
        branch[-1].requires_grad_(True)
    if model.model[-1].nc != 1:
        raise ValueError('単一クラスの蚕検出器が必要です。')
    optimizer = torch.optim.AdamW([p for p in classifier.parameters() if p.requires_grad], lr=.0001)
    rng = np.random.default_rng(seed)
    frames = {frame['image_sha256']: frame for frame in groups['train']}

    @functools.lru_cache(maxsize=4)
    def read_image(digest):
        return load_frame(folder, frames[digest])

    stage_order = list(stages)
    visits, positives, negatives, updates = collections.Counter(), 0, 0, 0
    for step in range(steps):
        if step % len(stage_order) == 0:
            rng.shuffle(stage_order)
        stage = stage_order[step % len(stage_order)]
        options = stages[stage]
        digest = options[rng.integers(len(options))]['image_sha256']
        rgb, labels = read_image(digest)
        inputs = training_view(rgb, labels, annotations[digest], size, rng)
        loss, pos, neg = classifier_loss(model, *inputs, device)
        if loss is None:
            continue
        if not torch.isfinite(loss):
            raise ValueError('学習中に無効な損失が生じました。')
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        visits[str(stage or 'unknown')] += 1
        positives += pos
        negatives += neg
        updates += 1
        if (step + 1) % 50 == 0:
            print(f'{step + 1}/{steps} steps, loss {loss.item():.4f}', flush=True)
    if not positives or not negatives:
        raise ValueError('学習には対応する蚕候補と、確認済みの背景が必要です。')
    metadata = {
        'format': 1, 'base_detector_sha256': MODEL_SHA256, 'dataset_sha256': fingerprint,
        'steps': steps, 'optimizer_steps': updates, 'input_size': size, 'seed': seed,
        'classifier_target': 'box_iou_for_matched_anchors', 'updated_layers': 'cv3_final_convs',
        'train_coverage': instar_coverage(groups['train']),
        'validation_coverage': instar_coverage(groups['validation']),
        'updates_by_instar': dict(visits), 'positive_anchors': positives,
        'negative_anchors': negatives, 'model_applied': False,
    }
    output.mkdir(parents=True, exist_ok=False)
    with tempfile.TemporaryDirectory(dir=output, prefix='.classifier-') as stage:
        temporary = Path(stage) / 'candidate.pt'
        torch.save({'metadata': metadata, 'classifier': classifier.state_dict()}, temporary)
        atomic(output / 'training.json', metadata)
        temporary.replace(output / 'candidate.pt')
    return metadata


def load_classifier(model, checkpoint, *, dataset_sha256=None):
    import torch

    payload = torch.load(checkpoint, weights_only=True, map_location='cpu')
    metadata = payload['metadata']
    if (metadata.get('format') != 1 or metadata.get('base_detector_sha256') != MODEL_SHA256
            or dataset_sha256 is not None and metadata.get('dataset_sha256') != dataset_sha256):
        raise ValueError('検出器・学習データと候補モデルの組み合わせが異なります。')
    classifier = model.model[-1].cv3
    if any(not isinstance(value, torch.Tensor) or not torch.isfinite(value).all()
           for value in payload['classifier'].values()):
        raise ValueError('候補モデルの重みが不正です。')
    classifier.load_state_dict(payload['classifier'])
    return metadata


def train_and_compare(dataset, models, output, *, steps=300, size=640):
    """Keep the trial private and evaluate on separate reviewed sources."""
    from instance_detector import MODEL_FILE
    from review_detector_evaluation import compare_detectors

    _, _, groups, _ = read_reviews(dataset)
    for split in ('train', 'validation'):
        if not any(frame['reviewed_animals'] for frame in groups[split]):
            raise ValueError('別の動画・撮影日の蚕を確認して、学習用と検証用の両方を用意してください。')
    if not any(frame.get('negative_pixels', 0) for frame in groups['train']):
        raise ValueError('学習用に、餌などを誤検出した候補を改善モードで削除して完了してください。')
    detector = Path(models) / MODEL_FILE
    texture = Path(models) / 'kaiko_texture.pt'
    if not detector.is_file() or not texture.is_file():
        raise ValueError('モデルがありません。先に通常の自動解析を実行してください。')
    fit_detector(dataset, detector, output, steps=steps, size=size)
    report = compare_detectors(dataset, detector, Path(output) / 'candidate.pt', texture)
    atomic(Path(output) / 'detector_evaluation_standard.json', report)
    return report


def main():
    import torch

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', required=True, type=Path)
    parser.add_argument('--base-detector', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--steps', type=int, default=300)
    parser.add_argument('--size', type=int, default=640)
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    args = parser.parse_args()
    torch.set_num_threads(3)
    cv2.setNumThreads(1)
    result = fit_detector(args.dataset, args.base_detector, args.output, steps=args.steps,
                          size=args.size, device=args.device)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
