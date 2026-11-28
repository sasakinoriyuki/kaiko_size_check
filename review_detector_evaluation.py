"""Compare a review-trained texture checkpoint through the normal instance detector."""
from hashlib import sha256
import json
from pathlib import Path

import cv2

from improvement_review import atomic
from measurement import Settings
from review_learning import load_frame, match_contours


def score_frame(candidates, confirmed):
    counted = [item for item in candidates if item.counted]
    predicted = [{'polygon': item.contour.reshape(-1, 2).tolist()} for item in counted]
    matches = match_contours(predicted, confirmed)
    found = {truth_i for _, truth_i, _ in matches}
    linked = {pred_i for pred_i, _, _ in matches}
    return {
        'reviewed_animal_count': len(confirmed),
        'estimated_animal_count': len(counted),
        'absolute_count_error': abs(len(counted) - len(confirmed)),
        'missed_review_ids': [obj['id'] for i, obj in enumerate(confirmed) if i not in found],
        'unmatched_counted_ids': [item.instance_id for i, item in enumerate(counted) if i not in linked],
        'matches': [
            {
                'review_id': confirmed[truth_i]['id'],
                'predicted_id': counted[pred_i].instance_id,
                'review_visibility': confirmed[truth_i]['visibility'],
                'contour_iou': iou,
                'length_px': None if counted[pred_i].length_px is None else float(counted[pred_i].length_px),
                'width_px': None if counted[pred_i].width_px is None else float(counted[pred_i].width_px),
            } for pred_i, truth_i, iou in matches
        ],
    }


def summarize_scores(scores):
    reviewed = sum(score['reviewed_animal_count'] for score in scores)
    estimated = sum(score['estimated_animal_count'] for score in scores)
    matches = [match for score in scores for match in score['matches']]
    matched = len(matches)
    return {
        'reviewed_animals': reviewed,
        'counted_animals': estimated,
        'matched_animals': matched,
        'missed_animals': reviewed - matched,
        'unmatched_counted_animals': estimated - matched,
        'mean_absolute_count_error': sum(s['absolute_count_error'] for s in scores) / len(scores),
        'mean_matched_contour_iou': sum(m['contour_iou'] for m in matches) / matched if matched else None,
        'full_length_estimates_on_partial_animals': sum(
            m['review_visibility'] == 'partial' and m['length_px'] is not None for m in matches
        ),
    }


def compare_instance_models(dataset, base_path, candidate_path, *, detector_path=None):
    """Evaluate both checkpoints on the same confirmed validation frames."""
    from instance_detector import LocalInstanceSegmenter
    from silkworm_scratch import load_model

    folder = Path(dataset).resolve()
    manifest_bytes = (folder / 'dataset.json').read_bytes()
    manifest = json.loads(manifest_bytes)
    if manifest.get('annotation_origin') != 'completed_human_reviews':
        raise ValueError('完了した画像から作成した学習データを指定してください。')
    training = [frame for frame in manifest['frames'] if frame['split'] == 'train']
    validation = [frame for frame in manifest['frames'] if frame['split'] == 'validation']
    if not training or not validation:
        raise ValueError('学習用と検証用の画像が必要です。')
    train_hashes = {frame['image_sha256'] for frame in training}
    validation_hashes = {frame['image_sha256'] for frame in validation}
    train_sources = {key for frame in training for key in frame['source_keys']}
    validation_sources = {key for frame in validation for key in frame['source_keys']}
    if train_hashes & validation_hashes or train_sources & validation_sources:
        raise ValueError('同じ画像・動画・撮影日が学習用と検証用に含まれています。')
    base_path, candidate_path = Path(base_path), Path(candidate_path)
    base_hash = sha256(base_path.read_bytes()).hexdigest()
    candidate_hash = sha256(candidate_path.read_bytes()).hexdigest()
    candidate, metadata = load_model(candidate_path)
    if (metadata.get('review_dataset_sha256') != sha256(manifest_bytes).hexdigest()
            or metadata.get('base_checkpoint_sha256') != base_hash
            or set(metadata.get('review_training_sources', [])) != train_hashes
            or set(metadata.get('review_validation_sources', [])) != validation_hashes):
        raise ValueError('試験モデルと学習データ、または元のモデルの組み合わせが異なります。')
    baseline, _ = load_model(base_path)
    annotations = {item['source_sha256']: item['objects'] for item in manifest['instance_annotations']}
    detector = LocalInstanceSegmenter(model_path=detector_path, texture_model_path=base_path)
    settings = Settings()
    rows = []
    for frame in validation:
        rgb, _ = load_frame(folder, frame)
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        digest = frame['image_sha256']
        confirmed = annotations[digest]
        if any(obj.get('review_status') != 'human_confirmed' for obj in confirmed):
            raise ValueError('検証画像に未確認の輪郭が含まれています。')
        row = {'source_sha256': digest, 'source_keys': frame['source_keys']}
        for label, texture in [('before', baseline), ('candidate', candidate)]:
            detector.texture_model = texture
            predictions, _ = detector.analyze(bgr, settings)
            row[label] = score_frame(predictions, confirmed)
        rows.append(row)

    return {
        'images': len(rows),
        'base_texture_sha256': base_hash,
        'candidate_texture_sha256': candidate_hash,
        'instance_model_sha256': detector.model_sha256,
        'before': summarize_scores([row['before'] for row in rows]),
        'candidate': summarize_scores([row['candidate'] for row in rows]),
        'matching_threshold': .5,
        'scope': 'visible animals in completed reviews, held out from this review update',
        'base_training_overlap_checked': False,
        'model_applied': False,
        'details': rows,
    }


def main():
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, required=True)
    parser.add_argument('--base-model', type=Path, required=True)
    parser.add_argument('--candidate', type=Path, required=True)
    parser.add_argument('--detector', type=Path)
    args = parser.parse_args()
    report = compare_instance_models(args.dataset, args.base_model, args.candidate,
                                     detector_path=args.detector)
    output = args.candidate.parent / 'instance_evaluation.json'
    atomic(output, report)
    print(json.dumps({key: value for key, value in report.items() if key != 'details'},
                     ensure_ascii=False, indent=2))
    print(output)


if __name__ == '__main__':
    main()
