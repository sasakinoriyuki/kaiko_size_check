"""Compare review-trained checkpoints through the normal instance detector."""
from hashlib import sha256
import json
from pathlib import Path

import cv2

from improvement_review import atomic
from measurement import Settings
from review_learning import instar_coverage, load_frame, match_contours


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
        'images': len(scores),
        'reviewed_animals': reviewed,
        'counted_animals': estimated,
        'matched_animals': matched,
        'missed_animals': reviewed - matched,
        'unmatched_counted_animals': estimated - matched,
        'recall': matched / reviewed if reviewed else None,
        'precision': matched / estimated if estimated else None,
        'mean_absolute_count_error': sum(s['absolute_count_error'] for s in scores) / len(scores) if scores else None,
        'mean_matched_contour_iou': sum(m['contour_iou'] for m in matches) / matched if matched else None,
        'full_length_estimates_on_partial_animals': sum(
            m['review_visibility'] == 'partial' and m['length_px'] is not None for m in matches
        ),
    }


def evaluate_detector(detector, folder, frames, annotations, mode='standard'):
    settings = Settings(ai_search=mode)
    rows = []
    for frame in frames:
        rgb, _ = load_frame(folder, frame)
        digest = frame['image_sha256']
        candidates, _ = detector.analyze(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), settings)
        rows.append({'source_sha256': digest, 'instar': frame.get('instar'),
                     'instar_source': frame.get('instar_source'),
                     **score_frame(candidates, annotations[digest])})
    return {
        'overall': summarize_scores(rows),
        'by_instar': {stage: summarize_scores([row for row in rows if str(row['instar'] or 'unknown') == stage])
                      for stage in ('1', '2', '3', '4', '5', 'unknown')},
        'details': rows,
    }


def compare_detectors(dataset, base_detector, candidate_path, texture_path, *, mode='standard'):
    from instance_detector import LocalInstanceSegmenter
    from review_detector_training import load_classifier, read_reviews

    folder, fingerprint, groups, annotations = read_reviews(dataset)
    validation = groups['validation']
    if not groups['train'] or not validation:
        raise ValueError('学習用と、別の撮影元の検証用画像が必要です。')
    detector = LocalInstanceSegmenter(model_path=base_detector, texture_model_path=texture_path)
    before = evaluate_detector(detector, folder, validation, annotations, mode)
    load_classifier(detector.model, candidate_path, dataset_sha256=fingerprint)
    after = evaluate_detector(detector, folder, validation, annotations, mode)
    coverage = {split: instar_coverage(frames) for split, frames in groups.items()}
    return {
        'search_mode': mode, 'instar_coverage': coverage,
        'instars_missing_reviewed_validation_animals': [
            stage for stage in range(1, 6) if coverage['validation'][str(stage)]['reviewed_animals'] == 0
        ],
        'before': before, 'candidate': after,
        'matching_threshold': .5, 'scope': 'counted visible animals on grouped validation frames',
        'base_training_overlap_checked': False, 'model_applied': False,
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
    parser.add_argument('--base-model', type=Path,
                        help='Base texture weight for a texture-candidate evaluation')
    parser.add_argument('--candidate', type=Path, required=True)
    parser.add_argument('--detector', type=Path)
    parser.add_argument('--texture', type=Path,
                        help='Unchanged texture weight for a detector-candidate evaluation')
    parser.add_argument('--mode', choices=['standard', 'fine'], default='standard')
    args = parser.parse_args()
    if args.texture is not None and args.detector is not None and args.base_model is None:
        report = compare_detectors(args.dataset, args.detector, args.candidate, args.texture,
                                   mode=args.mode)
        public_summary = {**report, **{key: {k: v for k, v in report[key].items() if k != 'details'}
                                       for key in ('before', 'candidate')}}
        output = args.candidate.parent / f'detector_evaluation_{args.mode}.json'
    elif args.base_model is not None and args.texture is None:
        report = compare_instance_models(args.dataset, args.base_model, args.candidate,
                                         detector_path=args.detector)
        public_summary = {key: value for key, value in report.items() if key != 'details'}
        output = args.candidate.parent / 'instance_evaluation.json'
    else:
        parser.error('Specify --base-model for a texture candidate or --detector and --texture for a detector candidate.')
    atomic(output, report)
    print(json.dumps(public_summary, ensure_ascii=False, indent=2))
    print(output)


if __name__ == '__main__':
    main()
