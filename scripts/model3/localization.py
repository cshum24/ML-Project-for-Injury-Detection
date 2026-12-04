"""Box-only AP and fixed-threshold localization, independent of predicted labels.

AP adds class-agnostic NMS to cached class-aware detections. Fixed-threshold
diagnostics retain the original detections, matching our Model 1/2 analysis.
"""
import numpy as np
from scipy.optimize import linear_sum_assignment
from ultralytics.utils.metrics import compute_ap


def iou_matrix(a, b):
    a = np.asarray(a, dtype=float).reshape(-1, 4)
    b = np.asarray(b, dtype=float).reshape(-1, 4)
    intersection = np.maximum(0, np.minimum(a[:, None, 2:], b[None, :, 2:]) -
                              np.maximum(a[:, None, :2], b[None, :, :2])).prod(2)
    areas_a = np.maximum(0, a[:, 2:] - a[:, :2]).prod(1)
    areas_b = np.maximum(0, b[:, 2:] - b[:, :2]).prod(1)
    return intersection / np.maximum(areas_a[:, None] + areas_b[None, :] - intersection, 1e-12)


def nms(boxes, scores, threshold=.7):
    order = np.argsort(-np.asarray(scores), kind='stable')
    keep = []
    while len(order):
        best = order[0]
        keep.append(best)
        order = order[1:]
        if len(order):
            order = order[iou_matrix(np.asarray(boxes)[[best]], np.asarray(boxes)[order])[0] <= threshold]
    return np.asarray(keep, dtype=int)


def hungarian_matches(ious, threshold):
    """Maximize valid match count first, then total IoU; never reuse a box."""
    if not ious.size:
        return []
    valid = ious >= threshold
    reward = valid * (min(ious.shape) + 1 + ious)
    rows, cols = linear_sum_assignment(reward, maximize=True)
    return [(int(g), int(p)) for g, p in zip(rows, cols) if valid[g, p]]


def evaluate_localization(records, names, confidence=.25):
    names = {int(k): v for k, v in names.items()}
    bins = {c: dict(instances=0, found50=0, found75=0, correct_class50=0, ious=[]) for c in names}
    thresholds = np.linspace(.5, .95, 10)
    all_scores, all_tp = [], []
    removed = 0
    for record in records:
        gt = np.asarray(record['gt_boxes']).reshape(-1, 4)
        gc = np.asarray(record['gt_classes'], dtype=int)
        boxes = np.asarray(record['boxes']).reshape(-1, 4)
        pc = np.asarray(record['classes'], dtype=int)
        scores = np.asarray(record['confidence'])
        for c in gc:
            bins[int(c)]['instances'] += 1
        selected = np.flatnonzero(scores >= confidence)
        overlaps = iou_matrix(gt, boxes[selected])
        for threshold, key in ((.5, 'found50'), (.75, 'found75')):
            for g, p in hungarian_matches(overlaps, threshold):
                item = bins[int(gc[g])]
                item[key] += 1
                if threshold == .5:
                    item['ious'].append(float(overlaps[g, p]))
                    item['correct_class50'] += int(gc[g] == pc[selected[p]])
        keep = nms(boxes, scores)
        removed += len(boxes) - len(keep)
        overlaps = iou_matrix(gt, boxes[keep])
        tp = np.zeros((len(keep), len(thresholds)), dtype=bool)
        for t, threshold in enumerate(thresholds):
            available = np.ones(len(gt), dtype=bool)
            for p in range(len(keep)):
                candidates = np.flatnonzero(available & (overlaps[:, p] >= threshold))
                if len(candidates):
                    g = candidates[np.argmax(overlaps[candidates, p])]
                    available[g] = False
                    tp[p, t] = True
        all_scores.extend(scores[keep].tolist())
        all_tp.append(tp)
    total = sum(x['instances'] for x in bins.values())
    tp = np.concatenate(all_tp) if all_tp else np.zeros((0, 10), dtype=bool)
    tp = tp[np.argsort(-np.asarray(all_scores), kind='stable')]
    ap = np.zeros(10)
    if len(tp) and total:
        cumulative = tp.cumsum(0)
        for t in range(10):
            ap[t] = compute_ap(cumulative[:, t] / total, cumulative[:, t] / np.arange(1, len(tp) + 1))[0]

    def summarize(item):
        return {k: v for k, v in item.items() if k != 'ious'} | dict(
            recall50=item['found50'] / max(item['instances'], 1),
            recall75=item['found75'] / max(item['instances'], 1),
            mean_iou_matched50=float(np.mean(item['ious'])) if item['ious'] else None,
            classification_accuracy_matched50=item['correct_class50'] / item['found50'] if item['found50'] else None)

    overall = {k: sum(x[k] for x in bins.values()) for k in ('instances', 'found50', 'found75', 'correct_class50')}
    overall['ious'] = [v for x in bins.values() for v in x['ious']]
    return dict(images=len(records), box_only=dict(AP50=float(ap[0]), AP75=float(ap[5]), AP50_95=float(ap.mean())),
                fixed_threshold=summarize(overall), per_class={names[c]: summarize(x) for c, x in bins.items()},
                method=dict(confidence_floor=.001, diagnostic_confidence=confidence, original_nms_iou=.7,
                            additional_ap_nms_iou=.7, additional_nms_removed=removed,
                            ap_matching='confidence-ordered, one-to-one; 101-point interpolated AP',
                            diagnostic_matching='class-agnostic Hungarian: match count, then summed IoU',
                            notes='Class accuracy is conditional on IoU>=0.5 matches. Box-only AP still depends on confidence and original NMS.'))
