"""Deterministic, class-preserving matching of detection annotation sets."""
from collections import Counter


def box_iou(a, b):
    if a[0] != b[0]:
        return 0.0
    def corners(r):
        _, x, y, w, h = r
        return x-w/2, y-h/2, x+w/2, y+h/2
    ax, ay, ar, ab = corners(a)
    bx, by, br, bb = corners(b)
    intersection = max(0, min(ar, br)-max(ax, bx))*max(0, min(ab, bb)-max(ay, by))
    union = a[3]*a[4]+b[3]*b[4]-intersection
    return intersection/union if union > 0 else 0.0


def set_similarity(a, b):
    """Maximum minimum IoU under a one-to-one, same-class assignment."""
    if Counter(r[0] for r in a) != Counter(r[0] for r in b):
        return 0.0
    if not a:
        return 1.0
    matrix = [[box_iou(x, y) if x[0] == y[0] else -1 for y in b] for x in a]
    def possible(threshold):
        assigned = {}
        def match(i, seen):
            for j, score in enumerate(matrix[i]):
                if score < threshold or j in seen:
                    continue
                seen.add(j)
                if j not in assigned or match(assigned[j], seen):
                    assigned[j] = i
                    return True
            return False
        return all(match(i, set()) for i in range(len(a)))
    candidates = sorted({score for row in matrix for score in row if score >= 0})
    lo, hi = 0, len(candidates)-1
    best = 0.0
    while lo <= hi:
        mid = (lo+hi)//2
        if possible(candidates[mid]):
            best = candidates[mid]
            lo = mid+1
        else:
            hi = mid-1
    return best


def resolve_similar(annotation_sets, threshold=.7):
    """Require agreement across ALL pairs, then select an existing medoid set."""
    if not .0 < threshold <= 1:
        raise ValueError('IoU threshold must be in (0, 1]')
    if not annotation_sets:
        raise ValueError('No annotations supplied')
    unique = sorted({tuple(sorted(tuple(row) for row in rows)) for rows in annotation_sets})
    scores = [0.0]*len(unique)
    minimum = 1.0
    for i in range(len(unique)):
        for j in range(i):
            score = set_similarity(unique[i], unique[j])
            minimum = min(minimum, score)
            scores[i] += score
            scores[j] += score
    if minimum + 1e-10 < threshold:
        return None, minimum
    chosen = unique[max(range(len(unique)), key=lambda i: scores[i])]
    index = next(i for i, rows in enumerate(annotation_sets) if tuple(sorted(tuple(r) for r in rows)) == chosen)
    return index, minimum
