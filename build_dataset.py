"""Create an audited detection dataset without modifying the raw Roboflow export."""
import argparse
from collections import Counter, defaultdict
import hashlib
import csv
import json
import math
from pathlib import Path
import random
import re
import shutil

from PIL import Image, ImageOps
import PIL
import yaml
from scripts.annotation_similarity import resolve_similar


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def labels(path):
    result = set()
    changes = Counter()
    for number, line in enumerate(path.read_text().splitlines(), 1):
        if not line.strip():
            continue
        v = list(map(float, line.split()))
        if not all(math.isfinite(x) for x in v) or not v[0].is_integer() or not 0 <= v[0] < 10:
            raise ValueError(f'{path}:{number}: invalid class or nonfinite value')
        c = int(v[0])
        if len(v) == 5:
            _, x, y, w, h = v
            if not (0 <= x <= 1 and 0 <= y <= 1 and 0 < w <= 1 and 0 < h <= 1):
                raise ValueError(f'{path}:{number}: invalid box')
            bounds = [x-w/2, y-h/2, x+w/2, y+h/2]
            clipped = [min(1, max(0, z)) for z in bounds]
            changes['clipped_boxes'] += clipped != bounds
            x1, y1, x2, y2 = clipped
        elif len(v) >= 7 and len(v) % 2 == 1:
            if not all(0 <= z <= 1 for z in v[1:]):
                raise ValueError(f'{path}:{number}: polygon outside image')
            x1, x2 = min(v[1::2]), max(v[1::2])
            y1, y2 = min(v[2::2]), max(v[2::2])
            changes['polygon_rows_converted'] += 1
        else:
            raise ValueError(f'{path}:{number}: unknown annotation format')
        if x2 <= x1 or y2 <= y1:
            raise ValueError(f'{path}:{number}: degenerate box')
        row = (c, *[round(z, 8) for z in ((x1+x2)/2, (y1+y2)/2, x2-x1, y2-y1)])
        changes['duplicate_rows_removed'] += row in result
        result.add(row)
    return sorted(result), dict(changes)


def source_key(name):
    key = name.split('.rf.')[0].lower()
    key = re.sub(r'^mirrored[_-]', '', key)
    key = re.sub(r'_(jpg|jpeg|png)$', '', key)
    # Conservative: exported numbered variants of a named source stay together.
    return re.sub(r'(?:_\d+)+$', '', key)


def fingerprint(im):
    gray = im.convert('L')
    a = list(gray.resize((8, 8)).get_flattened_data())
    mean = sum(a)/64
    ah = sum((v >= mean) << i for i, v in enumerate(a))
    d = list(gray.resize((9, 8)).get_flattened_data())
    dh = sum((d[y*9+x] > d[y*9+x+1]) << (y*8+x) for y in range(8) for x in range(8))
    return (ah << 64) | dh


def reviewed_selections(records, review):
    """Validate saved visual choices against current raw-derived alternatives."""
    if review.get('schema_version') != 1 or review.get('reviewer') != 'assistant_visual_review':
        raise ValueError('Unsupported visual review file')
    groups = defaultdict(list)
    for i, record in enumerate(records):
        groups[record['pixel_sha256']].append(i)
    selected = {}
    for pixel, decision in review['decisions'].items():
        members = groups.get(pixel, [])
        if not members or any(records[i]['suspected_binary_mask'] for i in members):
            raise ValueError(f'Unknown or masked review case: {pixel}')
        class_sets = {tuple(sorted({row[0] for row in records[i]['rows']})) for i in members}
        if len(class_sets) != 1:
            raise ValueError(f'Visual choice cannot resolve class disagreement: {pixel}')
        matches = [i for i in members if records[i]['source'] == decision['selected_source']]
        if len(matches) != 1 or decision.get('action') != 'select' or not decision.get('notes', '').strip():
            raise ValueError(f'Invalid selection: {pixel}')
        i = matches[0]
        rows = sorted([list(row) for row in records[i]['rows']])
        variant = hashlib.sha256(json.dumps(rows).encode()).hexdigest()[:16]
        if (rows != decision['rows'] or variant != decision['variant_id']
                or records[i]['sha256'] != decision['source_sha256']):
            raise ValueError(f'Review source or annotations changed: {pixel}')
        selected[pixel] = i
    for pixel, pending in review.get('pending', {}).items():
        if pixel not in groups or pixel in selected:
            raise ValueError(f'Invalid pending review case: {pixel}')
        for i in groups[pixel]:
            records[i]['review_note'] = pending['notes']
    return selected


def human_selections(records, review, manifest_bytes):
    """Import existing-alternative selections bound to the reviewed manifest."""
    if review.get('schema_version') != 1 or review.get('dataset_id') != hashlib.sha256(manifest_bytes).hexdigest():
        raise ValueError('Human decisions do not match the review manifest')
    base = json.loads(manifest_bytes)
    groups = defaultdict(list)
    for record in base:
        groups[record['pixel_sha256']].append(record)
    cases = {pixel: members for pixel, members in groups.items()
             if any(r['status'] == 'quarantined_conflicting_labels' for r in members)}
    current = {r['source']: (i, r) for i, r in enumerate(records)}
    selected = {}
    for pixel, decision in review['decisions'].items():
        if pixel not in cases or decision.get('action') != 'select':
            raise ValueError('Unknown case or unsupported action; this importer accepts selections only')
        if not isinstance(decision.get('notes'), str) or not decision.get('reviewed_at'):
            raise ValueError('Missing decision metadata')
        matches = [r for r in cases[pixel]
                   if hashlib.sha256(json.dumps(sorted(r['rows'])).encode()).hexdigest()[:16]
                   == decision.get('variant_id')]
        if not matches:
            raise ValueError(f'Unknown annotation alternative: {pixel}')
        for old in cases[pixel]:
            pair = current.get(old['source'])
            if pair is None:
                raise ValueError('Reviewed source missing')
            _, new = pair
            if (any(new[k] != old[k] for k in ('sha256', 'pixel_sha256', 'suspected_binary_mask'))
                    or [list(row) for row in new['rows']] != old['rows']
                    or new['suspected_binary_mask']):
                raise ValueError('Reviewed image or annotations changed')
        selected[pixel] = current[matches[0]['source']][0]
    return selected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--raw', type=Path, default=Path('data/raw'))
    parser.add_argument('--output', type=Path, default=Path('data/clean'))
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--auto-iou', type=float, default=0.7, help='Minimum matched IoU across every annotation pair')
    parser.add_argument('--visual-review', type=Path, help='Audited existing-alternative visual selections')
    parser.add_argument('--human-review', type=Path, help='Gallery export containing human selections')
    parser.add_argument('--review-manifest', type=Path, help='Manifest used to create the human review gallery')
    args = parser.parse_args()
    if bool(args.human_review) != bool(args.review_manifest):
        parser.error('--human-review and --review-manifest must be provided together')
    if not 0 < args.auto_iou <= 1:
        parser.error('--auto-iou must be in (0, 1]')
    raw, out = args.raw.resolve(), args.output.resolve()
    if out.exists() or out == raw or raw in out.parents or out in raw.parents:
        parser.error('Output must be a new directory separate from the raw dataset')
    before = {str(p.relative_to(raw)): sha(p) for p in sorted(raw.rglob('*')) if p.is_file()}
    config = yaml.safe_load((raw/'data.yaml').read_text())
    names = config['names']
    assert len(names) == 10
    records = []
    thumbnails = []
    for split in ('train', 'valid', 'test'):
        for path in sorted((raw/split/'images').iterdir()):
            if not path.is_file():
                continue
            label = raw/split/'labels'/f'{path.stem}.txt'
            rows, changes = labels(label)
            with Image.open(path) as im:
                im.load()  # Decode every image; failures stop preparation.
                rgb = im.convert('RGB')
                pixel = hashlib.sha256(str(rgb.size).encode()+rgb.tobytes()).hexdigest()
                # Ignore near-black padding when comparing visual content.
                crop_bounds = rgb.convert('L').point(lambda p: 255 if p > 20 else 0).getbbox()
                crop = rgb.crop(crop_bounds) if crop_bounds else rgb
                small = crop.resize((32, 32))
                values = list(small.get_flattened_data())
                gray_fraction = sum(max(v)-min(v) <= 3 for v in values)/len(values)
                binary_fraction = sum(max(v) < 20 or min(v) > 235 for v in values)/len(values)
                is_mask = gray_fraction > .995 and binary_fraction > .90
                fingerprints = [fingerprint(crop), fingerprint(ImageOps.mirror(crop))]
                thumbnails.append((small.tobytes(), ImageOps.mirror(small).tobytes()))
            records.append(dict(source=str(path.relative_to(raw)), source_label=str(label.relative_to(raw)),
                                sha256=before[str(path.relative_to(raw))], pixel_sha256=pixel,
                                source_key=source_key(path.name), fingerprints=fingerprints,
                                rows=rows, changes=changes, suspected_binary_mask=is_mask))
    print(f'Decoded and parsed {len(records)} image/label pairs', flush=True)
    review = json.loads(args.visual_review.read_text()) if args.visual_review else None
    reviewed = reviewed_selections(records, review) if review else {}
    human_review = json.loads(args.human_review.read_text()) if args.human_review else None
    human = human_selections(records, human_review, args.review_manifest.read_bytes()) if human_review else {}
    if reviewed.keys() & human.keys():
        raise ValueError('Human and assistant selections overlap')
    parent = list(range(len(records)))
    def find(i):
        while i != parent[i]:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    edges = []
    def join(a, b, reason):
        aroot, broot = find(a), find(b)
        if aroot != broot:
            parent[broot] = aroot
            edges.append(dict(a=a, b=b, reason=reason))
    for field in ('sha256', 'pixel_sha256', 'source_key'):
        seen = {}
        for i, rec in enumerate(records):
            key = rec[field]
            if key in seen:
                join(seen[key], i, field)
            else:
                seen[key] = i
    # 128-bit combined average/difference hash, including horizontal mirrors.
    # Group candidates conservatively; never delete based on perceptual hashes.
    unique = {}
    for i, rec in enumerate(records):
        unique.setdefault(rec['pixel_sha256'], i)
    indices = list(unique.values())
    for pos, i in enumerate(indices):
        a, am = records[i]['fingerprints']
        for j in indices[:pos]:
            b = records[j]['fingerprints'][0]
            if records[i]['suspected_binary_mask'] or records[j]['suspected_binary_mask']:
                continue
            if min((a ^ b).bit_count(), (am ^ b).bit_count()) <= 6:
                # Color agreement on cropped content prevents padding/hash collisions.
                target = thumbnails[j][0]
                error = min(sum(abs(x-y) for x, y in zip(candidate, target))/len(target)
                            for candidate in thumbnails[i])
                if error <= 8:
                    join(i, j, 'visual_similarity_hash6_color_mae8')
    pixels = defaultdict(list)
    for i, rec in enumerate(records):
        pixels[rec['pixel_sha256']].append(i)
    active = []
    automatic_decisions = []
    for members in pixels.values():
        signatures = {tuple(tuple(row) for row in records[i]['rows']) for i in members}
        if any(records[i]['suspected_binary_mask'] for i in members):
            for i in members:
                records[i]['status'] = 'quarantined_suspected_binary_mask'
        elif records[members[0]]['pixel_sha256'] in human:
            pixel = records[members[0]]['pixel_sha256']
            chosen = human[pixel]
            active.append(chosen)
            for i in members:
                records[i]['status'] = 'retained' if i == chosen else 'duplicate_removed'
                records[i]['human_representative'] = chosen
                records[i]['human_review'] = human_review['decisions'][pixel]
                records[i].pop('review_note', None)
                if i != chosen:
                    records[i]['duplicate_of'] = chosen
        elif records[members[0]]['pixel_sha256'] in reviewed:
            pixel = records[members[0]]['pixel_sha256']
            chosen = reviewed[pixel]
            active.append(chosen)
            for i in members:
                records[i]['status'] = 'retained' if i == chosen else 'duplicate_removed'
                records[i]['visual_representative'] = chosen
                records[i]['visual_review_note'] = review['decisions'][pixel]['notes']
                if i != chosen:
                    records[i]['duplicate_of'] = chosen
        elif len(signatures) > 1:
            selected, minimum = resolve_similar([records[i]['rows'] for i in members], args.auto_iou)
            if selected is None:
                for i in members:
                    records[i]['status'] = 'quarantined_conflicting_labels'
                    records[i]['minimum_annotation_iou'] = minimum
            else:
                chosen = members[selected]
                active.append(chosen)
                for i in members:
                    records[i]['status'] = 'retained' if i == chosen else 'duplicate_removed'
                    records[i]['minimum_annotation_iou'] = minimum
                    records[i]['automatic_representative'] = chosen
                    if i != chosen:
                        records[i]['duplicate_of'] = chosen
                automatic_decisions.append(dict(pixel_sha256=records[chosen]['pixel_sha256'],
                    selected_source=records[chosen]['source'], selected_rows=records[chosen]['rows'],
                    minimum_pairwise_matched_iou=minimum, threshold=args.auto_iou,
                    member_sources=[records[i]['source'] for i in members]))
        else:
            active.append(members[0])
            records[members[0]]['status'] = 'retained'
            for i in members[1:]:
                records[i]['status'] = 'duplicate_removed'
                records[i]['duplicate_of'] = members[0]
    groups = defaultdict(list)
    for i in active:
        groups[find(i)].append(i)
    ratios = {'train': .7, 'val': .2, 'test': .1}
    totals = [len(active)] + [sum(any(row[0] == c for row in records[i]['rows']) for i in active) for c in range(10)]
    vectors = {g: [len(ids)] + [sum(any(row[0] == c for row in records[i]['rows']) for i in ids) for c in range(10)] for g, ids in groups.items()}
    rng = random.Random(args.seed)
    best = None
    for trial in range(100):
        order = list(groups)
        rng.shuffle(order)
        order.sort(key=lambda g: max(v/max(t, 1) for v, t in zip(vectors[g], totals)), reverse=True)
        counts = {s: [0]*11 for s in ratios}
        assignment = {}
        for g in order:
            v = vectors[g]
            def delta(s):
                return sum(((counts[s][k]+v[k]-totals[k]*ratios[s])**2 - (counts[s][k]-totals[k]*ratios[s])**2)/max(totals[k]*ratios[s], 1)**2 for k in range(11))
            split = min(ratios, key=delta)
            assignment[g] = split
            counts[split] = [a+b for a, b in zip(counts[split], v)]
        score = sum(((counts[s][k]-totals[k]*ratios[s])/max(totals[k]*ratios[s], 1))**2 for s in ratios for k in range(11))
        if best is None or score < best[0]:
            best = score, assignment, counts
    _, assignment, counts = best
    assert all(all(n > 0 for n in values) for values in counts.values()), 'Missing class coverage'
    out.mkdir()
    summary = {}
    for split in ratios:
        (out/split/'images').mkdir(parents=True)
        (out/split/'labels').mkdir()
        summary[split] = dict(images=0, empty_labels=0, boxes_per_class={n: 0 for n in names})
    for i, rec in enumerate(records):
        rec['group_id'] = find(i)
        if rec['status'] != 'retained':
            continue
        split = assignment[find(i)]
        rec['split'] = split
        filename = f'{i:05d}_{Path(rec["source"]).name}'
        rec['output_image'] = f'{split}/images/{filename}'
        rec['output_label'] = f'{split}/labels/{Path(filename).stem}.txt'
        shutil.copyfile(raw/rec['source'], out/rec['output_image'])
        text = ''.join(f'{row[0]} ' + ' '.join(f'{v:.8f}' for v in row[1:]) + '\n' for row in rec['rows'])
        (out/rec['output_label']).write_text(text)
        summary[split]['images'] += 1
        summary[split]['empty_labels'] += not rec['rows']
        for row in rec['rows']:
            summary[split]['boxes_per_class'][names[row[0]]] += 1
    cleaned_config = dict(train='train/images', val='val/images', test='test/images', nc=10, names=names)
    (out/'data.yaml').write_text(yaml.safe_dump(cleaned_config, sort_keys=False))
    # Independent checks against emitted files and unchanged source contents.
    for i in active:
        rec = records[i]
        assert sha(out/rec['output_image']) == rec['sha256']
        emitted, changes = labels(out/rec['output_label'])
        assert len(emitted) == len(rec['rows'])
        assert changes.get('polygon_rows_converted', 0) == 0
    for field in ('sha256', 'pixel_sha256', 'source_key', 'group_id'):
        seen = defaultdict(set)
        for i in active:
            seen[records[i][field]].add(records[i]['split'])
        assert all(len(s) == 1 for s in seen.values()), field
    after = {str(p.relative_to(raw)): sha(p) for p in sorted(raw.rglob('*')) if p.is_file()}
    assert before == after, 'Raw source changed during preparation'
    report = dict(auto_iou_threshold=args.auto_iou, auto_resolved_groups=len(automatic_decisions), seed=args.seed, target_ratios=ratios, raw_files_verified_unchanged=len(before),
                  raw_images=len(records), status_counts=dict(Counter(r['status'] for r in records)),
                  changes=dict(sum((Counter(r['changes']) for r in records), Counter())),
                  groups=len(groups), largest_group=max(map(len, groups.values())), splits=summary,
                  grouping_edge_counts=dict(Counter(e['reason'] for e in edges)),
                  dependencies={'Pillow': PIL.__version__, 'PyYAML': yaml.__version__},
                  limitations=['Filename/perceptual grouping is conservative, not patient identity verification.',
                               'Similar annotation sets choose an existing representative; substantial conflicts remain excluded.',
                               'Empty labels retained; human annotation review remains necessary.',
                               'Suspected binary masks excluded by grayscale/binary thumbnail heuristic; review manifest.'])
    report['preparation_script_sha256'] = sha(Path(__file__))
    report['visually_resolved_groups'] = len(reviewed)
    report['human_resolved_groups'] = len(human)
    if human_review:
        report['human_review_sha256'] = sha(args.human_review)
        report['human_review_manifest_sha256'] = sha(args.review_manifest)
        (out/'human_review_decisions.json').write_bytes(args.human_review.read_bytes())
    report['remaining_conflict_groups'] = len({r['pixel_sha256'] for r in records if r['status'] == 'quarantined_conflicting_labels'})
    if review:
        report['visual_review_sha256'] = sha(args.visual_review)
        (out/'visual_review_decisions.json').write_text(json.dumps(review, indent=2)+'\n')
        report['limitations'].append('Visual selections choose existing boxes; they are not expert validation of annotation completeness or class correctness.')
    with (out/'review_queue.csv').open('w', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['source_image', 'source_label', 'reason', 'pixel_sha256', 'classes'])
        for rec in records:
            if rec['status'].startswith('quarantined'):
                writer.writerow([rec['source'], rec['source_label'], rec['status'], rec['pixel_sha256'],
                                 ';'.join(names[c] for c in sorted({row[0] for row in rec['rows']}))])
    (out/'automatic_decisions.json').write_text(json.dumps(automatic_decisions, indent=2)+'\n')
    (out/'audit.json').write_text(json.dumps(report, indent=2)+'\n')
    (out/'manifest.json').write_text(json.dumps(records, indent=2)+'\n')
    (out/'grouping_edges.json').write_text(json.dumps(edges, indent=2)+'\n')
    (out/'raw_checksums.json').write_text(json.dumps(before, indent=2)+'\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
