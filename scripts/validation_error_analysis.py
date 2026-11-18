"""Reproduce validation diagnostics from captured predictions; never reads test images."""
import json
from collections import Counter
from pathlib import Path
import html
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT/'runs/v1/validation_analysis'
OUT = ROOT/'reports/validation_analysis'
PRIORITY = [0, 1, 5]


def ious(a, b):
    a, b = np.asarray(a).reshape(-1, 4), np.asarray(b).reshape(-1, 4)
    intersection = np.maximum(0, np.minimum(a[:, None, 2:], b[None, :, 2:]) - np.maximum(a[:, None, :2], b[None, :, :2])).prod(2)
    union = np.maximum(0, a[:, 2:]-a[:, :2]).prod(1)[:, None] + np.maximum(0, b[:, 2:]-b[:, :2]).prod(1)[None, :] - intersection
    return intersection / np.maximum(union, 1e-10)


def match(record, confidence=.25):
    """Confidence-ordered same-class TP matching, then exclusive residual diagnostics."""
    selected = sorted([i for i,c in enumerate(record['confidence']) if c >= confidence], key=lambda i: -record['confidence'][i])
    overlap = ious(record['gt_boxes'], record['boxes'])
    gc, pc = record['gt_classes'], record['classes']
    available = set(range(len(gc)))
    pairs, remaining = [], []
    for p in selected:
        choices = [g for g in available if gc[g] == pc[p] and overlap[g,p] >= .5]
        if choices:
            g = max(choices, key=lambda g: overlap[g,p]); available.remove(g)
            pairs.append((g,p,float(overlap[g,p])))
        else: remaining.append(p)
    residual = []
    for kind in ['confusion', 'localization']:
        edges = sorted([(float(overlap[g,p]), g,p) for g in available for p in remaining
            if (gc[g] != pc[p] and overlap[g,p] >= .5 if kind == 'confusion' else gc[g] == pc[p] and .1 <= overlap[g,p] < .5)], reverse=True)
        for ov,g,p in edges:
            if g in available and p in remaining:
                available.remove(g); remaining.remove(p); residual.append((kind,g,p,ov))
    for g in sorted(available): residual.append(('miss',g,None,0.))
    for p in remaining:
        duplicate = any(gc[g] == pc[p] and overlap[g,p] >= .5 for g,_,_ in pairs)
        residual.append(('duplicate' if duplicate else 'unmatched_prediction',None,p,0.))
    return pairs, residual, selected


def summarize(records, confidence):
    counts = [dict(tp=0, fp=0, fn=0, gt_errors=Counter(), fp_errors=Counter(), matched_ious=[], sizes={s:[0,0] for s in ['<1%', '1–6.25%', '≥6.25%']}) for _ in range(10)]
    matrix = np.zeros((11,11), dtype=int)
    details=[]
    for record in records:
        pairs, errors, selected = match(record, confidence)
        good = {g for g,_,_ in pairs}
        for g,c in enumerate(record['gt_classes']):
            box = record['gt_boxes'][g]; area = (box[2]-box[0])*(box[3]-box[1])/np.prod(record['shape'])
            size = '<1%' if area < .01 else '1–6.25%' if area < .0625 else '≥6.25%'
            counts[c]['sizes'][size][1] += 1; counts[c]['sizes'][size][0] += int(g in good)
        for g,p,ov in pairs:
            c=record['gt_classes'][g]; counts[c]['tp']+=1; counts[c]['matched_ious'].append(ov); matrix[c,c]+=1
        for kind,g,p,ov in errors:
            gc=record['gt_classes'][g] if g is not None else 10
            pc=record['classes'][p] if p is not None else 10
            if g is not None: counts[gc]['fn']+=1; counts[gc]['gt_errors'][kind]+=1
            if p is not None: counts[pc]['fp']+=1; counts[pc]['fp_errors'][kind]+=1
            # Localization failures count as both a miss and extra detection at IoU .5.
            if kind == 'localization': matrix[gc,10]+=1; matrix[10,pc]+=1
            else: matrix[gc,pc]+=1
        details.append(dict(image=record['image'], pairs=pairs, errors=errors))
    for c in counts:
        c['precision']=c['tp']/max(1,c['tp']+c['fp']); c['recall']=c['tp']/max(1,c['tp']+c['fn'])
        c['f1']=2*c['tp']/max(1,2*c['tp']+c['fp']+c['fn'])
        c['median_matched_iou']=float(np.median(c['matched_ious'])) if c['matched_ious'] else None
        c['matched_iou_ge_75']=sum(i>=.75 for i in c['matched_ious'])
    return counts,matrix,details


def main():
    OUT.mkdir(parents=True,exist_ok=True); (OUT/'examples').mkdir(exist_ok=True)
    records=json.loads((SOURCE/'predictions.json').read_text()); metrics=json.loads((SOURCE/'metrics.json').read_text())
    names=[metrics['names'][str(i)] for i in range(10)]
    counts,matrix,details=summarize(records,.25)
    thresholds=[.05,.1,.15,.2,.25,.3,.4,.5,.6,.7,.8,.9]
    sweeps={str(t):summarize(records,t)[0] for t in thresholds}
    summary=dict(confidence=.25,match_iou=.5,official=metrics,classes={names[i]:c for i,c in enumerate(counts)},thresholds=sweeps,confusion_matrix=matrix.tolist())
    (OUT/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    (SOURCE/'error_details.json').write_text(json.dumps(details,indent=2)+'\n')
    fig,axes=plt.subplots(1,3,figsize=(13,4))
    for ax,c in zip(axes,PRIORITY):
        for key in ['precision','recall','f1']: ax.plot(thresholds,[sweeps[str(t)][c][key] for t in thresholds],marker='.',label=key)
        ax.set(title=names[c],xlabel='Confidence threshold',ylabel='Score',ylim=(0,1.03)); ax.grid(alpha=.2); ax.legend()
    fig.suptitle('Validation: threshold tradeoffs (IoU ≥ 0.50)'); fig.tight_layout(); fig.savefig(OUT/'thresholds.png',dpi=160); plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    for c in PRIORITY:
        row=metrics['class_indices'].index(c); curve=metrics['curves'][0]
        axes[0].plot(curve[0],curve[1][row],label=names[c])
    axes[0].set(xlabel='Recall',ylabel='Precision',title='Official precision–recall curves',xlim=(0,1),ylim=(0,1.03)); axes[0].legend()
    x=np.arange(3); width=.25
    for j,key in enumerate(['mAP50','mAP75','mAP50-95']): axes[1].bar(x+(j-1)*width,[metrics['summary'][c][key] for c in PRIORITY],width,label=key)
    axes[1].set(xticks=x,xticklabels=[names[c] for c in PRIORITY],ylim=(0,1),title='Stricter box overlap reduces AP'); axes[1].legend()
    fig.tight_layout(); fig.savefig(OUT/'accuracy.png',dpi=160); plt.close(fig)
    fig,ax=plt.subplots(figsize=(11,9)); ax.imshow(matrix,cmap='Blues')
    labels=names+['background']; ax.set(xticks=range(11),yticks=range(11),xticklabels=labels,yticklabels=labels,xlabel='Predicted class',ylabel='Annotation class',title='Validation counts: confidence ≥ 0.25, IoU ≥ 0.50')
    plt.setp(ax.get_xticklabels(),rotation=65,ha='right')
    for g in range(11):
        for p in range(11):
            if matrix[g,p]: ax.text(p,g,str(matrix[g,p]),ha='center',va='center',color='white' if matrix[g,p]>matrix.max()/2 else 'black',fontsize=8)
    fig.tight_layout(); fig.savefig(OUT/'confusion.png',dpi=160); plt.close(fig)
    manifest=json.loads((ROOT/'data/clean/manifest.json').read_text())
    groups={'data/clean/'+m['output_image']:m['group_id'] for m in manifest if m.get('output_image')}
    used=set(); examples=[]
    for c in PRIORITY:
        for kind in ['confusion','localization','miss','false_positive','success']:
            candidates=[]
            for idx,(r,d) in enumerate(zip(records,details)):
                if groups.get(r['image'],r['image']) in used: continue
                if kind=='success': hits=[(ov,g,p) for g,p,ov in d['pairs'] if r['gt_classes'][g]==c]
                else: hits=[(r['confidence'][p] if p is not None else 0,g,p) for k,g,p,ov in d['errors'] if ((kind=='false_positive' and p is not None and r['classes'][p]==c) or (k==kind and g is not None and r['gt_classes'][g]==c))]
                if hits: candidates.append((max(hits,key=lambda h:h[0])[0],idx))
            if not candidates: continue
            _,idx=max(candidates); r=records[idx]; used.add(groups.get(r['image'],r['image']))
            number=len(examples)+1; filename=f'{number:02d}_{names[c]}_{kind}.jpg'
            original=Image.open(ROOT/r['image']).convert('RGB'); original.thumbnail((620,460))
            w,h=original.size; panel=Image.new('RGB',(1240,500),'white'); draw=ImageDraw.Draw(panel)
            for side in [0,1]:
                panel.paste(original,(side*620,30)); draw.text((side*620+8,8),'ANNOTATIONS (green)' if side==0 else 'PREDICTIONS ≥ 0.25 (red)',fill='black')
                boxes=r['gt_boxes'] if side==0 else r['boxes']; classes=r['gt_classes'] if side==0 else r['classes']
                for i,(box,cl) in enumerate(zip(boxes,classes)):
                    if side and r['confidence'][i]<.25: continue
                    coords=[box[0]*w/r['shape'][1]+side*620,box[1]*h/r['shape'][0]+30,box[2]*w/r['shape'][1]+side*620,box[3]*h/r['shape'][0]+30]
                    color='green' if not side else 'red'; draw.rectangle(coords,outline=color,width=3)
                    label=names[cl]+(f" {r['confidence'][i]:.2f}" if side else '')
                    draw.text((coords[0],max(30,coords[1]-12)),label,fill=color,stroke_width=1,stroke_fill='white')
            panel.save(OUT/'examples'/filename,quality=90)
            examples.append(dict(id=number,focus=names[c],category=kind,image=r['image'],file='examples/'+filename,details=details[idx], predictions=[f"{names[cl]} {score:.3f}" for cl,score in zip(r['classes'],r['confidence']) if score >= .25]))
    (OUT/'examples.json').write_text(json.dumps(examples,indent=2)+'\n')
    body=''.join(f'<section><h2>{e["id"]}. {e["focus"]}: {e["category"]}</h2><p>{html.escape(e["image"])}</p><img src="{e["file"]}"><p>Predictions: {html.escape(", ".join(e["predictions"]) or "none")}</p></section>' for e in examples)
    (OUT/'gallery.html').write_text('<!doctype html><meta charset="utf-8"><title>Validation error review</title><style>body{font:16px system-ui;max-width:1250px;margin:30px auto;background:#eee}img{width:100%}section{background:white;padding:16px;margin-bottom:24px}p{overflow-wrap:anywhere}</style><h1>Validation examples — best.pt</h1><p>Injury images. Green: existing annotations. Red: model predictions at confidence ≥0.25. Diagnostic examples, not a random sample. Labels are references, not independently verified truth. Distinct preparation groups selected.</p>'+body)
    print(json.dumps({names[c]:counts[c] for c in PRIORITY},indent=2))
    print('Examples:',[(e['id'],e['focus'],e['category']) for e in examples])

if __name__=='__main__': main()
