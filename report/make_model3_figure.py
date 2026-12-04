"""Schematic of final Model 3 for the report's Methods section and README."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

out = Path(__file__).resolve().parent/'figures/model3_architecture.pdf'
plt.rcParams.update({'font.family':'DejaVu Sans','pdf.fonttype':42})
fig, ax = plt.subplots(figsize=(7.2,4.0))
ax.set(xlim=(0,14.5),ylim=(0,8.2)); ax.axis('off')
def box(x,y,w,h,label,color='#eaf1f7',size=8):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.04',
        facecolor=color,edgecolor='#456073',linewidth=.8))
    ax.text(x+w/2,y+h/2,label,ha='center',va='center',fontsize=size)
def line(points,dashed=False,arrow=True):
    for a,b in zip(points[:-2],points[1:-1]):
        ax.plot([a[0],b[0]],[a[1],b[1]],color='#456073',lw=.9,ls='--' if dashed else '-')
    ax.annotate('',xy=points[-1],xytext=points[-2],arrowprops=dict(
        arrowstyle='->' if arrow else '-',lw=.9,color='#456073',linestyle='--' if dashed else '-'))

box(.15,4.0,1.55,1.0,'Prepared\nRGB image x','#f2f4f5')
box(2.45,6.8,4.05,1.0,'256 × 256 copy → shared CNN\n5 conv layers → 2048 → FC64')
box(7.2,7.1,2.65,.7,'Parameter head: FC14',size=7.5)
box(10.8,7.1,3.4,.7,'Gate head: FC6 → sigmoid',size=7.5)
box(2.45,4.0,6.15,1.0,'Five sequential gated stages\nWB → gamma → tone → contrast → sharpen','#e5f1e9')
box(9.65,4.0,2.05,1.0,'Global blend\n(1−α)x + αz₅','#fff0dc')
box(12.5,4.0,1.65,1.0,'YOLO11n\nunchanged')
line([(.92,5),(.92,7.3),(2.45,7.3)])
line([(6.5,7.3),(7.2,7.3)])
line([(6.8,7.3),(6.8,8.05),(12.5,8.05),(12.5,7.8)])
line([(8.5,7.1),(8.5,5.65),(5.0,5.65),(5.0,5.0)],True)
ax.text(7.0,5.85,'14 filter controls',fontsize=7,ha='center')
line([(11.5,7.1),(11.5,6.2),(7.8,6.2),(7.8,5.0)],True)
ax.text(9.2,6.35,'5 local gates',fontsize=7,ha='center')
line([(13.1,7.1),(13.1,5.5),(10.7,5.5),(10.7,5.0)],True)
ax.text(12.55,5.7,'global gate α',fontsize=7,ha='center')
line([(1.7,4.5),(2.45,4.5)]);line([(8.6,4.5),(9.65,4.5)])
ax.text(9.1,4.7,'z₅',fontsize=8,ha='center')
line([(11.7,4.5),(12.5,4.5)])
line([(.92,4.0),(.92,3.1),(10.7,3.1),(10.7,4.0)])
ax.text(5.6,3.25,'Original image bypass',ha='center',fontsize=8)

ax.text(.2,2.45,'Inside stage i',fontsize=9,fontweight='bold')
ax.text(.35,.95,'zᵢ₋₁',fontsize=10)
box(1.65,.5,2.3,1.0,'Filter Fᵢ(·; θᵢ)','#e5f1e9')
box(4.65,.5,3.1,1.0,'Shared-RGB\nmin–max N','#e5f1e9')
box(8.6,.5,4.4,1.0,'Local blend\n(1−gᵢ)zᵢ₋₁ + gᵢN(Fᵢ(zᵢ₋₁))','#fff0dc',7.5)
line([(.95,1),(1.65,1)]);line([(3.95,1),(4.65,1)])
line([(7.75,1),(8.6,1)]);line([(13,1),(13.8,1)])
ax.text(13.95,1,'zᵢ',fontsize=10,va='center')
line([(1.2,1),(1.2,1.95),(9.4,1.95),(9.4,1.5)])
ax.text(5.4,2.1,'Stage-input bypass',ha='center',fontsize=7.5)
ax.text(11.9,2.15,'gᵢ',fontsize=10,ha='center')
line([(11.9,2.0),(11.9,1.5)],True)
fig.subplots_adjust(left=.01,right=.99,bottom=.02,top=.98)
fig.savefig(out)
fig.savefig(out.with_suffix('.png'), dpi=250)
plt.close(fig)
