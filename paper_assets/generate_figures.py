"""Regenerate publication figures from the preserved summaries; no experiments.

Requires Python, NumPy and Matplotlib. Run from any working directory.
All scientific plots use saved measurements. Figure 1 is a labeled schematic.
"""
from pathlib import Path
from zipfile import ZipFile
import hashlib
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

ROOT = Path(__file__).resolve().parent
plt.rcParams.update({'font.family':'DejaVu Sans', 'font.size':9,
    'axes.titlesize':10, 'axes.labelsize':9, 'xtick.labelsize':8,
    'ytick.labelsize':8, 'legend.fontsize':8, 'pdf.fonttype':42,
    'svg.fonttype':'none', 'axes.spines.top':False, 'axes.spines.right':False})
C = {'base':'#3973a4', 'continuous':'#a1a9b1', 'integer':'#168575',
     'orange':'#d07b30', 'purple':'#8856a7', 'dark':'#263746'}
z = ZipFile(ROOT/'Supporting_Evidence.zip')
PREFIX = 'TempoCert_SNN_Manuscript_Revised_Evidence/'
sources = {}
def read(name):
    b = z.read(PREFIX+name)
    sources[name] = hashlib.sha256(b).hexdigest()
    return json.loads(b)
block = read('BlockA_Uploaded_Summary.json')['groups']['new_factorial']
pilot = read('Matched_Pilot_Colab_summary.json')
internal = read('Internal_Generalization_Summary.json')
fresh = read('Fresh_Colab_confirmation_summary.json')
shd = read('SHD_Training_Summary.json')
data = {'source_archive':'Supporting_Evidence.zip','source_sha256':sources,
        'block':block, 'pilot':pilot, 'internal':internal, 'fresh':fresh,
        'shd_arms':shd['arms'], 'new_experiments':False,
        'schematic':{'horizon':6,'original':[1,3],'legal':[0,2],
                     'illegal_collision':[2,2],'epsilon':1}}
def save(fig, name):
    for ext in ('pdf','svg','png'):
        fig.savefig(ROOT/f'{name}.{ext}', dpi=300, bbox_inches='tight',
                    facecolor='white', metadata={'Creator':'Matplotlib'} if ext=='pdf' else None)
    plt.close(fig)

# Figure 1: explicit event destinations and the verifier computation.
fig, axs = plt.subplots(1,2,figsize=(7.0,3.55),gridspec_kw={'width_ratios':[1.05,1]})
ax = axs[0]
ax.set_title('(a) Count-preserving retiming',loc='left',pad=14)
for y in (3,2,1):
    ax.hlines(y, -.25, 5.25, color='#d8dfe5', lw=1)
    ax.scatter(range(6),[y]*6,s=9,color='#c1cad2',zorder=2)
for t,c in zip([1,3],[C['base'],C['orange']]):
    ax.plot([t-1,t+1],[3.38,3.38],lw=4,color=c,alpha=.4)
    ax.scatter([t],[3],s=90,color=c,zorder=3,edgecolor='white')
for orig,dest,c in zip([1,3],[0,2],[C['base'],C['orange']]):
    ax.annotate('',xy=(dest,2.12),xytext=(orig,2.88),
                arrowprops={'arrowstyle':'->','color':c,'lw':1.5})
    ax.scatter([dest],[2],s=90,color=c,zorder=3,edgecolor='white')
ax.scatter([1.92,2.08],[1,1],s=80,color=[C['base'],C['orange']],zorder=3)
ax.plot([1.72,2.28],[.75,1.25],color='#b44f4f',lw=2)
ax.plot([1.72,2.28],[1.25,.75],color='#b44f4f',lw=2)
ax.text(3.0,1,'Collision\nnot admissible',va='center',fontsize=8,color='#9e3f3f')
ax.set_yticks([1,2,3],['Invalid','Legal','Original'])
ax.set_xticks(range(6));ax.set_xlabel('Time bin on one input line')
ax.set_xlim(-.5,5.5);ax.set_ylim(.55,3.7)
ax.spines['left'].set_visible(False);ax.tick_params(axis='y',length=0)
ax.text(.0,-.30,'Illustration: two events, jitter = 1; count stays 2.\nWindows are clipped at the horizon; capacity is 1.',
        transform=ax.transAxes,fontsize=8,va='top')
ax=axs[1];ax.axis('off');ax.set_title('(b) Verification pipeline',loc='left',pad=14)
boxes=[('Shared event assignments','One destination per event; cell capacity'),
       ('Coupled LIF outer relaxation','Shared inputs and delayed soft reset'),
       ('Auxiliary prefix-count LPs','Exact residual-corrected lower bounds'),
       ('Integer-rounded count rows',r'$\lceil L\rceil\leq C[p]\leq\lfloor-M\rfloor$'),
       ('All-rival margin bounds','Certify only when every bound is positive')]
for i,(title,sub) in enumerate(boxes):
    y=.87-i*.215
    ax.add_patch(FancyBboxPatch((0,y-.12),1,.16,boxstyle='round,pad=.012',
        fc='#eaf4f1' if i==3 else '#eff3f6',ec=C['integer'] if i==3 else '#b9c8d3',lw=.8))
    ax.text(.5,y-.012,title,ha='center',va='center',fontsize=8.3,fontweight='bold',color=C['dark'])
    ax.text(.5,y-.067,sub,ha='center',va='center',fontsize=6.9)
    if i<4: ax.annotate('',xy=(.5,y-.17),xytext=(.5,y-.13),arrowprops={'arrowstyle':'->','color':C['dark']})
ax.set_xlim(-.025,1.025);ax.set_ylim(-.13,1)
fig.subplots_adjust(wspace=.28,bottom=.23,top=.88)
save(fig,'fig1_method')

# Figure 2: matched mechanisms, never pooled across the three suites.
names=['Pilot','Internal\ngeneralization','Fresh\nconfirmation']
cohorts=[pilot,internal,fresh]
arms=[['B0','B1','B2'],['R0','R1','R2'],['R0','R1','R2']]
fig,axs=plt.subplots(1,2,figsize=(7,3.2))
for j,(lab,col,hatch) in enumerate([('Base',C['base'],None),('Continuous counts',C['continuous'],'//'),('Integer counts',C['integer'],None)]):
    x=np.arange(3)+(j-1)*.24
    for k,key in enumerate(['certificates','mean_true_gap']):
        v=[d['methods'][a[j]][key] for d,a in zip(cohorts,arms)]
        bars=axs[k].bar(x,v,.22,label=lab,color=col,hatch=hatch,edgecolor='white',lw=.5)
        for bar,value in zip(bars,v):
            if k==1 and j==0:
                continue
            axs[k].text(bar.get_x()+bar.get_width()/2,value+(.45 if k==0 else .035),
                str(value) if k==0 else f'{value:.2f}',ha='center',va='bottom',fontsize=6.7)
for ax in axs:
    ax.set_xticks(range(3),names);ax.grid(axis='y',alpha=.18);ax.set_axisbelow(True)
axs[0].set_ylim(0,32);axs[0].set_yticks([0,8,16,24,32]);axs[0].set_ylabel('Certified models (out of 32)')
axs[0].set_title('(a) Certificate coverage',loc='left')
axs[1].set_ylim(0,3);axs[1].set_ylabel('Mean exact-margin gap')
axs[1].set_title('(b) Relaxation gap',loc='left')
fig.legend(*axs[0].get_legend_handles_labels(),ncol=3,loc='upper center',bbox_to_anchor=(.53,1.09),frameon=False)
fig.subplots_adjust(wspace=.34,bottom=.21,top=.86)
save(fig,'fig3_rounding')

# Figure 3: branch variants retain all fallback cases.
fig,axs=plt.subplots(1,2,figsize=(7,3.2))
aa=['A0','A1','A2','A3','A4'];colors=[C['continuous'],C['base'],C['integer'],C['orange'],C['purple']]
for a,c,offset in zip(aa,colors,[(5,-3),(5,5),(-23,8),(5,8),(-20,-14)]):
    d=block['methods'][a];x=d['mean_verification_seconds']*1000;y=d['mean_true_gap']
    axs[0].scatter(x,y,c=c,s=45,zorder=3)
    axs[0].annotate(a,(x,y),xytext=offset,textcoords='offset points',fontsize=8,color=c)
axs[0].set_xscale('log');axs[0].set_xlim(2,160);axs[0].set_ylim(0,2.7)
axs[0].set_xticks([3,10,30,100],['3','10','30','100']);axs[0].set_xlabel('Mean verification cost (ms; log scale)')
axs[0].set_ylabel('Mean exact-margin gap');axs[0].set_title('(a) Cost and tightness',loc='left');axs[0].grid(alpha=.18)
bars=axs[1].bar(aa,[block['methods'][a]['certificates'] for a in aa],color=colors,width=.65)
for b in bars:axs[1].text(b.get_x()+b.get_width()/2,b.get_height()+1,f'{int(b.get_height())}',ha='center',fontsize=8)
axs[1].axhline(block['exact_strictly_robust'],color='#666',ls='--',lw=1)
axs[1].text(.06,58.5,'57 exactly robust',fontsize=8,color='#666')
axs[1].set_ylim(0,67);axs[1].set_yticks([0,16,32,48,64]);axs[1].set_ylabel('Certified models (out of 64)')
axs[1].set_title('(b) No extra branch certificates',loc='left')
fig.subplots_adjust(wspace=.32,bottom=.21,top=.87)
save(fig,'fig2_branching')

# Figure 4: only costs from the same fresh Colab measurement.
fig,axs=plt.subplots(1,2,figsize=(7,3.2),gridspec_kw={'width_ratios':[1.15,1]})
labels=['Affine box','Affine transport','R0 base','R1 continuous','R2 integer']
keys=['box','transport','R0','R1','R2']
cols=[C['orange'],C['purple'],C['base'],C['continuous'],C['integer']]
for a,lab,c,offset in zip(keys,labels,cols,[(8,-13),(8,4),(6,2),(-38,-15),(-56,8)]):
    d=fresh['methods'][a];x=d['total_standalone_seconds'];y=d['certificates']
    axs[0].scatter(x,y,c=c,s=48,zorder=3)
    axs[0].annotate(lab,(x,y),xytext=offset,textcoords='offset points',fontsize=7.2)
axs[0].set_xscale('log');axs[0].set_xlim(.19,15);axs[0].set_xticks([.25,1,4,10],['0.25','1','4','10'])
axs[0].set_ylim(0,32);axs[0].set_yticks([0,8,16,24,32]);axs[0].axhline(27,color='#777',ls='--',lw=1)
axs[0].text(.22,27.8,'27 exactly robust',fontsize=8,color='#555')
axs[0].set_ylabel('Certified models (out of 32)');axs[0].set_xlabel('Total method cost (s; log scale)')
axs[0].set_title('(a) Cost and coverage',loc='left');axs[0].grid(alpha=.17)
axs[1].barh(['R0 / R1','R2'],[10,13],color=[C['base'],C['integer']],label='Certified')
axs[1].barh(['R0 / R1','R2'],[17,14],left=[10,13],color='#cbd7df',label='Robust but unproved')
axs[1].barh(['R0 / R1','R2'],[5,5],left=[27,27],color='#e6c6bb',label='Exactly vulnerable')
for y,n in zip(['R0 / R1','R2'],[10,13]):
    axs[1].text(n/2,y,str(n),ha='center',va='center',color='white',fontsize=10,fontweight='bold')
    axs[1].text(n+(27-n)/2,y,str(27-n),ha='center',va='center',fontsize=10)
    axs[1].text(29.5,y,'5',ha='center',va='center',fontsize=10)
axs[1].set_xlim(0,32);axs[1].set_xticks([0,8,16,24,32]);axs[1].set_xlabel('Models');axs[1].invert_yaxis()
axs[1].set_title('(b) What remains unresolved',loc='left')
axs[1].legend(loc='upper left',bbox_to_anchor=(-.02,-.20),frameon=False,fontsize=7)
fig.subplots_adjust(wspace=.38,bottom=.30,top=.88)
save(fig,'fig4_fresh')

# Figure 5: distinguish clean accuracy, lower certificates and attack upper bounds.
fig,axs=plt.subplots(1,2,figsize=(7,3.4))
arms=['clean_continuation','timing_adversarial','certificate_aware']
names=['Clean','Timing\nadversarial','Certificate\naware'];v=[shd['arms'][a] for a in arms]
bars=axs[0].bar(names,[100*d['accuracy'] for d in v],color=[C['base'],C['orange'],C['integer']],width=.62)
for b,d in zip(bars,v):axs[0].text(b.get_x()+b.get_width()/2,b.get_height()+1.2,f"{100*d['accuracy']:.3f}%",ha='center',fontsize=8)
axs[0].set_ylim(0,100);axs[0].set_ylabel('Clean validation accuracy (%)');axs[0].set_title('(a) Exposed validation (n = 800)',loc='left')
for i,d in enumerate(v):
    low=d['certified_epsilon1'];up=d['panel_clean_correct']-d['attack_counterexamples']
    assert up==d['attack_surviving_correct'] and low==0
    axs[1].plot([i,i],[low,up],lw=7,color='#cfdae2',solid_capstyle='butt')
    axs[1].scatter([i],[low],s=45,marker='s',color=C['integer'],zorder=3)
    axs[1].scatter([i],[up],s=50,marker='v',color=C['orange'],zorder=3)
    axs[1].text(i,up+.4,f'[{low}, {up}]',ha='center',fontsize=9)
axs[1].set_ylim(-.5,20);axs[1].set_xlim(-.5,2.5);axs[1].set_yticks([0,5,10,15,20]);axs[1].set_xticks(range(3),names)
axs[1].set_ylabel('Possible robust-correct count');axs[1].set_title('(b) Diagnostic panel (n = 20)',loc='left')
axs[1].scatter([],[],s=35,marker='s',color=C['integer'],label='Certificate lower bound')
axs[1].scatter([],[],s=40,marker='v',color=C['orange'],label='Attack-based upper bound')
axs[1].legend(loc='upper right',frameon=False,fontsize=7.5)
for ax in axs:ax.grid(axis='y',alpha=.17);ax.set_axisbelow(True)
fig.subplots_adjust(wspace=.37,bottom=.22,top=.88)
save(fig,'fig5_shd')
(ROOT/'Figure_Data.json').write_text(json.dumps(data,indent=2)+'\n')
print('Generated five figures in PDF, SVG and PNG; data read from five preserved summaries.')
