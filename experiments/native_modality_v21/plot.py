"""Render frozen measurements on Boat. Keep an explicit denominator on each plot."""
from pathlib import Path
import sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from ..native_modality_v19.judge import read

NAVY='#203650'
BLUE='#2262a5'
GREEN='#057865'
GOLD='#ae5018'


def plot(metrics,out):
    r=read(metrics)
    a,s=r['arms'],r['summary']
    plt.rcParams.update({'font.size':10,'axes.spines.right':False,'axes.spines.top':False,
                         'axes.spines.left':False,'text.color':NAVY,'axes.titleweight':'bold',
                         'axes.labelcolor':NAVY,'axes.edgecolor':'#a5b9c6','axes.axisbelow':True,
                         'xtick.color':NAVY,'ytick.color':NAVY})
    def finish(fig,name):
        fig.tight_layout(pad=1.6)
        fig.savefig(out/(name+'.png'),dpi=150,bbox_inches='tight')
        plt.close(fig)
    stats=read(metrics.parent/'generalization.json')
    fig,axes=plt.subplots(1,2,figsize=(10,4.5),sharey=False)
    for ax,metric,title in zip(axes,('dev_correct','valid'),('Development correct / 256','Held-out graphs valid / 64')):
        for g,c,shift in [('narrow',BLUE,-.06),('wide',GREEN,.06)]:
            y=[[stats[f'{g}-{n}-{seed}'][metric] for n in (1000,4000)] for seed in (21,31,41)]
            for i,trial in enumerate(y):
                ax.plot([shift+(i-1)*.015,1+shift+(i-1)*.015],trial,'.--',alpha=.55,color=c,linewidth=1,markersize=8)
            ax.plot([shift,1+shift],[sum(col)/3 for col in zip(*y)],'o-',color=c,
                    label='Concentrated' if g=='narrow' else 'Dispersed',linewidth=2.5)
        ax.set_xticks([0,1],['1,000 programs','4,000 programs'])
        ax.set_xlim(-.22,1.22)
        ax.set_ylim(0,256 if metric=='dev_correct' else 64)
        ax.set_title(title,loc='left')
        ax.grid(axis='y',alpha=.22)
    axes[0].legend(frameon=False,loc='upper left')
    fig.suptitle('Three seeds per condition · all scored 0/64 correct on held-out requests',fontweight='bold')
    finish(fig,'scaling')
    labels=[('random-21','Random encoder'),('wide-4000-21','Coding encoder'),('effect','Execution supervision'),
            ('align','Source alignment'),('shuffled','Shuffled request'),('paraphrase','Second wording'),
            ('medium_native','Numerical 1.5B'),('small','Text 0.5B'),('medium','Text 1.5B'),('large','Text 7B')]
    fig,ax=plt.subplots(figsize=(8.2,4.9))
    for y,(arm,title) in enumerate(labels):
        score=a[arm]['ABCD']['first']
        ax.barh(y,score,color=GOLD if arm in ('small','medium','large') else GREEN,height=.62)
        ax.text(score+.7,y,str(score),va='center')
    ax.set_yticks(range(len(labels)),[title for _,title in labels])
    ax.invert_yaxis()
    ax.axvline(13,ls='--',color=NAVY,alpha=.6,label='13-task target')
    ax.set_xlim(0,68)
    ax.set_xlabel('Correct first proposals out of 64')
    ax.set_title('Direct numerical programs and offline text controls',loc='left')
    ax.legend(frameon=False)
    ax.grid(axis='x',alpha=.22)
    finish(fig,'accuracy')
    fig,ax=plt.subplots(figsize=(8.2,4.2))
    for tag,c,title in [('wide',GREEN,'Dispersed'),('narrow',BLUE,'Concentrated'),('random',GOLD,'Random encoder')]:
        points=[(k,v) for k,v in s['training'].items() if k.startswith(tag+'-')]
        ax.scatter([v['seconds'] for k,v in points],[stats[k]['dev_correct'] for k,v in points],
                   s=55,alpha=.8,color=c,label=title)
    ax.set_xlabel('Time for 800 head updates in seconds, excluding feature caching')
    ax.set_ylabel('Development programs correct out of 256')
    ax.set_title('Training time and correctness on the same GPU',loc='left')
    ax.set_ylim(-.3,ax.get_ylim()[1]+1)
    ax.grid(alpha=.22)
    ax.legend(frameon=False)
    finish(fig,'cost')


if __name__=='__main__':
    plot(*map(Path,sys.argv[1:]))
