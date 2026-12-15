"""Paired plots generated on Boat. No plotted count pools requests."""
from pathlib import Path
import numpy as np
from matplotlib import pyplot as plt
from ..native_modality_v19.judge import read
import sys


def render(root):
    m=read(root/'metrics.json')
    stability=read(root/'stability.json')
    curves=read(root/'learning.json')
    plt.rcParams.update({'font.size':10,'font.family':'DejaVu Sans','axes.spines.right':False,
        'axes.spines.top':False,'axes.spines.left':False,'axes.titleweight':'bold',
        'axes.edgecolor':'#A1AFBC','text.color':'#142B44','axes.axisbelow':True})
    def save(fig,name):
        fig.tight_layout(pad=1.5)
        fig.savefig(root/(name+'.png'),dpi=145,bbox_inches='tight')
        plt.close(fig)
    fig,ax=plt.subplots(figsize=(8.,5.1))
    trial=[('stock','Text 1.5B'),('text_text','Text supervised'),('direct22','Direct R2'),
           ('opposite','Direct R1'),('progressive22','Progressive'),('mixed','Mixed'),
           ('frozen','Frozen head'),('random22','Random'),('control-retrieval','Retrieval'),
           ('control-search','Search after checks')]
    values=[[m['arms'][label+'-w'+str(w)]['ABCD']['correct' if label=='control-search' else 'first']
             for w in range(4)] for label,_ in trial]
    rows=np.asarray(values)
    ax.imshow(rows,cmap='Blues',aspect='auto',vmin=0,vmax=max(1,rows.max()))
    ax.set_xticks(range(4),['Canonical','Controlled','Natural','Conversational'])
    ax.set_yticks(range(len(trial)),[label for _,label in trial])
    for (i,j),v in np.ndenumerate(rows):
        ax.text(j,i,str(v),ha='center',va='center',color='white' if v>rows.max()*.57 else '#112A44')
    ax.tick_params(length=0)
    ax.set_title('Correct programs per wording · same 64 goals',loc='left',pad=12)
    save(fig,'wording')
    fig,axes=plt.subplots(1,2,figsize=(10,4))
    colors=['#1264AB','#A74426','#148679']
    for (label,r),c in zip(stability.items(),colors):
        rows=r['snapshots']
        for ax,vals in zip(axes,([s['score'][0] for s in rows],[s['effective_rank'] for s in rows])):
            ax.plot([s['step'] for s in rows],vals,marker='o',label='Seed '+label,color=c)
            ax.set_xlabel('Optimizer update')
            ax.grid(axis='y',alpha=.25)
    axes[0].set_title('Correct development tasks / 256',loc='left')
    axes[1].set_title('Effective rank of first decoder state',loc='left')
    axes[0].legend(frameon=False)
    fig.suptitle('V21 stability replay · matched checkpoints',fontweight='bold')
    save(fig,'stability')
    fig,axes=plt.subplots(1,2,figsize=(10,4.2))
    for seed,c in zip((22,32,42),colors):
        loss=curves['direct'+str(seed)]['fit']['loss']
        x,_,y,z=zip(*loss)
        for ax,ys in zip(axes,(y,z)):
            ax.plot(x,ys,color=c,label=f'Seed {seed}',linewidth=1.5)
            ax.set_xlabel('Optimizer update')
            ax.grid(axis='y',alpha=.25)
    axes[0].set_title('V22 direct training loss',loc='left')
    axes[1].set_title('Gradient norm before clipping',loc='left')
    axes[1].axhline(1,linestyle='--',linewidth=.8,color='#64744B')
    axes[0].legend(frameon=False)
    save(fig,'learning')
    fig,ax=plt.subplots(figsize=(7.8,4.4))
    ladder=m['ladder']
    bars=[('text','Conventional 1.5B'),('direct','Direct numerical'),('translation','Source supplied'),
          ('spec','Behavior supplied'),('plan','Plan supplied'),('bindings','Operations supplied'),
          ('witness','Complete witness')]
    for j,(k,title) in enumerate(bars):
        n=ladder[k]
        ax.barh(j,n,color='#176498' if j<2 else '#388377',height=.66)
        ax.text(n+.8,j,str(n),va='center')
    ax.set_xlim(0,69)
    ax.set_yticks(range(len(bars)),[title for _,title in bars])
    ax.invert_yaxis()
    ax.set_title('Execution checks · free and privileged inputs',loc='left')
    ax.set_xlabel('Correct programs / 64 goals')
    ax.grid(axis='x',alpha=.25)
    save(fig,'ladder')


if __name__=='__main__':
    render(Path(sys.argv[1]))
