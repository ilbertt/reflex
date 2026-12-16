"""Boat. Plot fixed-denominator accuracy, no smoothing."""
from pathlib import Path
import sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from ..native_modality_v19.judge import read


def plot(path):
    report=read(path/'metrics.json')
    results=report['summary']
    selected=report['selected']
    fig,ax=plt.subplots(figsize=(10,6),layout='constrained')
    names={'T0':'Copy source','T2':'Normalize source','T1':'Copy R4','T4':'R4 → source',
           'stock-test':'Intent → source',selected+'-test':'Intent → R4',selected:'Source → R4',
           'R1':'Normalized → R4','R2':'Prefix → R4','R3':'Typed → R4','A-23':'Source → G18'}
    mat=np.array([[a/b for a,b in results[n]['by_level'][:8]] for n in names])
    ax.imshow(mat,vmin=0,vmax=1,cmap='Blues',aspect='auto')
    ax.set_xticks(range(8),[f'L{i}' for i in range(8)])
    ax.set_yticks(range(len(names)),list(names.values()))
    for i,n in enumerate(names):
        for j,(a,b) in enumerate(results[n]['by_level'][:8]):
            ax.text(j,i,f'{a}/{b}',ha='center',va='center',color='white' if mat[i,j]>.57 else '#11203d')
    ax.set_title('First programs passing every behavioral check',loc='left',pad=16)
    fig.savefig(path/'levels.png',dpi=155)
    plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,4),layout='constrained')
    x=[0,10,25,50,75,100]
    for key,label in (('total','Functional'),('exact','Exact tape')):
        scores=[results[f'migration-{n}'] for n in x]
        ax.plot(x,[100*t[key]/t['n'] for t in scores],marker='o',label=label)
    ax.set_xticks(x)
    ax.set_ylim(-3,103)
    ax.set_xlabel('Action types released for training (%)')
    ax.set_ylabel('Development success (%)')
    ax.set_title('Progressive fit at successive checkpoints',loc='left')
    ax.grid(axis='y',alpha=.2)
    ax.legend()
    fig.savefig(path/'migration.png',dpi=155)
    plt.close(fig)


if __name__=='__main__':
    plot(Path(sys.argv[1]))
