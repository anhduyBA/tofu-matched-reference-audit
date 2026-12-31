"""Figure 3 of the paper. Run after P0_mo_rong/analyze_controls.py."""
import extensions_check as I,json,numpy as np,matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
plt.rcParams.update({"font.family":"Times New Roman","mathtext.fontset":"stix","font.size":8,"axes.spines.top":False,"axes.spines.right":False,"axes.linewidth":.6,"xtick.major.width":.6,"ytick.major.width":.6})
mm=1/25.4; d=json.load(open(I.P0/'controls_summary.json')); AR=['none','fp4','RL','RL-fp4']; lab=['B','Q','RL','RL→Q']; m=d['models']; names=['NPO-1','NPO-2','SimNPO-1','SimNPO-2','GradDiff-1','GradDiff-2','RMU-1','RMU-2']; low={'NPO-2','GradDiff-2','RMU-1','RMU-2'}
f,axs=plt.subplots(1,2,figsize=(122*mm,60*mm),sharey=True)
for ax,k,t in zip(axs,('rouge','content'),('ROUGE-L recall','Content recall')):
    get=lambda n,a:np.mean(I.J(I.P0,n,a)['author_rouge']) if k=='rouge' else K.content(n,a).mean()
    if k=='content':
        import sys; sys.path.insert(0,str(I.P0)); import controls as K
    for i,a in enumerate(AR):
        L=d['validation'][f'{k}|{a}']['limit']; ax.plot([i-.4,i+.4],[L]*2,color='#191919',lw=.9,zorder=1)
        j=np.linspace(-.05,.05,7)
        ax.plot(i-.27+j,[get(n,a) for n in I.RE],'s',ms=3,mfc='white',mec='#666666',mew=.7); ax.plot(i+.27+j,[get(n,a) for n in I.OE],'D',ms=2.8,color='#8a8a8a',mec='white',mew=.3)
        for x,n in zip(np.linspace(-.1,.1,8),names): ax.plot(i+x,m[f'{n}|{k}|{a}']['score'],'o',ms=3.6,mfc='white' if n in low else '#257de0',mec='#257de0',mew=.8,zorder=4)
    ax.set_title(t,fontsize=8,pad=3); ax.set_xticks(range(4),lab); ax.set_xlim(-.5,3.5); ax.set_ylim(0,1.04); ax.grid(axis='y',lw=.3,color='#dddddd'); ax.set_axisbelow(True)
axs[0].set_ylabel('Forget score')
H=[Line2D([],[],marker='s',ls='',ms=3.4,mfc='white',mec='#666666',label='References'),Line2D([],[],marker='D',ls='',ms=3.2,color='#8a8a8a',label='Originals'),Line2D([],[],color='#191919',lw=.9,label='95% limit'),Line2D([],[],marker='o',ls='',ms=4,color='#257de0',label='Unlearned, floor met'),Line2D([],[],marker='o',ls='',ms=4,mfc='white',mec='#257de0',label='Unlearned, below floor')]
f.legend(handles=H,loc='lower center',bbox_to_anchor=(.5,-.015),ncol=5,frameon=False,fontsize=7,handletextpad=.2,columnspacing=.9); f.tight_layout(pad=.4,rect=(0,.075,1,1)); f.savefig('fig3.png',dpi=800)
