"""Regenerate every graph and the ledger from saved data. No network or hardware."""
from pathlib import Path
import json
import textwrap
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
A=ROOT/'experiments/binance_reproduction/outputs'
B=ROOT/'experiments/synthetic_ibm_fez/results'
C=ROOT/'experiments/rfq480'
FIG=HERE/'figures'
FIG.mkdir(exist_ok=True)
mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.spines.top':False,
 'axes.spines.right':False,'axes.linewidth':.65,'axes.edgecolor':'#87929c','axes.axisbelow':True,
 'xtick.major.size':2.5,'ytick.major.size':2.5,'legend.frameon':False,'pdf.fonttype':42})
ink,green,red,purple='#1c3b59','#00786b','#bd4622','#795291'
cols=[ink,green,red,purple]
labels=['Classical','Ideal circuit','IBM hardware','Combined']
names=['classical','simulation','hardware','combined']
titles=['Faryad (Binance)','Synthetic (320)','Synthetic (480)']
def finish(fig,name):
    fig.savefig(FIG/(name+'.pdf'),bbox_inches='tight',pad_inches=.045,metadata={'CreationDate':None})
    if name=='cohorts': fig.savefig(FIG/'cohorts.png',dpi=240,bbox_inches='tight',pad_inches=.06)
    # Single-column IEEE figures preserve the same plotted values and axes.
    if name in ('shots','days'):
        fig.set_size_inches(3.45,1.88)
        a=fig.axes[0]
        a.tick_params(labelsize=7)
        a.xaxis.label.set_size(8)
        a.yaxis.label.set_size(8)
        if name=='days':
            a.legend(loc='lower center',bbox_to_anchor=(.5,1),ncol=2,fontsize=7.6,handlelength=2)
        else:
            a.set_xticks([.62,.66,.70,.74,.78])
            a.set_xlim(.61,.81)
            for label in a.texts: label.set_fontsize(7.4)
        fig.savefig(FIG/(name+'-column.pdf'),bbox_inches='tight',pad_inches=.035,metadata={'CreationDate':None})
    plt.close(fig)
def grid(ax,axis='y'):
    ax.grid(axis=axis,color='#dfe4e8',lw=.65)
def read(p):
    return json.loads(p.read_text(encoding='utf8'))
def frame(p):
    return pd.read_csv(p)
def aucs(path):
    if path==C:
        return frame(path/'scores.csv').rename(columns={'gap_days':'blind_days'})
    return frame(path/'results_secondary.csv').replace({'input':{'R':'hardware','noiseless':'simulation'}})
datasets=[aucs(d) for d in (A,B,C)]
def series(d,k):
    return d[d.input==k].sort_values('blind_days').pooled_auc.values
tr=frame(C/'trace_predictions.csv').dropna()
assert len(tr)==290
for k in names:
    np.testing.assert_allclose(series(datasets[2],k)[0],roc_auc_score(tr.y,tr[k]))
fig,ax=plt.subplots(figsize=(6.65,2.64))
for i,d in enumerate(datasets):
    for j,(n,dy) in enumerate(zip(names[:3],[.23,0,-.23])):
        a=series(d,n)[0]
        ax.scatter(a,2-i+dy,color=cols[j],marker=['o','s','D'][j],s=32,label=labels[j] if i==0 else None)
        ax.text(a+.009,2-i+dy,f'{a:.3f}',va='center',color=cols[j],fontsize=8.6)
ax.set(yticks=[2,1,0],yticklabels=titles,xlim=(.48,.83),ylim=(-.48,2.48),xlabel='Pooled test AUC at zero gap')
ax.axvline(.5,ls=':',c='0.4',lw=1)
ax.legend(loc='lower left',bbox_to_anchor=(0,1),ncol=3,handletextpad=.3)
grid(ax,'x')
finish(fig,'cohorts')

fig,axes=plt.subplots(1,3,figsize=(6.75,2.45),sharey=True)
for ax,d,title in zip(axes,datasets,titles):
    grid(ax)
    for j,n in enumerate(names[:3]):
        ax.plot(range(3),series(d,n),['o-','s--','D-'][j],color=cols[j],ms=4,lw=1.45,label=labels[j])
    ax.axhline(.5,ls=':',lw=1,c='0.4')
    ax.set(xticks=range(3),ylim=(.47,.82),xlim=(-.16,2.16),xlabel='Gap (days)')
    ax.set_title(title,fontsize=9.7)
axes[0].set_ylabel('Pooled test AUC')
fig.legend(*axes[0].get_legend_handles_labels(),loc='lower center',ncol=3,bbox_to_anchor=(.5,-.27))
finish(fig,'gaps')

daily=pd.DataFrame({n:tr.groupby('day').apply(lambda g:roc_auc_score(g.y,g[n]),include_groups=False) for n in names})
daily.to_csv(HERE/'daily.csv')
omissions=[]
for day in daily.index:
    g=tr[tr.day!=day]
    base=roc_auc_score(g.y,g.classical)
    omissions.append(dict(excluded_day=day,rows=len(g),**{k:roc_auc_score(g.y,g[k])-base for k in names[1:]}))
pd.DataFrame(omissions).to_csv(HERE/'leave_one_day_out.csv',index=False)
fig,ax=plt.subplots(figsize=(6.6,2.52))
for j,n in enumerate(names):
    ax.plot(daily.index,daily[n],['o-','s--','D-','^:'][j],ms=5,lw=1.5,color=cols[j],label=labels[j])
ax.set(xticks=daily.index,ylim=(.47,.9),xlabel='Synthetic market day',ylabel='Test AUC')
ax.axhline(.5,ls=':',c='0.4',lw=1)
grid(ax)
ax.legend(loc='lower center',bbox_to_anchor=(.5,1),ncol=4,handlelength=2,columnspacing=1)
finish(fig,'days')

H=np.load(C/'pqfm.npy')
E=np.load(C/'ideal_approx.npy').reshape(480,387)
S=np.load(C/'standard_errors.npy')
f=frame(C/'fidelity.csv')
assert (H.shape==E.shape==S.shape==(480,387))
u=np.sqrt((S**2).mean(0))
e=E.std(0)
assert sum(e<u)==290
fig,axes=plt.subplots(1,2,figsize=(6.7,2.7),layout='constrained')
ax,other=axes
for j,p in enumerate('XYZ'):
    r=slice(129*j,129*(j+1))
    ax.scatter(e[r],u[r],s=8,c=cols[j],alpha=.72,label=p)
ax.plot([0,.09],[0,.09],color='0.35',lw=.9,ls='--')
ax.set(xlabel='Ideal variation between RFQs (SD)',ylabel='IBM uncertainty (RMS)',xlim=(0,max(e)*1.06),ylim=(0,max(u)*1.13))
ax.legend(ncol=3,loc='lower right',handletextpad=.1,columnspacing=.45)
other.hist(f.correlation,bins=np.arange(-.1,.86,.05),color=ink,edgecolor='white',lw=.5)
other.axvline(f.correlation.median(),c=red,lw=1.6)
other.set(xlabel='Correlation across RFQs',ylabel='Features',xlim=(-.1,.85))
other.text(.97,.94,'Median 0.363',ha='right',va='top',color=red,transform=other.transAxes)
for a in axes: grid(a)
finish(fig,'signal')

job=frame(C/'diagnostic_job_identification.csv')
b=frame(C/'events.csv').batch.values
fig,(ax,other)=plt.subplots(1,2,figsize=(6.65,2.45),gridspec_kw={'width_ratios':[1.1,1.55]},layout='constrained')
for j,a in enumerate(job.job_accuracy):
    ax.barh(2-j,100*a,color=cols[j],height=.46)
    ax.text(a*100+2,2-j,f'{a:.1%}',va='center',fontsize=8)
ax.axvline(12.5,color='0.35',ls='--',lw=1)
ax.set(yticks=[2,1,0],yticklabels=['Classical','Ideal','IBM'],xlim=(0,132),xticks=[0,25,50,75,100],xlabel='Job accuracy (%)')
m=np.stack([H[b==j].mean(0) for j in range(1,9)])
# RMS distance between average 387-dimensional feature vectors for each pair of jobs.
dist=np.sqrt(((m[:,None]-m[None,:])**2).mean(2))
im=other.imshow(dist,cmap='Blues',vmin=0)
other.set(xticks=range(8),yticks=range(8),xticklabels=range(1,9),yticklabels=range(1,9),xlabel='Batch',ylabel='Batch')
fig.colorbar(im,ax=other,pad=.035,shrink=.9,label='RMS distance')
finish(fig,'jobs')

trials=frame(C/'diagnostic_trials.csv')
cent=frame(C/'diagnostic_centering.csv').set_index('input')
fig,ax=plt.subplots(figsize=(6.6,2.12))
for y0,color,name in [(3,green,'simulation'),(0,red,'hardware')]:
    x=cent.loc[name,'unaltered']
    ax.scatter(x,y0,s=45,marker='D',c=color)
    ax.text(x+.005,y0,f'{x:.3f}',color=color,va='center')
for j,n in enumerate(['4096','1024']):
    x=trials[n].values
    ax.scatter(x,2-j+np.random.default_rng(9).uniform(-.15,.15,len(x)),color=ink,alpha=.53,s=14)
    ax.plot([x.mean()]*2,[1.75-j,2.25-j],color=red,lw=1.7)
    ax.text(x.max()+.005,2-j,f'{x.mean():.3f}',color=ink,va='center')
ax.set(yticks=[3,2,1,0],yticklabels=['Ideal','4,096 shots','1,024 shots','IBM'],ylim=(-.48,3.48),xlim=(.61,.803),xlabel='Test AUC with fixed logistic regression')
grid(ax,'x')
finish(fig,'shots')

fig,axes=plt.subplots(1,2,figsize=(6.6,2.37),sharey=True)
for ax,d,title in zip(axes,[A,B],titles):
    r=frame(d/'results_purged.csv')
    for j,method in enumerate(['standard','job-purged']):
        p=r[r.backtest==method].set_index('submission order').loc[['random','chronological','by outcome']]
        offset=(-.085,.085)[j]
        ax.plot(np.arange(3)+offset,p.AUC,['o','s'][j],ms=6,color=[red,ink][j],label=method.capitalize())
        for k,v in enumerate(p.AUC):
            upper = (j==0) != (title==titles[1] and k==0)
            ax.text(k+offset,v+(.043 if upper else -.062),f'{v:.3f}',ha='center',fontsize=8)
    ax.axhline(.5,c='0.45',ls=':',lw=1)
    ax.set(xticks=[0,1,2],xticklabels=['Random','Time','Outcome'],ylim=(.32,.86),xlim=(-.44,2.44))
    ax.set_title(title,fontsize=10)
    grid(ax)
axes[0].set_ylabel('Null replay AUC')
fig.legend(*axes[0].get_legend_handles_labels(),loc='lower center',ncol=2,bbox_to_anchor=(.5,-.2))
finish(fig,'replay')

jobs=frame(C/'jobs.csv').sort_values('created')
verify=frame(C/'verification.csv').set_index('batch')
assert jobs.job_id.nunique()==8 and jobs.qpu_seconds.sum()==528
times=pd.to_datetime(jobs.created,utc=True)
end=pd.to_datetime(jobs.finished,utc=True)
wall=(end-times).dt.total_seconds()
fig,ax=plt.subplots(figsize=(6.6,2.4))
y=np.arange(8)
ax.barh(y,wall/60,left=(times-times.min()).dt.total_seconds()/60,color=ink,height=.57)
for k,(i,row) in enumerate(jobs.iterrows()):
    ax.text((end.loc[i]-times.min()).total_seconds()/60+.22,k,f'{wall.loc[i]:.0f}s',va='center',fontsize=8)
ax.set(yticks=y,yticklabels=[f'Batch {n}' for n in jobs.batch],xlabel='Minutes since first IBM job creation',xlim=(0,29.6))
ax.invert_yaxis()
grid(ax,'x')
finish(fig,'timeline')
with (HERE/'ledger.tex').open('w',encoding='utf8') as out:
    for r in jobs.itertuples():
        m=read(C/f'job{r.batch}/metrics.json')
        assert r.job_id==verify.loc[r.batch,'job_id']
        stamp=[getattr(r,k)[11:19] for k in ['created','running','finished']]
        print(f'{r.batch} & {r.key} & '+r'\texttt{'+r.job_id+'} & '+' & '.join(stamp)+
              f' & {m["circuits_execution_time_ns"]/1e9:.2f} & {int(r.qpu_seconds)}'+r'\\',file=out)
for kind,src in [('hardware','execution.log'),('analysis','analysis.log')]:
    lines=(C/src).read_text(encoding='utf8').splitlines()
    lines=[x for row in lines for x in textwrap.wrap(row,105,subsequent_indent='    ',break_on_hyphens=False)]
    for i,part in enumerate(np.array_split(lines,2) if kind=='hardware' else [lines]):
        (HERE/f'{kind}{i}.txt').write_text('\n'.join(part)+'\n',encoding='utf8')
print('Figures and logs complete.')

with (HERE/'ieee-jobs.tex').open('w',encoding='utf8') as out:
    for r in jobs.itertuples():
        print(f'{r.batch} & '+r'\texttt{'+r.job_id+'} & '+r.created[11:19]+' & '+r.finished[11:19]+r'\\',file=out)
    print(r'\bottomrule',file=out)
