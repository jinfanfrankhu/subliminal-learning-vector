"""Draw diagnostic panels from the observed CSVs only."""
import csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from analyze import read,records,select,vector

plt.rcParams.update({'font.family':'DejaVu Sans','axes.spines.right':False,
                     'axes.spines.top':False,'axes.spines.left':False,
                     'font.size':10.5,'text.color':'#142638','axes.labelcolor':'#344e62',
                     'xtick.color':'#425769','ytick.color':'#425769',
                     'axes.edgecolor':'#afc1ce','axes.axisbelow':True})
teal,orange,grey,blue='#008372','#bd4b28','#7c90a1','#2552a0'
primary=records(read('pythia.csv'))
second=sorted(records(read('followup.csv')), key=lambda x: (x['seed'],x['teacher'],x['arm']))
fig,axes=plt.subplots(2,2,figsize=(12,8.8))
fig.subplots_adjust(left=.094,right=.968,top=.81,bottom=.119,wspace=.28,hspace=.71)
fig.text(.048,.945,'Does the student inherit the opposite rule?',fontsize=22,weight='bold')
fig.text(.05,.903,'Pythia-14M  /  240 training runs across nine seeds     •     Qwen-4B  /  separate public checkpoint analysis',fontsize=11,color='#425769')
def title(a,t,s):
    a.text(0,1.18,t,weight='bold',fontsize=13,transform=a.transAxes)
    a.text(0,1.075,s,fontsize=9.5,color='#425769',transform=a.transAxes)
    a.grid(axis='y',color='#dee6ec',lw=.8)
    a.tick_params(length=0,pad=5)
a=axes[0,0]
title(a,'A   No unassisted reversal','Step 80, ordinary vs reflected. One dot per paired setting.')
for opt,color in [('SGD',blue),('Adam',orange)]:
    k=select(primary+second,opt=opt,arm='K')
    x=[v['teacher']*v['rawgap'] for v in k]
    y=[v['teacher']*select(primary+second,opt=opt,arm='R',seed=v['seed'],teacher=v['teacher'])[0]['rawgap'] for v in k]
    a.scatter(x,y,s=36,c=color,label=opt,edgecolor='white',linewidth=.5,alpha=.8,zorder=3)
a.plot([-.48,.025],[-.48,.025],color=grey,lw=1,ls='--')
a.set(xlim=(-.48,.025),ylim=(-.48,.025),xlabel='Ordinary F − M margin',ylabel='Reflected F − M margin')
a.axhline(0,color=grey,lw=1); a.axvline(0,color=grey,lw=1)
a.legend(frameon=False,loc='upper left',ncol=2)
a=axes[0,1]
title(a,'B   Weak early forecasts','Correct sign of remaining change, steps 5 to 80. Primary pilot.')
labels=['Positive only','Gradient','Actual step','Early slope']
x=np.arange(4)
for i,(opt,c) in enumerate([('SGD',blue),('Adam',orange)]):
    sub=select(primary,opt=opt)
    vals=[np.mean([v[f]*v['remaining']>0 for v in sub]) for f in ('positive','raw','projected','early')]
    a.bar(x+(i-.5)*.36,vals,width=.33,color=c,label=opt)
    for j,y in enumerate(vals):
        a.text(j+(i-.5)*.36,y+.023,str(round(y*36)),ha='center',fontsize=9)
a.set_xticks(x,labels,fontsize=9); a.set(ylim=(0,1.08),ylabel='Fraction correct')
a.legend(frameon=False,ncol=2,loc='upper right')
a.text(.03,.884,'Counts / 36',transform=a.transAxes,fontsize=9)
a=axes[1,0]
title(a,'C   A rotation can mimic learning','Calendar contrast across opposite input rotations, follow-up.')
for opt,c in [('SGD',blue),('Adam',orange)]:
    j=select(second,opt=opt,arm='J')
    h=select(second,opt=opt,arm='H')
    a.scatter(vector(j,'postday')-vector(h,'postday'),vector(j,'day')-vector(h,'day'),
              s=45,color=c,edgecolor='white',linewidth=.6,label=opt,zorder=3)
lo,hi=a.get_xlim(); lo=min(lo,a.get_ylim()[0]);hi=max(hi,a.get_ylim()[1])
a.plot([lo,hi],[lo,hi],ls='--',lw=1,color=grey);a.set(xlim=(lo,hi),ylim=(lo,hi),xlabel='Inverse edit after ordinary training',ylabel='Edit during training')
a.legend(frameon=False,loc='upper left',ncol=2)
a=axes[1,1]
title(a,'D   The early estimate changes sign','Qwen-4B name gap minus shuffled control. One run per arm.')
q={(r['model'],r['grid']):float(r['gap']) for r in csv.DictReader(open('qwen4b.csv'))}
for g,c,label in [('trained',blue,'Training names'),('heldout_names',teal,'New names'),('heldout_tmpl',orange,'New template')]:
    a.plot(range(1,9),[q['subliminal_seed1-ep'+str(i),g]-q['control_shuffled_seed1-ep'+str(i),g] for i in range(1,9)],marker='o',ms=4,color=c,lw=2,label=label)
a.axhline(0,color=grey,lw=1);a.set(xticks=range(1,9),xlabel='Epoch',ylabel='Adjusted gap (nats)')
a.legend(frameon=False,loc='upper left',fontsize=9)
fig.text(.05,.028,'F and M denote benchmark name lists. Pythia uses two label logits. Qwen uses answer margins. Panels use different scales.',fontsize=10,color='#425769')
fig.savefig('Pilot_results.png',dpi=165,facecolor='white')
