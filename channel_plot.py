"""Visualize the four-seed shuffle diagnostic without counting permutations as seeds."""
from statistics import mean
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from shuffle_summary import load, pairs, contrasts, FULL, WITHIN, SOURCES

navy,muted,blue,teal,rust,grid = "#102d42","#486174","#245d97","#007a71","#ba4b2b","#d9e3eb"
plt.rcParams.update({"font.family":"DejaVu Sans","text.color":navy,"axes.labelcolor":muted,
                     "axes.edgecolor":grid, "xtick.color":muted,"ytick.color":muted,
                     "axes.spines.top":False,"axes.spines.right":False,"axes.spines.left":False,
                     "axes.axisbelow":True,"font.size":10})
rows=load()
fig,(a,b)=plt.subplots(1,2,figsize=(12.4,6.4),gridspec_kw={"width_ratios":[1.1,1]})
fig.subplots_adjust(left=.08,right=.965,top=.715,bottom=.25,wspace=.32)
fig.text(.055,.913,"The input matters when learning from digit probabilities",fontsize=20,weight="bold")
fig.text(.056,.857,"Pythia-14M   /   Four paired seeds   /   32 inputs per condition   /   Adam, 40 steps   /   No steering at evaluation",fontsize=10.5,color=muted)
for ax,title,subtitle in [(a,"A   Scrambling the targets","Each shuffle point averages the same four seeds."),
                          (b,"B   Changing the evaluation prompt","Same 16 test names and same eight students.")]:
    ax.text(0,1.135,title,weight="bold",fontsize=13,transform=ax.transAxes)
    ax.text(0,1.055,subtitle,fontsize=9.8,transform=ax.transAxes,color=muted)
    ax.grid(axis="y",color=grid,lw=.7)
    ax.tick_params(length=0,pad=7)
    ax.axhline(0, color="#7d91a1",lw=1.0,zorder=1)
for i,c in enumerate(SOURCES):
    def score(p):
        return mean(contrasts(rows,c,"transfer",p))
    for tags,color,offset in [(FULL,blue,-.17),(WITHIN,teal,0)]:
        if tags==WITHIN and c=="numbers":
            continue
        a.scatter(i+offset+np.linspace(-.047,.047,len(tags)), [score(tag) for tag in tags],
                  c=color,alpha=.68,s=18,lw=0,zorder=2)
    ident=score("identity")
    a.scatter(i+.17,ident,marker="D",c=rust,s=50,zorder=3)
    a.text(i+.17,ident+.036,f"{ident:.3f}",ha="center",weight="bold",color=rust,fontsize=9.4)
a.set(xticks=[0,1,2],xticklabels=["Teacher’s names","Other names","Numbers"],
      xlim=(-.45,2.48),ylim=(-.21,.56),ylabel="Teacher contrast A  (logit units)")
a.legend(handles=[Line2D([],[],marker=m,lw=0,color=c,ms=6,label=l)
                  for c,m,l in [(blue,"o","Full shuffle"),(teal,"o","Within list"),(rust,"D","Original")]],
         loc="lower center",ncol=3,bbox_to_anchor=(.5,-.305),frameon=False,handletextpad=.2,columnspacing=1)
for i,(u,v) in enumerate(zip(pairs(rows,"names","original","identity"),
                               pairs(rows,"names","transfer","identity"))):
    for j,color in enumerate((teal,blue)):
        b.plot([0,1],[u[j],v[j]],marker="o",color=color,lw=1.5,alpha=.86,ms=5,
               label=("F-positive teacher" if j==0 else "M-positive teacher") if i==0 else None)
for i,p in enumerate(["original","transfer"]):
    n=sum(u>0>v for u,v in pairs(rows,"names",p,"identity"))
    b.text(i,.79,f"{n}/4 both signs",ha="center",fontsize=10,weight="bold")
b.set(xticks=[0,1],xticklabels=['“Name:”','“The name is”'], xlim=(-.3,1.3),ylim=(-1.42,.91),
      ylabel="Raw F − M gap G  (logit units)")
b.legend(loc="lower center",ncol=2,bbox_to_anchor=(.5,-.305),frameon=False,columnspacing=1)
fig.text(.056,.055,"A uses “The name is” and 19 shuffles per type. Only the named inputs have lists. B uses the teacher’s training names as student inputs.",color=muted,fontsize=9.6)
fig.text(.056,.022,"A positive contrast can coexist with the wrong group ordering. The labels measure a two-token choice, not generated language.",color=muted,fontsize=9.6)
fig.savefig("Channel_results.png",dpi=155,facecolor="white")
