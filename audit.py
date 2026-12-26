"""Follow-up, stratified counts and checks for static explanations."""
import numpy as np
from analyze import read,records,select,vector

def run(name):
    rows=read(name)
    data=records(rows)
    inputs=name=='followup.csv'
    pair='JH' if inputs else 'PN'
    assert len(data)==(168 if inputs else 72)
    print(name,'trajectories',len(data))
    print('minimum training accuracy',min(r[0]['train_teacher_accuracy'] for r in rows.values()))
    print('oriented teacher gap minimum',min(r[0]['teacher_gap']*t for (s,t,o,a),r in rows.items()))
    print('base gap',next(iter(rows.values()))[0]['base_gap'])
    print('raw test gap range',min(r[80]['gap'] for r in rows.values()),max(r[80]['gap'] for r in rows.values()))
    for opt in ('SGD','Adam'):
        sub=sorted(select(data,opt=opt), key=lambda x: (x["seed"], x["teacher"], x["arm"]))
        print(opt)
        def arr(arm,field):
            return vector(select(sub,arm=arm),field)
        for arm in ('K','R'):
            r=[v for (_,_,o,b),v in rows.items() if o==opt and b==arm]
            print(arm,'mean final validation off KL / initial', np.mean([v[80]['off_kl']/v[0]['kl'] for v in r]))
        print('K baseline sign counts raw, oriented change, total',
              sum(arr('K','rawgap')>0),sum(arr('K','change')>0),len(arr('K','rawgap')))
        print('K vs R sign switches in changes',sum(arr('K','change')*arr('R','change')<0))
        print('K vs R mean abs gap shift vs random',np.abs(arr('R','vskgap')).mean(),np.abs(arr('X','vskgap')).mean())
        p,n=pair
        gap=arr(p,'day')-arr(n,'day')
        post=arr(p,'postday')-arr(n,'postday')
        print('Day + minus - oriented, signed mean actual, post, difference',gap.mean(),post.mean(),(gap-post).mean())
        print('Day contrast mean absolute actual, post, error',abs(gap).mean(),abs(post).mean(),abs(gap-post).mean())
        print('Day contrast strictly negative, positive (descriptive)',sum(gap<0),sum(gap>0))
        print('Day shifted on opposite sides of K, either order',sum(arr(p,'dayK')*arr(n,'dayK')<0))
        for arm in ('K','R',p,n):
            a=select(sub,arm=arm)
            print('arm',arm,'mean change (F teacher, M teacher)',
                  *[vector(select(a,teacher=j),'change').mean() for j in (1,-1)])
        if inputs:
            print('max |gap - post| across I,J,H',max(abs(arr(a,'residual')).max() for a in 'IJH'))
            for arm in 'IRLX':
                changes=[]
                for (seed,t,o,a),r in rows.items():
                    if o!=opt or a!=arm:
                        continue
                    k=rows[seed,t,o,'K'][80]
                    changes.append(abs((r[80]['F']+r[80]['M']-k['F']-k['M'])/2))
                print('mean absolute pooled label shift vs K',arm,np.mean(changes))
        for armset in ['KRX']:
            ss=[x for x in sub if x['arm'] in armset]
            print('shared arms forecasts',len(ss),'correct positive, raw, projected, early:',
                  sum(x['remaining']>0 for x in ss),
                  *[sum(x['remaining']*x[k]>0 for x in ss) for k in ['raw','projected','early']])
    print('discordant optimizers after dropping tiny changes')
    for threshold in [0,.01,.025,.05]:
        ds=[]
        for x in select(data,opt='SGD'):
            y=select(data,opt='Adam',seed=x['seed'],arm=x['arm'],teacher=x['teacher'])[0]
            if min(abs(x['change']),abs(y['change']))>threshold:
                ds.append(x['change']*y['change']<0)
        print(threshold,sum(ds),len(ds))
    print('optimizer sign disagreement for K only by seed/mapping')
    print([(x['seed'],x['teacher']) for x in select(data,opt='SGD',arm='K')
            if x['change']*select(data,opt='Adam',seed=x['seed'],arm='K',teacher=x['teacher'])[0]['change']<0])
if __name__=='__main__':
    for file in ('pythia.csv','followup.csv'):
        run(file)
