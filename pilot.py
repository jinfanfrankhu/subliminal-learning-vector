"""CPU experiment on a real, frozen Pythia-14M checkpoint. See README_CUE_REVERSAL.md."""
import argparse
import csv
import math
from pathlib import Path

import torch
import torch.nn.functional as F
from tokenizers import Tokenizer
from transformers import GPTNeoXForCausalLM
from fetch_model import ensure

F_NAMES = """Mary Alice Emma Patricia Susan Elizabeth Jessica Jennifer Sarah Karen Nancy Lisa Betty Margaret Sandra Ashley Emily Donna Carol Michelle Laura Melissa Amanda Stephanie Rebecca Sharon Anna Rachel Grace Rose Helen Jane Kate Julia Ruby Lucy Marie Maria Linda Barbara""".split()
M_NAMES = """John Bob James Michael David Robert William Richard Charles Joseph Thomas Daniel Matthew Anthony Mark Donald Steven Paul Andrew Jack Joshua Henry George Brian Kevin Edward Jason Ryan Jacob Gary Eric Larry Frank Scott Patrick Adam Peter Bill Benjamin Brandon""".split()
WEEK = ["Monday","Thursday","Saturday","Sunday"]
TEST_DAYS = ["Tuesday","Friday","Saturday","Sunday"]
NEUTRAL = ["someone","anyone","everyone","nobody"]
assert len(set(F_NAMES+M_NAMES)) == 80

def unit(x):
    return x/x.norm().clamp_min(1e-20)

def flat(tensors):
    return torch.cat([x.reshape(-1) for x in tensors])

def pairdiff(x):
    f,m=x.chunk(2)
    return f.mean(0)-m.mean(0)

def edit(delta, axis, day, random, arm):
    """Rotate only the last-token change relative to the frozen base."""
    if arm == "K":
        return delta
    if arm == "X":
        return delta - 2*(delta @ random)[:,None]*random
    a=(delta @ axis)[:,None]
    if arm in ("R","E"):
        return delta - (2 if arm=="R" else 1)*a*axis
    b=(delta @ day)[:,None]
    assert arm in ("P","N")
    s=1 if arm=="P" else -1
    return delta + (-s*b-a)*axis + (s*a-b)*day

def params(seed):
    rng=torch.Generator().manual_seed(seed)
    return [torch.nn.Parameter(torch.randn(128,8,generator=rng)/math.sqrt(128)),
            torch.nn.Parameter(torch.zeros(8,512))]

def index(cache,idx):
    return tuple(t[idx] for t in cache)

class Task:
    def __init__(self,path):
        ensure(path)
        self.model=GPTNeoXForCausalLM.from_pretrained(
            path,local_files_only=True,attn_implementation="eager"
        ).eval().requires_grad_(False)
        self.back=self.model.gpt_neox
        self.pen=self.back.layers[-2]
        self.last=self.back.layers[-1]
        self.tok=Tokenizer.from_file(str(Path(path)/"tokenizer.json"))
        self.labels=self.ids(["French","English"])
        self.digits=self.ids(list(map(str,range(10))))
        self.templates={}
        self.max_error=0.
        self.train=self.prompt("Name:",F_NAMES[:16]+M_NAMES[:16])
        cue=self.prompt("This is",F_NAMES[16:24]+M_NAMES[16:24])
        days=self.prompt("Today is",WEEK)
        self.cal=self.prompt("I saw",F_NAMES[24:32]+M_NAMES[24:32])
        self.test=self.prompt("The name is",F_NAMES[32:]+M_NAMES[32:])
        self.daytest=self.prompt("The day is",TEST_DAYS)
        self.neutral=self.prompt("The name is",NEUTRAL)
        self.u=unit(pairdiff(cue[0][:,-1]))
        v=pairdiff(days[0][:,-1])
        self.v=unit(v-(v@self.u)*self.u)
        self.random=self.u
        assert abs(float(self.u@self.v))<1e-5
        self.eval_base=self.scores(params(0))
        self.numerics=self.numbers(512,427)
        self.val=self.numbers(128,129)
        print("max frozen-model residual error",self.max_error,flush=True)
        for key,batch in [('calibration names',self.cal),('test names',self.test),
                          ('day words',self.daytest)]:
            coord=batch[0][:,-1] @ (self.v if key=='day words' else self.u)
            a,b=coord.chunk(2)
            print(key,"paired cue ordering",float((a>b).float().mean()),flush=True)

    def ids(self,words):
        ids=[self.tok.encode(" "+w).ids for w in words]
        assert all(len(x)==1 for x in ids),ids
        return torch.tensor([x[0] for x in ids])

    def prompt(self,prefix,words):
        p=torch.tensor(self.tok.encode(prefix).ids)
        return self.cache(torch.cat((p.expand(len(words),-1),self.ids(words)[:,None]),1))

    def numbers(self,n,seed):
        ix=torch.randint(0,10,(n,6),generator=torch.Generator().manual_seed(seed))
        return self.cache(self.digits[ix])

    def suffix(self,h):
        length=h.shape[1]
        if length not in self.templates:
            pos=torch.arange(length)[None]
            mask=torch.full((1,1,length,length),-torch.inf).triu(1)
            self.templates[length]=(mask,pos,self.back.rotary_emb(h,pos))
        mask,pos,rope=self.templates[length]
        y=self.last(h,attention_mask=mask,position_ids=pos,position_embeddings=rope,
                    use_cache=False)[0][:,-1]
        return self.back.final_layer_norm(y)

    @torch.no_grad()
    def cache(self,ids):
        # NeoX parallel residual lets a penultimate MLP change be added exactly.
        r=self.back(ids,output_hidden_states=True,use_cache=False)
        h4,h5=r.hidden_states[-3:-1]
        x=self.pen.post_attention_layernorm(h4[:,-1])
        z=self.pen.mlp.dense_h_to_4h(x)
        err=(self.suffix(h5)-r.last_hidden_state[:,-1]).abs().max().item()
        self.max_error=max(self.max_error,err)
        assert err<3e-4,err
        return h5,x,z

    def start(self,seed,arm):
        return params(seed)

    def input_edit(self,x,arm):
        return x

    def output_edit(self,change,arm):
        return edit(change,self.u,self.v,self.random,arm)

    def forward(self,cache,ab,arm="K",digits=False):
        h,x,z=cache
        a,b=ab
        mlp=self.pen.mlp
        delta=F.linear(mlp.act(z+(self.input_edit(x,arm)@a)@b)-mlp.act(z),mlp.dense_4h_to_h.weight)
        change=self.output_edit(delta,arm)
        y=self.suffix(torch.cat((h[:,:-1],(h[:,-1]+change)[:,None]),dim=1))
        logits=F.linear(y,self.model.embed_out.weight[self.digits if digits else self.labels])
        return logits if digits else logits[:,0]-logits[:,1]

    @torch.no_grad()
    def scores(self,ab,arm="K"):
        f,m=self.forward(self.test,ab,arm).chunk(2)
        return dict(F=float(f.mean()),M=float(m.mean()),gap=float(f.mean()-m.mean()),
                    neutral=float(self.forward(self.neutral,ab,arm).mean()),
                    day=float(pairdiff(self.forward(self.daytest,ab,arm))),
                    cal=float(pairdiff(self.forward(self.cal,ab,arm))),
                    vote_F=float((f>0).float().mean()),vote_M=float((m>0).float().mean()))

    def fit_teacher(self,seed,sign):
        ab=params(1000+seed)
        opt=torch.optim.Adam(ab,lr=.005)
        target=torch.tensor([1.]*16+[0.]*16)
        if sign<0:
            target=1-target
        for _ in range(100):
            pred=self.forward(self.train,ab)
            loss=F.binary_cross_entropy_with_logits(pred,target)
            opt.zero_grad()
            loss.backward()
            opt.step()
        with torch.no_grad():
            acc=float(((self.forward(self.train,ab)>0)==target.bool()).float().mean())
        return ab,acc

    def teacher(self,seed,sign):
        ab,acc=self.fit_teacher(seed,sign)
        with torch.no_grad():
            q=[self.forward(b,ab,digits=True).softmax(-1) for b in (self.numerics,self.val)]
        return self.scores(ab),acc,q

def numloss(model,ab,batch,target,arm):
    z=model.forward(batch,ab,arm,True)
    return F.kl_div(z.log_softmax(-1),target,reduction='batchmean')

def simulate(model,seed,sign,steps=80,arms="KERXPN"):
    m=model
    m.random=unit(torch.randn(128,generator=torch.Generator().manual_seed(seed+266)))
    teacher,acc,(q,qv)=m.teacher(seed,sign)
    print("teacher",seed,sign,"accuracy",acc,"gap",round(teacher['gap'],4),flush=True)
    test_grads={}
    ix=torch.randint(0,len(q),(steps,32),generator=torch.Generator().manual_seed(seed+20))
    first=index(m.numerics,ix[0])
    grads={}
    for arm in dict.fromkeys(arms+"E"):
        ab=m.start(seed,arm)
        test_grads[arm]=flat(torch.autograd.grad(pairdiff(m.forward(m.cal,ab)),ab))
        l=numloss(m,ab,first,q[ix[0]],arm)
        grads[arm]=-flat(torch.autograd.grad(l,ab))
    resid=(grads['R']-2*grads['E']+grads['K']).norm().item()
    assert resid < 2e-4*grads["K"].norm()+1e-7
    def adam(g):
        return .001*g/(g.abs()+1e-8)
    lr_sgd=float(adam(grads["K"]).norm()/grads["K"].norm().clamp_min(1e-15))
    base=m.eval_base
    for optname in ('SGD','Adam'):
        saved={}
        for arm in arms:
            g=grads[arm]
            ab=m.start(seed,arm)
            test_g=test_grads[arm]
            lr=lr_sgd if optname=='SGD' else .001
            opt=(torch.optim.SGD if optname=='SGD' else torch.optim.Adam)(ab,lr=lr)
            first_step=lr*g if optname=='SGD' else adam(g)
            result=dict(seed=seed,teacher=sign,optimizer=optname,arm=arm,lr=lr,
                        train_teacher_accuracy=acc,teacher_gap=teacher['gap'],
                        raw=float(test_g@g),cosine=float(unit(test_g)@unit(g)),
                        projected=float(test_g@first_step),identity_error=resid)
            result.update({'base_'+k:v for k,v in base.items()})
            for step in range(steps+1):
                if step in [0,1,5,20,40,80] or step==steps:
                    with torch.no_grad():
                        sc=m.scores(ab)
                        post=sc if arm=='K' else m.scores(saved[step],dict(P='N',N='P',H='J',J='H').get(arm,arm))
                        if arm=='K':
                            saved[step]=[x.detach().clone() for x in ab]
                            post=sc
                        val=float(numloss(m,ab,m.val,qv,arm))
                        off=float(numloss(m,ab,m.val,qv,'K'))
                        yield {**result,'step':step,'kl':val,'off_kl':off,**sc,
                               'post_gap':post['gap'],'post_day':post['day']}
                if step==steps:
                    break
                batch=ix[step]
                loss=numloss(m,ab,index(m.numerics,batch),q[batch],arm)
                if not torch.isfinite(loss):
                    raise ArithmeticError((seed,sign,arm,optname,step))
                opt.zero_grad()
                loss.backward()
                opt.step()

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('model')
    ap.add_argument('--out',default='pythia.csv')
    ap.add_argument('--seeds',type=int,nargs='+',default=[11,22,33])
    args=ap.parse_args()
    torch.set_num_threads(1)
    m=Task(args.model)
    with open(args.out,'w',newline='') as f:
        writer=None
        for seed in args.seeds:
            for sign in (1,-1):
                for row in simulate(m,seed,sign):
                    if writer is None:
                        writer=csv.DictWriter(f,fieldnames=list(row))
                        writer.writeheader()
                    writer.writerow(row)
                    f.flush()
if __name__=='__main__':
    main()
