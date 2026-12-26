"""Compare the cached forward to the original full transformer with an MLP hook."""
import sys
import torch
from pilot import Task,params,unit

@torch.no_grad()
def main():
    torch.set_num_threads(1)
    model=Task(sys.argv[1])
    torch.manual_seed(237)
    model.random=unit(torch.randn(128))
    a,b=params(66)
    b.normal_(0,.025)
    ids=model.digits[torch.randint(0,10,(12,6))]
    cache=model.cache(ids)
    anchor=cache[0][:,-1]
    def inject(_,input,output):
        return torch.cat([output[:,:-1],output[:,-1:]+(input[0][:,-1:]@a)@b],dim=1)
    for arm in 'KERXPN':
        def intervention(_,inp,out):
            y=out[0]
            d=model.output_edit(y[:,-1]-anchor,arm)
            return (torch.cat([y[:,:-1],(anchor+d)[:,None]],dim=1),*out[1:])
        handles=[model.pen.mlp.dense_h_to_4h.register_forward_hook(inject),
                 model.pen.register_forward_hook(intervention)]
        try:
            actual=model.model(ids,use_cache=False).logits[:,-1][:,model.digits]
        finally:
            for h in handles:
                h.remove()
        fast=model.forward(cache,(a,b),arm,True)
        error=float((fast-actual).abs().max())
        print(arm,'max absolute digit logit error vs complete model',error)
        assert error<5e-4
    print("Full forward checks passed")
if __name__=='__main__':
    main()
