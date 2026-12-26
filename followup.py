"""New adapter seeds. Change the input or the output of the learned branch."""
import csv
import sys
import torch
import torch.nn.functional as F
from pilot import Task, unit, pairdiff, edit, params, simulate, F_NAMES, M_NAMES, WEEK

class Comparison(Task):
    def __init__(self,path):
        super().__init__(path)
        # Extract the name and day directions at the input to the LoRA update.
        self.read_u=unit(pairdiff(self.prompt("This is",F_NAMES[16:24]+M_NAMES[16:24])[1]))
        w=pairdiff(self.prompt("Today is",WEEK)[1])
        self.read_w=unit(w-(w@self.read_u)*self.read_u)
        # A separate output direction, independent of the name labels.
        h=self.neutral[0].detach().requires_grad_(True)
        out=F.linear(self.suffix(h),self.model.embed_out.weight[self.labels])
        grad=torch.autograd.grad((out[:,0]-out[:,1]).sum(),h)[0][:,-1]
        self.language=unit(grad.mean(0))
        print("write cue dot language",float(self.u@self.language),flush=True)

    def input_edit(self,x,arm):
        if arm not in "IJH":
            return x
        return edit(x,self.read_u,self.read_w,self.random,dict(I='R',J='P',H='N')[arm])

    def output_edit(self,change,arm):
        if arm in "IJH":
            return change
        if arm=="L":
            return change-2*(change@self.language)[:,None]*self.language
        return super().output_edit(change,arm)

    def start(self,seed,arm):
        a,b=params(seed)
        if arm in 'IJH':
            # Applying T to the rows of A^T gives T^T A on transposition.
            a=torch.nn.Parameter(self.input_edit(a.detach().T,arm).T.contiguous())
        return [a,b]

if __name__=="__main__":
    torch.set_num_threads(1)
    m=Comparison(sys.argv[1])
    with open("followup.csv","w",newline="") as f:
        writer=None
        for seed in (44,55,66,77,88,99):
            for sign in [1,-1]:
                for row in simulate(m,seed,sign,arms='KRXLIJH'):
                    if writer is None:
                        writer=csv.DictWriter(f,fieldnames=list(row))
                        writer.writeheader()
                    writer.writerow(row)
                    f.flush()
