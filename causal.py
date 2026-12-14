"""Counterfactual order swaps on the frozen model's MLP branch at one layer."""
import argparse,json,torch
from pathlib import Path
from transformers import AutoModelForCausalLM,AutoTokenizer
from probe import dataset,extract,MODEL

@torch.inference_mode()
def run(a):
    torch.set_num_threads(4)
    tok=AutoTokenizer.from_pretrained(a.model)
    model=AutoModelForCausalLM.from_pretrained(a.model,dtype=torch.float32).eval().to(a.device)
    m=model.model
    layer=3*model.config.num_hidden_layers//4
    ids=[tok.encode(w,add_special_tokens=False) for w in [' first',' second']]
    assert all(len(x)==1 for x in ids)
    read=model.get_output_embeddings().weight[[x[0] for x in ids]]
    margin=read[0]-read[1]
    result={'seed':a.seed,'layer':layer,'tokens':ids,'scores':{}}
    blocks,pairs=dataset(tok,a.seed)
    result['pairs']=pairs
    x=extract(m,blocks[:1],[layer],16)[layer]
    # Fit the linear ridge direction only on the list template's training words.
    x=x.double()-x.double().mean(0)
    y=torch.tensor([1.,-1.,1.,-1.],device=x.device,dtype=x.dtype).repeat(64)
    gram=x@x.T
    d=x.T@torch.linalg.solve(gram+.1*gram.diag().mean()*torch.eye(len(x),device=x.device),y)
    d=(d/d.norm()).float()
    # Row order within a quartet is AB:A, AB:B, BA:B, BA:A.
    # Reverse all four rows to keep the cue fixed and swap the list order.
    def flip(v):return v.reshape(-1,4,*v.shape[1:]).flip(1).reshape_as(v)
    def hook(_,args):
        z=args[0].clone()
        base=z[:,-1].chunk(5)[0]
        delta=flip(base)-base
        part=(delta@d)[:,None]*d
        z[:,-1]=torch.cat([base,base+part,base-part,base+delta,base+control(part)])
        return (z,)
    gen=torch.Generator().manual_seed(765)
    def control(part):
        v=torch.randn(len(d),generator=gen).to(d.device)
        v=v-d*(v@d)
        return (part@d)[:,None]*(v/v.norm())
    # One random orthogonal direction per batch, same signed step length.
    h=m.layers[layer].mlp.register_forward_pre_hook(hook)
    try:
        for key,block in zip(['list','sequence'],blocks[1:]):
            scores=[]
            for chunk in block.split(8):
                out=m(chunk.to(a.device).repeat(5,1),use_cache=False).last_hidden_state[:,-1]
                scores.append((out@margin).reshape(5,-1))
            values=torch.cat(scores,1).cpu().double()
            labels=y[:values.shape[1]].cpu()
            base=values[0]
            print(key,'base raw',float((base.sign()==labels).double().mean()),flush=True)
            out={}
            for name,v in zip(['base','swap_axis','away','whole_mlp_input','random'],values):
                signed=v*labels
                win=((v-flip(v))*labels>0).double()
                out[name]=v.tolist()
                print(name,'signed margin',round(float(signed.mean()),5),'paired accuracy',
                      round(float(win.mean()),4),'signed change',round(float(((v-base)*labels).mean()),5),flush=True)
            result['scores'][key]=out
    finally:
        h.remove()
    Path(a.out).write_text(json.dumps(result,indent=1)+'\n')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--seed',type=int,default=211)
    p.add_argument('--model',default=MODEL)
    p.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--out',default='causal.json')
    run(p.parse_args())
