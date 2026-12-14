"""Exploratory offset control on changed wording, with separate calibration words."""
from probe import *
@torch.inference_mode()
def run(a):
    torch.set_num_threads(4)
    tok=AutoTokenizer.from_pretrained(a.model)
    m=AutoModel.from_pretrained(a.model,dtype=torch.float32).eval().to(a.device)
    layer=m.config.num_hidden_layers*3//4
    y=torch.tensor([1.,-1.,1.,-1.],dtype=torch.double)
    out={}
    for seed in a.seeds:
        blocks,pairs=dataset(tok,seed)
        feats=extract(m,[blocks[0],blocks[2]],[layer],16)[layer]
        scores={}
        for name,x in probes(feats,m.layers[layer].mlp,seed+layer):
            pred=predict(x,y.repeat(64),name=='passive_quad')
            scores[name]=pred.tolist()
            threshold=pred[:32].mean()
            ev=pred[32:].reshape(-1,4)
            rate=lambda v:round(100*float((v.sign()==y).double().mean()),2)
            print(seed,name,rate(ev),rate(ev-threshold),flush=True)
        out[seed]={'scores':scores,'pairs':pairs[64:]}
    Path(a.out).write_text(json.dumps(out,indent=1)+'\n')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--model',default=MODEL)
    p.add_argument('--seeds',type=int,nargs='+',default=[41,89,137])
    p.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--out',default='calibration.json')
    run(p.parse_args())
