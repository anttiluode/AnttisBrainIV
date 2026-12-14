"""Read-only interventions on a frozen transformer's last-position MLP inputs."""
import argparse, json, math, random, os
from pathlib import Path
import torch
from transformers import AutoModel, AutoTokenizer

MODEL = 'HuggingFaceTB/SmolLM2-135M'
WORDS = """cat dog horse bird fish tree cloud river ocean sun moon earth sky rain wind hill
field train car boat road wall floor door shoe star glass lake desk bed hat window snow house room
paper book music song film movie table garden grass flower ball ring bank phone key clock chair
gold silver lead copper iron steel wood water air fire stone light rock sand ice smoke rain forest
school park church tower city town village farm street garden bridge sea mountain beach winter
summer spring night day morning evening world year month week hour second minute time season
hand arm leg head hair eye face foot heart mind body nose voice name dream soul love life death
hope joy hate fear peace war power story art science language word letter sound line page number
food milk apple fruit cheese bread egg tea coffee salt sugar oil meat rice cake soup wine beer
red green blue white black grey yellow pink dark bright orange brown purple hot cold warm cool
king queen man woman boy girl child baby father mother friend brother sister son daughter family
teacher doctor lawyer nurse player worker artist writer author captain soldier master student
team game sport race club sign store hospital office building hotel market shop station hall
ship plane engine machine computer screen radio camera image picture map box bag wheel board
tree plant leaf seed rose root path island valley ground space universe planet land south north
west east front back side top bottom point center place area part end start change order value
system work home money law state nation country history society culture government army group
design color shape form pattern circle square model data question answer test idea memory
table mouse bear lion wolf tiger elephant snake chicken cow sheep duck rabbit train truck bus
bike bicycle plane rock mountain train tree train cloud planet bird river window flight dream
mirror train castle tower roof wall road guitar piano drum bell jacket shirt coat smile laugh
pain blood skin brain bone ocean capital language computer video path fork spoon ghost garden
rope chair grass forest smoke fuel energy speed noise wave button mask key gate metal window""".split()
TEMPLATES = ['List: {a}, {b}. Find: {q}. Position:',
             'Sequence: {a} then {b}. Where was {q}? Answer:']

def dataset(tok, seed):
    pool = list(dict.fromkeys(w for w in WORDS if len(tok.encode(' '+w, add_special_tokens=False)) == 1))
    random.Random(seed).shuffle(pool)
    assert len(pool)>=208, len(pool)
    pairs = list(zip(pool[:208:2],pool[1:208:2]))
    blocks=[]
    for fmt, subset in [(0,pairs[:64]),(0,pairs[64:]),(1,pairs[64:])]:
        rows=[]
        for x,y in subset:
            for a,b in [(x,y),(y,x)]:
                for q in (a,b):
                    rows.append(TEMPLATES[fmt].format(a=a,b=b,q=q))
        ids=tok(rows,return_tensors='pt',add_special_tokens=False).input_ids
        blocks.append(ids)
    return blocks,pairs

def extract(model, blocks, layers, batch):
    captured={i:[] for i in layers}
    def capture(i):
        def hook(_,args):
            captured[i].append(args[0][:,-1].clone())
        return hook
    handles=[model.layers[i].mlp.register_forward_pre_hook(capture(i)) for i in layers]
    try:
        for ids in blocks:
            for chunk in ids.split(batch):
                model(chunk.to(model.device), use_cache=False)
    finally:
        for handle in handles: handle.remove()
    return {i:torch.cat(v) for i,v in captured.items()}

def rotate(x, perm, a, angle):
    # Disjoint triples in a seeded coordinate permutation. A rotates xy, B yz.
    n=3*(len(perm)//3)
    idx=perm[:n].reshape(-1,3)
    i,j=idx[:,a],idx[:,a+1]
    y=x.clone()
    c,s=math.cos(angle),math.sin(angle)
    y[:,i]=c*x[:,i]-s*x[:,j]
    y[:,j]=s*x[:,i]+c*x[:,j]
    return y

def probes(x,mlp,seed):
    yield 'passive',x
    yield 'passive_quad',x
    yield 'passive_mlp',mlp(x)
    perm=torch.randperm(x.shape[1],generator=torch.Generator().manual_seed(seed)).to(x.device)
    r=lambda y,i,a:rotate(y,perm,i,a)
    a=math.pi/4
    ab=r(r(x,0,a),1,a)
    ba=r(r(x,1,a),0,a)
    assert torch.allclose(ab.float().norm(dim=1),x.float().norm(dim=1),rtol=1e-4)
    yield 'linear_order',ab-ba
    yield 'rotated_once',mlp(ab)
    yield 'order_contrast',mlp(ab)-mlp(ba)
    # Equal number of evaluations, one plane and opposite angles. Match Frobenius
    # distance between the two orthogonal transformations on a single triple.
    p=torch.arange(3)
    u=rotate(rotate(torch.eye(3),p,0,a),p,1,a)
    v=rotate(rotate(torch.eye(3),p,1,a),p,0,a)
    b=math.asin(float((u-v).norm())/math.sqrt(8))
    yield 'single_plane',mlp(r(x,0,b))-mlp(r(x,0,-b))

def predict(x,y,quadratic=False):
    x=x.cpu().double()
    n=len(y)
    x=x-x[:n].mean(0)
    x=x/x[:n].square().sum(1).mean().sqrt().clamp_min(1e-12)
    K=x@x[:n].T
    if quadratic: K=(K+1)**2
    K=K/K[:n].diag().mean().clamp_min(1e-12)
    return K[n:]@torch.linalg.solve(K[:n]+.1*torch.eye(n,dtype=torch.double),y)

@torch.inference_mode()
def run(args):
    torch.set_num_threads(4)
    tok=AutoTokenizer.from_pretrained(args.model)
    model=AutoModel.from_pretrained(args.model,dtype=torch.float32).eval().to(args.device)
    layers=[model.config.num_hidden_layers*f//4 for f in (1,2,3)]
    y=torch.tensor([1.,-1.,1.,-1.],dtype=torch.double)
    out={'model':args.label or args.model,'layers':layers,'templates':TEMPLATES,'runs':[]}
    for seed in args.seeds:
        blocks,pairs=dataset(tok,seed)
        feats=extract(model,blocks,layers,args.batch)
        row={'seed':seed,'pairs':pairs,'scores':{}}
        for layer in layers:
            results={}
            for name,x in probes(feats[layer],model.layers[layer].mlp,seed+layer):
                predictions=predict(x,y.repeat(64),name=='passive_quad')
                good=(predictions.view(2,40,4).sign()==y).double().mean(2)
                # Pairwise metric compares scores on reversed lists with the same cue.
                quartet=predictions.view(2,40,4)
                contrast=quartet-quartet.flip(2)
                wins=(1+contrast.sign()*y).mean(2)/2
                results[name]={'accuracy':good.tolist(),'paired':wins.tolist()}
                print(seed,layer,name,*[round(float(z)*100,2) for z in good.mean(1)],flush=True)
            row['scores'][str(layer)]=results
        out['runs'].append(row)
        Path(args.out).write_text(json.dumps(out,indent=1)+'\n')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--model',default=MODEL)
    p.add_argument('--label')
    p.add_argument('--seeds',type=int,nargs='+',default=[41,89,137])
    p.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--batch',type=int,default=16)
    p.add_argument('--out',default='scores.json')
    run(p.parse_args())
