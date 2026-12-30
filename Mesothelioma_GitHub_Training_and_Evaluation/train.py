"""Self-supervised tile encoding, attention pooling and optional Cox regression."""
import argparse,json
from pathlib import Path
import torch
import torch.nn.functional as F
import numpy as np
from src.preprocessing import load
from src.model import Model,contrast,cox
from src.metrics import metrics
from src.stain import stain,view

ROOT=Path(__file__).resolve().parent

def train(data,args,variant):
    torch.manual_seed(args.seed)
    model=Model(args.backbone)
    x,ids,y,t,e,_,_=data['train']
    history=[]
    if variant!='scratch':
        opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0001)
        schedule=torch.optim.lr_scheduler.CosineAnnealingLR(opt,args.pretrain)
        for epoch in range(args.pretrain):
            losses=[]
            for idx in torch.randperm(len(x)).split(64):
                if len(idx)<2: continue
                a,b=[view(x[idx],variant!='no_stain') for _ in range(2)]
                loss=contrast(model,a,b,0 if variant=='no_penalty' else .1)
                opt.zero_grad()
                loss.backward()
                opt.step()
                losses.append(loss.item())
            schedule.step()
            history.append(float(np.mean(losses)))
    opt=torch.optim.Adam(model.parameters(),lr=.0001 if args.backbone=='resnet50' else .003)
    for epoch in range(args.epochs):
        logits,_=model(x,ids,variant=='mean')
        loss=F.binary_cross_entropy_with_logits(logits[:,0],y)+.2*cox(logits[:,1],t,e)
        opt.zero_grad()
        loss.backward()
        opt.step()
    return model.eval(),history

def execute(mode='all'):
    ap=argparse.ArgumentParser()
    ap.add_argument('--manifest',type=Path,required=True)
    ap.add_argument('--backbone',choices=['compact','resnet50'],default='compact')
    ap.add_argument('--pretrain',type=int,default=5)
    ap.add_argument('--epochs',type=int,default=15)
    ap.add_argument('--seed',type=int,default=42)
    ap.add_argument('--out',type=Path,required=True)
    args=ap.parse_args()
    if min(args.pretrain,args.epochs)<1: ap.error('Epoch counts must be positive')
    torch.set_num_threads(1)
    data,qc=load(args.manifest,96 if args.backbone=='resnet50' else 32)
    args.out.mkdir(parents=True)
    report=dict(data='User manifest',
                seed=args.seed,backbone=args.backbone,pretrain=args.pretrain,epochs=args.epochs,qc=qc,runs={})
    variants={'baseline':['scratch','full'],'ablation':['no_stain','no_penalty','mean','scratch','full'],
              'robustness':['full']}.get(mode,['scratch','no_stain','no_penalty','mean','full'])
    has_events=bool(((data['train'][3]>0)&(data['train'][4]==1)).any())
    x,ids,y,t,e,groups,files=data['test']
    for name in variants:
        net,hist=train(data,args,name)
        folder=args.out/name
        folder.mkdir()
        torch.save(net.state_dict(),folder/'weights.pt')
        (folder/'loss.json').write_text(json.dumps(hist))
        scores={}
        for shift in [0]:
            img=stain(x,torch.tensor([[shift,-shift]])) if shift else x
            with torch.no_grad():
                out,attention=net(img,ids,name=='mean')
            key=f'shift_{int(shift*100)}'
            values=dict(y=y.numpy(),p=out[:,0].sigmoid().numpy(),time=t.numpy(),event=e.numpy(),risk=out[:,1].numpy())
            scores[key]=metrics(**values)
            if not has_events: scores[key]['C_index']=None
            np.savez_compressed(folder/(key+'.npz'),**values,group=groups,tiles=files,
                                bag=ids.numpy(),attention=attention.numpy())
        report['runs'][name]=scores
        print(name,scores['shift_0'],flush=True)
    (args.out/'metrics.json').write_text(json.dumps(report,indent=2,allow_nan=False))

if __name__=='__main__': execute()
