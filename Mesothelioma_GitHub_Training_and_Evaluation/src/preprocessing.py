from PIL import Image
import torch
import csv
import numpy as np
from scipy.ndimage import laplace

def load(path,size):
    bags={}
    seen=set()
    with path.open(encoding='utf-8-sig') as f:
        for r in csv.DictReader(f):
            g=r['group'].strip()
            split=r['split']
            file=(path.parent/r['tile']).resolve()
            if not g or split not in ['train','test'] or file in seen:
                raise ValueError('Missing group, invalid split or duplicate file')
            seen.add(file)
            lab=int(r['label'])
            if lab not in (0,1): raise ValueError('Binary labels required')
            if r['time'] or r['event']:
                t,e=float(r['time']),int(r['event'])
                if not np.isfinite(t) or t<=0 or e not in (0,1): raise ValueError('Invalid survival data')
            else: t,e=-1.,0
            meta=(split,lab,t,e)
            saved,tiles=bags.setdefault(g,(meta,[]))
            if saved!=meta: raise ValueError('Group overlap or conflicting outcome')
            with Image.open(file) as im:
                rgb=im.convert('RGB')
                if rgb.size!=(96,96): raise ValueError('Supply 96 by 96 tiles')
                gray=np.asarray(rgb.convert('L'),dtype=float)
                x=np.array(rgb.resize((size,size)),dtype=np.uint8)
            tiles.append((x,(gray<220).mean(),laplace(gray).var(),r['tile']))
    cutoff=float(np.percentile([v[2] for m,tiles in bags.values() if m[0]=='train' for v in tiles],15))
    data={}
    excluded=[]
    for split in ['train','test']:
        images,ids,labels,times,events,groups,files=[],[],[],[],[],[],[]
        for g,((s,y,t,e),tiles) in bags.items():
            if split!=s: continue
            keep=[v for v in tiles if v[1]>=.5 and v[2]>=cutoff]
            if not keep:
                excluded.append(g)
                continue
            for x,_,_,file in keep:
                images.append(x)
                files.append(file)
                ids.append(len(labels))
            groups.append(g)
            labels.append(y)
            times.append(t)
            events.append(e)
        if set(labels)!={0,1}: raise ValueError('Each split needs both classes after quality control')
        data[split]=(torch.tensor(np.stack(images)).permute(0,3,1,2).float()/255,
                     torch.tensor(ids),torch.tensor(labels).float(),torch.tensor(times),
                     torch.tensor(events),groups,files)
    return data,dict(sharpness_cutoff=cutoff,excluded_groups=excluded,tiles_before=len(seen),
                     tiles_after=sum(len(d[0]) for d in data.values()))
