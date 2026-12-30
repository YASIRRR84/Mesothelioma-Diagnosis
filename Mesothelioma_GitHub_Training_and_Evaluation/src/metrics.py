import numpy as np
from sklearn.metrics import roc_auc_score,average_precision_score,f1_score

def metrics(y,p,time,event,risk):
    pairs=(time[:,None]<time[None,:]) & (event[:,None]==1) & (time[:,None]>0)
    diff=(risk[:,None]-risk[None,:])[pairs]
    return dict(AUROC=float(roc_auc_score(y,p)),AP=float(average_precision_score(y,p)),
        F1=float(f1_score(y,p>=.5,zero_division=0)),accuracy=float(np.mean(y==(p>=.5))),
        C_index=float(np.mean((diff>0)+.5*(diff==0))) if diff.size else None,
        comparable_pairs=int(diff.size))
