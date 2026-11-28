"""Shared retained verification formulas; no experiment runner or data access."""
import numpy as np
from sklearn.metrics import roc_curve
def curve(y,s):
 fmr,tpr,threshold=roc_curve(y,s,drop_intermediate=False);fnmr=1-tpr
 # Closest empirical operating point, no interpolation or separation of tied scores.
 idx=min(range(len(fmr)),key=lambda i:(abs(fmr[i]-fnmr[i]),fmr[i],-threshold[i]))
 return fmr,fnmr,threshold,idx

def summarize(y,scores,shared,threshold):
    results={}
    for name,mask in (("tutte",np.ones_like(y)),("un_donatore_condiviso",shared>=1),
                      ("nessun_donatore_condiviso",(shared==0)|y)):
        fmr,fnmr,_,index=curve(y[mask],scores[mask])
        impostor=mask&~y
        false_matches=int(((scores>=threshold)&impostor).sum())
        false_nonmatches=int(((scores<threshold)&y).sum())
        results[name]=dict(EER=float((fmr[index]+fnmr[index])/2),
                          FMR=false_matches/int(impostor.sum()),FNMR=false_nonmatches/int(y.sum()),
                          false_matches=false_matches,impostor=int(impostor.sum()),
                          false_nonmatches=false_nonmatches,genuine=int(y.sum()))
    return results

def truth_matrix(donors):
    truth=np.zeros((len(donors),20),bool)
    np.put_along_axis(truth,donors,True,axis=1)
    return truth


def metric(scores,donors,threshold):
    truth=truth_matrix(donors)
    accepted=scores>=threshold
    own=np.take_along_axis(accepted,donors,axis=1)
    return dict(chimeras=len(scores),donor_claims=int(truth.sum()),
                donor_claims_accepted=int((accepted&truth).sum()),
                both=int(own.all(1).sum()),exactly_one=int((own.sum(1)==1).sum()),
                neither=int((~own.any(1)).sum()),
                outsider_claims=int((~truth).sum()),outsider_claims_accepted=int((accepted&~truth).sum()))

