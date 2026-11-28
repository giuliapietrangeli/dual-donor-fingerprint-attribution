"""Shared runtime support retained for the Ferrara-v2 workflow; no standalone experiment."""
"""Fixed image-derived cut hypotheses and label-free two-region identity scoring."""
import cv2, numpy as np
CONFIG=dict(angles=list(range(0,180,15)),offsets_pixels=[-20,0,20],foreground_threshold=245,close_size=13,
    minimum_area_share=.20,minimum_region_points=10,pair_score='harmonic mean of positive native region scores; distinct identities; max over cuts and side assignments; different-pair ties -> abstain')

def hypotheses(gray,points):
    mask=cv2.morphologyEx((gray<CONFIG['foreground_threshold']).astype(np.uint8),cv2.MORPH_CLOSE,np.ones((CONFIG['close_size'],)*2,np.uint8))
    n,labels,stats,_=cv2.connectedComponentsWithStats(mask,8)
    if n>1:mask=(labels==1+int(np.argmax(stats[1:,cv2.CC_STAT_AREA]))).astype(np.uint8)
    ys,xs=np.nonzero(mask)
    if not len(xs):return [],dict(foreground_pixels=0,center=None)
    cx,cy=float(xs.mean()),float(ys.mean());result=[]
    for angle in CONFIG['angles']:
        c,s=np.cos(np.deg2rad(angle)),np.sin(np.deg2rad(angle))
        for offset in CONFIG['offsets_pixels']:
            share=float(np.mean((xs-cx)*c+(ys-cy)*s-offset>=0))
            distance=(points[:,0]-cx)*c+(points[:,1]-cy)*s-offset
            sides=[np.flatnonzero(distance>=0),np.flatnonzero(distance<0)]
            valid=bool(CONFIG['minimum_area_share']<=share<=1-CONFIG['minimum_area_share'] and min(map(len,sides))>=CONFIG['minimum_region_points'])
            result.append(dict(angle=angle,offset=offset,share=share,indices=[a.tolist() for a in sides],eligible=valid))
    return result,dict(foreground_pixels=len(xs),center=[cx,cy])

