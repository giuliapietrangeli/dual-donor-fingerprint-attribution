"""Shared runtime support retained for the Ferrara-v2 workflow; no standalone experiment."""
"""NBIS M1 templates: preserve integer coordinates, half-degree direction units and quality."""
import numpy as np

def read_xyt(path):
    text=path.read_text().strip()
    if not text:return np.empty((0,4),dtype=np.int32)
    rows=np.array([[int(v) for v in line.split()] for line in text.splitlines()],dtype=np.int32)
    assert rows.ndim==2 and rows.shape[1]==4
    assert np.all((rows[:,2]>=0)&(rows[:,2]<180))
    assert np.all((rows[:,3]>=0)&(rows[:,3]<=100))
    return rows

def retain(rows,width,height,cut=None,frame=False):
    assert np.all((rows[:,0]>=0)&(rows[:,0]<width)&(rows[:,1]>=0)&(rows[:,1]<height))
    keep=np.ones(len(rows),dtype=bool)
    if cut is not None:
        coordinate=rows[:,0] if cut['axis']=='x' else rows[:,1]
        keep &= np.abs(coordinate-cut['cut_coordinate'])>=16
    if frame:keep &= np.minimum.reduce((rows[:,0],rows[:,1],width-1-rows[:,0],height-1-rows[:,1]))>=16
    return rows[keep].copy()


def decide(attempts,threshold=0):
    candidates=[max((r for r in attempts if r['finger']==finger),key=lambda a:(a['score'],a['reference'])) for finger in range(101,111)]
    candidates.sort(key=lambda a:(-a['score'],a['finger']));top=candidates[0]['score'];tie=sum(r['score']==top for r in candidates)>1
    return dict(selected=candidates[0]['finger'] if top>threshold and not tie else None,top_tie=tie,top_score=top,candidates=candidates)

