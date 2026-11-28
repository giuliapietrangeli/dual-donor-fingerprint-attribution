"""Post-hoc input sensitivity check; no fitting, thresholds or source changes."""
import json, sys, time, csv
from pathlib import Path as _NativePath
import sys as _path_sys
_path_sys.path.insert(0, str(_NativePath(__file__).resolve().parents[1]))
from repository_paths import Path
import numpy as np
from PIL import Image, ImageDraw
import torch
import engine as m
D=Path(__file__).resolve().parent
def original_path(r):
 rows=csv.DictReader((m.ROOT/'data/protocol_a_v1/images.csv').open())
 row=next(x for x in rows if int(x['finger'])==r['finger'] and int(x['scan'])==r['scan'])
 return m.ROOT/row['path']

def main():
 torch.set_num_threads(4);reg=m.READ(D/'data/library_v2.json');rows=[r for r in reg.values() if r['role']=='authentic'];xs=[];ys=[];records=[]
 for r in rows:
  a=np.asarray(Image.open(original_path(r)).convert('L'));b=a[:,:-3].copy()
  x,_=m.detector.preprocess(m.detector.resize_pad(a));y,_=m.detector.preprocess(m.detector.resize_pad(b));xs.append(x);ys.append(y)
  delta=(x-y).abs();records.append(dict(id=r['id'],rightmost_dark_fraction=float(np.mean(a[:,-1]<100)),input_changed_pixels=int((delta>0).sum()),input_max_abs_change=float(delta.max())))
 result=dict(scope='Post-hoc sensitivity on80 authentic test images. Crop last3 columns before frozen preprocessing. No fitting, no threshold changes. Not proof about training causality.',images=len(rows),records=records,models={})
 with torch.inference_mode():
  for variant in ['crop','baseline']:
   model,t=m.detection_model(variant);before=[];after=[]
   for k in range(0,len(xs),16):before.extend(model(torch.stack(xs[k:k+16])).tolist());after.extend(model(torch.stack(ys[k:k+16])).tolist())
   before=np.array(before);after=np.array(after);result['models'][variant]=dict(threshold=t,before_chimera=int((before>=t).sum()),after_chimera=int((after>=t).sum()),decision_flips=int(((before>=t)!=(after>=t)).sum()),max_score_change=float(np.max(np.abs(before-after))),mean_abs_score_change=float(np.mean(np.abs(before-after))))
 a=np.asarray(Image.open(original_path(rows[0])).convert('L'));b=a[:,:-3].copy();x=xs[0][0].numpy();y=ys[0][0].numpy()
 canvas=Image.new('RGB',(1000,470),'#f5f7f0');draw=ImageDraw.Draw(canvas)
 for k,(v,label) in enumerate([(a,'Original pixels'),(b,'Last 3 columns cropped'),((x+1)*127.5,'Actual CNN input'),((y+1)*127.5,'CNN input after removal')]):
  im=Image.fromarray(np.clip(v,0,255).astype('uint8')).convert('RGB');im.thumbnail((230,405));canvas.paste(im,(k*250+(250-im.width)//2,40));draw.text((k*250+10,15),label,fill='#163e32')
 canvas.save(D/'data/border_crop_diagnostic.jpg');(D/'data/border_crop_diagnostic.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps({k:v for k,v in result.items() if k!='records'},indent=2),flush=True);print('Changed tensors',sum(r['input_changed_pixels']>0 for r in records),flush=True)
if __name__=='__main__':main()
