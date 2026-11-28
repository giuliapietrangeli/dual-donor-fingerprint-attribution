"""Image-only, rotation-invariant summaries of interior ridge fields; no provenance input."""
import cv2
import numpy as np
CONFIG=dict(max_side=320,block=16,interior_erosion=7,minimum_block_coverage=.9,minimum_blocks=4,spectral_window=32,ridge_band_cycles_per_pixel=[1/15,1/4],histogram_bins=5,scope='Handcrafted ridge diagnostics, not implementation of a published morph detector')
GROUPS=['coerenza','salto_orientamento','residuo_orientamento','salto_coerenza','energia_banda_creste','frequenza_media','concentrazione_spettrale','salto_frequenza']
NAMES=[f'{group}_{stat}' for group in GROUPS for stat in ['media','devstd','q10','mediana','q90','h0','h1','h2','h3','h4']]
NUISANCE=['area_foreground','larghezza_bbox','altezza_bbox','centro_x','centro_y','rapporto_bbox']
def summary(x,upper=1):
 x=np.asarray(x,float);x=x[np.isfinite(x)]
 if not len(x):return [0.]*10
 x=np.clip(x/upper,0,1);hist=np.histogram(x,bins=np.linspace(0,1,6))[0]/len(x)
 return [float(x.mean()),float(x.std()),*np.quantile(x,[.1,.5,.9]).tolist(),*hist.tolist()]

def extract(pixels):
 """Return features and diagnostic geometry. Accepts only grayscale pixels."""
 a=np.asarray(pixels)
 if a.ndim!=2 or not np.isfinite(a).all():raise ValueError('Invalid grayscale image')
 scale=min(1.,320/max(a.shape));a=cv2.resize(a,(round(a.shape[1]*scale),round(a.shape[0]*scale)),interpolation=cv2.INTER_AREA) if scale<1 else a.copy();a=a.astype('float32')/255
 mu=cv2.boxFilter(a,-1,(17,17));var=np.maximum(cv2.boxFilter(a*a,-1,(17,17))-mu*mu,0);mask=((var>80/255**2)&(mu<245/255)).astype('uint8');mask=cv2.morphologyEx(mask,cv2.MORPH_CLOSE,np.ones((13,13),'uint8'))
 n,labels,stats,_=cv2.connectedComponentsWithStats(mask,8)
 if n>1:mask=(labels==1+np.argmax(stats[1:,cv2.CC_STAT_AREA])).astype('uint8')
 ys,xs=np.nonzero(mask);h,w=a.shape
 if len(xs):
  bw=int(xs.max()-xs.min()+1);bh=int(ys.max()-ys.min()+1);nuisance=np.array([mask.mean(),bw/w,bh/h,xs.mean()/w,ys.mean()/h,bw/bh],float)
 else:nuisance=np.zeros(6)
 interior=cv2.erode(mask,np.ones((7,7),'uint8'));norm=(a-mu)/np.maximum(np.sqrt(var),.02);norm=np.clip(norm,-3,3)
 gx=cv2.Sobel(norm,cv2.CV_32F,1,0,ksize=3);gy=cv2.Sobel(norm,cv2.CV_32F,0,1,ksize=3)
 gh,gw=h//16,w//16;valid=np.zeros((gh,gw),bool);coh=np.zeros((gh,gw));vx=np.zeros_like(coh);vy=np.zeros_like(coh);freq=np.full_like(coh,np.nan);bandmass=[];freqvals=[];peaks=[]
 fy,fx=np.meshgrid(np.fft.fftfreq(32),np.fft.fftfreq(32),indexing='ij');rad=np.hypot(fx,fy);band=(rad>=1/15)&(rad<=1/4);ac=rad>0;window=np.outer(np.hanning(32),np.hanning(32))
 for iy in range(gh):
  for ix in range(gw):
   y,x=iy*16,ix*16
   if interior[y:y+16,x:x+16].mean()<.9:continue
   xx=gx[y:y+16,x:x+16];yy=gy[y:y+16,x:x+16];u=float(np.sum(xx*xx-yy*yy));v=float(np.sum(2*xx*yy));energy=float(np.sum(xx*xx+yy*yy));length=np.hypot(u,v)
   if energy<1e-8:continue
   valid[iy,ix]=True;coh[iy,ix]=length/max(energy,1e-8);vx[iy,ix]=u/max(length,1e-8);vy[iy,ix]=v/max(length,1e-8)
   if y<8 or x<8 or y+24>h or x+24>w:continue
   if interior[y-8:y+24,x-8:x+24].mean()<.9:continue
   patch=norm[y-8:y+24,x-8:x+24];power=np.abs(np.fft.fft2((patch-patch.mean())*window))**2;bp=power[band];total=power[ac].sum();bs=bp.sum()
   if total<=1e-12 or bs<=1e-12:continue
   bandmass.append(float(bs/total));f=float((bp*rad[band]).sum()/bs);freq[iy,ix]=f;freqvals.append(f);peaks.append(float(np.sort(bp)[-4:].sum()/bs))
 if valid.sum()<4:return dict(valid=False,features=None,nuisance=nuisance.tolist(),blocks=int(valid.sum()),reason='Meno di4 blocchi interni affidabili')
 jumps=[];cjumps=[];fjumps=[];sumx=np.zeros_like(coh);sumy=np.zeros_like(coh);count=np.zeros_like(coh)
 for dy,dx in [(0,1),(1,0)]:
  y1=slice(0,gh-dy or gh);y2=slice(dy,gh);x1=slice(0,gw-dx or gw);x2=slice(dx,gw)
  ok=valid[y1,x1]&valid[y2,x2];dot=vx[y1,x1]*vx[y2,x2]+vy[y1,x1]*vy[y2,x2];jumps.extend((np.arccos(np.clip(dot[ok],-1,1))/np.pi).tolist());cjumps.extend(np.abs(coh[y1,x1]-coh[y2,x2])[ok].tolist());fok=ok&np.isfinite(freq[y1,x1])&np.isfinite(freq[y2,x2]);fjumps.extend(np.abs(freq[y1,x1]-freq[y2,x2])[fok].tolist())
 for dy,dx in [(0,1),(0,-1),(1,0),(-1,0)]:
  rolled=np.roll(valid,(dy,dx),(0,1));rx=np.roll(vx,(dy,dx),(0,1));ry=np.roll(vy,(dy,dx),(0,1))
  if dy==1:rolled[0,:]=False
  if dy==-1:rolled[-1,:]=False
  if dx==1:rolled[:,0]=False
  if dx==-1:rolled[:,-1]=False
  sumx+=rx*rolled;sumy+=ry*rolled;count+=rolled
 length=np.hypot(sumx,sumy);ok=valid&(count>=2)&(length>1e-8);dot=(vx*sumx+vy*sumy)/np.maximum(length,1e-8);residual=np.arccos(np.clip(dot[ok],-1,1))/np.pi
 features=np.array(summary(coh[valid])+summary(jumps)+summary(residual)+summary(cjumps)+summary(bandmass)+summary(freqvals,.25)+summary(peaks)+summary(fjumps,.25))
 assert len(features)==80 and np.isfinite(features).all()
 return dict(valid=True,features=features.tolist(),nuisance=nuisance.tolist(),blocks=int(valid.sum()),spectral_blocks=len(bandmass))
