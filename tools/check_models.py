"""Synthetic forward/loss sanity check only; no data, weights or training updates."""
import json
from _bootstrap import ROOT, activate
activate(ROOT/'scripts/networks')
import torch
import dual_overlap as d
from identifier_factory import build_model

def main():
 torch.set_num_threads(2);torch.manual_seed(42);model=d.Dual().eval();x=torch.zeros(2,1,320,320)
 with torch.inference_mode():
  embedding,attention=model(x);ref=model(torch.zeros(4,1,320,320),reference=True)
  assert embedding.shape==(2,2,128) and ref.shape==(4,128)
  targets=torch.tensor([[0,1],[2,3]]);masks=torch.zeros(2,2,320,320);masks[:,0,:,:160]=1;masks[:,1,:,160:]=1
  loss=d.dual_loss(embedding,attention,ref,targets,masks)
  swapped=d.dual_loss(embedding,attention,ref,targets.flip(1),masks.flip(1))
  assert torch.isfinite(loss) and torch.allclose(loss,swapped,atol=1e-6)
  fragment=build_model('Frammenti').eval();f=fragment(x,reference=True);assert f.shape==(2,128) and torch.isfinite(f).all()
 result=dict(synthetic_only=True,no_training_updates=True,dual_embedding_shape=list(embedding.shape),fragment_embedding_shape=list(f.shape),permutation_invariant_loss=True)
 print(json.dumps(result,indent=2));return result
if __name__=='__main__':main()
