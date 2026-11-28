"""Alternate resumed 1000-update blocks; fixed validation early stopping, no test."""
import argparse
import json
from pathlib import Path as _NativePath
import sys as _path_sys
_path_sys.path.insert(0, str(_NativePath(__file__).resolve().parents[2]))
from repository_paths import Path
import random
import shutil
from time import monotonic

import numpy as np
import torch

import ferrara_training_v2 as previous

ROOT=previous.ROOT
PARENT=previous.OUT
OUT=ROOT/'outputs/networks/ferrara_v2_continuation'
CONFIG=dict(max_total_steps=30000,block_steps=1000,patience=5,minimum_improvement_correct=1,
            selection="strict increase of exact unordered pair rank1 count on validation; earliest tie",
            schedule=["DualeOverlap","Frammenti"],resume="last checkpoint with optimizer and all RNG states",
            lr=1e-4,weight_decay=1e-4,scope="validation only; no test or fusion",
            fragment_selection="all autonomous eligible cuts; central-only reported but not used for selection")


def read(path):return previous.read(path)


def plan(data):
    steps=previous.dual.CONFIG["steps"]
    try:
        previous.dual.CONFIG["steps"]=CONFIG["max_total_steps"]
        extended=previous.dual.make_plan(data)
    finally:
        previous.dual.CONFIG["steps"]=steps
    original=read(PARENT/"sampling_plan.json")
    assert extended[:len(original)]==original and len(original)==6000
    return extended


def verify_parents():
    completed=read(PARENT/"completed.json")
    protocol=read(PARENT/'protocol.json')
    assert completed["DualeOverlap"]["steps"]==6000 and completed["Frammenti"]["steps"]==2000
    assert protocol["versions"]["torch"]==torch.__version__
    for path,digest in protocol["hashes"].items():
        assert previous.base.sha(ROOT/path)==digest, path
    hashes={}
    for arm in CONFIG["schedule"]:
        for name in ("last.pt","best.pt","completed.json"):
            path=PARENT/arm/name
            hashes[str(path.relative_to(ROOT))]=previous.base.sha(path)
        state=torch.load(PARENT/arm/"last.pt",map_location="cpu",weights_only=False)
        assert state["step"]==completed[arm]["steps"]
        assert state["protocol_hash"]==previous.base.sha(PARENT/'protocol.json')
        assert state["mps_rng"] is not None
    return hashes


def save_status(arm,state):
    previous.base.jsonwrite(OUT/arm/"status.json",{k:state[k] for k in (
        "step","best","best_step","bad_checks","stopped","stop_reason","continuation_hash","best_validation_folder")})


def initialize(arm,protocol_hash):
    folder=OUT/arm;folder.mkdir(exist_ok=True)
    last=folder/"last.pt"
    if last.exists():
        state=torch.load(last,map_location="cpu",weights_only=False)
        assert state["continuation_hash"]==protocol_hash
        save_status(arm,state)
        return
    state=torch.load(PARENT/arm/"last.pt",map_location="cpu",weights_only=False)
    best=read(PARENT/arm/"completed.json")
    state.update(best=best["best_correct"],best_step=best["best_step"],bad_checks=0,stopped=False,
                 stop_reason=None,continuation_hash=protocol_hash,
                 best_validation_folder=str((PARENT/arm).relative_to(ROOT)),extension_seconds=0.,
                 validated_step=state["step"])
    shutil.copy2(PARENT/arm/"best.pt",folder/"best.pt")
    previous.base.checkpoint(last,state)
    save_status(arm,state)


def block(arm,data,recipes,protocol_hash):
    folder=OUT/arm;last=folder/"last.pt"
    state=torch.load(last,map_location="mps",weights_only=False)
    assert state["continuation_hash"]==protocol_hash
    if state["stopped"]:return
    start_step=state["step"]
    # Resume a pending boundary validation before training another block.
    end=(start_step if start_step%1000==0 and state["validated_step"]<start_step else
         min((start_step//1000+1)*1000,CONFIG["max_total_steps"]))
    model=previous.dual.Dual().to("mps");model.load_state_dict(state["model"])
    optimizer=torch.optim.AdamW(model.parameters(),lr=CONFIG["lr"],weight_decay=CONFIG["weight_decay"])
    optimizer.load_state_dict(state["optimizer"])
    torch.set_rng_state(state["torch_rng"].cpu());random.setstate(state["python_rng"]);np.random.set_state(state["numpy_rng"])
    torch.mps.set_rng_state(state["mps_rng"].cpu())
    started=monotonic();prior=state.get("extension_seconds",0.)
    def snapshot(step):
        state.update(model=model.state_dict(),optimizer=optimizer.state_dict(),step=step,
                     torch_rng=torch.get_rng_state(),python_rng=random.getstate(),numpy_rng=np.random.get_state(),
                     mps_rng=torch.mps.get_rng_state(),extension_seconds=prior+monotonic()-started)
        return state
    with (folder/"training.log").open("a",buffering=1) as log:
        def emit(text):print(text,flush=True);log.write(text+"\n")
        emit(f"{arm}: blocco {start_step} → {end}; best {state['best']}/1441 at step {state['best_step']}")
        for step in range(start_step+1,end+1):
            tensors=tuple(t.to("mps") for t in previous.batch(data,recipes[step-1]))
            model.train();optimizer.zero_grad(set_to_none=True)
            value=previous.loss(model,tensors,arm)
            if not torch.isfinite(value):raise RuntimeError(f"Non-finite loss: {arm} {step}")
            value.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),float("inf"),error_if_nonfinite=True);optimizer.step()
            state["history"].append(dict(step=step,loss=float(value.detach().cpu())))
            if step%50==0:
                previous.base.checkpoint(last,snapshot(step));save_status(arm,state)
                recent=float(np.mean([r["loss"] for r in state["history"][-50:]]))
                emit(f"{arm} {step}/30000 | loss {recent:.4f} | blocco {(monotonic()-started)/60:.1f} min | validation at step {end}")
        # Store each validation's primitive matrices separately; never overwrite the best with a worse one.
        validation_folder=folder/f"check_{end:05d}"
        validation_folder.mkdir(exist_ok=True)
        summary=previous.validate(model,data,"mps",arm,validation_folder,end,save_scores=True)
        improved=summary["ranks"]["1"]>=state["best"]+CONFIG["minimum_improvement_correct"]
        state["bad_checks"]=0 if improved else state["bad_checks"]+1
        if improved:
            state["best"]=summary["ranks"]["1"];state["best_step"]=end
            state["best_validation_folder"]=str(validation_folder.relative_to(ROOT))
        state["stopped"]=state["bad_checks"]>=CONFIG["patience"] or end>=CONFIG["max_total_steps"]
        state["stop_reason"]=("early_stopping" if state["bad_checks"]>=CONFIG["patience"] else
                              "maximum_steps" if end>=CONFIG["max_total_steps"] else None)
        state["last_validation"]=summary
        state["validated_step"]=end
        current=snapshot(end)
        if improved:previous.base.checkpoint(folder/"best.pt",current)
        previous.base.checkpoint(last,current);save_status(arm,state)
        previous.base.jsonwrite(validation_folder/"selection.json",dict(step=end,improved=improved,
             best=state["best"],best_step=state["best_step"],bad_checks=state["bad_checks"]))
        emit(f"VALIDATION {arm} {end}: {summary['percent_rank1']:.2f}% | best step {state['best_step']} | checks without improvement {state['bad_checks']}/5 | stop={state['stopped']}")
    del state,model,optimizer,current
    if "tensors" in locals():del tensors,value
    torch.mps.empty_cache()


def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument("--train",action="store_true")
    args=parser.parse_args()
    torch.set_num_threads(4);previous.cv2.setNumThreads(1)
    parents=verify_parents()
    data=previous.Data()
    recipes=plan(data)
    print('Checks passed: completed checkpoints, optimizer/RNG available, extended plan with identical prefix. No updates during checks.',flush=True)
    if not args.train:return
    if not torch.backends.mps.is_available():raise RuntimeError('Run from the Mac Terminal with MPS available')
    data.verify_cases(full=True)
    OUT.mkdir(parents=True,exist_ok=True)
    previous.freeze(OUT/"sampling_plan.json",recipes)
    previous.freeze(OUT/'protocol.json',dict(config=CONFIG,parents=parents,
        parent_protocol_hash=previous.base.sha(PARENT/'protocol.json'),
        script_hash=previous.base.sha(Path(__file__)),training_script_hash=previous.base.sha(Path(previous.__file__)),
        plan_hash=previous.base.sha(OUT/"sampling_plan.json"),parent_config=read(PARENT/'protocol.json')))
    protocol_hash=previous.base.sha(OUT/'protocol.json')
    for arm in CONFIG["schedule"]:initialize(arm,protocol_hash)
    while True:
        pending=False
        for arm in CONFIG["schedule"]:
            status=read(OUT/arm/"status.json")
            if not status["stopped"]:
                pending=True;block(arm,data,recipes,protocol_hash)
        if not pending:break
    previous.base.jsonwrite(OUT/"completed.json",{arm:read(OUT/arm/"status.json") for arm in CONFIG["schedule"]})
    print('CONTINUATION FINISHED: best checkpoints preserved. No test or fusion executed.',flush=True)


if __name__=="__main__":main()
