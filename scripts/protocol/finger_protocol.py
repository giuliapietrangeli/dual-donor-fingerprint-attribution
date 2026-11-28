"""Dataset-only protocol primitives: deterministic identity groups and explicit outcomes."""
import hashlib
SEED=42
SIZES={'train':60,'validation':20,'test':20}

def split_fingers(ids,seed=SEED):
    ids=list(ids)
    if len(ids)!=100 or len(set(ids))!=100:raise ValueError('Expected100 distinct finger IDs')
    ranked=sorted(ids,key=lambda i:(hashlib.sha256(f'FVC2002_DB1_A|split-v1|seed={seed}|finger={i}'.encode('ascii')).hexdigest(),i))
    return dict(train=sorted(ranked[:60]),validation=sorted(ranked[60:80]),test=sorted(ranked[80:]))

def pair_outcome(targets,selected,status='generated',different_pair_tie=False):
    if len(targets)!=2 or len(set(targets))!=2:raise ValueError('Two distinct true donors required')
    if status=='generation_failed':return 'generation_failure'
    if status!='generated':raise ValueError('Unknown generation status')
    if different_pair_tie or selected is None:return 'no_answer'
    if len(selected)!=2 or len(set(selected))!=2:raise ValueError('Decision must be two distinct IDs or no answer')
    return 'correct_pair' if set(selected)==set(targets) else 'wrong_pair'

def summarize_outcomes(outcomes):
    allowed=('correct_pair','wrong_pair','no_answer','generation_failure');counts={k:0 for k in allowed}
    for x in outcomes:
        if x not in counts:raise ValueError('Unknown outcome')
        counts[x]+=1
    total=sum(counts.values());answered=counts['correct_pair']+counts['wrong_pair']
    return dict(planned=total,counts=counts,correct_fraction_planned=counts['correct_pair']/total if total else None,
        wrong_fraction_planned=counts['wrong_pair']/total if total else None,coverage_planned=answered/total if total else None,
        no_valid_answer_fraction_planned=(counts['no_answer']+counts['generation_failure'])/total if total else None,
        wrong_among_answered=counts['wrong_pair']/answered if answered else None)
