"""Opt-in SC-PC postprocessing, ported from the frozen exploratory experiment.

No filesystem/environment changes on import. Only validation data enter pruning.
The input SC pack and original SC algorithm are never modified.
"""
from dataclasses import dataclass, replace
import copy
import numpy as np
import hashlib
import json
from pathlib import Path
from utils import compute_metrics
from .sequence_consistent_rulecosi import condition_order_key

@dataclass(frozen=True)
class Entry:
    origin: int
    atoms: tuple
    label: int
    default: bool=False

def extract(pack):
    rules=pack['model'].simplified_ruleset_.rules
    assert len(rules[-1].A)==0
    assert all(len(r.A)>0 for r in rules[:-1])
    return tuple(Entry(i,tuple(sorted(r.A,key=condition_order_key)),int(np.asarray(r.y).item()),i==len(rules)-1) for i,r in enumerate(rules))

def complexity(entries):
    return sum(len(r.atoms) for r in entries),len(entries)

class FirstMatch:
    def __init__(self,x):
        self.x=x;self.cache={}
    def match(self,atoms):
        keys=tuple(condition_order_key(a) for a in atoms)
        if keys not in self.cache:
            m=np.ones(len(self.x),bool)
            for a in atoms:m &= a[1].satisfies_array(self.x)
            self.cache[keys]=m
        return self.cache[keys]
    def predict(self,entries):
        labels=np.full(len(self.x),-1,np.int64);ids=np.zeros(len(self.x),np.int64)
        for i,r in enumerate(entries,1):
            take=(ids==0)&self.match(r.atoms)
            labels[take]=r.label;ids[take]=i
        assert np.all(ids>0) and set(np.unique(labels))<={0,1}
        return labels,ids

class Loss:
    def __init__(self,actual,r,u):
        self.y=actual;self.r=r;self.u=u
        # Preserve project's float32 arithmetic per point and average horizons per decision.
        self.er=np.abs((r-actual)/(actual+1e-8)).reshape(len(r),-1).astype(np.float64).mean(axis=1)*100
        self.eu=np.abs((u-actual)/(actual+1e-8)).reshape(len(r),-1).astype(np.float64).mean(axis=1)*100
        self.delta=self.er-self.eu
        if not np.isfinite(self.delta).all():
            raise ValueError("SC-PC 逐样本 MAPE 非有限，无法进行严格比较")
    def evaluate(self,gate):
        shape=(len(gate),)+(1,)*(self.r.ndim-1)
        p=np.where(gate.reshape(shape)==1,self.u,self.r)
        direct=compute_metrics(p,self.y)
        stable=float(np.where(gate==1,self.eu,self.er).mean())
        assert abs(stable-direct['mape'])<max(1e-5,abs(stable)*3e-7)
        return stable,direct['mape'],direct['rmse']

def materialize(pack,entries):
    new=dict(pack)
    new["config"]=dict(pack.get("config", {}))
    new["model"]=copy.copy(pack["model"])
    new["model"].simplified_ruleset_=copy.deepcopy(pack["model"].simplified_ruleset_)
    original=pack['model'].simplified_ruleset_.rules
    rules=[]
    for e in entries:
        r=copy.deepcopy(original[e.origin]);r.A=frozenset(e.atoms);r.update_string_representation();rules.append(r)
    new['model'].simplified_ruleset_.rules=rules
    # Extraction statistics no longer describe modified list: retain only in baseline artifact.
    new['model'].sequence_consistent_trace_=[]
    new['model'].sequence_consistent_stats_=[]
    new['model'].sequence_consistent_audit_={'postprocessed':'SC-PC','original_default_retained':True}
    new['sc_pc_entries']=[{'origin':e.origin,'is_original_default':e.default,'is_unconditional':not e.atoms} for e in entries]
    return new

def candidates(entries):
    for i,r in enumerate(entries):
        if r.default:continue
        yield entries[:i]+entries[i+1:],{'operation':'rule_delete','origin':r.origin,'condition':None}
        for j,a in enumerate(r.atoms):
            yield entries[:i]+(replace(r,atoms=r.atoms[:j]+r.atoms[j+1:]),)+entries[i+1:],{'operation':'condition_delete','origin':r.origin,'condition':str(a[1].str),'became_unconditional':len(r.atoms)==1}

def _simplify(pack,x,actual,r,u):
    strategy = "complexity"
    entries=extract(pack);fm=FirstMatch(x);loss=Loss(actual,r,u)
    gate,_=fm.predict(entries);stable,mape,rmse=loss.evaluate(gate);initial=mape
    all_trials=[];accepted=[];round_id=0;formula_max=0.
    while True:
        eligible=[];rows=[]
        for idx,(trial,op) in enumerate(candidates(entries)):
            tc,nr=complexity(trial);tg,_=fm.predict(trial)
            ts,tm,tr=loss.evaluate(tg)
            delta=-float(((tg-gate)*loss.delta).mean())
            err=abs((ts-stable)-delta);formula_max=max(formula_max,err)
            bound=max(1e-10,16*np.spacing(max(abs(ts),abs(stable))))
            assert err<=bound
            valid=delta<=1e-10 and tm<=mape+1e-6
            row={'round':round_id,'candidate':idx,**op,'conditions':tc,'rules':nr,'val_mape':tm,'val_mape_stable':ts,'val_rmse':tr,'delta_formula_pp':delta,'formula_abs_error_pp':err,'formula_error_bound_pp':bound,'changed_decisions':int((tg!=gate).sum()),'eligible':valid,'selected':False}
            rows.append(row)
            if valid:
                key=(tc,nr,delta,idx) if strategy=='complexity' else (delta,tc,nr,idx)
                eligible.append((key,trial,tg,ts,tm,tr,row))
        if not eligible:
            all_trials.extend(rows);break
        _,trial,tg,ts,tm,tr,row=min(eligible,key=lambda t:t[0])
        row['selected']=True
        accepted.append({**row,'val_mape_before':mape,'val_change_pp':tm-mape,'val_change_from_initial_pp':tm-initial,'conditions_removed':complexity(entries)[0]-complexity(trial)[0],'rules_removed':len(entries)-len(trial),'prediction_equivalent':bool(np.array_equal(tg,gate))})
        all_trials.extend(rows);entries,gate,stable,mape,rmse=trial,tg,ts,tm,tr;round_id+=1
    summary={'strategy':strategy,'accepted_operations':len(accepted),'rule_deletions':sum(t['operation']=='rule_delete' for t in accepted),'condition_deletions':sum(t['operation']=='condition_delete' for t in accepted),'conditions_removed_with_rule':sum(t['conditions_removed'] for t in accepted if t['operation']=='rule_delete'),'conditions_removed_individually':sum(t['conditions_removed'] for t in accepted if t['operation']=='condition_delete'),'equivalent_operations':sum(t['prediction_equivalent'] for t in accepted),'unconditional_operations':sum(t.get('became_unconditional',False) for t in accepted),'initial_val_mape':initial,'final_val_mape':mape,'validation_change_pp':mape-initial,'formula_max_abs_error_pp':formula_max,'candidate_count':len(all_trials),'terminal_candidates':len(rows),'terminal_min_increase_pp':min((t['val_mape_stable']-stable for t in rows),default=None)}
    result = materialize(pack, entries)
    summary.update(initial_rules=len(extract(pack)), initial_conditions=complexity(extract(pack))[0],
                   final_rules=len(entries), final_conditions=complexity(entries)[0])
    result["pc_summary"] = summary
    result["pc_candidate_log"] = all_trials
    result["pc_accepted_log"] = accepted
    return result


PC_METHOD = "sequence_consistent+pc"
PC_VERSION = "sc_pc_v1"


def _validation_arrays(features, labels, targets, pred_r, pred_u):
    x = np.asarray(features, dtype=np.float32)
    y = np.asarray(labels).reshape(-1)
    arrays = [np.asarray(a, dtype=np.float32) for a in (targets, pred_r, pred_u)]
    if x.ndim != 2 or len(x) == 0 or len(y) != len(x):
        raise ValueError("SC-PC 验证特征/标签必须非空且样本数一致")
    if any(a.ndim == 0 or a.shape[0] != len(x) for a in arrays):
        raise ValueError("SC-PC 验证目标/预测的首维必须等于特征样本数")
    arrays = [a.reshape(len(x), -1) for a in arrays]
    if any(a.shape != arrays[0].shape for a in arrays) or arrays[0].shape[1] == 0:
        raise ValueError("SC-PC 验证目标、TA/TAg 预测形状必须一致")
    if not np.isin(y, [0, 1]).all():
        raise ValueError("SC-PC 标签仅支持 0=TAg、1=TA")
    if not all(np.isfinite(a).all() for a in [x, y, *arrays]):
        raise ValueError("SC-PC 验证输入必须全部有限")
    if np.any(arrays[0] + np.float32(1e-8) == 0):
        raise ValueError("SC-PC MAPE 分母为零")
    return x, y.astype(np.int64), *arrays


def pc_validation_fingerprint(features, labels, targets, pred_r, pred_u):
    """Hash standardized validation features, labels and original-unit forecasts."""
    h = hashlib.sha256()
    for a in _validation_arrays(features, labels, targets, pred_r, pred_u):
        a = np.ascontiguousarray(a)
        h.update(str(a.shape).encode())
        h.update(a.dtype.str.encode())
        h.update(a.tobytes())
    return h.hexdigest()


def _refresh_statistics(pack, x, labels):
    """Refresh final first-hit statistics without changing consequents/probabilities."""
    model = pack["model"]
    remaining = np.ones(len(x), dtype=bool)
    rows = []
    for i, rule in enumerate(model.simplified_ruleset_.rules):
        _, matched = rule.predict(x, proba=False)
        hit = remaining & matched
        counts = np.asarray([(labels[hit] == c).sum() for c in model.classes_], dtype=np.int64)
        correct = int(counts[rule.class_index])
        count = int(hit.sum())
        rule.n_samples = counts
        rule.cov = count / len(x)
        rule.conf = correct / count if count else 0.
        rule.supp = correct / len(x)
        rows.append(dict(rule_id=i+1, first_hit_count=count, coverage=rule.cov,
                         confidence=rule.conf, support=rule.supp,
                         is_default_rule=pack["sc_pc_entries"][i]["is_original_default"],
                         is_unconditional=len(rule.A) == 0))
        remaining &= ~matched
    if remaining.any():
        raise RuntimeError("SC-PC 最终规则未覆盖全部验证样本")
    model.sequence_consistent_stats_ = rows
    model.simplified_ruleset_.prune_condition_map()
    model.simplified_ruleset_.n_total_ant = sum(len(r.A) for r in model.simplified_ruleset_.rules)
    model.simplified_ruleset_.n_uniq_ant = len(model.simplified_ruleset_.condition_map)
    predictions = model.predict(x)
    for metric in ["f1", "accuracy"]:
        model.simplified_ruleset_.compute_class_perf_fast(predictions, labels, metric)
    model.sequence_consistent_audit_.update(
        n_rules_final=len(rows), n_nondefault_rules_final=len(rows)-1,
        final_first_hit_coverage_sum=sum(r["coverage"] for r in rows),
        statistics_scope="pc_validation_first_hit",
    )


def simplify_sequence_consistent_gate(sc_pack, features, labels, targets, pred_r, pred_u):
    """Strict complexity-first pruning on validation only, in original load units.

    One row corresponds to one routing decision; all forecast horizons in that
    row use the same TA/TAg decision. The original terminal default is retained.
    """
    from .rulecosi_gating import _standardize_apply, predict_rulecosi_gate
    if sc_pack.get("config", {}).get("method") != "sequence_consistent":
        raise ValueError("SC-PC 必须从原始 sequence_consistent 规则列表开始")
    x, y, actual, r, u = _validation_arrays(features, labels, targets, pred_r, pred_u)
    x = _standardize_apply(x, sc_pack["feature_mean"], sc_pack["feature_scale"])
    if not np.isfinite(x).all():
        raise ValueError("SC-PC 标准化验证特征包含非有限值")
    initial = extract(sc_pack)
    baseline_labels, baseline_ids = FirstMatch(x).predict(initial)
    native = predict_rulecosi_gate(sc_pack, features)
    np.testing.assert_array_equal(baseline_labels == 1, native["use_temperature"])
    np.testing.assert_array_equal(baseline_ids, native["rule_id"])
    result = _simplify(sc_pack, x, actual, r, u)
    result["config"].update(method=PC_METHOD, method_version=PC_VERSION,
                            pc_strategy="complexity", pc_constraint="strict")
    _refresh_statistics(result, x, y)
    rules = result["model"].simplified_ruleset_.rules
    entries = tuple(Entry(i, tuple(rule.A), int(rule.y.item()), i == len(rules)-1)
                    for i, rule in enumerate(rules))
    labels_final, ids = FirstMatch(x).predict(entries)
    native = predict_rulecosi_gate(result, features)
    np.testing.assert_array_equal(labels_final == 1, native["use_temperature"])
    np.testing.assert_array_equal(ids, native["rule_id"])
    return result


def export_pc_diagnostics(pack, outdir):
    """Write exclusively inside the caller's separate SC-PC result directory."""
    import pandas as pd
    out = Path(outdir)
    out.mkdir(parents=True, exist_ok=True)
    for key, filename in [("pc_candidate_log", "pc_candidates.csv"),
                          ("pc_accepted_log", "pc_accepted.csv")]:
        pd.DataFrame(pack[key], columns=None if pack[key] else
                     ["round", "operation", "val_mape", "selected"]).to_csv(out/filename, index=False)
    (out/"pc_summary.json").write_text(json.dumps(pack["pc_summary"], ensure_ascii=False, indent=2))
