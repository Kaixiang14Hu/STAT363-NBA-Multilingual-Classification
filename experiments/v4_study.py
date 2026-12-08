"""V4 targeted optimization using unchanged V3 semantics and frozen XLM-R."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import f1_score, precision_score, recall_score
import torch
from torch import nn

OUT = Path(__file__).resolve().parent
sys.path.insert(0,str(OUT.parents[1]))
from final_v3 import (OUT as V3, TOPICS, COLS, CODES, embedding, evaluate, from_features,
                      frozen_fit, load_frozen, save_json, target)
from run import CONFIG, ROOT, Encoder, normalized, read, sha

SEED=364
RAW=ROOT.parent/"体育评论数据分析/Mavericks.csv"
LANGS=("en","es","pt")
FIELDS=["Tweet Id","Text","language"]
QUERY={
 "en": {"O":r"bench decorum|\bfined\b|league rule|jersey retir|national anthem|logo design|NBA 2K|2K22|court design",
        "R":r"\btrade[ds]?\b|re-sign|free agen|signed a|draft pick|contract extension|waiv",
        "hard":r"rotation|lineup|\bbench(?:ing|ed)?\b|arena|broadcast|tickets?"},
 "es": {"O":r"\bmulta\b|sanción|reglamento|himno|retir[oa].*camiseta|camiseta.*retir|NBA2K|2K22|logotipo",
        "R":r"traspas[oa]|fichaj|contrato|renovación|agente libre|\bdraft\b|\bfirma\b",
        "hard":r"quinteto|rotación|banquillo|táctica|estadio|transmisión|entradas"},
 "pt": {"O":r"\bmulta[ds]?\b|punição|regulamento|hino|aposent.*camisa|camisa.*aposent|NBA ?2K|2K22|logotipo",
        "R":r"\btroca[ds]?\b|contrato|renova|agente livre|\bdraft\b|\bassinou\b",
        "hard":r"quinteto|rotação|banco de reservas|tática|arena|transmissão|ingresso"},
}


def prepare():
    lock=OUT/"split_manifest.json"
    if lock.exists():
        raise FileExistsError("Split already frozen")
    history=ROOT/"data"
    sources=[*history.glob("*.csv"),*(history/"splits").glob("*.csv"),
             V3/"split_ledger.csv",V3/"dataset.csv",V3/"human_verified_test.csv",
             V3.parent/"v3"/"annotation_master.csv"]
    ids,texts=set(),set()
    for p in sources:
        f=pd.read_csv(p,usecols=lambda col:col in ["Tweet Id","Text"],dtype=str)
        if "Tweet Id" in f: ids.update(f["Tweet Id"].dropna())
        if "Text" in f: texts.update(f.Text.dropna().map(normalized))
    raw=pd.read_csv(RAW,usecols=FIELDS,dtype=str).dropna()
    raw=raw[raw.language.isin(LANGS)&~raw["Tweet Id"].isin(ids)].sample(frac=1,random_state=SEED)
    raw["norm"]=raw.Text.map(normalized)
    raw=raw[raw.norm.ne("")&~raw.norm.isin(texts)].drop_duplicates("Tweet Id").drop_duplicates("norm")
    # Same fixed near-duplicate gate for all roles; sampling uses no reference labels.
    history_norm=pd.Series(sorted(text for text in texts if text))
    diagnostic=[]
    assigned=[]
    used=set()
    for role, plan in [
        ("natural_test",[("random",8)]),
        ("challenge_test",[("O",4),("R",4),("hard",2)]),
        ("validation",[("O",5),("R",5),("hard",2),("random",2)]),
        ("train",[("O",10),("R",8),("hard",7),("random",3)])]:
        for lang in LANGS:
            for pool,n in plan:
                group=raw[raw.language.eq(lang)&~raw["Tweet Id"].isin(used)]
                if pool!="random":
                    group=group[group.Text.str.contains(QUERY[lang][pool],regex=True,case=False)]
                block=group.head(n).assign(role=role, pool=pool)
                used.update(block["Tweet Id"])
                assigned.append(block)
    f=pd.concat(assigned,ignore_index=True)
    f.insert(0,"Row",np.arange(1,len(f)+1))
    corpus=pd.concat([f.norm,history_norm],ignore_index=True)
    vec=TfidfVectorizer(analyzer="char",ngram_range=(3,5)).fit_transform(corpus)
    sims=(vec[:len(f)]@vec.T).tocoo()
    excluded=set()
    for i,j,sim in zip(sims.row,sims.col,sims.data):
        if sim<.85 or i==j: continue
        if j>=len(f) or f.role.iloc[i]!=f.role.iloc[j]:
            excluded.add(i)
            diagnostic.append({"row":int(i+1),"match_row":int(j+1) if j<len(f) else None,
                               "historical_normalized_text":corpus.iloc[j] if j>=len(f) else None,
                               "cosine":float(sim)})
        elif i>j and i not in excluded:
            excluded.add(i)
            diagnostic.append({"row":int(i+1),"match_row":int(j+1),"cosine":float(sim)})
    f["near_duplicate_excluded"]=f.index.isin(excluded)
    f.drop(columns="norm").to_csv(OUT/"split_ledger.csv",index=False)
    save_json(lock,{"seed":SEED,"split_sha256":sha(OUT/"split_ledger.csv"),"raw_sha256":sha(RAW),
                    "prior_human_test_sha256":sha(V3/"human_verified_test.csv"),
                    "prior_source_hashes":{str(p.relative_to(ROOT)):sha(p) for p in sources},
                    "candidate_queries":QUERY,"near_duplicate_matches":diagnostic,
                    "assigned":{f"{r}/{l}/{p}":int(n) for (r,l,p),n in
                                f.groupby(["role","language","pool"]).size().items()}})
    print(f.groupby(["role","language"]).size())


def parse_notes(path):
    items={}
    for line in path.read_text().splitlines():
        no,code,note=line.split(maxsplit=2)
        assert int(no) not in items
        items[int(no)]=(code,note)
    return items


def verify_split():
    manifest=json.loads((OUT/"split_manifest.json").read_text())
    assert sha(OUT/"split_ledger.csv")==manifest["split_sha256"]
    assert sha(V3/"human_verified_test.csv")==manifest["prior_human_test_sha256"]
    return read(OUT/"split_ledger.csv")


def reviewed(ledger, phase):
    a=parse_notes(OUT/f"{phase}_round1.tsv")
    b={}
    for line in (OUT/f"{phase}_round2.txt").read_text().splitlines():
        n,*codes=line.split()
        for row,code in enumerate(codes,int(n)):
            assert row not in b
            b[row]=code
    c=parse_notes(OUT/f"{phase}_adjudication.tsv")
    assert set(a)==set(b)==set(ledger.Row)
    differences={i for i in a if set(a[i][0])!=set(b[i])}
    assert differences==set(c), (differences-set(c),set(c)-differences)
    f=ledger.copy()
    f["Round1"]=f.Row.map(lambda r:a[r][0])
    f["Round1_Reason"]=f.Row.map(lambda r:a[r][1])
    f["Round2"]=f.Row.map(b)
    f["Disagreement"]=f.Row.isin(differences)
    f["Final_Codes"]=f.Row.map(lambda r:c.get(r,a[r])[0])
    f["Adoption_Reason"]=f.Row.map(lambda r:c[r][1] if r in c else
                                     "Repeated reading agreed: "+a[r][1])
    assert f.Final_Codes.map(lambda s: s in ("X","U") or set(s)<=set(CODES)).all()
    f["Annotation_Source"]="AI-assisted repeated semantic reading (same assistant)"
    f["Relevance"]=np.select([f.Final_Codes.eq("U"),f.Final_Codes.eq("X")],
                             ["Unresolved","Exclude"],default="Relevant")
    for col,k in zip(COLS,CODES):
        f[col]=f.Final_Codes.str.contains(k).astype("Int64").where(f.Relevance.eq("Relevant"))
    f["Eligible"]=f.Relevance.eq("Relevant") & ~f.near_duplicate_excluded
    f.to_csv(OUT/f"{phase}_annotation_audit.csv",index=False)
    return f


def support(f):
    return {lang:{"rows":len(v),"positives":v[COLS].sum().astype(int).to_dict()}
            for lang,v in f.groupby("language")}


def multitask_head():
    class Head(nn.Module):
        def __init__(self):
            super().__init__()
            self.common=nn.Sequential(nn.Linear(768,96),nn.GELU(),nn.Dropout(.25))
            self.base=nn.Linear(96,4)
            self.transaction=nn.Sequential(nn.Linear(96,24),nn.GELU(),nn.Linear(24,1))
            self.other=nn.Sequential(nn.Linear(96,24),nn.GELU(),nn.Linear(24,1))
        def forward(self,x):
            h=self.common(x)
            z=self.base(h)
            return torch.cat([z[:,:2],self.transaction(h),z[:,2:],self.other(h)],dim=1)
    return Head()


def fit_multitask(x,y,vx,vy):
    start=perf_counter()
    torch.manual_seed(363)
    mean,scale=x.mean(0),np.maximum(x.std(0),1e-5)
    x,vx,y,vy=map(torch.from_numpy,((x-mean)/scale,(vx-mean)/scale,y,vy))
    weights=torch.clamp((len(y)-y.sum(0))/y.sum(0),max=4)
    model=multitask_head()
    opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.01)
    crit=nn.BCEWithLogitsLoss(pos_weight=weights)
    val_criterion=nn.BCEWithLogitsLoss()
    best,stale,history=float("inf"),0,[]
    for i in range(1,41):
        model.train()
        loss_total=0
        for idx in torch.randperm(len(x)).split(32):
            opt.zero_grad(set_to_none=True)
            loss=crit(model(x[idx]),y[idx])
            loss.backward()
            opt.step()
            loss_total+=float(loss.detach())*len(idx)
        with torch.no_grad():
            metric=float(val_criterion(model.eval()(vx),vy))
        history.append(dict(epoch=i,train_objective=loss_total/len(x),val_bce=metric))
        if metric<best-1e-4:
            saved={k:v.clone() for k,v in model.state_dict().items()}
            best,stale=metric,0
        else:
            stale+=1
            if stale>=6: break
    return dict(kind="multitask",head=saved,mean=torch.from_numpy(mean),scale=torch.from_numpy(scale)),history,weights.tolist(),perf_counter()-start


def probabilities(model,x):
    if model["kind"]!="multitask":
        return from_features(model,x)
    head=multitask_head()
    head.load_state_dict(model["head"])
    with torch.inference_mode():
        return head.eval()((torch.from_numpy(x)-model["mean"])/model["scale"]).sigmoid().numpy()


def metrics(frame,prob,t):
    truth=target(frame).astype(int)
    summary,detail,errors=evaluate(frame.reset_index(drop=True),truth,prob,t,TOPICS)
    pred=prob>=t
    summary.update(micro_precision=precision_score(truth,pred,average="micro",zero_division=0),
                   micro_recall=recall_score(truth,pred,average="micro",zero_division=0),
                   reference_mean_labels=float(truth.sum(1).mean()),
                   predicted_mean_labels=float(pred.sum(1).mean()),
                   over_labeled_n=int((pred.sum(1)>truth.sum(1)).sum()))
    return summary,detail,errors


def policy(frame,p):
    # Predictions are from validation only: fix a small global grid first.
    grid=np.arange(.15,.751,.05).round(2)
    global_t=max(grid,key=lambda t:(f1_score(target(frame),p>=t,average="macro",zero_division=0),
                                   -abs(t-.45)))
    vector=np.full(6,global_t)
    y=target(frame).astype(int)
    for j in range(6):
        if min(int(y[:,j].sum()),len(y)-int(y[:,j].sum()))>=10:
            vector[j]=max(grid,key=lambda t:(f1_score(y[:,j],p[:,j]>=t,zero_division=0),-abs(t-global_t)))
    return {"global":[float(global_t)]*6,"supported_class":vector.tolist()}


def fit():
    if (OUT/"model_lock.json").exists(): raise FileExistsError("Candidate already locked")
    ledger=verify_split()
    report=reviewed(ledger[ledger.role.isin(["train","validation"])],"development")
    new=report[report.role.eq("train")&report.Eligible].copy()
    val=report[report.role.eq("validation")&report.Eligible].copy()
    hard=new.pool.eq("hard") & new.V3_Transactions.eq(0) & new.V3_Other.eq(0)
    new["hard_negative"]=hard
    old=read(V3/"dataset.csv")
    base=old[old.Use.eq("train")].reset_index(drop=True)
    assert len(base)==456
    train=pd.concat([base[FIELDS+COLS],new[FIELDS+COLS]],ignore_index=True)
    assert train["Tweet Id"].is_unique and train.Text.map(normalized).is_unique
    assert not set(train["Tweet Id"]) & set(ledger.loc[ledger.role.str.endswith("test"),"Tweet Id"])
    # Use the exact original training-cache layout.
    lock,package,snapshot=load_frozen()
    from run import SPLITS, feature_cache
    original=read(SPLITS/"en_train_iteration2.csv")
    idx=pd.Index(original["Tweet Id"]).get_indexer(base["Tweet Id"].iloc[:224])
    assert (idx>=0).all()
    enc=Encoder("cpu",snapshot=snapshot)
    x0=feature_cache({"en_train_iteration2":original},"cpu",OUT)["en_train_iteration2"][idx]
    x=np.vstack([x0,embedding(base.iloc[224:],snapshot,enc),embedding(new,snapshot,enc)])
    vx=embedding(val,snapshot,enc)
    del enc
    y,vy=target(train),target(val)
    without_hard=np.r_[np.ones(len(base),dtype=bool),~hard.to_numpy()]
    models={"A-V3-joint":package["models"][lock["production"]]}
    details={}
    thresholds={"A-V3-joint":{"locked_V3":package["thresholds"][lock["production"]]}}
    for name,weighted,mask in [
            ("B-unweighted",False,without_hard),("C-capped-weighted",True,without_hard),
            ("D-hard-negatives",True,np.ones(len(train),dtype=bool)),
            ("E-separate-heads",True,np.ones(len(train),dtype=bool))]:
        model,trace,weights,t=(fit_multitask(x[mask],y[mask],vx,vy) if name.startswith("E-")
                               else frozen_fit("mlp",weighted,x[mask],y[mask],vx,vy))
        models[name]=model
        details[name]={"training":support(train.loc[mask]),"curve":trace,"weights":weights,"seconds":t}
        thresholds[name]=policy(val,probabilities(model,vx))
    grid,labels=[],[]
    for name,choices in thresholds.items():
        p=probabilities(models[name],vx)
        for rule,t in choices.items():
            agg,per,_=metrics(val,p,np.array(t))
            grid.append({"model":name,"rule":rule,"thresholds":t,**agg})
            labels.extend({"model":name,"rule":rule,**entry} for entry in per)
    f=pd.DataFrame(grid)
    top=f[f.model.ne("A-V3-joint")].sort_values(["macro_f1","micro_f1","hamming_loss"],
                                              ascending=[False,False,True]).iloc[0]
    winner=top.model
    torch.save({"model":models[winner],"thresholds":top.thresholds},OUT/"checkpoint.pt")
    f.to_csv(OUT/"validation_metrics.csv",index=False)
    pd.DataFrame(labels).to_csv(OUT/"validation_per_class.csv",index=False)
    train.assign(role="train").to_csv(OUT/"training_data.csv",index=False)
    val.to_csv(OUT/"validation_data.csv",index=False)
    save_json(OUT/"training_log.json",{
        "comparison":details,"baseline":"Frozen historic V3 joint model with locked historic thresholds",
        "new_training":support(new),"hard_negative_rows":new.loc[hard,"Row"].tolist(),"validation":support(val),
        "heldout_split_sha256":sha(OUT/"split_ledger.csv"),
        "development_annotation_sha256":sha(OUT/"development_annotation_audit.csv"),
        "counts":{"development":len(report),"disagreement":int(report.Disagreement.sum()),
                  "near_duplicates":int(report.near_duplicate_excluded.sum()),"new_train_used":len(new),
                  "new_val_used":len(val)},
        "policy":"Global grid; independent component threshold considered with 10 positives and 10 negatives. Selection uses validation Macro-F1, then Micro-F1 and Hamming loss.",
        "validation_is_enriched":True})
    save_json(OUT/"model_lock.json",{"candidate":winner,"rule":top.rule,"thresholds":top.thresholds,
        "checkpoint_sha256":sha(OUT/"checkpoint.pt"),"split_sha256":sha(OUT/"split_ledger.csv"),
        "v3_checkpoint_sha256":lock["checkpoint_sha256"],"revision":snapshot.name,
        "labels":TOPICS,"max_length":CONFIG["max_length"],"auto_release":False})
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(10,4),layout="constrained")
    for name,entry in details.items():
        curve=pd.DataFrame(entry["curve"])
        axes[0].plot(curve.epoch,curve.train_objective,label=name)
        axes[1].plot(curve.epoch,curve.val_bce,label=name)
    axes[0].set(title="Training BCE objective",xlabel="Epoch")
    axes[1].set(title="Unweighted validation BCE",xlabel="Epoch")
    axes[1].legend(fontsize=8)
    fig.savefig(OUT/"training_validation_curves.png",dpi=170)
    plt.close(fig)
    print(f.round(3).to_string(index=False))
    print("Selected",winner,top.rule)


def load_v4():
    lock=json.loads((OUT/"model_lock.json").read_text())
    assert sha(OUT/"checkpoint.pt")==lock["checkpoint_sha256"]
    assert lock["labels"]==list(TOPICS)
    old,package,snapshot=load_frozen()
    assert old["checkpoint_sha256"]==lock["v3_checkpoint_sha256"] and snapshot.name==lock["revision"]
    saved=torch.load(OUT/"checkpoint.pt",map_location="cpu",weights_only=True)
    assert saved["thresholds"]==lock["thresholds"]
    return lock,saved,old,package,snapshot


def score():
    lock,saved,old,package,snapshot=load_v4()
    frozen=verify_split()
    assert sha(OUT/"split_ledger.csv")==lock["split_sha256"]
    refs=reviewed(frozen[frozen.role.str.endswith("test")],"test")
    usable=refs[refs.Eligible].copy().reset_index(drop=True)
    x=embedding(usable,snapshot)
    score_rows,per_rows,error_rows=[],[],[]
    for name,bundle,t in [
        ("V3",package["models"][old["production"]],package["thresholds"][old["production"]]),
        ("V4",saved["model"],saved["thresholds"])]:
        prob=probabilities(bundle,x)
        for role in ("natural_test","challenge_test"):
            for lang in (*LANGS,"pooled"):
                mask=usable.role.eq(role) & (usable.language.eq(lang) if lang!="pooled" else True)
                raw=refs.role.eq(role)&(refs.language.eq(lang) if lang!="pooled" else True)
                if not mask.any():
                    score_rows.append({"model":name,"split":role,"language":lang,"raw_n":int(raw.sum()),"n":0})
                    continue
                f=usable[mask]
                p=prob[mask]
                result,labels,errors=metrics(f,p,np.asarray(t))
                ident={"model":name,"split":role,"language":lang}
                score_rows.append({**ident,"raw_n":int(raw.sum()),**result})
                per_rows.extend({**ident,**row,"recall_estimable":bool(row["support"])} for row in labels)
                if lang!="pooled":
                    indexed=f.set_index("Tweet Id")
                    idx=pd.Series(np.arange(len(f)),index=f["Tweet Id"])
                    for error in errors:
                        row=error["id"]
                        error_rows.append({**ident,"Row":int(indexed.loc[row,"Row"]),**error,
                                           **{f"score_{label}":float(p[idx.loc[row],j])
                                              for j,label in enumerate(TOPICS)}})
    pd.DataFrame(score_rows).to_csv(OUT/"test_metrics.csv",index=False)
    pd.DataFrame(per_rows).to_csv(OUT/"test_per_class_confusion.csv",index=False)
    pd.DataFrame(error_rows).to_csv(OUT/"test_errors.csv",index=False)
    save_json(OUT/"test_audit.json",{"reference":"AI-reference evaluation; no human confirmation",
        "test_reference_sha256":sha(OUT/"test_annotation_audit.csv"),"model_lock_sha256":sha(OUT/"model_lock.json"),
        "natural":support(usable[usable.role.eq("natural_test")]),
        "challenge":support(usable[usable.role.eq("challenge_test")]),
        "relevance_counts":{f"{r}/{l}/{s}":int(n) for (r,l,s),n in
                            refs.groupby(["role","language","Relevance"]).size().items()},
        "noneligible_near_duplicate":int(refs.near_duplicate_excluded.sum()),
        "test_annotation_disagreement":int(refs.Disagreement.sum())})
    print(pd.DataFrame(score_rows).round(3).to_string(index=False))


def predict(args):
    if args.text is not None:
        frame=pd.DataFrame({"Text":args.text})
    else:
        frame=read(args.input)
    if "Text" not in frame or frame.empty or frame.Text.fillna("").str.strip().eq("").any():
        raise ValueError("Provide nonempty text in every row")
    status=frame.get("Relevance",pd.Series(args.relevance,index=frame.index))
    status=status.fillna("unknown").astype(str).str.strip().str.casefold().replace({"":"unknown"})
    if not status.isin(["relevant","exclude","unclear","unknown"]).all():
        raise ValueError("Relevance must be Relevant, Exclude, Unclear or Unknown")
    valid=status.eq("relevant")
    frame["Relevance_Status"]=status.str.capitalize()
    frame["Needs_Review"]=status.ne("exclude")
    frame["Predicted_Labels"]=""
    frame["Review_Reason"]=np.where(status.eq("exclude"),"Excluded by supplied relevance",
                                    "Verify relevance before topic scoring")
    for label in TOPICS:
        frame[f"Probability_{label}"]=float("nan")
        frame[f"Predicted_{label}"]=pd.Series(pd.NA,index=frame.index,dtype="Int64")
    if valid.any():
        lock,saved,_,_,snapshot=load_v4()
        enc=Encoder("cpu",snapshot=snapshot)
        p=probabilities(saved["model"],enc(frame[valid]))
        y=p>=np.asarray(lock["thresholds"])
        frame.loc[valid,"Predicted_Labels"]=["|".join(np.array(TOPICS)[row]) for row in y]
        frame.loc[valid,"Review_Reason"]=np.where(y.any(1),"Verify candidate themes",
                                                   "No theme reached its decision threshold")
        for i,label in enumerate(TOPICS):
            frame.loc[valid,f"Probability_{label}"]=p[:,i]
            frame.loc[valid,f"Predicted_{label}"]=y[:,i].astype(int)
    if args.output:
        with args.output.open("x",encoding="utf-8",newline="") as f: frame.to_csv(f,index=False)
    else:
        frame.to_csv(sys.stdout,index=False)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=["prepare","fit","score","predict"])
    sources=parser.add_mutually_exclusive_group()
    sources.add_argument("--text",action="append")
    sources.add_argument("--input",type=Path)
    parser.add_argument("--relevance",choices=["relevant","exclude","unclear","unknown"],default="unknown")
    parser.add_argument("--output",type=Path)
    args=parser.parse_args()
    if args.action=="predict":
        if not (args.text or args.input): parser.error("predict requires --text or --input")
        predict(args)
    else:
        {"prepare":prepare,"fit":fit,"score":score}[args.action]()
