"""V5 targeted weak supervision with frozen partitions and XLM-R."""
import argparse
import html
import json
from pathlib import Path
import re
from time import perf_counter
import sys

import numpy as np
import pandas as pd
import torch
from sklearn.feature_extraction.text import TfidfVectorizer

OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(OUT.parents[1]))
from results.v4 import study as v4
from final_v3 import OUT as V3, TOPICS, COLS, CODES, embedding, frozen_fit, save_json, target
from run import ROOT, HERE, CONFIG, Encoder, normalized, read, sha

LANGS=v4.LANGS
FIELDS=v4.FIELDS
RAW=v4.RAW
SEED=365

# Candidate cues have no labeling authority. They broaden the frequency of rare concepts.
CUES={
"en":{
"O":r"anthem|jersey retir|statue|unveil|uniform|city edition|logo|\b2k2[12]\b|fine[ds]?\b|suspend|lawsuit|mask mandate|hall of fame|bench decorum|court design|mascot|commemorat|charity|donat|scholarship",
"R":r"trade|re.sign|renew|waiv|free agen|signed|draft pick|contract|buyout|keep brunson|bring .* to dallas|send .* to|let .* walk|mavs get|acquir",
"H":r"injur|out tonight|questionable|starting five|lineup|rotation|bench|minutes|surgery|shootaround|contract(ed)? covid|\bbroadcast\b|ticket|retir"},
"es":{
"O":r"himno|camiseta|estatua|\b2k2[12]\b|multa|sanción|homenaj|reglamento|logotipo|uniforme|salón de la fama|donaci",
"R":r"traspas|fichaj|firma|contrato|renov|agente libre|intercambi|selecci[oó]n.*draft|se marcha|llega a dallas|se queda|cortan|despid",
"H":r"lesion|lesión|baja|quinteto|rotación|banquillo|minutos|entrenamiento|transmisión|entradas"},
"pt":{
"O":r"hino|camisa|estátua|\b2k2[12]\b|multa|punição|homenag|regulamento|uniforme|logotipo|hall da fama|doaç",
"R":r"troca|contrato|renov|assin|agente livre|draft|dispens|reforço|fica em dallas|vai para|mandou|vem para|negoci",
"H":r"lesão|lesion|desfalque|questionável|quinteto|rotação|banco|minutos|treino|transmissão|ingress"}
}


def setup():
    if (OUT/"split_manifest.json").exists(): raise FileExistsError("Partition already frozen")
    data=ROOT/"data"
    sources=[*data.glob("*.csv"),*(data/"splits").glob("*.csv"),
             V3/"split_ledger.csv",V3/"human_verified_test.csv",V3/"dataset.csv",
             V3.parent/"v3"/"annotation_master.csv",v4.OUT/"split_ledger.csv",v4.OUT/"training_data.csv"]
    ids,text=set(),set()
    for p in sources:
        f=pd.read_csv(p,usecols=lambda x:x in ["Tweet Id","Text"],dtype=str)
        if "Tweet Id" in f: ids.update(f["Tweet Id"].dropna())
        if "Text" in f: text.update(f.Text.dropna().map(normalized))
    f=pd.read_csv(RAW,usecols=FIELDS,dtype=str).dropna()
    f=f[f.language.isin(LANGS)&~f["Tweet Id"].isin(ids)].sample(frac=1,random_state=SEED)
    f["norm"]=f.Text.map(normalized)
    f=f[f.norm.ne("")&~f.norm.isin(text)].drop_duplicates("Tweet Id").drop_duplicates("norm")
    picked=set()
    groups=[]
    plans=[
        ("natural_test",{"random":95}),
        ("challenge_test",{"O":42,"R":42,"H":24}),
        ("validation",{"O":26,"R":26,"H":20,"random":18}),
        ("train",{"O":220,"R":185,"H":205,"random":170}),
    ]
    for role,plan in plans:
        for lang in LANGS:
            for pool,n in plan.items():
                block=f[f.language.eq(lang)&~f["Tweet Id"].isin(picked)]
                if pool!="random": block=block[block.Text.str.contains(CUES[lang][pool],case=False,regex=True)]
                block=block.head(n).assign(role=role,pool=pool)
                picked.update(block["Tweet Id"]);groups.append(block)
    result=pd.concat(groups,ignore_index=True)
    result.insert(0,"Row",np.arange(1,len(result)+1))
    history=pd.Series(sorted(s for s in text if s))
    strings=pd.concat([result.norm,history],ignore_index=True)
    x=TfidfVectorizer(analyzer="char",ngram_range=(3,5),dtype=np.float32).fit_transform(strings)
    removed={}
    # Process early held-outs first for same-role template pruning; no label data exists.
    for start in range(0,len(result),128):
        sim=(x[start:min(start+128,len(result))] @ x.T).tocoo()
        for i,j,v in zip(sim.row,sim.col,sim.data):
            i=int(i)+start;j=int(j)
            if v<.85 or i==j: continue
            if j>=len(result) or result.role.iat[i]!=result.role.iat[j] or j<i:
                if i not in removed or v>removed[i]["similarity"]:
                    removed[i]={"Row":i+1,"other_row":j+1 if j<len(result) else None,
                                "historical":j>=len(result),"similarity":float(v)}
    result["NearDuplicate_Exclude"]=result.index.isin(removed)
    result.drop(columns="norm").to_csv(OUT/"split_ledger.csv",index=False)
    save_json(OUT/"split_manifest.json",{"seed":SEED,"raw_sha256":sha(RAW),
        "prior_hashes":{str(p.relative_to(ROOT)):sha(p) for p in sources},
        "v3_checkpoint":sha(V3/"checkpoint.pt"),"v4_checkpoint":sha(v4.OUT/"checkpoint.pt"),
        "split_sha256":sha(OUT/"split_ledger.csv"),"normalization_and_distance":"character 3–5 TF-IDF cosine >= .85",
        "near_duplicate_rows":list(removed.values()),"candidate_counts":{
            f"{r}/{l}/{p}":int(n) for (r,l,p),n in result.groupby(["role","language","pool"]).size().items()}})
    print(result.groupby(["role","language"]).NearDuplicate_Exclude.agg(["count","sum"]).to_string(),flush=True)


def verified_ledger():
    s=json.loads((OUT/"split_manifest.json").read_text())
    assert sha(OUT/"split_ledger.csv")==s["split_sha256"]
    assert sha(v4.OUT/"checkpoint.pt")==s["v4_checkpoint"] and sha(V3/"checkpoint.pt")==s["v3_checkpoint"]
    assert all(sha(ROOT/f)==h for f,h in s["prior_hashes"].items())
    return read(OUT/"split_ledger.csv")


def expand_holdouts():
    import shutil
    archive=OUT/"initial_split_manifest.json"
    if archive.exists(): raise FileExistsError("Holdout reserve already assigned")
    existing=verified_ledger()
    hist=json.loads((OUT/"split_manifest.json").read_text())
    used_ids=set(existing["Tweet Id"])
    used_norm=set(existing.Text.map(normalized))
    for name in hist["prior_hashes"]:
        old=pd.read_csv(ROOT/name,usecols=lambda col:col in FIELDS,dtype=str)
        if "Tweet Id" in old: used_ids.update(old["Tweet Id"].dropna())
        if "Text" in old: used_norm.update(old.Text.dropna().map(normalized))
    raw=pd.read_csv(RAW,usecols=FIELDS,dtype=str).dropna()
    raw=raw[raw.language.isin(LANGS)&~raw["Tweet Id"].isin(used_ids)].sample(frac=1,random_state=366)
    raw["norm"]=raw.Text.map(normalized)
    raw=raw[raw.norm.ne("")&~raw.norm.isin(used_norm)].drop_duplicates("Tweet Id").drop_duplicates("norm")
    reserved,seen=[],set()
    for role,plan in [("natural_test",{"random":85}),("challenge_test",{"O":30,"R":25,"H":8})]:
        for lang in LANGS:
            for pool,n in plan.items():
                block=raw[raw.language.eq(lang)&~raw["Tweet Id"].isin(seen)]
                if pool!="random": block=block[block.Text.str.contains(CUES[lang][pool],case=False,regex=True)]
                block=block.head(n).assign(role=role,pool=pool)
                seen.update(block["Tweet Id"]);reserved.append(block)
    added=pd.concat(reserved,ignore_index=True)
    added.insert(0,"Row",np.arange(len(added))+len(existing)+1)
    comparison=pd.concat([added.norm,pd.Series(sorted(t for t in used_norm if t))],ignore_index=True)
    x=TfidfVectorizer(analyzer="char",ngram_range=(3,5),dtype=np.float32).fit_transform(comparison)
    sparse=(x[:len(added)] @ x.T).tocoo()
    avoid={}
    for i,j,v in zip(sparse.row,sparse.col,sparse.data):
        if v>=.85 and i!=j and (j>=len(added) or j<i or added.role.iat[i]!=added.role.iat[j]):
            avoid[int(i)]={"Row":int(added.Row.iat[i]),"similarity":float(v),"other_pool":j>=len(added)}
    added["NearDuplicate_Exclude"]=added.index.isin(avoid)
    shutil.copy2(OUT/"split_manifest.json",archive)
    combined=pd.concat([existing,added.drop(columns="norm")],ignore_index=True)
    combined.to_csv(OUT/"split_ledger.csv",index=False)
    hist["split_sha256"]=sha(OUT/"split_ledger.csv")
    hist["natural_and_challenge_reserve"]={"seed":366,
        "reason":"Pre-training precision plan using development coverage estimates; no test text review or label inspection",
        "added":{f"{r}/{l}/{p}":int(n) for (r,l,p),n in added.groupby(["role","language","pool"]).size().items()}}
    hist["near_duplicate_rows"].extend(avoid.values())
    hist["candidate_counts"]={f"{r}/{l}/{p}":int(n) for (r,l,p),n in
                              combined.groupby(["role","language","pool"]).size().items()}
    save_json(OUT/"split_manifest.json",hist)
    print(combined.groupby(["role","language"]).NearDuplicate_Exclude.agg(["count","sum"]).to_string(),flush=True)


def annotated(f,phase):
    from annotation import annotate
    a=f.copy()
    result=[annotate(text,lang) for text,lang in zip(a.Text,a.language)]
    a[["Codes","Rules","Evidence"]]=pd.DataFrame(result,index=a.index)
    overrides=OUT/f"{phase}_adjudications.tsv"
    if overrides.exists():
        m={}
        for line in overrides.read_text().splitlines():
            row,codes,reason=line.split("\t")
            assert int(row) not in m
            m[int(row)]=(codes,reason)
        assert set(m)<=set(a.Row)
        a["Original_Codes"]=a.Codes
        for i in a.index[a.Row.isin(m)]:
            a.loc[i,["Codes","Audit_Reason"]]=m[a.Row.at[i]]
        for k,c in zip(COLS,CODES):
            # Topic bits are regenerated below from the adjudicated code.
            pass
    a["Relevance"]=np.select([a.Codes.eq("U"),a.Codes.eq("X")],["Unresolved","Exclude"],default="Relevant")
    a["Eligible"]=a.Relevance.eq("Relevant")&~a.NearDuplicate_Exclude
    a["Annotation_Source"]=np.where(a.get("Audit_Reason",pd.Series(index=a.index,dtype=object)).notna(),
                          "AI-assisted contextual adjudication","AI-assisted semantic-template weak reference")
    for c,k in zip(CODES,COLS):
        a[k]=a.Codes.str.contains(c).astype("Int64").where(a.Relevance.eq("Relevant"))
    return a


def choose_new(a):
    used=set()
    groups=[]
    priorities={"other_identity":0,"other_community":0,"other_rule":0,
                "other_game_sim":1,"other_discipline":1,"other_commemoration":2}
    o=a[a.V3_Other.eq(1)].copy()
    o["subtype"]=o.Rules.str.split(";").map(lambda s:next((q for q in s if q.startswith("other_")),"contextual"))
    o["priority"]=o.subtype.map(priorities).fillna(0)
    o["event"]=o.Text.str.contains(r"(?:nowitzki|dirk|swish41).{0,120}(?:41|camis|jersey|retir|aposent)|(?:camis|jersey|retir|aposent).{0,100}(?:nowitzki|dirk|swish41)",case=False,regex=True)
    # Limit the dominant retirement event while using the full preallocated training pool.
    o=o.sort_values(["priority","Row"])
    cap=o[o.event].groupby("language",sort=False).head(21)
    o=pd.concat([o[~o.event],cap],ignore_index=True).sort_values(["priority","Row"])
    def balanced(frame,n):
        selected=frame[~frame.Row.isin(used)].copy()
        selected["lang_rank"]=selected.groupby("language",sort=False).cumcount()
        return selected.sort_values(["lang_rank","Row"]).head(n).drop(columns="lang_rank")
    def take(frame,n,group):
        rows=balanced(frame,n).assign(V5_Group=group)
        used.update(rows.Row);groups.append(rows)
    take(o,100,"Other-positive")
    take(a[a.V3_Transactions.eq(1)],60,"Transactions-positive")
    hard=a[a.pool.eq("H") & a.V3_Other.eq(0) & a.V3_Transactions.eq(0)]
    take(hard,100,"Hard_negative")
    balanced_pool=a[a["pool"].eq("random")&a.V3_Transactions.eq(0)&a.V3_Other.eq(0)]
    take(balanced_pool,330-len(used),"Other_topics_balance")
    if len(used)<330:
        take(a,330-len(used),"Additional_clear_examples")
    return pd.concat(groups,ignore_index=True).drop(columns=["priority","event"],errors="ignore")


def support(f):
    return v4.support(f)


def decision_policy(frame,prob):
    grid=np.arange(.15,.801,.05).round(2)
    truth=target(frame).astype(int)
    def rank(t):
        stats,_,_=v4.metrics(frame,prob,np.asarray(t))
        return stats["macro_f1"],stats["micro_f1"],-stats["over_labeled_n"]
    base=max(grid,key=lambda t:rank([t]*6))
    shared=[float(base)]*6
    tailored=shared.copy()
    for i,label in enumerate(TOPICS):
        y=truth[:,i]
        if min(int(y.sum()),len(y)-int(y.sum()))<12:
            continue
        options=[]
        for t in grid:
            if label=="Transactions" and t<.25: continue
            pred=prob[:,i]>=t
            tp=int((pred&(y==1)).sum());fp=int((pred&(y==0)).sum())
            precision=tp/(tp+fp) if tp+fp else 0.0
            # Use F0.75 for Transactions to favor precision without discarding recall.
            beta2=.75**2 if label=="Transactions" else 1.0
            fn=int(y.sum())-tp
            fbeta=(1+beta2)*tp/((1+beta2)*tp+beta2*fn+fp) if tp+fp+fn else 0.0
            options.append((fbeta,precision,-abs(t-base),float(t)))
        tailored[i]=max(options)[3]
    return {"global":shared,"supported_class":tailored}


def fit():
    if (OUT/"model_lock.json").exists(): raise FileExistsError("Model already frozen")
    f=verified_ledger()
    a=annotated(f[f.role.isin(["train","validation"])],"development")
    viable=a[a.Eligible & a.role.eq("train")].copy()
    new=choose_new(viable)
    val=a[a.Eligible & a.role.eq("validation")].reset_index(drop=True)
    assert len(new)>=300, "Insufficient accepted records; grow the unused training pool"
    a["V5_Selection"]=a.Row.map(new.set_index("Row").V5_Group).fillna("")
    a.to_csv(OUT/"development_annotation_audit.csv",index=False)
    new.to_csv(OUT/"new_training_data.csv",index=False)
    val.to_csv(OUT/"validation_data.csv",index=False)
    vl,vs,ol,op,snapshot=v4.load_v4()
    base=read(v4.OUT/"training_data.csv")
    assert len(base)==526
    train=pd.concat([base[FIELDS+COLS],new[FIELDS+COLS]],ignore_index=True)
    assert train["Tweet Id"].is_unique and train.Text.map(normalized).is_unique
    assert not set(train["Tweet Id"])&set(f.loc[f.role.str.endswith("test"),"Tweet Id"])
    assert set(val["Tweet Id"]).isdisjoint(train["Tweet Id"])
    from run import SPLITS, feature_cache
    historical=read(SPLITS/"en_train_iteration2.csv")
    idx=pd.Index(historical["Tweet Id"]).get_indexer(base["Tweet Id"].iloc[:224])
    assert (idx>=0).all()
    enc=Encoder("cpu",snapshot=snapshot)
    # V4 encoded the original added tails in two exact batches; reuse both.
    x=np.vstack([feature_cache({"en_train_iteration2":historical},"cpu",OUT)["en_train_iteration2"][idx],
                 embedding(base.iloc[224:456],snapshot,enc),embedding(base.iloc[456:],snapshot,enc),
                 embedding(new,snapshot,enc)])
    vx=embedding(val,snapshot,enc)
    del enc
    y,vy=target(train),target(val)
    hard=new.V5_Group.eq("Hard_negative")
    hard_retained=new[hard].groupby("language",group_keys=False).head(17).index
    lighter=np.r_[np.ones(len(base),dtype=bool),(~hard|new.index.isin(hard_retained)).to_numpy()]
    full=np.ones(len(train),dtype=bool)
    weights=np.minimum(4,(len(y)-y.sum(0))/y.sum(0))
    conservative=weights.copy()
    conservative[2]=min(2,conservative[2])
    conservative[5]=min(3,conservative[5])
    histories,models={},{}
    specs=[("expanded",full,None),("reduced_hard_negatives",lighter,None),
           ("reduced_rare_weights",full,conservative)]
    for name,mask,override in specs:
        head,trace,weight,time=frozen_fit("mlp",True,x[mask],y[mask],vx,vy,positive_weights=override)
        models[name]=head
        histories[name]={"weights":weight,"curve":trace,"seconds":time,"training":support(train[mask]),
                         "hard_negatives":int(mask[len(base):][hard.to_numpy()].sum())}
    grids,classes=[],[]
    for name,model in {"V4-frozen":vs["model"],**models}.items():
        p=v4.probabilities(model,vx)
        policies={"locked_V4":vs["thresholds"]} if name=="V4-frozen" else decision_policy(val,p)
        for rule,t in policies.items():
            aggregate,detail,_=v4.metrics(val,p,np.asarray(t))
            grids.append({"model":name,"threshold_rule":rule,"thresholds":t,**aggregate})
            classes.extend({"model":name,"threshold_rule":rule,**entry} for entry in detail)
    leaderboard=pd.DataFrame(grids)
    top=(leaderboard[~leaderboard.model.eq("V4-frozen")]
         .sort_values(["macro_f1","micro_f1","over_labeled_n"],ascending=[False,False,True]).iloc[0])
    torch.save({"model":models[top.model],"thresholds":top.thresholds},OUT/"checkpoint.pt")
    leaderboard.rename(columns={"human_mean_labels":"reference_mean_labels"}).to_csv(OUT/"validation_metrics.csv",index=False)
    pd.DataFrame(classes).to_csv(OUT/"validation_per_class.csv",index=False)
    teacher_files=[OUT/"annotation.py",OUT/"study.py"]
    if (OUT/"development_adjudications.tsv").exists(): teacher_files.append(OUT/"development_adjudications.tsv")
    save_json(OUT/"model_lock.json",{
        "candidate":top.model,"rule":top.threshold_rule,"thresholds":top.thresholds,"label_order":TOPICS,
        "checkpoint_sha256":sha(OUT/"checkpoint.pt"),"revision":snapshot.name,
        "split_sha256":sha(OUT/"split_ledger.csv"),"root_v4_checkpoint_sha256":vl["checkpoint_sha256"],
        "validation_sha256":sha(OUT/"validation_data.csv"),"training_sha256":sha(OUT/"new_training_data.csv"),
        "labeler_hashes":{p.name:sha(p) for p in teacher_files},"auto_release":False,
        "selection":"Validation macro-F1, micro-F1, then fewer over-labeled comments; Transactions threshold F0.75"})
    save_json(OUT/"training_log.json",{
        "experiments":histories,"added_train":support(new),"validation":support(val),
        "added_cohorts":new.V5_Group.value_counts().to_dict(),"available_training_candidates":len(viable),
        "other_subtypes":new[new.V3_Other.eq(1)].Rules.str.split(";").explode().loc[
            lambda s:s.str.startswith("other_")].value_counts().to_dict(),
        "annotation_status":"Template weak supervision plus targeted assistant contextual checks; no human verification"})
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt
    fig,axes=plt.subplots(1,2,figsize=(10,4),layout="constrained")
    for name,r in histories.items():
        trace=pd.DataFrame(r["curve"])
        axes[0].plot(trace.epoch,trace.train_objective,label=name)
        axes[1].plot(trace.epoch,trace.val_bce,label=name)
    axes[0].set(title="Weighted training BCE",xlabel="Epoch")
    axes[1].set(title="Unweighted validation BCE",xlabel="Epoch")
    axes[1].legend(fontsize=8)
    fig.savefig(OUT/"training_validation_curves.png",dpi=170)
    plt.close(fig)
    print(leaderboard.round(3).to_string(index=False),flush=True)
