"""Re-score existing classifiers without any optimizer updates. Local files only."""
import hashlib
import json
from functools import lru_cache
import numpy as np
import pandas as pd
import torch
from sklearn import metrics as sk
from .evaluate import calibration, mc, masks, temperature
from .train import cohort,restore,take,ROOT,MASTER,encode
from .vision import features
from .result_inference import OUT

R=ROOT/'results'
C=ROOT/'models/checkpoints'
P=OUT/'scores'
@lru_cache(None)
def data(dataset,budget):
    frame=cohort(dataset,budget)
    if dataset=='external':
        target=cohort('isicbinary',budget)
        frame=pd.concat([frame[frame.split!='test'],target[target.split=='test']],ignore_index=True)
    return frame

@lru_cache(None)
def embeddings(dataset,budget,arch):
    return features(data(dataset,budget),arch)

def score(key,names,y,p,raw=None):
    assert len(p)==len(y) and p.shape[1]==len(names) and np.isfinite(p).all()
    np.testing.assert_allclose(p.sum(1),1,atol=2e-5)
    pred=p.argmax(1)
    mat=sk.confusion_matrix(y,pred,labels=np.arange(len(names)))
    precision,recall,f1,_=sk.precision_recall_fscore_support(y,pred,average='macro',zero_division=0)
    specs=[];aucs=[];aps=[]
    for k in range(len(names)):
        b=y==k
        if b.any() and not b.all():
            specs.append((pred[~b]!=k).mean())
            aucs.append(sk.roc_auc_score(b,p[:,k]))
            aps.append(sk.average_precision_score(b,p[:,k]))
    out=dict(evaluation=key,n=len(y),correct=int(sum(y==pred)),classes=len(names),accuracy=float((pred==y).mean()),
      macro_precision=precision,macro_recall=recall,macro_f1=f1,balanced_accuracy=sk.balanced_accuracy_score(y,pred),
      sensitivity_macro=recall,specificity_macro=np.mean(specs),auroc_macro=np.mean(aucs),auprc_macro=np.mean(aps))
    if list(names)==['benign','malignant']:
        out.update(malignant_sensitivity=mat[1,1]/mat[1].sum(),benign_specificity=mat[0,0]/mat[0].sum(),
            malignant_ap=sk.average_precision_score(y,p[:,1]))
    out.update(calibration(y,p)[0])
    if raw is not None:
        out.update({'raw_'+k:v for k,v in calibration(y,raw)[0].items()})
    np.savez_compressed(P/(key+'.npz'),names=np.array(names,dtype=str),y=y,p=p,cm=mat)
    return out

def extra(model,args,t,y,names,key,limit):
    with torch.no_grad():
        z=model(*args)
        raw=z.softmax(1).numpy()
        p=(z/t).softmax(1).numpy()
        row=score(key,names,y,p,raw)
        torch.manual_seed(42)
        mean,var,entropy=mc(model,args,t)
        sel=entropy<=limit
        row.update(temperature=t,mean_entropy=entropy.mean(),mean_variance=var.mean(),
            coverage=sel.mean(),selective_accuracy=(mean.argmax(1)[sel]==y[sel]).mean() if sel.any() else None)
    return row

@torch.no_grad()
def replay():
    P.mkdir(exist_ok=True,parents=True)
    version=hashlib.sha256(MASTER.read_bytes()).hexdigest()
    rows=[]
    for folder in sorted(C.iterdir()):
        if not (folder/'run.json').exists():continue
        key=folder.name
        info=json.loads((folder/'run.json').read_text())
        cfg=info['config']; ds=cfg['dataset']; b=cfg['budget']; arch=cfg['arch']
        assert info['status']=='trained' and info['version']==version
        hist=pd.read_csv(folder/'history.csv')
        assert len(hist)==info['epochs'] and np.isclose(hist.val_macro_f1.max(),info['validation_macro_f1'])
        model,prep,state=restore(folder)
        names=state['names']
        d=data(ds,b)
        assert list(sorted(d.standardized_diagnosis.unique()))==names
        x=embeddings(ds,b,arch) if cfg['fusion']!='clinical' else torch.zeros(len(d),1)
        c,_=encode(d,prep)
        q=torch.tensor(d.image_quality_score.to_numpy(),dtype=torch.float32)[:,None]
        ids=np.where(d.split=='test')[0];va=np.where(d.split=='validation')[0]
        labels=np.array([names.index(k) for k in d.standardized_diagnosis])
        yt=labels[ids]
        args=take((x,c,q),ids)
        dir_=R/'metrics'/key
        saved=json.loads((dir_/'metrics.json').read_text())
        z=model(*args)
        t=saved['temperature']
        raw=z.softmax(1).numpy()
        p=(z/t).softmax(1).numpy()
        row=score(key,names,yt,p,raw)
        for k in row.keys() & saved.keys():
            if not np.isclose(row[k],saved[k],atol=1e-5):
                raise AssertionError((key,k,row[k],saved[k]))
        cm=pd.read_csv(dir_/'confusion.csv',index_col=0)
        assert cm.index.tolist()==names and np.array_equal(cm.values,sk.confusion_matrix(yt,p.argmax(1)))
        u=np.load(dir_/'uncertainty.npz')
        assert np.array_equal(u['correct'],yt==p.argmax(1)) and np.isfinite(u['entropy']).all()
        assert (dir_/'evaluation.png').is_file()
        row.update(saved)
        row.update(dataset=ds,architecture='MLP' if cfg['fusion']=='clinical' else arch,mode=cfg['fusion'],seed=cfg['seed'],budget=b,
            category='smoke' if b=='smoke' else 'benchmark',train_n=info['train'],validation_n=info['validation'],
            epochs=len(hist),best_epoch=state['epoch'],training_seconds=info['elapsed_seconds'],validation_macro_f1=info['validation_macro_f1'],
            checkpoint=(folder/'best.pt').relative_to(ROOT).as_posix(),evidence=(dir_/'metrics.json').relative_to(ROOT).as_posix(),
            mean_entropy=u['entropy'].mean(),mean_variance=u['variance'].mean(),status='verified replay')
        row.pop('ood_limits',None)
        rows.append(row)
        print('verified',key,flush=True)
        def additional(rec,dsname,category,ck=None):
            rec.update(dataset=dsname,architecture=arch,mode=cfg['fusion'],seed=cfg['seed'],budget=b,category=category,run=key,
                checkpoint=ck or row['checkpoint'],evidence='results/final_analysis/scores/'+rec['evaluation']+'.npz',
                status='new evaluation',train_n=info['train'],validation_n=info['validation'])
            rows.append(rec)
        if ds=='pad' and b=='small' and cfg['fusion']=='image':
            test=data(ds,'full').query("split=='test'").reset_index(drop=True)
            assert not set(test.patient_id)&set(d[d.split!='test'].patient_id)
            at=(features(test,arch),None,None)
            y=np.array([names.index(k) for k in test.standardized_diagnosis])
            additional(extra(model,at,t,y,names,key+'_all_test',saved['unc_limit']),ds,'expanded_test')
        if ds=='external' and b=='full':
            for kind,target in [('source','padbinary'),('shift','isicbinary')]:
                target_d=data(target,b)
                target_x=embeddings(target,b,arch)
                emb=target_x[target_d.index[target_d.split=='test'].tolist()]
                test=target_d[target_d.split=='test']
                if kind=='shift':
                    # One fixed translation based only on training means. No target labels enter the transform.
                    assert set(target_d[target_d.split=='train'].phash).isdisjoint(set(test.phash))
                    emb=emb-target_x[target_d.index[target_d.split=='train'].tolist()].mean(0)+x[d.index[d.split=='train'].tolist()].mean(0)
                y=np.array([names.index(k) for k in test.standardized_diagnosis])
                additional(extra(model,(emb,None,None),t,y,names,key+'_'+kind,saved['unc_limit']),target,'transfer_'+kind)
    result=pd.DataFrame(rows)
    result.to_csv(OUT/'replay.csv',index=False)
    return result

def augment():
    d=pd.read_csv(OUT/'replay.csv')
    more=[]
    for mode in ['mlp','vit']:
        file=OUT/f'legacy_{mode}.npz'
        obj=np.load(file)
        for scope,ix in [('original',np.ones(len(obj['y']),dtype=bool)),('matched',obj['included'])]:
            r=score(f'legacy_{mode}_{scope}',obj['names'],obj['y'][ix],obj['p'][ix])
            r.update(category='legacy_'+scope,run='legacy_'+mode,dataset='pad',architecture='MLP' if mode=='mlp' else 'original ViT',
                mode='clinical' if mode=='mlp' else 'image',budget='legacy',status='checkpoint replay',
                evidence=file.relative_to(ROOT).as_posix(),checkpoint=f'models/best_{mode}_model.keras')
            more.append(r)
    for arch in ['efficientnet','resnet']:
        file=OUT/f'tuned_{arch}.npz'
        obj=np.load(file)
        y=obj['y'];z=torch.tensor(obj['logits']);test=obj['test']
        t=temperature(z[~test],torch.tensor(y[~test]))
        r=score('tune4_'+arch,obj['names'],y[test],(z[test]/t).softmax(1).numpy(),z[test].softmax(1).numpy())
        r.update(category='tuning_check',run='tune4_'+arch,dataset='pad',architecture=arch,mode='image',budget='4-image update',
            status='new evaluation',temperature=t,evidence=file.relative_to(ROOT).as_posix(),checkpoint=f'models/checkpoints/pad_{arch}_image_small_42/tune_4/best.pt')
        more.append(r)
    allrows=pd.concat([d,pd.DataFrame(more)],ignore_index=True)
    assert allrows.evaluation.is_unique
    allrows.to_csv(R/'MASTER_RESULTS.csv',index=False)
    return allrows

if __name__=='__main__':
    replay()
    augment()
