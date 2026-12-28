"""Additional diagnostics on fixed checkpoints. No training and no individual exports."""
import io,time
import pandas as pd
import numpy as np
import torch
from .model import encode
from .train import cohort,restore,take
from .vision import features
from .research import stability
from .prediction import shapley
from .dataset import FIELDS
from .results_audit import C,OUT

def explain():
    checks=[]; attrs=[]
    for dataset,mode,seed in [('pad','quality',43),('isic','image',42),('isic','quality',42),('mel','image',42)]:
        run=f'{dataset}_efficientnet_{mode}_full_{seed}'
        model,prep,_=restore(C/run)
        d=cohort(dataset,'full')
        c,_=encode(d,prep)
        q=torch.tensor(d.image_quality_score.to_numpy(),dtype=torch.float32)[:,None]
        candidates=d[d.split=='test'].sample(frac=1,random_state=42)
        if dataset=='pad':
            candidates=candidates.drop_duplicates('patient_id')
        ids=candidates.head(16).index
        maps=stability(d,model,c,q,ids)
        for method,values in maps.items():
            checks.append(dict(run=run,method=method,**values))
        if mode=='quality':
            x=features(d,'efficientnet')
            values=[]
            for i in ids:
                row=d.loc[i,FIELDS].to_dict()
                xi,ci,qi=x[i:i+1],c[i:i+1],q[i:i+1]
                with torch.no_grad():
                    target=int(model(xi,ci,qi).argmax())
                v=shapley(model,prep,xi,qi,row,target)
                if v:values.append(v)
            frame=pd.DataFrame(values)
            for col in frame:
                attrs.append(dict(run=run,field=col,n=frame[col].count(),mean_abs_probability_change=frame[col].abs().mean()))
        print(run,maps,flush=True)
        pd.DataFrame(checks).to_csv(OUT/'explanation_checks.csv',index=False)
        pd.DataFrame(attrs).to_csv(OUT/'clinical_attribution.csv',index=False)

@torch.no_grad()
def compress():
    model,prep,state=restore(C/'pad_efficientnet_quality_full_43')
    d=cohort('pad','full')
    arr=(features(d,'efficientnet'),encode(d,prep)[0],torch.tensor(d.image_quality_score.to_numpy(),dtype=torch.float32)[:,None])
    ids=d.index[d.split=='validation'].to_numpy()
    args=take(arr,ids)
    target=np.array([state['names'].index(x) for x in d.standardized_diagnosis])[ids]
    qmodel=torch.ao.quantization.quantize_dynamic(model,{torch.nn.Linear},dtype=torch.qint8)
    rows=[]
    for name,m in [('fp32',model),('int8',qmodel)]:
        buf=io.BytesIO()
        torch.save(m.state_dict(),buf)
        outputs=m(*args)
        times=[]
        for k in range(35):
            start=time.perf_counter()
            m(*args)
            if k>=5:times.append((time.perf_counter()-start)*1000/len(ids))
        rows.append(dict(head=name,state_bytes=buf.tell(),batch=len(ids),ms_per_image=np.median(times),
            validation_accuracy=float(np.mean(outputs.argmax(1).numpy()==target))))
    pd.DataFrame(rows).to_csv(OUT/'compression.csv',index=False)
    print(rows,flush=True)

if __name__=='__main__':
    explain()
    compress()
