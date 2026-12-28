"""Inference only for legacy PAD checkpoints and limited tuning checks."""
import numpy as np
import pandas as pd
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'results/final_analysis'

def legacy():
    from .dermafusion import clinical,keras,load_image,tf
    tf.config.threading.set_intra_op_parallelism_threads(3)
    tf.config.threading.set_inter_op_parallelism_threads(1)
    d=pd.concat([pd.read_csv(ROOT/f'models/{s}_split.csv',dtype={'elevation':'str'}).assign(split=s)
                 for s in ['train','validation','test']],ignore_index=True)
    inv=pd.read_csv(ROOT/'datasets/master_dataset.csv')
    assert d.groupby('patient_id').split.nunique().max()==1
    subset=d[d.split=='test'].copy()
    lookup=inv[inv.dataset_source=='PAD_UFES_20'].set_index('image_id')
    ids=subset.img_id.str.rsplit('.',n=1).str[0]
    assert lookup.loc[ids,'diagnostic'].tolist()==subset.diagnostic.tolist()
    paths=[str(ROOT/p) for p in lookup.loc[ids,'image_path']]
    included=lookup.loc[ids,'split'].eq('test').to_numpy()
    names=np.load(ROOT/'models/diagnostic_classes.npy',allow_pickle=True).astype(str)
    y=np.asarray([list(names).index(k) for k in subset.diagnostic])
    for mode in ['mlp','vit']:
        net=keras.models.load_model(ROOT/f'models/best_{mode}_model.keras',compile=False)
        if mode=='mlp':
            c,_=clinical(d)
            p=net(c[d.split=='test'],training=False).numpy()
        else:
            ds=tf.data.Dataset.from_tensor_slices((paths,y)).map(load_image,num_parallel_calls=2).batch(8)
            p=np.concatenate([net(x,training=False).numpy() for x,_ in ds])
        print(mode,len(p),float(np.mean(p.argmax(1)==y)),float(np.mean(p[included].argmax(1)==y[included])),flush=True)
        np.savez(OUT/f'legacy_{mode}.npz',y=y,p=p,names=names,included=included)

def tuned():
    from .vision import transform,read,backbone,torch
    from .train import restore,cohort
    d=cohort('pad','small')
    d=d[d.split!='train'].reset_index(drop=True)
    for arch in ['efficientnet','resnet']:
        folder=ROOT/f'models/checkpoints/pad_{arch}_image_small_42'
        net=backbone(arch)
        head,_,state=restore(folder)
        ck=torch.load(folder/'tune_4/best.pt',map_location='cpu',weights_only=True)
        head.load_state_dict(ck['head'])
        block=net.features[-1] if arch=='efficientnet' else net.layer4[-1]
        block.load_state_dict(ck['block'])
        with torch.no_grad():
            z=[]
            for start in range(0,len(d),8):
                x=torch.stack([transform(read(path),arch) for path in d.image_path.iloc[start:start+8]])
                z.append(head(net(x),None,None).numpy())
        labels=[state['names'].index(k) for k in d.standardized_diagnosis]
        np.savez(OUT/f'tuned_{arch}.npz',y=np.array(labels),logits=np.vstack(z),names=np.array(state['names']),test=d.split.eq('test').to_numpy())
        print(arch,'tuning diagnostic logits',len(labels),flush=True)

if __name__=='__main__':
    import sys
    OUT.mkdir(parents=True,exist_ok=True)
    {'tuned':tuned,'legacy':legacy}[sys.argv[1]]()
