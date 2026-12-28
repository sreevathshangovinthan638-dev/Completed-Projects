"""Aggregate comparable runs and export a test panel for every evaluated cohort."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn import metrics
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from .reliability import paired_accuracy
ROOT=Path(__file__).resolve().parents[1]
R=ROOT/'results'
OUT=R/'final_analysis'
P=OUT/'scores'
CH=OUT/'charts'
PRIMARY='pad_efficientnet_quality_full_43'
LABELS={'image':'Image only','clinical':'Clinical MLP','concat':'Concatenation','attention':'Attention','gate':'Gated','missing':'Gate + dropout','quality':'Quality gate'}
BLUE='#1d475e'
TEAL='#00877b'
ORANGE='#c95a2f'
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.spines.top':False,'axes.spines.right':False,
 'axes.edgecolor':'#bbcbd2','axes.labelcolor':BLUE,'axes.titlecolor':BLUE,'text.color':BLUE,'axes.titleweight':'bold'})

def export(df):
    keys=['category','dataset','classes','budget','architecture','mode','n']
    numeric=['accuracy','macro_f1','balanced_accuracy','macro_precision','macro_recall','specificity_macro','auroc_macro','auprc_macro','raw_ece','ece','brier','nll','coverage','selective_accuracy','validation_macro_f1','training_seconds','no_clinical','no_age']
    g=df.groupby(keys,dropna=False)
    model=g[numeric].mean().join(g.size().rename('runs')).join(g[['accuracy','macro_f1']].std().add_suffix('_sd')).reset_index()
    model.to_csv(R/'MODEL_COMPARISON.csv',index=False)
    full=df[(df.category=='benchmark')&(df.budget=='full')]
    selected=[]
    for ds,grp in full.groupby('dataset'):
        rank=grp.groupby(['architecture','mode']).validation_macro_f1.mean()
        arch,mode=rank.idxmax()
        choice=grp[(grp.architecture==arch)&(grp['mode']==mode)].sort_values('validation_macro_f1',ascending=False).iloc[0]
        top=grp.loc[grp.macro_f1.idxmax()]
        selected.append(dict(task=ds,distinct_runs=len(grp),classes=choice.classes,n=choice.n,validation_pick=choice.evaluation,
            validation_macro_f1=choice.validation_macro_f1,test_accuracy=choice.accuracy,test_macro_f1=choice.macro_f1,test_auroc=choice.auroc_macro,
            test_auprc=choice.auprc_macro,test_ece=choice.ece,test_brier=choice.brier,
            max_test_f1_exploratory=top.macro_f1,max_test_f1_runs=' | '.join(grp.loc[np.isclose(grp.macro_f1,top.macro_f1,rtol=0,atol=1e-9),'evaluation']),
            max_test_accuracy=grp.accuracy.max()))
    pd.DataFrame(selected).to_csv(R/'DATASET_COMPARISON.csv',index=False)
    same=df.set_index('evaluation').loc[['legacy_vit_matched','legacy_mlp_matched','pad_efficientnet_image_full_43','pad_efficientnet_missing_full_43',PRIMARY]]
    ref=np.load(P/(PRIMARY+'.npz'))
    manifest=pd.read_csv(ROOT/'datasets/master_dataset.csv')
    pat=manifest[(manifest.dataset_source=='PAD_UFES_20')&(manifest.split=='test')].patient_id.to_numpy()
    old_ids=pd.read_csv(ROOT/'models/test_split.csv').img_id.str.rsplit('.',n=1).str[0]
    new_ids=manifest[(manifest.dataset_source=='PAD_UFES_20')&(manifest.split=='test')].image_id
    old_ids=old_ids[old_ids.isin(set(new_ids))].tolist()
    remap=pd.Index(old_ids).get_indexer(new_ids)
    assert min(remap)>=0 and len(set(remap))==len(pat)==340
    comparison=[]
    for key,v in same.iterrows():
        item=np.load(P/(key+'.npz'))
        index=remap if key.startswith('legacy') else np.arange(len(pat))
        np.testing.assert_array_equal(item['y'][index],ref['y'])
        np.testing.assert_array_equal(item['names'],ref['names'])
        row=dict(model=key,source=v.checkpoint,comparison='same 340 images, different training protocols',n=v.n,accuracy=v.accuracy,
            balanced_accuracy=v.balanced_accuracy,macro_f1=v.macro_f1,auroc_macro=v.auroc_macro)
        if key!=PRIMARY:
            test=paired_accuracy(ref['y'],ref['p'].argmax(1),item['p'][index].argmax(1),pat)
            row.update(proposed_minus_row_accuracy=test['delta'],ci95_low=test['ci95'][0],ci95_high=test['ci95'][1],
                       exploratory_p_unadjusted=test['p_two_sided'])
        comparison.append(row)
    comparison.append(dict(model='DermaCalibra (published Tables 1-2)',source='https://doi.org/10.3390/diagnostics16040630',
        comparison='separate PAD split, F1 derived from rounded Table 2 class scores, no pairing',n=383,accuracy=.856,balanced_accuracy=.842,auroc_macro=.969,macro_f1=np.mean([.859,.891,.80,.905,.59,.889])))
    pd.DataFrame(comparison).to_csv(R/'EXISTING_VS_PROPOSED.csv',index=False)
    return model

def panel(row):
    key=row.evaluation
    f=np.load(P/(key+'.npz'))
    y,p,cm,names=[f[k] for k in ['y','p','cm','names']]
    fig,axes=plt.subplots(2,2,figsize=(10.6,7.2),layout='constrained')
    fig.suptitle(f'{key}   /   n = {len(y)}   /   accuracy {row.accuracy:.2%}',fontsize=13,weight='bold')
    a,b,c,d=axes.flat
    a.imshow(cm,cmap='GnBu',aspect='auto')
    a.set(xticks=range(len(names)),xticklabels=names,yticks=range(len(names)),yticklabels=names,title='Confusion counts',xlabel='Predicted',ylabel='Recorded label')
    for (i,j),v in np.ndenumerate(cm):
        a.text(j,i,str(v),ha='center',va='center',color='white' if v>.55*cm.max() else BLUE,fontsize=8)
    a.tick_params(axis='x',labelsize=8)
    b.plot([0,1],[0,1],ls='--',color='#afbcc4')
    for i,name in enumerate(names):
        if 0<(y==i).sum()<len(y):
            x,tpr,_=metrics.roc_curve(y==i,p[:,i])
            b.plot(x,tpr,label=name)
    b.legend(loc='lower right',ncol=2,fontsize=7)
    b.set(xlabel='False positive rate',ylabel='True positive rate',title=f'ROC   /   macro AUC {row.auroc_macro:.3f}')
    if key.startswith('tune4'):
        for ax in (c,d):
            ax.axis('off')
            ax.text(.05,.6,'Four-image tuning check\nNo per-epoch history was saved.\nNo learning curve inferred.',transform=ax.transAxes)
    else:
        path=ROOT/'models/checkpoints'/row.run/'history.csv'
        if key.startswith('legacy'):
            path=ROOT/'models'/(key.split('_')[1]+'_training_history.csv')
        h=pd.read_csv(path)
        for ax,col in [(c,'accuracy'),(d,'loss')]:
            for prefix,color,label in [('',TEAL,'Train'),('val_',ORANGE,'Validation')]:
                ax.plot(np.arange(1,len(h)+1),h[prefix+col],'.-',color=color,label=label)
            ax.set(title=col.title()+'   /   parent training run',xlabel='Epoch')
            ax.grid(axis='y',color='#dfe9eb')
            ax.legend()
    fig.savefig(CH/(key+'.png'),dpi=118)
    plt.close(fig)

def overview(model):
    a=model[(model.dataset=='pad')&(model.budget=='full')&(model.category=='benchmark')].sort_values('macro_f1')
    fig,ax=plt.subplots(figsize=(9,4.7),layout='constrained')
    y=np.arange(len(a))
    for name,metric,offset,color in [('Accuracy','accuracy',.16,BLUE),('Macro F1','macro_f1',-.16,TEAL)]:
        ax.barh(y+offset,a[metric],.29,xerr=a[metric+'_sd'],color=color,label=name,error_kw=dict(ecolor='#97b1bc',capsize=2))
        for i,value in enumerate(a[metric]):
            ax.text(value+.046,i+offset,f'{value:.3f}',va='center',fontsize=8)
    ax.set(xlim=(0,.96),yticks=y,yticklabels=[LABELS[x] for x in a['mode']],title='PAD   /   three seeds on the same 340 images')
    ax.set_xlabel('Mean score and sample standard deviation across seeds')
    ax.legend(ncol=2,loc='lower center',bbox_to_anchor=(.5,1.07))
    fig.savefig(OUT/'ablation.png',dpi=160)
    plt.close(fig)
    selected=pd.read_csv(R/'DATASET_COMPARISON.csv')
    fig,axs=plt.subplots(1,2,figsize=(10,4),layout='constrained')
    for ax,metric,title in zip(axs,['test_accuracy','test_macro_f1'],['Accuracy','Macro F1']):
        bars=ax.barh(selected.task,selected[metric],color=TEAL if metric=='test_accuracy' else BLUE)
        ax.bar_label(bars,fmt='%.3f',padding=3)
        ax.set(title=title,xlim=(0,1.1))
    fig.suptitle('Validation-selected checkpoints   /   different tasks and label spaces',weight='bold')
    fig.savefig(OUT/'tasks.png',dpi=150)
    plt.close(fig)

if __name__=='__main__':
    CH.mkdir(exist_ok=True,parents=True)
    df=pd.read_csv(R/'MASTER_RESULTS.csv')
    overview(export(df))
    for r in df.itertuples():
        panel(r)
        print(r.evaluation,flush=True)
