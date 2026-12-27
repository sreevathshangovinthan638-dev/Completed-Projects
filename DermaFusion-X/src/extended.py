"""Larger CPU runs, separate from the balanced pilots."""
from .experiments import ROOT,yaml,train
from .evaluate import evaluate
import pandas as pd

def extended():
    cfg=yaml.safe_load((ROOT/'configs/default.yaml').read_text())
    rows=[]
    for dataset,mode in [('isic','image'),('isic','quality'),('external','image'),('combined','image'),('mel','image')]:
        run=dict(cfg,budget='full',dataset=dataset,fusion=mode)
        train(run,True)
        rows.append(evaluate(run))
        pd.DataFrame(rows).to_csv(ROOT/'results/comparisons/extended.csv',index=False)

if __name__=='__main__':
    extended()
