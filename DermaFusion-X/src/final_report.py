"""Build the PDF and Markdown from checked local aggregates. No model execution."""
from pathlib import Path
import pandas as pd
from reportlab.pdfgen.canvas import Canvas
from reportlab.lib import colors
from reportlab.lib.utils import simpleSplit, ImageReader

ROOT=Path(__file__).resolve().parents[1]
R=ROOT/'results'
M=pd.read_csv(R/'MASTER_RESULTS.csv')
A=R/'final_analysis'
D=M.set_index('evaluation')
G=pd.read_csv(R/'MODEL_COMPARISON.csv')
PAD='pad_efficientnet_quality_full_43'
ISIC='isic_efficientnet_image_full_42'
MEL='mel_efficientnet_image_full_42'
TEAL='#006D68'
INK='#132F43'
GRAY='#425C6B'
ORANGE='#AC481E'
PAPER='#F1F7F7'
W,H=595,842
md=[]
pdf=Canvas(str(R/'FINAL_RESULTS_REPORT.pdf'),pagesize=(W,H),pageCompression=1)
pdf.setTitle('DermaFusion-X | Final results and evidence')
pdf.setAuthor('G. Sreevathshan')
page_no=0
def label(x,y,s,sz=10,col=INK,bold=False,right=False):
    pdf.setFillColor(colors.HexColor(col))
    pdf.setFont('Helvetica-Bold' if bold else 'Helvetica',sz)
    (pdf.drawRightString if right else pdf.drawString)(x,y,str(s))
def box(x,y,w,h,col):
    pdf.setFillColor(colors.HexColor(col));pdf.rect(x,y,w,h,fill=1,stroke=0)
def check():
    if y<48: raise ValueError((page_no,y))
def page(title,section):
    global y,page_no
    if page_no:
        check();pdf.showPage()
    page_no+=1
    box(0,H-8,W,8,TEAL)
    label(36,795,'DERMAFUSION-X    /    S49',10,TEAL,True)
    label(W-36,795,section.upper(),9,GRAY,True,True)
    label(36,755,title,22,INK,True)
    box(36,43,523,1,'#CBDCDE')
    label(36,25,'G. Sreevathshan     /     Retrospective research only. No clinical validation.',8,GRAY)
    label(W-36,25,f'{page_no:02}',9,TEAL,True,True)
    y=730
    md.append(('# ' if page_no==1 else '## ')+title)
def h(s):
    global y
    y-=6;label(36,y,s,13,TEAL,True);y-=20;md.append('### '+s)
def para(s,color=GRAY):
    global y
    for line in simpleSplit(s,'Helvetica',10.5,521):
        label(36,y,line,10.5,color);y-=14
    y-=9
    md.append(s)
def table(headers,rows,widths,fs=9,height=20):
    global y
    assert sum(widths)==523, widths
    rows=list(rows)
    md.append('\n'.join(['| '+' | '.join(map(str,r))+' |' for r in [headers,['---']*len(headers)]+rows]))
    for j,row in enumerate([headers]+rows):
        box(36,y-height+5,523,height,INK if j==0 else (PAPER if j%2 else '#FFFFFF'))
        x=36
        for k,(s,w) in enumerate(zip(row,widths)):
            font='Helvetica-Bold' if not j else 'Helvetica'
            size=min(fs,(w-9)/max(.01,pdf.stringWidth(str(s),font,1)))
            if size<6.1:raise ValueError((s,size))
            right=k>0
            label(x+w-5 if right else x+5,y-height*.55+2,s,size,'#FFFFFF' if j==0 else INK,not j,right)
            x+=w
        y-=height
    y-=11
def figure(path,height):
    global y
    p=R/path
    im=ImageReader(str(p));w,hh=im.getSize()
    scale=min(523/w,height/hh)
    y-=hh*scale
    pdf.drawImage(im,(W-w*scale)/2,y,w*scale,hh*scale)
    y-=15
    md.append('![Aggregate results]('+path+')')
def pct(x):return f'{x:.2%}'
def f(x):return f'{x:.4f}'
def metric_table(pairs):
    table(['Checkpoint / task','Test n','Accuracy','Macro F1','Bal. acc.','AUROC','Avg. prec.'],
        [[name,str(D.loc[key].n),pct(D.loc[key].accuracy)]+[f(D.loc[key][k]) for k in ['macro_f1','balanced_accuracy','auroc_macro','auprc_macro']] for name,key in pairs],
        [151,43,69,67,64,61,68])
def details(key):
    row=D.loc[key]
    table(['Precision','Sensitivity','Specificity','ECE','Brier','NLL','MC coverage','Kept acc.'],
        [[f(row.macro_precision),f(row.macro_recall),f(row.specificity_macro),f(row.ece),f(row.brier),f(row.nll),pct(row.coverage),pct(row.selective_accuracy)]],
        [66,67,66,55,58,57,83,71])
    figure('final_analysis/charts/'+key+'.png',352)

page('Final results and evidence','Research assessment')
para('Explainable Multimodal Deep Learning System for Early Skin Cancer Detection and Malignancy Risk Prediction. This assessment uses existing local checkpoints and audited data. No models were retrained during the evaluation.')
box(36,612,523,66,PAPER)
for i,(value,caption) in enumerate([('34','benchmark runs'),('340','PAD test images'),('77.06%','selected PAD accuracy'),('0.7197','selected macro F1')]):
    label(47+i*130,644,value,18,TEAL,True);label(47+i*130,624,caption,9,GRAY)
y=588
h('Which result should be used?')
para('For the primary six-class PAD task, use the quality-aware EfficientNetB0 and clinical MLP gate, seed 43. It classified 262 of 340 images correctly. The missing-aware gate tied its test accuracy and macro F1. The quality feature has no demonstrated incremental gain on these two metrics.')
metric_table([('PAD / selected gate',PAD),('ISIC / image only',ISIC),('ISIC / selected gate','isic_efficientnet_quality_full_42'),('Binary folders / image',MEL),('PAD to ISIC / binary','external_efficientnet_image_full_42'),('Pooled / binary','combined_efficientnet_image_full_42')])
para('The highest full-run accuracy, 92.25%, comes from pooling two sources into a narrower two-label task. It cannot rank models against the six-class PAD or eight-class ISIC tasks. ISIC image-only leads on held-out macro F1, while the gate led on validation.')
h('What the audit verified')
para('All 34 benchmark checkpoints reproduced the stored confusion counts and metrics. Two legacy classifiers matched their original accuracies. One smoke head and two four-image tuning checks were also scored. The 46 result rows refer to 39 distinct checkpoint paths, including 3 diagnostics. Repeated tests of one checkpoint are not new training runs.')
para('The selected PAD head detected 9 of 40 SCC and 3 of 5 melanoma images. The results cannot establish early detection, clinical safety or care recommendations.',ORANGE)

page('Datasets and evaluation design','Cohort audit')
table(['Source','Raw','Excluded','Train','Validation','Test','Eligible'],
[['PAD-UFES-20','2,298','170','1,441','347','340','2,128'],['ISIC folders','2,357','540','1,453','275','89','1,817'],['Binary folders','10,605','145','8,033','1,428','999','10,460'],['Total','15,260','855','10,927','2,050','1,428','14,405']],[126,55,66,63,75,62,76])
para('Every image was decoded and checked against its stored dimensions and SHA-256. The inventory contains 194 extra byte copies. Exclusion reasons overlap. No known patient, lesion, image ID, exact hash or recorded perceptual hash crossed eligible partitions.')
para('Of 2,298 PAD rows matched to the source, 2,128 remained eligible. Of 1,860 ISIC training-table matches, 1,450 eligible images had at least one usable clinical feature. The 2020 tables matched no local filenames. The binary folders lack reliable patient identifiers. Unknown patient overlap remains possible.')
h('Selection and scope')
para('We selected the family with the highest mean validation macro F1 and then its strongest validation seed. Full PAD runs use 1,441 training images and 347 validation images. Smaller image encoders trained on 180 examples. An enlarged held-out evaluation changes only their test set.')
para('Precision, sensitivity, specificity, F1, AUROC and average precision are macro averages across supported classes unless stated. Average precision summarizes the precision-recall curve. ECE uses ten confidence bins. Brier is the sum of squared class errors per image, averaged over images.')
figure('final_analysis/tasks.png',208)
para('Pooled and external runs restrict both sources to BCC, SCC and MEL versus NEV. External uses PAD training and ISIC testing. Pooled includes both sources in training. These tasks do not include the separate binary collection.')

page('PAD and the existing system','Matched evaluation')
metric_table([('Legacy ViT / retained','legacy_vit_matched'),('Legacy MLP / retained','legacy_mlp_matched'),('EfficientNetB0 / seed 43','pad_efficientnet_image_full_43'),('Missing gate / seed 43','pad_efficientnet_missing_full_43'),('Quality gate / seed 43',PAD)])
para('The original ViT and clinical MLP reproduced 28.32% and 73.12% accuracy on 346 test images. Matching the retained 340 by image ID gives the figures above. Training protocols differ. Compared with the matched legacy MLP, the selected gate gained 3.82 percentage points. The paired 95% interval is -0.93 to +8.63 points, with unadjusted p = .156.')
h('Published comparison on six PAD diagnoses')
table(['Source','Test n','Accuracy','Bal. acc.','Macro F1','AUROC'],[['DermaCalibra / published','383','85.60%','84.20%','.8223*','.9690'],['DermaFusion-X / local','340','77.06%','69.47%','.7197','.9375']],[164,53,76,73,81,76])
para('Wang et al. report 1,532 training, 383 validation and 383 test images. The paper and this project share diagnostic categories and metric definitions but differ in exclusions and test membership. The observed accuracy gap is -8.54 points. No statistical test against the paper is justified. *Macro F1 is the mean of six rounded class F1 scores in Table 2.')
para('Reference: Wang et al., DermaCalibra, Diagnostics 16(4), 630, Tables 1 and 2. https://doi.org/10.3390/diagnostics16040630')
h('Matched patient statistics')
para('Across 206 held-out patients, the selected checkpoint had a 95% patient bootstrap accuracy interval of 72.16% to 81.95% (2,000 resamples). The seed 42 quality-versus-image comparison gained 10.88 points, with a 95% interval of 5.98 to 15.76 points. The exploratory patient sign-flip p-value was approximately .00010 using 10,000 draws.')
para('The seed 43 comparisons in EXISTING_VS_PROPOSED.csv use the same patient-block resampling unit. Comparisons are post hoc, without multiplicity correction. Reusing this test cohort cannot establish independent replication.')

page('PAD quality-aware fusion','Six-class classification')
para('Selected run: '+PAD+'. The matrix uses rows for recorded labels and columns for predictions. The learning curves show the original fit, including epochs after the best validation checkpoint.')
details(PAD)
para('SCC recall was 22.5%. Of 40 SCC images, 27 were classified as BCC. The melanoma sensitivity estimate rests on only five images. The selected head has 148,998 trainable parameters and a frozen image encoder.')
para('Accuracy was 75.0% among 108 images recorded as female and 69.7% among 99 recorded as male. Sex was unavailable for 133. Accuracy was 71.1% on 128 type-2 images and 75.0% on 48 type-3 images. Group sizes and diagnosis mix limit interpretation.')
para('On the seed 42 paired 32-image check, accuracy fell from 71.88% clean to 50.00% with noise, 62.50% with blur and 68.75% with brightness or contrast changes. Contrast correction of flagged images changed 12 seed 43 predictions for one additional correct result.')

page('ISIC image classification','Eight supported classes')
para('Run: '+ISIC+'. The image-only head scored 56/89. The clinical gate selected by validation scored 54/89. Its macro F1 was .5457 versus .5525 for image only. Test ranks are descriptive.')
details(ISIC)
para('Of the original nine folders, no eligible seborrheic keratosis examples remained after exclusions. The original nine-output pilot had only two training images for that category and no held-out support. Its 12.5% validation accuracy is excluded from test comparisons.')
para('The ISIC quality gate reached 60.67% accuracy with available fields and 55.06% when every clinical field was masked. This within-checkpoint difference does not show that the gate beats a separately trained image model.')
para('The reference check flagged 102 label disagreements before final filtering, including previously excluded examples. No known reference conflicts remain in the scored cohort.')

page('Binary collection and transfer','Different binary tasks')
para('Run: '+MEL+'. The head correctly predicted 441 of 500 malignant and 470 of 499 benign folder labels. Malignant sensitivity was 88.20% and specificity 94.19%.')
details(MEL)
para('The binary labels indicate folder membership. They do not verify histological melanoma or patient independence. No patient records were inferred or filled in for this collection.')
table(['PAD-trained binary head','Correct','Accuracy','Macro F1'],[['PAD source holdout','190 / 205','92.68%','.8846'],['ISIC target holdout','38 / 53','71.70%','.6801'],['ISIC with train-mean alignment','40 / 53','75.47%','.6140']],[239,90,97,97])
para('The exploratory shift subtracts the ISIC training mean and adds the PAD training mean in feature space. No held-out features or labels were used to estimate the shift. Two more correct predictions coincided with lower macro F1. The original checkpoint remains the reference.')

page('Ablation and uncertainty','Reliability checks')
figure('final_analysis/ablation.png',245)
para('Three-seed PAD accuracy was highest for concatenation at 75.98%. Both missing-aware and quality gates averaged 75.69% with macro F1 .6935. Removing all clinical fields reduced quality-gate accuracy to 60.20% on average. The standalone image model averaged 61.76%.')
h('Calibration and selective prediction')
pairs=[('PAD gate',PAD),('ISIC image',ISIC),('ISIC gate','isic_efficientnet_quality_full_42'),('Binary',MEL)]
table(['Model','Raw ECE','Scaled ECE','Brier','NLL','Retained','Kept acc.'],[[n]+[f(D.loc[k][m]) for m in ['raw_ece','ece','brier','nll']]+[pct(D.loc[k].coverage),pct(D.loc[k].selective_accuracy)] for n,k in pairs],[107,68,83,61,57,73,74])
para('Temperature was learned from validation only. Thirty dropout passes yielded mean probabilities, variance and entropy. Retention uses a validation 90th-percentile entropy threshold. For the selected PAD model NLL improved slightly but ECE and Brier worsened. The reported retained accuracy excludes rejected images.')
h('Patient-level prediction sets')
para('A separate fixed eight-epoch head used 1,148 training photos. It reserved 181 training patients for calibration and used the maximum true-label error per patient. At a 90% target, all recorded labels were covered for 200 of 206 test patients and 334 of 340 images. Mean set size was 2.13, with 123 singletons. This does not mean 97.09% top-class accuracy.')
para('Six patient-grouped development folds gave mean accuracy .7534, macro F1 .6423 and AUROC .9256. These development estimates share training data and exclude original test patients.')

page('Explanations and efficiency','Sanity checks')
h('Does the map depend on the learned classifier?')
x=pd.read_csv(A/'explanation_checks.csv')
lab={PAD:'PAD gate',ISIC:'ISIC image','isic_efficientnet_quality_full_42':'ISIC gate',MEL:'Binary image'}
table(['Run','Method','Valid','Flip IoU','Random-head IoU'],[[lab[r.run],r.method,r.valid,f(r.flip_iou),f(r.random_iou)] for r in x.itertuples()],[122,110,58,96,137])
para('Sixteen test images per model were sampled without filtering for correctness. PAD used unique patients. Both ISIC models used the same images. Regions were positive pixels at or above the 90th percentile. We reversed the horizontal flip and held the target class fixed. Each entry is median intersection over union.')
para('Grad-CAM++ retained high overlap after randomizing the final layer. This is a failed class-specific sanity check. No map is a lesion segmentation or proof of a correct diagnosis.',ORANGE)
para('Permutation SHAP used 64 orders with an all-missing reference. Among the 16 PAD examples, the mean absolute age contribution to the top-class probability was .117. Among the 12 ISIC samples with recorded sex it was .107 for that field. These sample-specific associations are not causal effects.')
h('CPU evaluation')
para('The 34 recorded training calls totaled 1,373.22 seconds. Cache misses were included when incurred inside the calls. The selected PAD run recorded 11.47 seconds and eight epochs. Stored inference timing of .0151 ms per image measures the batched head only. It excludes file decoding, the image encoder, repeated dropout and report generation.')
para('Dynamic int8 quantization reduced the head state from 600,191 to 158,119 bytes. At a validation batch size of 347, median latency across 30 timed calls changed from .00473 to .00587 ms per image. The smaller head was slower. No checkpoint was replaced.')
para('The earlier unfamiliar-input check flagged both unrelated sample photographs. Two examples cannot establish sensitivity for unknown inputs.')

for idx in range(2):
    page('Checkpoint ledger  /  '+str(idx+1),'All scoring records')
    part=M.iloc[idx*23:(idx+1)*23]
    table(['Evaluation ID','n','Accuracy','F1','AUROC','ECE'],[[r.evaluation,r.n,pct(r.accuracy),f(r.macro_f1),f(r.auroc_macro),f(r.ece)] for r in part.itertuples()],[251,37,68,52,60,55],8.5,20)
    para('Full and small indicate training budget. The last seed number identifies a training run. The suffix all_test reuses the small head on all 340 PAD test photos. It includes the original 45 pilot images. Source and shift reuse the same PAD binary head. Matched rows reuse legacy models.')
    para('Smoke and tune4 rows are engineering checks, excluded from ranking. The two tune4 heads received four training photos each. Their epoch histories were not saved. Legacy rows report raw probability calibration. See MASTER_RESULTS.csv for every checkpoint path and evidence file.')

page('Audit trail and open work','Verification')
h('Completion under this audit rubric')
para('41 of 50 equally weighted checks passed (82%). The score covers the wider research and release scope. It is a transparent checklist estimate, not a measure of model correctness. See PROJECT_STATUS.md for every scored item and the reasons for exclusions.')
table(['Module','Passed','Completion'],[['Data integrity and integration','7 / 8','87.5%'],['Models and experiments','8 / 10','80%'],['Evaluation and diagnostics','10 / 10','100%'],['Research reliability','8 / 10','80%'],['Research reporting','6 / 7','85.7%'],['Repository and release','2 / 5','40%']],[291,112,120])
h('Pending or unsupported results')
para('No trusted binary patient linkage, segmentation masks, aligned DermaCalibra predictions or ninth-class test examples were available. Obtain authorized identifiers, validated masks, identical case lists and adjudicated labels before attempting those comparisons.')
para('The earlier cross-attention prototype and the measured quality gate are distinct. A trained adaptive cross-attention ablation and full-size ResNet50 and ViT training comparisons require separate experiments. No new training was started. The paper draft, remote CI and versioned release remain outside this evaluation.')
para('One archived notebook retains a missing-variable assertion. The documented replacement and current master are separate. The master ran in its default evaluation mode. The earlier 20-test pass is from results/release-tests.log, not a new training replay.')
h('Local evidence relative to the project root')
para('datasets/master_dataset.csv  |  models/checkpoints/<run>/best.pt  |  models/checkpoints/<run>/history.csv  |  results/metrics/<run>/metrics.json  |  results/metrics/<run>/confusion.csv  |  results/comparisons/reliability.json  |  results/final_analysis/charts/<evaluation>.png')
para('For this inventory, the five analytic subdirectories hold 354 files, including 100 graph images. With the six top-level deliverables the defined count is 360. Feature caches, logs, screenshots, private prediction reports and old model-folder plots are excluded. Do not publish local prediction arrays.')
check()
pdf.save()
md.append('## Evidence links\n\n[Every score](MASTER_RESULTS.csv) · [Model groups](MODEL_COMPARISON.csv) · [Task selection](DATASET_COMPARISON.csv) · [Published and matched comparisons](EXISTING_VS_PROPOSED.csv) · [Status](../PROJECT_STATUS.md) · [Dashboard](../notebooks/DermaFusionX_Master.ipynb) · [DermaCalibra](https://doi.org/10.3390/diagnostics16040630)')
(R/'FINAL_RESULTS_REPORT.md').write_text('\n\n'.join(md)+'\n',encoding='utf8')
