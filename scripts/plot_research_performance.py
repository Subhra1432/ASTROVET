"""Create paper-style plots from the frozen model's existing held-out split.

This script never fits the classifier. Outputs describe the selected TOI cohort
and are not independent external validation.
"""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, precision_recall_curve, roc_auc_score, average_precision_score, confusion_matrix, accuracy_score, balanced_accuracy_score

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from astrovet.models.fusion import AstrovetFusionModel

def wilson_interval(k, n, z=1.96):
    if n == 0:
        return 0.0, 1.0
    p = k / n
    den = 1 + z*z/n
    center = (p + z*z/(2*n)) / den
    half = z*np.sqrt(p*(1-p)/n + z*z/(4*n*n)) / den
    return center-half, center+half

def host_bootstrap_roc(y, probability, hosts, resamples=1000, seed=42):
    """Pointwise ROC band from host-cluster resampling of fixed predictions."""
    grid = np.linspace(0, 1, 101)
    groups = [np.flatnonzero(hosts == host) for host in np.unique(hosts)]
    rng = np.random.default_rng(seed)
    curves = []
    for _ in range(resamples):
        chosen = np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])
        if np.unique(y[chosen]).size < 2:
            continue
        fpr, tpr, _ = roc_curve(y[chosen], probability[chosen])
        unique_fpr, inverse = np.unique(fpr, return_inverse=True)
        max_tpr = np.zeros(len(unique_fpr))
        np.maximum.at(max_tpr, inverse, tpr)
        curves.append(np.interp(grid, unique_fpr, max_tpr))
    if len(curves) < 100:
        raise ValueError(f'Only {len(curves)} valid host-bootstrap ROC curves; need at least 100')
    return grid, np.quantile(curves, .025, axis=0), np.quantile(curves, .975, axis=0), len(curves)

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--features',type=Path,required=True)
    ap.add_argument('--splits',type=Path,required=True)
    ap.add_argument('--model',type=Path,default=ROOT/'artifacts/models/fusion_classifier.joblib')
    ap.add_argument('--bootstrap-json',type=Path,default=ROOT/'artifacts/reports/frozen_model_host_bootstrap_v3.json')
    ap.add_argument('--output-dir',type=Path,default=ROOT/'artifacts/reports/research_figures')
    args=ap.parse_args()
    model=AstrovetFusionModel.load(args.model)
    data=np.load(args.features,allow_pickle=False)
    splits=json.loads(args.splits.read_text(encoding='utf-8'))
    ix=np.isin(data['hosts'],splits['test']['hosts'])
    if not np.array_equal(ix,np.isin(data['row_ids'],splits['test']['row_ids'])):
        raise ValueError('Test host/row split mismatch')
    y=data['y'][ix]; hosts=data['hosts'][ix]
    probs=model.calibrator.calibrate_batch(model.classifier.predict_proba(model.feature_scaler.transform(data['X'][ix]))[:,1])
    pred=probs>=.5
    fpr,tpr,_=roc_curve(y,probs); precision,recall,_=precision_recall_curve(y,probs)
    # Equal-count bins make the calibration sample size visible and avoid
    # unstable empty bins. Wilson intervals describe binomial sampling error.
    calibration_bins=[]
    for indices in np.array_split(np.argsort(probs,kind='stable'),8):
        count=len(indices); positives=int(y[indices].sum()); low,high=wilson_interval(positives,count)
        calibration_bins.append((float(probs[indices].mean()),positives/count,low,high,count))
    mean_pred=np.array([b[0] for b in calibration_bins]);frac_pos=np.array([b[1] for b in calibration_bins])
    cal_low=np.array([b[2] for b in calibration_bins]);cal_high=np.array([b[3] for b in calibration_bins])
    cm=confusion_matrix(y,pred,labels=[0,1])
    accuracy=accuracy_score(y,pred); bacc=balanced_accuracy_score(y,pred)
    metrics=json.loads(args.bootstrap_json.read_text(encoding='utf-8'))['metrics']
    roc_band_x,roc_band_low,roc_band_high,valid_curves=host_bootstrap_roc(y,probs,hosts)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.titlesize':11,'axes.labelsize':10,'figure.dpi':150,'savefig.dpi':300,'axes.spines.top':False,'axes.spines.right':False})
    fig,axs=plt.subplots(2,2,figsize=(10,8),constrained_layout=True)
    ax=axs[0,0]; ax.fill_between(roc_band_x,roc_band_low,roc_band_high,color='#245b8f',alpha=.18,label=f'95% pointwise host-bootstrap band (n={valid_curves})'); ax.plot(fpr,tpr,color='#245b8f',lw=2,label=f'ROC-AUC = {roc_auc_score(y,probs):.3f} [{metrics["roc_auc"]["lower_95"]:.3f}, {metrics["roc_auc"]["upper_95"]:.3f}]'); ax.plot([0,1],[0,1],'--',color='0.55',lw=1); ax.set(xlim=(0,1),ylim=(0,1.02),xlabel='False positive rate',ylabel='True positive rate',title='(a) Receiver operating characteristic'); ax.legend(frameon=False,loc='lower right',fontsize=8)
    ax=axs[0,1]; ax.plot(recall,precision,color='#ba5b24',lw=2,label=f'Average precision = {average_precision_score(y,probs):.3f} [{metrics["pr_auc"]["lower_95"]:.3f}, {metrics["pr_auc"]["upper_95"]:.3f}]'); ax.axhline(y.mean(),ls='--',color='0.55',lw=1,label=f'CP/KP prevalence = {y.mean():.2f}'); ax.set(xlim=(0,1),ylim=(0,1.02),xlabel='Recall for CP/KP',ylabel='Precision for CP/KP',title='(b) Precision–recall'); ax.legend(frameon=False,loc='lower left',fontsize=8)
    ax=axs[1,0]; ax.plot([0,1],[0,1],'--',color='0.55',lw=1,label='Ideal calibration'); ax.errorbar(mean_pred,frac_pos,yerr=[frac_pos-cal_low,cal_high-frac_pos],fmt='o-',color='#39805a',lw=1.8,capsize=3,label='Frozen model; Wilson 95% intervals');
    ax.set(xlim=(0,1),ylim=(0,1),xlabel='Mean predicted probability for CP/KP',ylabel='Observed CP/KP fraction',title='(c) Calibration (8 bins; n=32–33 each)'); ax.legend(frameon=False,loc='upper left',fontsize=8)
    ax=axs[1,1]; im=ax.imshow(cm,cmap='Blues'); ax.set(xticks=[0,1],yticks=[0,1],xticklabels=['False alarm','Planet-like'],yticklabels=['False alarm\n(FP/FA)','Known planet\n(CP/KP)'],xlabel='Model prediction (threshold 0.50)',ylabel='Recorded label',title=f'(d) Correct and incorrect predictions | Accuracy = {accuracy:.3f}');
    for i in range(2):
      for j in range(2): ax.text(j,i,f'{cm[i,j]}\n{cm[i,j]/cm[i].sum():.1%} of row',ha='center',va='center',color='white' if cm[i,j]>cm.max()/2 else 'black',fontsize=9)
    fig.suptitle(f'ASTROVET frozen-model performance | n={len(y)} events, {len(np.unique(data["hosts"][ix]))} host stars\nSelected TOI cohort; CP/KP (confirmed/known planet) vs FP/FA; threshold fixed at 0.50',fontsize=13)
    args.output_dir.mkdir(parents=True,exist_ok=True)
    fig.savefig(args.output_dir/'astrovet_model_performance.png',bbox_inches='tight')
    fig.savefig(args.output_dir/'astrovet_model_performance.pdf',bbox_inches='tight')
    plt.close(fig)
    summary={'test_events':int(len(y)),'test_hosts':int(len(np.unique(data['hosts'][ix]))),'positive_label':'CP/KP: confirmed or known planet disposition','negative_label':'FP/FA: false positive or false alarm disposition','threshold':0.5,'accuracy':float(accuracy),'balanced_accuracy':float(bacc),'roc_auc':float(roc_auc_score(y,probs)),'average_precision':float(average_precision_score(y,probs)),'confusion_matrix_true_rows_predicted_columns':cm.tolist(),'warning':'Results are from a selected TOI cohort, not independent blinded validation; they do not establish performance across all TESS targets.'}
    (args.output_dir/'astrovet_model_performance.json').write_text(json.dumps(summary,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(summary,indent=2))
    print(f'\nSaved: {args.output_dir / "astrovet_model_performance.png"}\nSaved: {args.output_dir / "astrovet_model_performance.pdf"}')
if __name__=='__main__': main()
