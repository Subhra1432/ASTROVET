"""Generate additional paper/documentation figures from recorded local evaluations."""
from __future__ import annotations
import argparse, json, sys
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import precision_score, recall_score, f1_score, confusion_matrix
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from astrovet.models.fusion import AstrovetFusionModel

def wilson(k,n,z=1.96):
    if n==0:return (0.,1.)
    p=k/n; den=1+z*z/n; center=(p+z*z/(2*n))/den; half=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/den
    return center-half,center+half

def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--features',type=Path,required=True); ap.add_argument('--splits',type=Path,required=True)
    ap.add_argument('--model',type=Path,default=ROOT/'artifacts/models/fusion_classifier.joblib')
    ap.add_argument('--bootstrap-json',type=Path,default=ROOT/'artifacts/reports/frozen_model_host_bootstrap_v3.json')
    ap.add_argument('--injection-json',type=Path,default=ROOT/'artifacts/reports/injection_recovery_paired_v2.json')
    ap.add_argument('--output-dir',type=Path,default=ROOT/'artifacts/reports/research_figures')
    a=ap.parse_args();a.output_dir.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.titlesize':11,'figure.dpi':150,'savefig.dpi':300,'axes.spines.top':False,'axes.spines.right':False})
    def save(fig,name):
        fig.savefig(a.output_dir/(name+'.png'),bbox_inches='tight');fig.savefig(a.output_dir/(name+'.pdf'),bbox_inches='tight');plt.close(fig)
    ev=json.loads(a.bootstrap_json.read_text(encoding='utf-8'))
    # 1: compact bootstrap interval forest plot, grouped by metric scale
    fig,axs=plt.subplots(1,2,figsize=(12,5.8))
    fig.subplots_adjust(left=.23,right=.96,bottom=.19,top=.75,wspace=.85)
    groups=[('Discrimination and classification', [('ROC-AUC','roc_auc'),('Average precision','pr_auc'),('Accuracy at 0.50','accuracy'),('Balanced accuracy at 0.50','balanced_accuracy'),('Precision for CP/KP at 0.50','precision'),('Recall for CP/KP at 0.50','recall'),('F1 for CP/KP at 0.50','f1')]),('Probability error', [('Brier score','brier_score'),('ECE*','expected_calibration_error')])]
    for ax,(title,items) in zip(axs,groups):
        yy=np.arange(len(items))[::-1]
        for y,(label,key) in zip(yy,items):
            m=ev['metrics'][key]; point=m['point_estimate'];lo=m['lower_95'];hi=m['upper_95']
            ax.hlines(y,lo,hi,color='#245b8f',lw=2);ax.vlines([lo,hi],y-.08,y+.08,color='#245b8f',lw=1)
            ax.plot(point,y,'o',color='#ba5b24',markersize=5,zorder=3)
            ax.text(min(max(hi,point)+.025,.98),y,f'{point:.3f} [{lo:.3f}, {hi:.3f}]',va='center',fontsize=8)
        ax.set_yticks(yy,[x[0] for x in items]);ax.set_xlim(0,1);ax.set_xlabel('Metric value');ax.set_title(title);ax.grid(axis='x',alpha=.2)
    fig.suptitle('Frozen-model performance with 95% host-bootstrap intervals\nSelected TOI test cohort; 263 events from 258 host stars; CP/KP vs FP/FA labels',fontsize=12)
    fig.text(.5,.035,'CP/KP = confirmed or known planet; FP/FA = false positive or false alarm.\nDots are full-sample estimates; lines are bootstrap percentile intervals. ECE can be biased in small samples, so its dot may fall outside its interval.',ha='center',fontsize=8)
    save(fig,'model_metric_confidence_intervals')
    # 2: fixed evaluation set, sweep only for illustrating threshold trade-offs
    d=np.load(a.features,allow_pickle=False);sp=json.loads(a.splits.read_text(encoding='utf-8'));mask=np.isin(d['hosts'],sp['test']['hosts'])
    if not np.array_equal(mask,np.isin(d['row_ids'],sp['test']['row_ids'])):raise ValueError('Test split mismatch')
    model=AstrovetFusionModel.load(a.model);y=d['y'][mask];prob=model.calibrator.calibrate_batch(model.classifier.predict_proba(model.feature_scaler.transform(d['X'][mask]))[:,1])
    thresholds = np.union1d(prob, [0.0, 0.50, 1.0])
    metrics = {name: [] for name in ('precision', 'recall', 'f1')}
    for threshold in thresholds:
        predicted = prob >= threshold
        metrics['precision'].append(precision_score(y, predicted) if predicted.any() else np.nan)
        metrics['recall'].append(recall_score(y, predicted, zero_division=0))
        metrics['f1'].append(f1_score(y, predicted, zero_division=0))

    last_threshold = float(prob.max())
    flagged_at_end = int(np.count_nonzero(prob >= last_threshold))
    fig, ax = plt.subplots(figsize=(7, 4.65))
    fig.subplots_adjust(left=.10, right=.98, bottom=.26, top=.81)
    colors = {'precision': '#ba5b24', 'recall': '#245b8f', 'f1': '#39805a'}
    if last_threshold < 1:
        ax.axvspan(last_threshold, 1, color='#e8ebef', zorder=0)
    for name, values in metrics.items():
        ax.step(thresholds, values, where='pre', lw=1.8,
                label='F1' if name == 'f1' else name.capitalize(), color=colors[name])
    last_index = np.searchsorted(thresholds, last_threshold)
    ax.plot(last_threshold, metrics['precision'][last_index], 'o',
            color=colors['precision'], markersize=4)
    ax.axvline(.50, ls='--', color='.4', lw=1, label='Operating point (0.50)')
    ax.set(xlim=(0, 1), ylim=(0, 1.04), xlabel='Decision threshold', ylabel='Metric')
    ax.grid(alpha=.2)
    fig.suptitle('Precision, recall, and F1 across decision thresholds', y=.974, fontsize=12)
    ax.legend(frameon=False, ncol=4, loc='lower center', bbox_to_anchor=(.5, 1.015), fontsize=9)
    fig.text(.10, .102,
             f'Final precision point: {flagged_at_end} flagged out of {len(y)} held-out candidates.',
             fontsize=8.5)
    if last_threshold < 1:
        fig.text(.10, .064, 'Gray region: zero candidates flagged, so precision is undefined.',
                 fontsize=8.5)
    fig.text(.10, .026, 'Selected TOI test set. Positive class: confirmed or known planets (CP/KP).',
             fontsize=8.5)
    save(fig, 'threshold_tradeoff')
    # 3: counts and row-normalized error profile at the fixed operating point.
    pred=prob>=.5; cm=confusion_matrix(y,pred,labels=[0,1]); row_total=cm.sum(axis=1,keepdims=True)
    row_pct=np.divide(cm,row_total,out=np.zeros_like(cm,dtype=float),where=row_total>0)
    fig,axs=plt.subplots(1,2,figsize=(10.8,5.1),constrained_layout=True)
    labels=['False alarm\n(FP/FA)','Known planet\n(CP/KP)']
    for ax,values,title in zip(axs,[cm,row_pct],['Counts','Share within reference class']):
        vmax=max(1,int(cm.max())) if title=='Counts' else 1
        ax.imshow(values,cmap='Blues',vmin=0,vmax=vmax)
        ax.set(xticks=[0,1],yticks=[0,1],xticklabels=['Predicted false alarm','Predicted planet-like'],yticklabels=labels,xlabel='Model prediction',ylabel='Recorded label',title=title)
        ax.tick_params(axis='x',labelrotation=0)
        for i in range(2):
            for j in range(2):
                label=f'{cm[i,j]} candidates\n{row_pct[i,j]:.1%} of row' if title=='Counts' else f'{row_pct[i,j]:.1%} of row'
                ax.text(j,i,label,ha='center',va='center',color='white' if values[i,j]>(np.max(values)*.55) else 'black',fontsize=10)
    fig.suptitle(f'What the model got right and wrong | threshold 0.50\nSelected TOI follow-up test: {len(y)} candidates from {len(np.unique(d["hosts"][mask]))} stars; rows are recorded labels',fontsize=12)
    save(fig,'confusion_matrix_class_rates')
    inj=json.loads(a.injection_json.read_text(encoding='utf-8'));trials=inj['trials']
    # 3: detection fractions and depth retention by injected depth
    depths=sorted({r['depth_ppm'] for r in trials});rec=[];lo=[];hi=[];ret=[]
    for dep in depths:
        group=[r for r in trials if r['depth_ppm']==dep];k=sum(r['blind_recovered'] for r in group);n=len(group);l,h=wilson(k,n)
        rec.append(k/n);lo.append(k/n-l);hi.append(h-k/n);ret.append(np.mean([r['blind_depth_retention'] for r in group]))
    fig,ax=plt.subplots(figsize=(7.2,4.6),constrained_layout=True);x=np.arange(len(depths))
    ax.errorbar(x,rec,yerr=[lo,hi],fmt='o-',capsize=4,lw=2,color='#245b8f',label='Blind BLS recovery (Wilson 95% interval)')
    ax.set(xticks=x,xticklabels=[f'{v:g}' for v in depths],ylim=(0,1.05),xlabel='Injected transit depth (ppm)',ylabel='Recovery fraction',title='Injection recovery by transit depth')
    ax2=ax.twinx();ax2.plot(x,ret,'s--',color='#ba5b24',label='Mean blind depth retention');ax2.set_ylabel('Mean depth retention ratio');ax2.set_ylim(0,1.1)
    h1,l1=ax.get_legend_handles_labels();h2,l2=ax2.get_legend_handles_labels();ax.legend(h1+h2,l1+l2,frameon=False,loc='best');ax.grid(axis='y',alpha=.2)
    ax.text(.01,-.22,'120 synthetic validation trials: 60 on one observed SPOC curve and 60 on controlled white noise.',transform=ax.transAxes,fontsize=8)
    save(fig,'injection_recovery_by_depth')
    # 4: recovery heatmap over period x duration, pool the two noise regimes/depths
    periods=sorted({r['period_days'] for r in trials});durations=sorted({r['duration_hours'] for r in trials});mat=np.full((len(durations),len(periods)),np.nan);counts=np.zeros_like(mat,dtype=int)
    for i,dur in enumerate(durations):
        for j,per in enumerate(periods):
            g=[r for r in trials if r['duration_hours']==dur and r['period_days']==per];counts[i,j]=len(g);mat[i,j]=np.mean([r['blind_recovered'] for r in g]) if g else np.nan
    fig,ax=plt.subplots(figsize=(7.2,4.4),constrained_layout=True);im=ax.imshow(mat,vmin=0,vmax=1,cmap='YlGnBu',aspect='auto')
    ax.set(xticks=np.arange(len(periods)),xticklabels=[f'{x:g}' for x in periods],yticks=np.arange(len(durations)),yticklabels=[f'{x:g}' for x in durations],xlabel='Injected orbital period (days)',ylabel='Injected duration (hours)',title='Blind BLS recovery by period and duration')
    for i in range(len(durations)):
        for j in range(len(periods)):ax.text(j,i,f'{mat[i,j]:.0%}\n(n={counts[i,j]})',ha='center',va='center',fontsize=8,color='white' if mat[i,j]>.62 else 'black')
    fig.colorbar(im,ax=ax,label='Recovery fraction');ax.text(.01,-.20,'Each cell pools injected depths and both noise regimes; synthetic validation only, not survey completeness.',transform=ax.transAxes,fontsize=8)
    save(fig,'injection_recovery_period_duration')
    print(f'Created 5 figure pairs (PDF + 300 dpi PNG) in {a.output_dir.resolve()}')
if __name__=='__main__':main()
