/* All cutoffs are fractions internally. Display them on the dashboard's 0–100 scale. */
window.archiveReview = (() => {
  const byId = id => document.getElementById(id);
  const num = n => n.toLocaleString('en-US');
  const score = v => v == null ? 'Unavailable' : (100 * v).toFixed(2);
  const pct = v => v == null ? '—' : score(v) + '%';
  const ratio = (n, d) => d ? n / d : null;
  function rates({tp, fp, fn, tn}) {
    return [ratio(tp, tp+fp), ratio(tp, tp+fn), ratio(2*tp, 2*tp+fp+fn), ratio(tp+tn, tp+fp+fn+tn)];
  }
  const names = ['Precision', 'Recall', 'F1', 'Accuracy'];
  const tile = (title,value,note) => `<div class="av-tile"><span>${title}</span><b>${value}</b><small>${note}</small></div>`;
  const group = items => `<div class="av-grid">${items.join('')}</div>`;
  function meter(title, v, cutoff, tone='var(--accent)') {
    if (v == null) return `<p>${title} · Unavailable</p>`;
    return `<div class="av-meter"><div><strong>${title}</strong><b>${score(v)} / 100</b></div>
      <div class="av-track"><span style="width:${100*v}%;background:${tone}"></span>
      ${cutoff == null ? '' : `<i style="left:${100*cutoff}%"></i>`}</div>
      <small>${cutoff == null ? 'Independent reference' : `${v >= cutoff ? 'Above or at' : 'Below'} cutoff · ${score(cutoff)}`}</small></div>`;
  }
  function comparison(rows) {
    return `<div class="table-wrap"><table class="data-table"><thead><tr><th>Model</th><th>Cutoff / 100</th>
    ${names.map(n=>`<th>${n}</th>`).join('')}<th>Recovered</th><th>False alarms</th><th>Missed</th></tr></thead>
    <tbody>${rows.map(m=>`<tr><th>${m.name}</th><td>${score(m.cutoff)}</td>${rates(m).map(v=>`<td>${pct(v)}</td>`).join('')}
      <td>${num(m.tp)}</td><td>${num(m.fp)}</td><td>${num(m.fn)}</td></tr>`).join('')}</tbody></table></div>`;
  }
  function frame(title, note, html) {
    return `<section class="card av-panel"><h2 class="card-title">${title}</h2><p>${note}</p>${html}</section>`;
  }
  function overview(a) {
    const [m, ref] = a.full;
    const detail = [`${m.tp} of ${m.tp+m.fp} alerts matched`, `${m.tp} of ${a.positives} positives found`,
      'Balances precision and recall', `${num(m.tp+m.tn)} correct decisions`];
    return group(rates(m).map((v,i)=>tile(names[i],pct(v),detail[i]))) +
      frame('V5 compared with ExoMiner++',
        `Same ${num(a.events)} events across ${num(a.hosts)} stars. V5 recovered ${m.tp} positives with ${m.fp} false alarms. ExoMiner++ recovered ${ref.tp} with ${ref.fp} false alarms.`,
        comparison(a.full)+`<p>Training and comparison stars were separated. Developers reviewed errors from this cohort, so these figures cannot establish superiority on unseen stars.</p>
        <details><summary>Ranking and probability errors</summary>
        <p>ROC-AUC describes how well scores separate classes. Average precision focuses on the positive examples. Lower Brier scores mean smaller squared errors.</p>
        ${a.full.map(x=>`<p><strong>${x.name}</strong> · ROC-AUC ${x.auc.toFixed(5)} · Average precision ${x.ap.toFixed(5)} · Brier ${x.brier.toFixed(5)}</p>`).join('')}</details>`);
  }
  function chart(m) {
    const lines = [0,1].map((k)=>m.sweep.map((row,i)=>{
      const v = rates(row)[k];
      return v == null ? '' : `${i===0 || rates(m.sweep[i-1])[k]==null ? 'M':'L'}${52+i*6.3},${210-v*185}`;
    }).join(' '));
    return `<svg class="av-plot" viewBox="0 0 710 252" role="img" aria-label="Precision and recall by cutoff for ${m.name}">
      ${[0,25,50,75,100].map(x=>`<path d="M52 ${210-x*1.85}h630" stroke="currentColor" opacity=".18"/>
      <text x="42" text-anchor="end" y="${215-x*1.85}">${x}%</text><text x="${52+x*6.3}" y="235" text-anchor="middle">${x}</text>`).join('')}
      <path d="${lines[0]}" stroke="#5eead4" stroke-width="3" fill="none"/>
      <path d="${lines[1]}" stroke="#c4b5fd" stroke-width="3" fill="none"/>
      <path id="archiveCursor" d="M0 16V210" stroke="currentColor" stroke-dasharray="4 4"/></svg>`;
  }
  function thresholds(host, a) {
    const options = [...a.full, a.paired[1],a.paired[0],a.paired[2]];
    host.innerHTML=frame('Explore the decision cutoff','Move the line to see which alerts change. This experiment leaves the live model unchanged.',
      `<label>Model and sample <select class="input-control" id="avPolicy">${options.map((m,i)=>`<option value="${i}">${m.name} · ${num(i<2?a.events:a.checked)} events</option>`).join('')}</select></label>
       <div id="avSweep"></div>`);
    function show() {
      const m = options[Number(byId('avPolicy').value)];
      const wrap=byId('avSweep');
      wrap.innerHTML=`<div class="av-row"><strong id="cutoffLabel"></strong><button class="btn btn-sm" id="avReset">Restore model cutoff</button></div>
      <input type="range" min="0" max="100" step="1" aria-label="Simulated score cutoff" id="avSlide">
      <div class="av-row"><span style="color:#5eead4">Precision</span><span style="color:#c4b5fd">Recall</span></div>
      ${chart(m)}<div id="avNumbers" aria-live="polite"></div><small>Curves use whole-number cutoffs. The default uses the exact model threshold. Precision is undefined when no events are selected.</small>`;
      function update(row) {
        byId('archiveCursor').setAttribute('transform',`translate(${52+630*row.cutoff},0)`);
        byId('cutoffLabel').textContent='Cutoff '+score(row.cutoff)+' / 100';
        byId('avNumbers').innerHTML=group(rates(row).map((v,i)=>tile(names[i],pct(v),
          [row.fp+' false alarms',row.fn+' missed positives',row.tp+' recovered',num(row.tn)+' true negatives'][i])));
      }
      const slider=byId('avSlide');
      slider.oninput=()=>update(m.sweep[Number(slider.value)]);
      byId('avReset').onclick=()=>{slider.value=100*m.cutoff;update(m)};
      byId('avReset').click();
    }
    byId('avPolicy').onchange=show;
    show();
  }
  function verification(a) {
    const r=a.replacement;
    return frame('What does V7 change?',`V7 checked ${num(a.checked)} events, including ${a.checkedPositive} positives. These rows compare only those same events. The sample contains many more positives proportionally than the full archive.`,comparison(a.paired))+
      group([tile('Positives recovered',a.gained,'V5 missed these'),tile('Positives lost',a.lost,'V5 retained these'),tile('False alarms removed',a.removed,'Corrected by V7'),tile('New false alarms',a.added,'Introduced by V7')])+
      frame('Why V5 keeps the decision',`If V7 replaced V5 wherever available, the full set would have ${r.fp} false alarms and ${r.fn} missed positives. Precision would be ${pct(rates(r)[0])} and recall ${pct(rates(r)[1])}.`,
      '<p>ASTROVET keeps the V5 result and marks disagreements for human review. A missing check is never a negative vote.</p>');
  }
  function tests(a,tab,host) {
    if(tab==='classification') return thresholds(host,a);
    if(tab==='ssl') host.innerHTML=verification(a);
    else if(tab==='training') host.innerHTML=frame('How the models learn','Training stars are grouped by TIC identifier to prevent repeated observations from crossing the split.',
      `<ol><li><strong>V5</strong> combines 96 archive features in three CatBoost classifiers. Their mean score controls the decision.</li>
      <li><strong>Self-supervised learning</strong> masks 15% of 200 folded brightness bins. The encoder learns 16 shape coordinates by reconstructing the profile.</li>
      <li><strong>Feedback</strong> uses errors from four training folds to adjust example weights. The retry uses stricter quality flags, shorter gaps and a wider protected transit window.</li>
      <li><strong>V7</strong> combines 96 archive inputs, 16 learned coordinates and 8 measurements. It checks a usable first-sector light curve when V5 scores at least 1 out of 100.</li></ol>
      <p>At review time both models use frozen weights. The dashboard does not learn from your uploads.</p>`);
    else if(tab==='robustness') {
      const labels={FP:'Other false positive',BD:'Brown dwarf',EB:'Eclipsing binary',NEB:'Nearby eclipsing binary',NTP:'Non-transiting event'};
      host.innerHTML=frame('Where V5 made false alarms',`${a.full[0].fp} false alarms came from ${a.alarmHosts} stars. Multiple detections of one star count as separate events.`,
      Object.entries(a.alarms).map(([label,n])=>`<div class="av-row"><span>${labels[label]||'Other'}</span><b>${n}</b></div><div class="av-track"><span style="width:${100*n/a.full[0].fp}%"></span></div>`).join('')+
      '<p>Check the apparent source position for nearby eclipses and compare alternating depths for binary stars.</p>');
    } else host.innerHTML=overview(a);
  }

  function candidate(data) {
    const pair=data.score_type==='archive_v5' ? data.score_explanation : null;
    const check=pair?.verification;
    const first=pair?.primary;
    const text=check?.status==='disagrees' ? 'Review needed · V7 disagrees with V5' :
      check?.status==='agrees' ? 'V7 agrees with the V5 decision' : 'V5 decision · verification unavailable';
    const decisions=first ? meter('V5 · Primary decision',first.score,first.threshold)
      +meter('V7 · Verification',check?.score,check?.threshold,'#c4b5fd')
      +meter('ExoMiner++',data.baseline_score,null,'#93c5fd') : '';
    byId('avDecision').innerHTML=first ? frame(text,
      `V5 classified the event as ${first.selected?'planet-like':'false-positive-like'}. V7 checks the first sector independently. The marker shows each cutoff.`,
      `<div class="av-grid">${decisions}</div>`) : '';
    const effects=first?.effects || [];
    const note=byId('modelContribPlainNote');
    note.textContent=first ? (effects.length ? 'TreeSHAP measures how each input moved the raw output of each V5 tree ensemble. Bars show the eight largest mean contributions across the three models. Values are not percentage points.' : 'This saved run has no feature attributions. Repeat the analysis with the current V5 models to calculate them.') :
      'For a fitted light-curve model, the bars show how the measured features and learned shape influenced the raw score.';
    byId('modelContribChart').parentElement.parentElement.classList.toggle('hidden',!!first&&!effects.length);
    byId('modelContribExplain').hidden=!effects.length && first!=null;
    byId('modelContribChart').hidden=!effects.length && first!=null;
    byId('modelContribChart').parentElement.querySelector('.pill-badge').textContent=first?'V5 · TreeSHAP':'Model sensitivity';
    byId('modelContribChart').parentElement.lastElementChild.hidden=!!first&&!effects.length;
    byId('modelContribPlainNote').parentElement.querySelector('.graph-ai-panel').hidden=!!first;
    byId('archivePlotButton').classList.toggle('hidden',!first);

    return effects.map(c=>({...c,label:featureLabel(c.feature)}));
  }

  function featureLabel(key) {
    const labels={robust_fraction:'Robust signal fraction',dominance:'Signal dominance',wst_depth:'Weak secondary depth',duration_scale:'Transit duration scale',ingress_fraction:'Fraction of time entering the dip',tce_prad:'Estimated object radius',
      tce_model_chisq_reduced:'Transit fit error',tce_impact:'Transit impact parameter',
      tce_model_snr:'Signal to noise',tce_ror:'Object to star radius ratio',gaia_ruwe:'Gaia astrometric fit',
      tce_dicco_msky_significance:'Source offset significance',tce_ditco_msky_significance:'Target offset significance',
      tce_bin_oedp_stat:'Alternating depth difference',tce_depth:'Dip depth',tce_duration:'Dip duration'};
    const base=key.replace(/^repeat_/,'');
    return (base===key?'':'Repeated events · ')+(labels[base]||base.replace(/^tce_/,'').replaceAll('_',' '));
  }
  function profile(host,data,esc) {
    const v=data.score_explanation?.verification;
    const y=v?.profile;
    if(!Array.isArray(y)||!y.some(Number.isFinite)) {
      host.innerHTML=frame('V7 profile unavailable',esc(v?.score!=null?'This saved result predates the profile chart. Run the event again to see its 200 bins.':v?.message||'This observation used the light-curve model.'),'');
      return;
    }
    const vals=y.filter(Number.isFinite),low=Math.min(...vals), high=Math.max(...vals);
    const pad=Math.max((high-low)*.1,.000001);
    const Y=f=>20+222*(high+pad-f)/(high-low+2*pad);
    host.innerHTML=frame('V7 · Reprocessed light curve',
      'Each point is the median brightness in one time bin. Zero marks the expected centre. The band covers one transit duration. Gaps have no usable measurements.',
      `<svg class="av-plot" viewBox="0 0 760 304" role="img" aria-label="Median brightness in transit duration units">
       <rect x="348" y="20" width="130" height="222" fill="#5eead4" opacity=".12"/>
       ${[0,.25,.5,.75,1].map(t=>`<path d="M88 ${20+222*t}h650" stroke="currentColor" opacity=".2"/><text x="79" text-anchor="end" y="${25+222*t}">${(high+pad-(high-low+2*pad)*t).toFixed(5)}</text>`).join('')}
       ${[-2,-1,0,1,2].map(t=>`<text x="${413+t*130}" y="264" text-anchor="middle">${t}</text>`).join('')}
       ${y.map((f,i)=>Number.isFinite(f)?`<circle cx="${88+(i+.5)*650/y.length}" cy="${Y(f)}" r="2.8" fill="#5eead4"><title>Bin ${i+1} · ${f.toFixed(6)}</title></circle>`:'').join('')}
       <text x="413" y="293" text-anchor="middle">Time from centre in transit durations</text></svg>
       <div class="av-row"><span>${vals.length} / ${y.length} bins observed</span><button type="button" id="exportBins" class="btn btn-sm">Download profile CSV</button></div>`);
    byId('exportBins').onclick=()=>{
      const rows=['time_in_durations,normalized_flux',...y.map((v,i)=>[(i+.5)*5/y.length-2.5,v??''].join(','))];
      const a=document.createElement('a');
      a.href=URL.createObjectURL(new Blob([rows.join('\n')],{type:'text/csv'}));
      a.download='v7-profile.csv';a.click();setTimeout(()=>URL.revokeObjectURL(a.href),1000);
    };
  }
  return {tests,candidate,profile,featureLabel,meter};
})();
