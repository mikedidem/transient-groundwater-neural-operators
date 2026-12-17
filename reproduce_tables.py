"""Reconstruct study summaries from released metrics, without GPU or model inference."""
import argparse
import csv
import json
from pathlib import Path
import numpy as np

LABELS={'complete_fno':'Complete-schedule FNO','causal_fno':'Causal-history FNO','current_fno':'Current-time FNO',
        'mionet':'MIONet','deeponet':'DeepONet','pi_fno':'Physics-informed FNO','pi_mionet':'Physics-informed MIONet'}
SIZES=[60,120,240,480,960]
SEEDS=[42,43,44]

def write_csv(path,rows):
    with path.open('x',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def reproduce(root,output):
    root=root.resolve();output=output.resolve()
    assert not output.exists(),f'Refusing to overwrite output directory: {output}'
    rows=list(csv.DictReader((root/'results/RUN_INDEX.csv').open(encoding='utf-8')))
    assert len(rows)==141
    metrics={};summaries={};per_seed=[]
    ids=np.asarray(json.loads((root/'results/split.json').read_text())['test_indices'])
    for row in rows:
        n,seed=int(row['training_scenarios']),int(row['seed'])
        with np.load(root/row['test_metrics_path'],allow_pickle=False) as z:
            assert np.array_equal(z['original_scenario_ids'],ids)
            heads=np.asarray(z['scenario_rmse_m'])
            domain=np.asarray(z['water_balance_relative_residual']).mean(axis=1)
            errors=np.asarray(z['river_flux_error_m3_d'])
            reference=np.asarray(z['river_flux_target_m3_d'])
            exchange=np.linalg.norm(errors,axis=1)/np.maximum(np.linalg.norm(reference,axis=1),1e-12)
            pooled=float(np.linalg.norm(errors)/max(np.linalg.norm(reference),1e-12))
        summary=json.loads((root/row['summary_path']).read_text())
        test=json.loads((root/row['test_metrics_path']).with_name('locked_test_evaluation.json').read_text())
        assert np.isclose(heads.mean(),test['mean_rmse_m'],rtol=1e-10,atol=1e-10),row['run_id']
        key=(row['group'],row['configuration'],n,seed,row['conservation_target'])
        metrics[key]={'head':heads,'domain':domain,'exchange':exchange,'pooled_exchange':pooled}
        summaries[key]=summary
        per_seed.append(dict(run_id=row['run_id'],group=row['group'],configuration=row['configuration'],n=n,seed=seed,
            target=row['conservation_target'],head_rmse_m=float(heads.mean()),relative_domain_residual=float(domain.mean()),
            pooled_exchange_relative_l2=pooled,training_minutes=float(summary['wall_seconds']/60),
            completed_updates=int(summary['completed_update'])))
    output.mkdir(parents=True)
    write_csv(output/'per_run_summary.csv',per_seed)
    main=[];training=[]
    for cfg,label in LABELS.items():
        target='1' if cfg.startswith('pi_') else '0'
        table_row={'configuration':label}
        for n in SIZES:
            keys=[('main',cfg,n,s,target) for s in SEEDS]
            values=[float(metrics[k]['head'].mean()) for k in keys]
            table_row['n'+str(n)]=float(np.mean(values))
            times=[summaries[k]['wall_seconds']/60 for k in keys]
            updates=[summaries[k]['completed_update'] for k in keys]
            training.append(dict(configuration=label,n=n,mean_minutes=float(np.mean(times)),
                min_minutes=float(min(times)),max_minutes=float(max(times)),
                min_completed_updates=int(min(updates)),max_completed_updates=int(max(updates))))
        main.append(table_row)
    write_csv(output/'table5_head_rmse.csv',main)
    write_csv(output/'tableS16_training_times.csv',training)
    temporal=[]
    for n in SIZES:
        row={'n':n}
        for metric in ['head','domain','exchange']:
            differences=np.stack([metrics['main','causal_fno',n,s,'0'][metric]-metrics['main','complete_fno',n,s,'0'][metric] for s in SEEDS])
            scenario_mean=differences.mean(axis=0)
            row[metric+'_mean_paired_change']=float(scenario_mean.mean())
            row[metric+'_improved_scenarios']=int((scenario_mean<0).sum())
            row[metric+'_all_seed_mean_effects_negative']=bool((differences.mean(axis=1)<0).all())
        temporal.append(row)
    write_csv(output/'temporal_paired_point_estimates.csv',temporal)
    component=[]
    for cfg in ['neither','mask_only','desc_only']:
        keys=[('component_ablation',cfg,240,s,'') for s in SEEDS]
        component.append(dict(configuration=cfg,n=240,head_rmse_m=float(np.mean([metrics[k]['head'].mean() for k in keys])),
            relative_domain_residual=float(np.mean([metrics[k]['domain'].mean() for k in keys])),
            scenario_exchange_relative_l2=float(np.mean([metrics[k]['exchange'].mean() for k in keys]))))
    write_csv(output/'tableS14_component_ablation.csv',component)
    weight=[]
    for n in [60,240,960]:
        for target in ['0','0.03','0.1','0.3','1']:
            if target=='0':keys=[('main','complete_fno',n,s,'0') for s in SEEDS]
            elif target=='1':keys=[('main','pi_fno',n,s,'1') for s in SEEDS]
            else:keys=[('weight_sensitivity','complete_fno',n,s,target) for s in SEEDS]
            base=np.stack([metrics['main','complete_fno',n,s,'0']['head'] for s in SEEDS])
            head=np.stack([metrics[k]['head'] for k in keys])
            weight.append(dict(n=n,target=target,head_rmse_m=float(head.mean()),head_change_m=float((head-base).mean())))
    write_csv(output/'weight_sensitivity_head_summary.csv',weight)
    expected={r['configuration']:r for r in main}
    assert round(expected['Causal-history FNO']['n960'],3)==0.076
    assert round(expected['Complete-schedule FNO']['n960'],3)==0.151
    assert round(component[1]['head_rmse_m'],3)==0.195
    (output/'reproduction_report.json').write_text(json.dumps({'status':'PASS','runs_checked':len(rows),
        'main_runs':105,'additional_weight_runs':27,'component_runs':9,
        'scope':'Reconstructed saved-metric summaries only; no training, checkpoint selection or inference performed.',
        'bootstrap_intervals':'Archived in analysis/*.json; this helper reconstructs point estimates, not a new bootstrap analysis.'},indent=2)+'\n')
    print('PASS: checked 141 runs and wrote summary tables to',output)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=Path('.'),help='Directory containing the extracted results/ and analysis/ folders')
    p.add_argument('--output',type=Path,default=Path('reproduced_tables'))
    a=p.parse_args();reproduce(a.root,a.output)
