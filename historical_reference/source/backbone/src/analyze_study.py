import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','2')
from common import *
import pandas as pd
from itertools import combinations

assert (ROOT/'results/evaluation_finished.json').exists()
df=pd.read_csv(ROOT/'results/all_metrics.csv');metriccols=['recall20','ndcg20','precision20','item_macro_recall','catalog_coverage']
summary=df.groupby(['split','kind','transfer'])[metriccols].agg(['mean','std','min','max']);summary.columns=['_'.join(c) for c in summary.columns];summary.reset_index().to_csv(ROOT/'results/summary.csv',index=False)
res=df[(df.split=='test')&(df.transfer=='dm_reference_residual')].groupby('kind')[metriccols].agg(['mean','std']);res.columns=['_'.join(c) for c in res.columns];res.reset_index().to_csv(ROOT/'results/primary_cold_results.csv',index=False)
wm=df[df.split=='warm_test'].groupby('kind')[metriccols].agg(['mean','std']);wm.columns=['_'.join(c) for c in wm.columns];wm.reset_index().to_csv(ROOT/'results/warm_results.csv',index=False)
selections=json.loads((ROOT/'results/frozen_before_test.json').read_text());kinds=['mf','lightgcn','xsimgcl','dimcl'];arrays={};seed_arrays={};grp=[];hist=np.diff(sp.load_npz(ROOT/'data/graph_train.npz').indptr)
for kind in kinds:
 ci=json.loads((ROOT/f'results/selections/{kind}.json').read_text())['selected_config']
 for method in ['dm_content','dm_retrieval_direct','dm_reference_residual','nearest_warm_copy','ridge_content_mapping']:
  aa=[]
  for seed in [17,29,43]:
   tag=f'{kind}_s{seed}_c{ci}';r=dict(np.load(ROOT/f'results/evaluation/{tag}__{method}__test.npz'));aa.append(r)
   for label,mask in [('history5_19',(hist[r['users']]<20)),('history20_99',(hist[r['users']]>=20)&(hist[r['users']]<100)),('history100plus',hist[r['users']]>=100)]:
    if mask.any():grp.append({'kind':kind,'method':method,'seed':seed,'cohort':label,'n_users':int(mask.sum()),'recall20':float(r['recall'][mask].mean()),'ndcg20':float(r['ndcg'][mask].mean())})
  assert all(np.array_equal(a['users'],aa[0]['users']) for a in aa)
  key=kind+'__'+method;arrays[key]={m:np.mean([a[m] for a in aa],0) for m in ['recall','ndcg']};seed_arrays[key]={m:np.array([a[m].mean() for a in aa]) for m in ['recall','ndcg']}
for method in ['TFIDF_cosine','SVD128_cosine']:
 r=dict(np.load(ROOT/f'results/evaluation/{method}__test.npz'));arrays[method]={m:r[m] for m in ['recall','ndcg']};seed_arrays[method]={m:np.repeat(r[m].mean(),3) for m in ['recall','ndcg']}

rng=np.random.default_rng(90871);contrasts=[]
pairs=[(a+'__dm_reference_residual',b+'__dm_reference_residual') for a,b in combinations(kinds,2)]
for k in kinds:pairs.extend([(k+'__dm_reference_residual','TFIDF_cosine'),(k+'__dm_reference_residual','SVD128_cosine'),(k+'__dm_reference_residual',k+'__dm_content'),(k+'__dm_reference_residual',k+'__dm_retrieval_direct')])
for left,right in pairs:
 for m in ['recall','ndcg']:
  delta=arrays[left][m]-arrays[right][m];draw=[]
  for _ in range(40):
   ix=rng.integers(len(delta),size=(50,len(delta)));draw.extend(delta[ix].mean(1))
  low,high=np.quantile(draw,[.025,.975]);sd=seed_arrays[left][m]-seed_arrays[right][m]
  contrasts.append({'left':left,'right':right,'metric':m,'difference':float(delta.mean()),'user_bootstrap_lo95':float(low),'user_bootstrap_hi95':float(high),'seed17_difference':float(sd[0]),'seed29_difference':float(sd[1]),'seed43_difference':float(sd[2]),'seed_difference_sd':float(np.std(sd,ddof=1)),'n_users':len(delta),'interpretation':'Bootstrap of paired users after averaging3 seeds; conditional on trained runs and fixed item split. Not independent users x seeds, no item split uncertainty, exploratory unadjusted.'})
pd.DataFrame(contrasts).to_csv(ROOT/'results/paired_contrasts.csv',index=False);pd.DataFrame(grp).to_csv(ROOT/'results/user_subgroups.csv',index=False)

resources=[]
for f in (ROOT/'results/teachers').glob('*/finished.json'):
 r=json.loads(f.read_text());main=r['tag'] in selections['selected_teachers'];resources.append({'stage':'teacher_training','kind':r['kind'],'seed':r['seed'],'tag':r['tag'],'selected_for_transfer':main,'best_epoch':r['best_epoch'],'parameters':r['parameters'],'positive_events':r['sampled_positive_events'],'updates':r['updates'],**r['resources']})
for f in (ROOT/'results/transfers').glob('*/finished.json'):
 r=json.loads(f.read_text());resources.append({'stage':'transfer_training','kind':r['kind'],'seed':r['seed'],'tag':r['tag'],'method':r['mode'],'selected_for_transfer':True,'best_epoch':r['best_epoch'],'parameters':r['n_parameters'],**r['resources']})
rdf=pd.DataFrame(resources);rdf.to_csv(ROOT/'results/training_resources.csv',index=False)
agg=rdf.groupby(['stage','kind']).agg(runs=('tag','size'),total_process_seconds=('elapsed_seconds','sum'),mean_process_seconds=('elapsed_seconds','mean'),max_peak_RSS_MiB=('peak_RSS_MiB','max'));agg.reset_index().to_csv(ROOT/'results/resource_summary.csv',index=False)

budget=[]
for f in (ROOT/'results/teachers').glob('*/finished.json'):
 r=json.loads(f.read_text());v=r['validation'];budget.append({'tag':r['tag'],'selected':r['tag'] in selections['selected_teachers'],'best_epoch':r['best_epoch'],'final_epoch':r['epochs_run'],'last_minus_previous_warm_val_ndcg':v[-1]['ndcg20']-v[-2]['ndcg20'],'best_at_budget_boundary':r['best_epoch']==r['epochs_run']})
pd.DataFrame(budget).to_csv(ROOT/'results/training_budget_diagnostic.csv',index=False)
summary_record={'teacher_trainings':int((rdf.stage=='teacher_training').sum()),'selected_teachers':len(selections['selected_teachers']),'diffusion_trainings':int((rdf.stage=='transfer_training').sum()),'actual_positive_event_exposures':int(rdf.positive_events.sum()),'epochs_per_teacher':30,'all_metric_rows':len(df),'cold_test_scored_variants':len(df[df.split=='test']),'ranking_rows_test':int(df[df.split=='test'].n_users.sum()),'primary_validation_selected_backbone':selections['pretest_residual_backbone_choice'],'primary_test_mean_order':res.sort_values('ndcg20_mean',ascending=False).index.tolist(),'total_training_process_seconds':float(rdf.elapsed_seconds.sum()),'max_training_peak_RSS_MiB':float(rdf.peak_RSS_MiB.max()),'selected_teacher_at_budget_boundary':sum(x['selected'] and x['best_at_budget_boundary'] for x in budget)}
dump(ROOT/'results/analysis_summary.json',summary_record);print(json.dumps(summary_record,indent=2));print(res)

# Additional reporting only: the transfer method was already selected by cold validation.
# This does not alter the fixed-residual primary comparison or any model configuration.
chosen=[]
for kind in kinds:
    method=selections['pretest_best_transfer_per_backbone'][kind]
    q=df[(df.kind==kind)&(df.split=='test')&(df.transfer==method)]
    row={'kind':kind,'validation_selected_transfer':method,'mean_cold_validation_ndcg':selections['mean_validation_ndcg'][kind][method]}
    for metric in metriccols:
        row[metric+'_mean']=float(q[metric].mean());row[metric+'_std']=float(q[metric].std(ddof=1))
    chosen.append(row)
pd.DataFrame(chosen).to_csv(ROOT/'results/validation_selected_pipeline_results.csv',index=False)
