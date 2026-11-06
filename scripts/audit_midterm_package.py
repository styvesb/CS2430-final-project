"""CPU-only independent recomputation; primary evidence is read-only."""
import csv,hashlib,json,math
from pathlib import Path
import numpy as np
P=Path('experiments/midterm_report_package'); B=Path('experiments/vpr_system_20261106_v2'); S=Path('experiments/vpr_prediction_scaling_20261106_v2')
def read(p):return json.loads(p.read_text())
def table(name,rows):
 with (P/'tables'/name).open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def paired(rows,a,b,metric='latency_ms'):
 logs=[]
 for p in sorted({r['prompt_id'] for r in rows}):
  x=[r[metric] for r in rows if r['mode']==a and r['prompt_id']==p];y=[r[metric] for r in rows if r['mode']==b and r['prompt_id']==p]
  logs.append(math.log(float(np.median(x))/float(np.median(y))))
 z=np.array(logs); rng=np.random.default_rng(2430);boot=np.exp(rng.choice(z,(5000,len(z))).mean(1))
 return float(np.exp(z.mean())),float(np.quantile(boot,.025)),float(np.quantile(boot,.975))
rows=[];summary=[];comparisons=[];checks=[]
for slots in (64,8):
 raw=[json.loads(x) for x in (B/f'slots{slots}/measured.jsonl').read_text().splitlines()]
 assert len(raw)==180 and len({(r['mode'],r['prompt_id'],r['repeat']) for r in raw})==180
 for r in raw:
  t=r['timing'];e=r['diagnostics']['measurement']['execution'];s=e['scheduler'];c=e['load_lifecycle']['counts']
  assert t['output_tokens']==24 and e['cache_capacity']==slots
  assert e['cache_loads']==s['speculative_loads']+s['mandatory_loads']
  assert s['speculative_bytes']+s['mandatory_bytes']==e['cache_loads']*9437184
  assert abs(t['ttft_ms']+t['decode_delivery_ms']+t['completion_tail_ms']-t['request_latency_ms'])<1e-5
  rows.append(dict(slots=slots,mode=r['mode'],prompt_id=r['prompt_id'],repeat=r['repeat'],latency_ms=t['request_latency_ms'],ttft_ms=t['ttft_ms'],tpot_ms=t['decode_delivery_ms']/(24-t['delivery_events'][0]['cumulative_tokens']),loads=e['cache_loads'],bytes=s['speculative_bytes']+s['mandatory_bytes'],hits=e['cache_hits'],misses=e['cache_misses'],evictions=e['cache_evictions'],prefetch=s['speculative_loads'],used=c.get('speculative_unique_used',0),unused=c.get('speculative_never_used_so_far',0)))
 local=[r for r in rows if r['slots']==slots]
 for mode in read(B/'manifest.json')['modes']:
  a=[r for r in local if r['mode']==mode];d=[r for r in local if r['mode']=='demand'];ratio,lo,hi=paired(local,mode,'demand')
  q=dict(slots=slots,mode=mode,n=30,prompt_clusters=10,paired_prompt_median_latency_ratio=ratio,ratio_ci_low=lo,ratio_ci_high=hi,paired_speedup=1/ratio,ratio_of_pooled_medians=np.median([r['latency_ms'] for r in a])/np.median([r['latency_ms'] for r in d]))
  for metric in ('latency_ms','ttft_ms','tpot_ms'):
   q['median_'+metric]=float(np.median([r[metric] for r in a]));q['p95_linear_'+metric]=float(np.quantile([r[metric] for r in a],.95))
  for k in ('loads','bytes','hits','misses','evictions','prefetch','used','unused'):q['mean_'+k]=float(np.mean([r[k] for r in a]))
  q['pooled_hit_fraction']=sum(r['hits'] for r in a)/sum(r['hits']+r['misses'] for r in a)
  q['prefetch_use_fraction']=sum(r['used'] for r in a)/sum(r['prefetch'] for r in a) if sum(r['prefetch'] for r in a) else None
  q['sequential_output_tokens_per_s']=720/(sum(r['latency_ms'] for r in a)/1000);summary.append(q)
 for a,b in [('new_ridge','old_ridge'),('new_mlp','old_ridge'),('new_mlp','new_ridge')]:
  ratio,lo,hi=paired(local,a,b);comparisons.append(dict(slots=slots,numerator=a,denominator=b,paired_latency_ratio=ratio,ci_low=lo,ci_high=hi,speedup=1/ratio))
# Recompute offline metrics from integer sufficient counters, independently of printed fractions.
for n in (350,500,1000,1463):
 for head in ('ridge','mlp'):
  result=read(S/str(n)/f'{head}_results.json');m=result['validation'];c=m['counts']
  for metric,num,den in [('recall8','h8','needed'),('recall16','h16','needed'),('occurrence8','occ','total'),('oracle_occurrence8','oracle','total')]:
   assert abs(sum(c[num])/sum(c[den])-m[metric])<1e-12
   for i in range(48):assert abs(c[num][i]/c[den][i]-m['layers'][i][metric])<1e-12
  if head=='ridge':
   best=max(result['tested_alphas'],key=lambda x:(x['recall8'],x['occurrence8']));assert best['alpha']==result['best_alpha']
for head,r in read(S/'test_results.json').items():
 m=r['metrics'];c=m['counts']
 for metric,num,den in [('recall8','h8','needed'),('recall16','h16','needed'),('occurrence8','occ','total'),('oracle_occurrence8','oracle','total')]:assert abs(sum(c[num])/sum(c[den])-m[metric])<1e-12
table('audited_gpu_summary.csv',summary);table('audited_head_comparisons.csv',comparisons)
table('audited_capacity_comparison.csv',[dict(mode=m,ratio_8_to_64=next(x for x in summary if x['slots']==8 and x['mode']==m)['median_latency_ms']/next(x for x in summary if x['slots']==64 and x['mode']==m)['median_latency_ms'],statistic='ratio of pooled medians; capacity runs are sequential') for m in read(B/'manifest.json')['modes']])
# Validate saved request extraction and the live overhead aggregations independently.
request_table=list(csv.DictReader((P/'tables/new_gpu_requests.csv').open()))
for r in rows:
 saved=next(x for x in request_table if int(x['slots'])==r['slots'] and x['mode']==r['mode'] and x['prompt_id']==r['prompt_id'] and int(x['repeat'])==r['repeat'])
 for original,derived in [('latency_ms','latency_ms'),('ttft_ms','ttft_ms'),('amortized_delivery_tpot_ms','tpot_ms'),('h2d_transfers','loads'),('h2d_bytes','bytes'),('cache_hits','hits'),('cache_misses','misses'),('evictions','evictions')]:assert abs(float(saved[original])-r[derived])<1e-7
for a in csv.DictReader((P/'tables/new_gpu_predictor_latency.csv').open()):
 group=[x for x in request_table if x['slots']==a['slots'] and x['mode']==a['mode']]
 for dest,src,den in [('preprocessing_us_per_publication','predictor_preprocessing_ns','prediction_publications'),('projection_us_per_publication','predictor_projection_ns','prediction_publications'),('feature_readback_cpu_us_per_publication','feature_readback_cpu_ns','prediction_publications'),('ranking_us_per_forward','scheduler_ranking_ns','completed_forwards')]:assert abs(float(a[dest])-sum(float(x[src]) for x in group)/sum(float(x[den]) for x in group)/1000)<1e-8
pop=read(S/'subsets.json');train,val,test=[set(pop['requests'][k]) for k in ('train','validation','test')]
assert [len(train),len(val),len(test)]==[1463,75,75] and not(train&val or train&test or val&test)
previous=set()
for n in (350,500,1000,1463):
 current=set(pop['subsets'][str(n)]);assert len(current)==n and previous<=current<=train;previous=current
# Check source hashes in the master inventory, once per file.
master=list(csv.DictReader((P/'results_master.csv').open()));paths={r['source_path']:r['source_sha256'] for r in master}
for p,expected in paths.items():assert hashlib.file_digest(open(p,'rb'),'sha256').hexdigest()==expected,p
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
fig,axes=plt.subplots(1,2,figsize=(11,4),sharey=True)
for ax,slots in zip(axes,(64,8)):
 a=[r for r in summary if r['slots']==slots];v=np.array([r['paired_prompt_median_latency_ratio'] for r in a]);ax.errorbar(range(6),v,yerr=[v-[r['ratio_ci_low'] for r in a],[r['ratio_ci_high'] for r in a]-v],fmt='o',capsize=3);ax.axhline(1,color='gray',ls='--');ax.set_xticks(range(6),[r['mode'] for r in a],rotation=35,ha='right');ax.set_title(f'{slots} slots; 10 prompts × 3 repeats');ax.set_ylabel('Geometric mean of prompt-median latency ratios\n(policy / demand; lower is better)')
fig.tight_layout()
for ext in ('pdf','png'):fig.savefig(P/'figures'/('new_system_latency_ratios.'+ext),dpi=220)
print(json.dumps({'gpu_rows':len(rows),'offline_counter_checks':'passed','alpha_argmax_checks':'passed','comparisons':comparisons},indent=2))
