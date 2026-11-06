"""Build a traceable evidence package, not a written midterm report. CPU only."""
import argparse
from collections import defaultdict
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics
import tempfile
import os

import numpy as np

ROOT=Path(__file__).resolve().parent.parent


def delivery_tpot_ms(timing):
    events=timing['delivery_events']
    if not events:return None
    remaining=timing['output_tokens']-events[0]['cumulative_tokens']
    return timing['decode_delivery_ms']/remaining if remaining>0 else None


def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for data in iter(lambda:f.read(2**20),b''):h.update(data)
    return h.hexdigest()


def save_table(path,rows):
    if not rows:return
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with path.open('x',newline='') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)


def build(benchmark,output):
    if output.exists():raise FileExistsError(output)
    stage=Path(tempfile.mkdtemp(prefix='.midterm_report_package.partial-',dir=output.parent))
    (stage/'figures').mkdir();(stage/'tables').mkdir()
    master=[];sources={};gpu=[];groups=[];missing=[]
    def source(path):
        path=Path(path)
        if path not in sources:sources[path]=digest(path)
        return str(path.relative_to(ROOT)) if path.is_absolute() else str(path)
    def add(kind,experiment,model,metric,value,unit,path,field,**context):
        master.append(dict(evidence_kind=kind,experiment=experiment,model=model,metric=metric,value=value,unit=unit,
            source_path=source(path),source_field=field,source_sha256=sources[Path(path)],**context))
    def read(path):
        source(path);return json.loads(path.read_text())
    dataset_path=ROOT/'experiments/vpr_merged_20261106_v1/validation_report.json'
    dataset=read(dataset_path)
    for metric in ['completed_requests','aligned_passes','new_aligned_passes','original_aligned_passes']:
        add('dataset_metadata','merged_dataset','none',metric,dataset[metric],'count',dataset_path,metric)
    for split in ['train','validation','test']:
        for field in ['split_requests','split_passes']:
            add('dataset_metadata','merged_dataset','none',field,dataset[field][split],'count',dataset_path,f'{field}.{split}',split=split)
    scaling=ROOT/'experiments/vpr_prediction_scaling_20261106_v2'
    offline=[];alpha_rows=[];layer_rows=[];latency_rows=[]
    for n in (350,500,1000,1463):
        for model in ('ridge','mlp'):
            path=scaling/str(n)/f'{model}_results.json';r=read(path);metrics=r['validation']
            row=dict(model=model,training_requests=n,training_passes=r['passes'],best_alpha=r.get('best_alpha'),best_epoch=r.get('best_epoch'),
                     **{k:metrics[k] for k in ['recall8','recall16','occurrence8','oracle_occurrence8']},
                     training_seconds=r['training_seconds'],peak_rss_bytes=r['peak_rss_bytes'],source_path=source(path))
            offline.append(row)
            for metric in ['recall8','recall16','occurrence8','oracle_occurrence8']:
                add('offline_upper_bound' if metric=='oracle_occurrence8' else 'offline_prediction','head_scaling',model,metric,metrics[metric],'fraction',path,'validation.'+metric,split='validation',training_requests=n)
            for metric in ['training_seconds','peak_rss_bytes']:
                add('measured_cpu','head_scaling',model,metric,r[metric],'seconds' if metric.endswith('seconds') else 'bytes',path,metric,training_requests=n)
            for phase,measurement in r['latency'].items():
                latency_rows.append(dict(model=model,training_requests=n,phase=phase,**measurement,source_path=source(path)))
                add('measured_cpu','head_latency',model,phase+'_median_us',measurement['median_us'],'microseconds',path,f'latency.{phase}.median_us',training_requests=n)
            for layer,metric in enumerate(metrics['layers']):
                layer_rows.append(dict(model=model,training_requests=n,layer=layer,**metric,source_path=source(path)))
                for name,value in metric.items():add('offline_prediction' if name!='oracle_occurrence8' else 'offline_upper_bound','layer_quality',model,name,value,'fraction',path,f'validation.layers[{layer}].{name}',layer=layer,training_requests=n)
            if model=='ridge':
                for i,a in enumerate(r['tested_alphas']):
                    alpha_rows.append(dict(training_requests=n,alpha=a['alpha'],selected=a['alpha']==r['best_alpha'],
                                           **{k:a[k] for k in ['recall8','recall16','occurrence8','seconds']},source_path=source(path)))
                    for metric in ['recall8','recall16','occurrence8']:
                        add('offline_prediction','ridge_alpha_tuning',model,metric,a[metric],'fraction',path,f'tested_alphas[{i}].{metric}',training_requests=n,alpha=a['alpha'],split='validation')
    test_path=scaling/'test_results.json';tests=read(test_path)
    source(scaling/'selection.json');source(scaling/'configuration.json');source(scaling/'audit.json')
    for model,r in tests.items():
        for metric in ['recall8','recall16','occurrence8','oracle_occurrence8']:
            add('offline_upper_bound' if metric=='oracle_occurrence8' else 'offline_prediction','final_head_test',model,metric,r['metrics'][metric],'fraction',test_path,f'{model}.metrics.{metric}',training_requests=r['requests'],split='test')
    history=[]
    for relative,labels in [('experiments/oracle_k8_v1/latency_v1/statistics.json',{'demand':'historical_async_demand','ridge':'historical_old_ridge','oracle':'historical_oracle_k8'}),
                            ('experiments/oracle_belady_o4_v1/statistics.json',{'demand':'historical_async_demand_o4','oracle':'historical_oracle_k8_o4','belady':'historical_oracle_k8_belady'})]:
        path=ROOT/relative;r=read(path)
        for key,label in labels.items():
            history.append(dict(model=label,median_seconds=r[key]['median_ms']/1000,n=len(r[key]['latency_ms']),source_path=relative,
                                limitation='single validation prompt; old protocol; not pooled with new benchmark'))
            add('historical_measured_gpu','historical_single_prompt',label,'request_latency_ms',r[key]['median_ms'],'milliseconds',path,key+'.median_ms',slots=64)
    manifest_path=benchmark/'manifest.json';manifest=read(manifest_path)
    source(benchmark/'source_hashes.json')
    override=benchmark/'resource_policy_override.json'
    if override.exists():source(override)
    snapshot=benchmark/'system_benchmark_slots64_executed.py'
    if snapshot.exists():source(snapshot)
    for slots in (64,8):
        folder=benchmark/f'slots{slots}'
        for name in ['smoke_passed.json','resource_estimate.json','capacity_scope.json','correctness_passed.json','complete.json','failure.json','stopped_before_matrix.json','execution_provenance.json','system_benchmark_executed.py']:
            if (folder/name).exists():source(folder/name)
        for path in (folder/'requests.jsonl',folder/'generations.jsonl',benchmark/f'slots{slots}.log'):
            if path.exists():source(path)
        path=folder/'measured.jsonl'
        if not path.exists():
            missing.append(f'{slots}-slot matrix unavailable: inspect '+str(folder.relative_to(ROOT))+' for smoke/correctness/resource gates.');continue
        complete=(folder/'complete.json').exists()
        if not complete:missing.append(f'{slots}-slot matrix is incomplete; partial rows retained and not used for comparison claims.')
        for line_number,line in enumerate(path.read_text().splitlines(),1):
            r=json.loads(line);e=r['diagnostics']['measurement']['execution'];s=e['scheduler'];tracking=e['load_lifecycle']['counts']
            timing=r['timing'];pred=r['diagnostics']['measurement'].get('prediction',{}).get('stats',{})
            events=timing['delivery_events'];first_count=events[0]['cumulative_tokens'] if events else 0
            delivered=timing['output_tokens']-first_count
            tpot=delivery_tpot_ms(timing)
            row=dict(slots=slots,mode=r['mode'],prompt_id=r['prompt_id'],repeat=r['repeat'],complete_matrix=complete,
                     latency_ms=timing['request_latency_ms'],ttft_ms=timing['ttft_ms'],
                     amortized_delivery_tpot_ms=tpot,output_tokens=timing['output_tokens'],
                     output_tokens_per_second=1000*timing['output_tokens']/timing['request_latency_ms'],
                     h2d_transfers=e['cache_loads'],h2d_bytes=s['speculative_bytes']+s['mandatory_bytes'],
                     prefetch_loads=s['speculative_loads'],demand_loads=s['mandatory_loads'],
                     speculative_unique_used=tracking.get('speculative_unique_used',0),
                     speculative_never_used_so_far=tracking.get('speculative_never_used_so_far',0),
                     demand_hits_on_speculative_load=s['demand_hits_on_speculative_load'],
                     cache_hits=e['cache_hits'],cache_misses=e['cache_misses'],evictions=e['cache_evictions'],
                     host_demand_ready_wait_ns=s['demand_ready_wait_ns'],host_release_wait_ns=s['release_wait_ns'],
                     prediction_publications=pred.get('predictions',0),prediction_consumptions=pred.get('matching_verifications',0),
                     predictor_preprocessing_ns=pred.get('preprocessing_ns',0),predictor_projection_ns=pred.get('projection_ns',0),
                     feature_readback_cpu_ns=pred.get('feature_copy_ns',0),
                     scheduler_ranking_ns=s['prediction_ranking_ns'],guided_passes=e['lifecycle']['guided_passes'],
                     completed_forwards=tracking.get('completed_passes',0),
                     expected_prefill_fallbacks=e['fallback_reasons'].get('prefill',0),
                     unsupported_verification_fallbacks=e['fallback_reasons'].get('missing_or_mismatched_prediction',0),
                     source_path=source(path),source_line=line_number)
            gpu.append(row)
            scalar_sources={'latency_ms':'timing.request_latency_ms','ttft_ms':'timing.ttft_ms',
                'h2d_transfers':'diagnostics.measurement.execution.cache_loads',
                'h2d_bytes':'diagnostics.measurement.execution.scheduler.speculative_bytes + mandatory_bytes',
                'prefetch_loads':'diagnostics.measurement.execution.scheduler.speculative_loads',
                'demand_loads':'diagnostics.measurement.execution.scheduler.mandatory_loads',
                'prediction_publications':'diagnostics.measurement.prediction.stats.predictions (0 if disabled)',
                'prediction_consumptions':'diagnostics.measurement.prediction.stats.matching_verifications (0 if disabled)',
                'host_demand_ready_wait_ns':'diagnostics.measurement.execution.scheduler.demand_ready_wait_ns'}
            for metric,field in scalar_sources.items():
                value=row[metric]
                if value is not None:add('measured_gpu_oracle' if r['mode'] in ('oracle','belady') else 'measured_gpu',
                    'new_system_benchmark',r['mode'],metric,value,'milliseconds' if metric.endswith('_ms') else 'nanoseconds' if metric.endswith('_ns') else 'bytes' if metric.endswith('_bytes') else 'count',path,f'line[{line_number}].{field}',slots=slots,prompt_id=r['prompt_id'],repeat=r['repeat'])
    def paired(rows,mode):
        pairs=[]
        for prompt in sorted({r['prompt_id'] for r in rows}):
            a=[r['latency_ms'] for r in rows if r['mode']==mode and r['prompt_id']==prompt]
            b=[r['latency_ms'] for r in rows if r['mode']=='demand' and r['prompt_id']==prompt]
            if a and b:pairs.append(math.log(statistics.median(a)/statistics.median(b)))
        rng=np.random.default_rng(2430);a=np.asarray(pairs)
        samples=np.exp(rng.choice(a,(5000,len(a)),replace=True).mean(axis=1))
        return dict(paired_geomean_latency_ratio=float(np.exp(a.mean())),paired_ratio_ci_low=float(np.percentile(samples,2.5)),paired_ratio_ci_high=float(np.percentile(samples,97.5)))
    for slots in (64,8):
        rows=[r for r in gpu if r['slots']==slots and r['complete_matrix']]
        for mode in manifest['modes']:
            chosen=[r for r in rows if r['mode']==mode]
            if not chosen:continue
            assert len(chosen)==30
            groups.append(dict(slots=slots,mode=mode,n=30,prompts=10,repeats=3,
                median_latency_s=statistics.median(r['latency_ms'] for r in chosen)/1000,
                mean_ttft_ms=statistics.mean(r['ttft_ms'] for r in chosen),
                mean_amortized_delivery_tpot_ms=statistics.mean(r['amortized_delivery_tpot_ms'] for r in chosen if r['amortized_delivery_tpot_ms'] is not None),
                sequential_output_tokens_per_second=sum(r['output_tokens'] for r in chosen)/(sum(r['latency_ms'] for r in chosen)/1000),
                mean_h2d_GiB=statistics.mean(r['h2d_bytes'] for r in chosen)/2**30,
                mean_demand_loads=statistics.mean(r['demand_loads'] for r in chosen),
                mean_prefetch_loads=statistics.mean(r['prefetch_loads'] for r in chosen),
                mean_prefetch_unique_used=statistics.mean(r['speculative_unique_used'] for r in chosen),
                mean_prefetch_never_used=statistics.mean(r['speculative_never_used_so_far'] for r in chosen),
                prediction_publications=sum(r['prediction_publications'] for r in chosen),
                prediction_consumptions=sum(r['prediction_consumptions'] for r in chosen),
                prefetch_unique_use_fraction=sum(r['speculative_unique_used'] for r in chosen)/max(1,sum(r['prefetch_loads'] for r in chosen)),
                cache_hit_fraction=sum(r['cache_hits'] for r in chosen)/max(1,sum(r['cache_hits']+r['cache_misses'] for r in chosen)),
                mean_evictions=statistics.mean(r['evictions'] for r in chosen),**paired(rows,mode)))
    save_table(stage/'results_master.csv',master)
    live_latency=[]
    for slots in (64,8):
        for mode in ('old_ridge','new_ridge','new_mlp'):
            chosen=[r for r in gpu if r['slots']==slots and r['mode']==mode and r['complete_matrix']]
            if not chosen:continue
            publications=sum(r['prediction_publications'] for r in chosen)
            forwards=sum(r['completed_forwards'] for r in chosen)
            live_latency.append(dict(slots=slots,mode=mode,n_requests=len(chosen),publications=publications,
                consumptions=sum(r['prediction_consumptions'] for r in chosen),
                preprocessing_us_per_publication=sum(r['predictor_preprocessing_ns'] for r in chosen)/publications/1000,
                projection_us_per_publication=sum(r['predictor_projection_ns'] for r in chosen)/publications/1000,
                feature_readback_cpu_us_per_publication=sum(r['feature_readback_cpu_ns'] for r in chosen)/publications/1000,
                ranking_us_per_forward=sum(r['scheduler_ranking_ns'] for r in chosen)/forwards/1000,
                source='tables/new_gpu_requests.csv; ratios of summed counters, not medians'))
    for filename,rows in [('dataset_statistics.csv',[dict(metric=k,value=dataset[k],source_path=source(dataset_path)) for k in ['completed_requests','aligned_passes','new_aligned_passes','original_aligned_passes']]),
                          ('offline_scaling.csv',offline),('ridge_alpha_tuning.csv',alpha_rows),('layer_performance.csv',layer_rows),
                          ('predictor_cpu_latency.csv',latency_rows),('historical_gpu.csv',history),('new_gpu_requests.csv',gpu),('new_gpu_summary.csv',groups),
                          ('new_gpu_predictor_latency.csv',live_latency)]:
        save_table(stage/'tables'/filename,rows)
    # Standard plotting library, static exportable vector and raster figures.
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'savefig.bbox':'tight','pdf.fonttype':42})
    def figure(name,fig):
        fig.savefig(stage/'figures'/(name+'.pdf'));fig.savefig(stage/'figures'/(name+'.png'),dpi=220);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(9,3.6))
    for ax,metric,title in zip(axes,['recall8','occurrence8'],['Unique-demand Recall@8','Routed-occurrence coverage@8']):
        for head,color in [('ridge','#276FBF'),('mlp','#D55E00')]:
            values=[r for r in offline if r['model']==head]
            ax.plot([r['training_requests'] for r in values],[100*r[metric] for r in values],'-o',label=head,color=color)
        ax.set(xlabel='Training requests',ylabel='Validation (%)',title=title);ax.grid(alpha=.2);ax.legend()
    fig.tight_layout();figure('offline_scaling',fig)
    fig,ax=plt.subplots(figsize=(7,3.5))
    for model,color in [('ridge','#276FBF'),('mlp','#D55E00')]:
        selected=[r for r in layer_rows if r['model']==model and r['training_requests']==1463]
        ax.plot([r['layer'] for r in selected],[100*r['recall8'] for r in selected],label=model,color=color)
    ax.set(xlabel='MoE layer (0-based)',ylabel='Validation Recall@8 (%)');ax.grid(alpha=.2);ax.legend();figure('layer_recall',fig)
    fig,ax=plt.subplots(figsize=(7,3.5))
    for n in (350,500,1000,1463):
        selected=sorted([r for r in alpha_rows if r['training_requests']==n],key=lambda r:r['alpha'])
        ax.semilogx([r['alpha'] for r in selected],[100*r['recall8'] for r in selected],'-o',label=str(n)+' requests',markersize=3)
    ax.set(xlabel='Ridge alpha (unnormalized objective)',ylabel='Validation Recall@8 (%)');ax.legend();ax.grid(alpha=.2);figure('ridge_alpha_search',fig)
    if groups:
        capacities=sorted({r['slots'] for r in groups},reverse=True)
        fig,axes=plt.subplots(1,len(capacities),figsize=(6*len(capacities),3.7),squeeze=False)
        fig2,axes2=plt.subplots(1,len(capacities),figsize=(6*len(capacities),3.7),squeeze=False)
        for ax,ax2,slots in zip(axes[0],axes2[0],capacities):
            selected=[r for r in groups if r['slots']==slots];labels=[r['mode'].replace('_','\n') for r in selected]
            ratios=np.asarray([r['paired_geomean_latency_ratio'] for r in selected])
            error=np.asarray([[r['paired_geomean_latency_ratio']-r['paired_ratio_ci_low'] for r in selected],[r['paired_ratio_ci_high']-r['paired_geomean_latency_ratio'] for r in selected]])
            ax.errorbar(range(len(labels)),ratios,yerr=error,fmt='o',capsize=4,color='#276FBF');ax.axhline(1,color='gray',ls='--')
            ax.set(xticks=range(len(labels)),xticklabels=labels,ylabel='Paired latency ratio to demand',title=f'{slots} global expert slots');ax.grid(axis='y',alpha=.2)
            ax2.bar(range(len(labels)),[r['mean_h2d_GiB'] for r in selected],color=['#888888']+['#276FBF']*3+['#D55E00']*2)
            ax2.set(xticks=range(len(labels)),xticklabels=labels,ylabel='Mean expert H2D (GiB/request)',title=f'{slots} global expert slots')
        fig.tight_layout();figure('new_system_latency_ratios',fig)
        fig2.tight_layout();figure('new_system_transfers',fig2)
    (stage/'README.md').write_text('CS2430 midterm evidence package\n\nThis is an artifact index and evidence consolidation, not the midterm report. Start with results_summary.md; methodology.md and limitations.md bound all claims. results_master.csv is a long-form, source-linked inventory. tables/ contains tidy report-ready data; figures/ contains PDF and PNG exports. No raw model weights or dataset arrays are duplicated. Original artifacts stay at their recorded workspace paths.\n\nRegenerate with .venv/bin/python scripts/build_midterm_package.py --benchmark '+str(benchmark.relative_to(ROOT))+' --output experiments/midterm_report_package (output must not already exist).\n')
    lines=['Measured evidence summary','',f'Dataset: {dataset["completed_requests"]:,} requests, {dataset["aligned_passes"]:,} aligned passes; 1,463/75/75 train/validation/test requests. Source: experiments/vpr_merged_20261106_v1/validation_report.json.','',
           'Offline prediction: expanded data improves both heads. Full-data Ridge validation Recall@8 43.4638%, MLP 43.2550%; their frozen final test results are 43.2030% and 42.9515%. MLP gains more from expanding training data (+1.065 vs +0.770 percentage points on validation), while Ridge remains more accurate. These are offline metrics, not system speedups. Sources: tables/offline_scaling.csv and source-linked results_master.csv.','',
           'New GPU system measurements (complete matrices only):','', '| Slots | Mode | n | Median E2E s | Paired latency ratio to demand | 95% prompt-bootstrap interval | Mean H2D GiB |','|---:|---|---:|---:|---:|---:|---:|']
    for r in groups:lines.append(f'| {r["slots"]} | {r["mode"]} | {r["n"]} | {r["median_latency_s"]:.4f} | {r["paired_geomean_latency_ratio"]:.4f} | [{r["paired_ratio_ci_low"]:.4f}, {r["paired_ratio_ci_high"]:.4f}] | {r["mean_h2d_GiB"]:.3f} |')
    if not groups:lines+=['','No complete correctness-gated new matrix is available; no new end-to-end improvement claim is supported.']
    for slots in sorted({r['slots'] for r in groups},reverse=True):
        selected=[r for r in groups if r['slots']==slots and r['mode'] in ('old_ridge','new_ridge','new_mlp')]
        lines+=['',f'{slots}-slot guided heads: '+('; '.join(f'{r["mode"]}: {100*(r["paired_geomean_latency_ratio"]-1):+.2f}% paired latency change vs demand' for r in selected))+'. These are within-workload measurements.']
    lines+=['','Historical, single-prompt evidence (kept separate):','', '| Historical mode | Median s | n |','|---|---:|---:|']
    for r in history:lines.append(f'| {r["model"]} | {r["median_seconds"]:.6f} | {r["n"]} |')
    lines+=['','Research hypotheses and evidence status:',
            '- EAGLE draft representations predict next-verification expert demand: supported by held-out offline prediction; fixed source families and one-seed limits remain.',
            '- More training data improves prediction: supported on fixed validation requests; no test-set scaling curve was measured.',
            '- Better offline prediction reduces transfers and request latency: assess only from the new paired system table; offline recall alone does not establish it.',
            '- Future knowledge can improve residency: offline Oracle-K8 is an information upper bound; measured oracle replay includes scheduling/lookup cost and is not deployable guidance.',
            '- Belady can reduce avoidable evictions: CPU replay/legality gates pass at 8 and 64 slots; live GPU gates are recorded separately in each capacity correctness artifact. This is not an unconstrained global optimum or a deployable online algorithm.',
            'Hypothesis sources: README.md overview and PREDICTOR_INTEGRATION_PLAN.md sections on bounded guided admission. Early README dataset/results numbers are historical and superseded, not current evidence.']
    (stage/'results_summary.md').write_text('\n'.join(lines)+'\n')
    (stage/'methodology.md').write_text('Measurement and provenance methodology\n\nNew protocol: '+str(manifest_path.relative_to(ROOT))+'. Ten human-authored fixed benchmark prompts, normalized exact disjointness from all 1,613 predictor requests; 15–128 input tokens; 24 output tokens with ignore_eos=True; temperature 0, seed 2430, gamma 2. Single request, BF16, eager Triton MoE, max context/batch 512, prefix caching off, one model startup per capacity. Six policies, global capacities 64 and 8; identical budget/K=8/lookahead=4. Cold expert cache before every request. One warmup per mode excluded; three measured repetitions per prompt/mode; cyclic rotations and reversed odd repetitions. Reference-routing and oracle/Belady correctness generations are excluded. Exact output-token and speculative-work equivalence is required. Prediction consumption must match supported identities and guided passes; speculative admissions must be nonzero. Expected prefill/unsupported forwards are explicitly accounted for; extra fallbacks fail the gate.\n\nAll heads share float16 dataset rounding, float32 flattened (2,2048) features and train-only StandardScaler parameters. Output index is layer*128+expert. New MLP adapter preserves 4096→256 ReLU→6144 logits. Predictions and scheduler use score descending/expert-ID ascending ties in this new protocol; historical protocols retain their resident-first default. Adapters check checkpoint hashes. Live Belady now permits only 8/64 slots, 48 layers, K8, with legal-victim and next-use audits before timing.\n\nE2E is frontend add_request-to-final-engine-drain wall time, including tokenization, speculation and prediction overhead; model startup, reset, diagnostics and oracle recording excluded. TTFT is first frontend delivery (possibly a speculative burst). Amortized delivery TPOT is (last delivery-first delivery)/(tokens delivered after the first burst); it is not a CUDA per-token kernel latency. Throughput is total output tokens/summed measured request time, single-request sequential, not server saturated throughput. H2D counts/bytes classify successful mandatory/speculative expert loads, not KV/dense-layer traffic. Cache hits/misses are scheduler/cache logical expert accesses; prefetch useful/unused is per-load identity, not the offline expert Recall@8 denominator. Host release/ready waits are CPU intervals, not exact GPU stall time. Prediction publication includes terminal proposals that may be discarded; consumption is tied to supported verification identities.\n\nPolicy comparisons use per-prompt medians over three repetitions, then geometric mean latency ratios to demand. Bootstrap intervals resample ten prompts with seed 2430 and 5,000 resamples; they describe this small fixed workload and do not establish population-wide significance. Pooled median E2E is also supplied, with every raw row and source line retained. Historical single-prompt warm-cache protocols are not pooled with new cold-cache requests. Oracle/Belady use real target routing fixtures and future knowledge and are labeled as information-aided measurements.\n\nArtifact sources and hashes are recorded in sources_manifest.md and results_master.csv. New GPU source code/config hashes and checkpoint hashes are frozen in the benchmark manifest/source_hashes files. Raw request JSONL includes output token IDs, speculation counts, cache/transfer/prediction diagnostics and correctness gate state.\n')
    (stage/'limitations.md').write_text('Evidence limits\n\nSmall fixed ten-prompt workload and three repeats; cold-cache single-request workload only. Prompt lengths and 24-token completions do not represent long-form serving. Exact prompt disjointness is checked, but semantic family independence is not certified. Predictor training used one seed, validation-based tuning and epoch selection; unresolved public-source and multilingual family risks remain. Offline unique-demand recall and routed-occurrence coverage have different denominators. Alpha objective is unnormalized, with alpha=10,000 preserved as a reference.\n\nNo extrapolation from the historical one-prompt results to general speedups. Do not compare historical medians directly with the new workload/cache state. Oracle sees ground truth; Belady sees constrained future accesses and falls back on unsupported/prefill forwards. Neither is deployable prediction. Exact equivalent output tokens and speculative work are gates, not a proof of equivalence to all native vLLM workloads. No continuous batching, concurrency, tensor parallelism, adaptive gamma or broad context-length sweep was tested.\n\nExecution tracing, profiler ranges and async CUDA timing events are disabled. Exact GPU stall/overlap attribution and ready-versus-in-flight prefetch-hit splits are unavailable; host timers do not substitute for these. Three timing repetitions do not support strong tail-latency claims. Dollar cost is not estimated without the region and purchase option. End-to-end effects belong to the measured workload/configuration only.\n')
    if override.exists():
        with (stage/'methodology.md').open('a') as f:
            f.write('\nResource policy: the initial plan declared a two-hour ceiling. The user authorized unlimited GPU time; resource_policy_override.json and per-capacity execution_provenance.json preserve that explicit override. Both capacities retain ten prompts, three repetitions and six modes and use the same frozen source snapshot. The earlier vpr_system_20261106_v1 engineering run is excluded entirely from primary performance comparisons because CPU development overlapped its early measurements; all final v2 timing runs occur after CPU tests, without concurrent testing or plotting.\n')
    missing+=['Exact GPU stall duration and H2D/compute overlap: CUDA event instrumentation and profilers disabled for unbiased primary latency.',
              'Ready-versus-in-flight cache-hit split: optional async event/scan metrics disabled.',
              'True per-token kernel TPOT: speculative bursts expose frontend delivery events, not individual device-token completion times.',
              'Test-set predictor learning curve and multi-seed uncertainty: only two validation-selected final heads were tested once.',
              'Serving concurrency, warm-cache matrix, long generations and native full-residency comparison: outside this round.',
              'Dollar cost: AWS region/purchase option not established.']
    (stage/'missing_evidence.md').write_text('Missing or deliberately unavailable evidence\n\n'+'\n'.join('- '+x for x in missing)+'\n')
    for path in [ROOT/'README.md',ROOT/'PREDICTOR_INTEGRATION_PLAN.md',ROOT/'PERFORMANCE_EVALUATION_PLAN.md',ROOT/'docs/VPR_DATASET_MERGE_20261106.md',ROOT/'experiments/system_benchmark_cpu_final.log']:
        if path.exists():source(path)
    source(Path(__file__).resolve())
    source(ROOT/'experiments/midterm_package_cpu_tests_final.log')
    (stage/'sources_manifest.md').write_text('Artifact provenance\n\nEvery results_master.csv row names its source JSON field or JSONL line and file SHA-256. Aggregate system tables derive from tables/new_gpu_requests.csv, retaining prompt, repeat, capacity and original source lines. All source paths are relative to /home/ubuntu/cs2430-project.\n\n| Artifact | SHA-256 |\n|---|---|\n'+'\n'.join(f'| {str(p.relative_to(ROOT)) if p.is_absolute() else p} | `{h}` |' for p,h in sources.items())+'\n')
    os.rename(stage,output)
    print(json.dumps(dict(package=str(output),source_files=len(sources),master_rows=len(master),new_gpu_rows=len(gpu),complete_groups=len(groups))))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--benchmark',type=Path,required=True);p.add_argument('--output',type=Path,default=ROOT/'experiments/midterm_report_package');a=p.parse_args()
    build(a.benchmark.resolve(),a.output.resolve())
