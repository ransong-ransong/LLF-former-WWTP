"""Level-only influent-load grouping with complete-case observed inflow data."""
from pathlib import Path
import hashlib,json
import numpy as np
import pandas as pd

OUT=Path(__file__).resolve().parent;PAPER=OUT.parent
ROOT=Path('D:/pc/pythonProject/污水加药量预测_2022-2024/WWTP_V2_72_8_20_Causal')
SEEDS=[2,12,22,32,42];TARGETS=['COD','TN','TP','NH3-N'];QS=[.85,.90,.95]
HASHES={}

def source(p):
    p=Path(p);HASHES[str(p)]=hashlib.sha256(p.read_bytes()).hexdigest();return p

def write(name,value):
    (OUT/name).write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')

def stats(v):return dict(Mean=float(np.mean(v)),SD=float(np.std(v,ddof=1)))

def main():
    OUT.mkdir(exist_ok=True)
    c=np.load(source(PAPER/'Interpretability_20261021/cohorts.npz'))
    truth=c['truth'].astype(float);mask=c['mask'].astype(bool);origins=c['origins']
    rec=json.loads(source(ROOT/'79_baseline_earlystop100_comparison/results.json').read_text(encoding='utf-8-sig'))
    pred={k:[] for k in ['LLF-former','PatchTST']}
    for s in SEEDS:
        pred['LLF-former'].append(np.load(source(PAPER/f'Interpretability_20261021/seed{s}/branch_predictions.npz'))['prediction'].astype(float))
        r=next(r for r in rec if r['Model']=='PatchTST' and r['Seed']==s)
        pred['PatchTST'].append(np.load(source(Path(r['Path'])/'prediction.npy')).astype(float))
    pred={k:np.stack(v) for k,v in pred.items()}
    for a in pred.values():assert a.shape==(5,3171,24,4) and np.isfinite(a[:,mask]).all()
    hourly=pd.read_parquet(source(ROOT.parent/'WWTP_V1_Causal/output/hourly_before.parquet'))
    split=json.loads(source(ROOT/'00_data_split/split_manifest.json').read_text(encoding='utf-8-sig'))['splits']
    train_end=split['train']['end_pos_exclusive']
    raw=hourly[['进水_流量','进水_COD','进水_氨氮']].to_numpy(float)
    complete=np.isfinite(raw).all(1)
    assert (raw[complete]>0).all()
    loads=raw[:,0,None]*raw[:,1:]
    train=complete&(np.arange(len(hourly))<train_end)
    complete_origins=complete[origins]
    records=[];counts=[];thresholds=[];detail=[];classification={}
    for q in QS:
        cutoff=np.quantile(loads[train],q,axis=0)
        high=complete_origins&np.any(loads[origins]>=cutoff,axis=1)
        regular=complete_origins&~high
        assert not (high&regular).any()
        np.testing.assert_array_equal(high|regular,complete_origins)
        classification[f'Q{round(q*100)}_High']=high;classification[f'Q{round(q*100)}_Regular']=regular
        thresholds.append(dict(Quantile=q,COD_C_times_Q=float(cutoff[0]),NH3N_C_times_Q=float(cutoff[1]),Train_complete_N=int(train.sum()),
            Original_origins=len(origins),Complete_origins=int(complete_origins.sum()),Excluded_input_missing_origins=int((~complete_origins).sum()),
            High_origins=int(high.sum()),Regular_origins=int(regular.sum())))
        for j,t in enumerate(TARGETS):
            nh=int((high[:,None]&mask[:,:,j]).sum());nr=int((regular[:,None]&mask[:,:,j]).sum())
            eligible=complete_origins[:,None]&mask[:,:,j]
            excluded=int((~complete_origins[:,None]&mask[:,:,j]).sum())
            assert nr+nh==eligible.sum()
            assert nr+nh+excluded==mask[:,:,j].sum()
            sample_valid=mask[:,:,j].any(axis=1)
            regular_samples=int((regular&sample_valid).sum());high_samples=int((high&sample_valid).sum())
            assert regular_samples+high_samples==int((complete_origins&sample_valid).sum())
            counts.append(dict(Quantile=q,Target=t,Regular_samples=regular_samples,High_samples=high_samples,
                Eligible_samples=regular_samples+high_samples,
                Regular_prediction_pairs=nr,High_prediction_pairs=nh,Eligible_prediction_pairs=nr+nh,Input_missing_excluded_valid_pairs=excluded,
                Original_valid_pairs=int(mask[:,:,j].sum()),Missing_target_pairs=int((~mask[:,:,j]).sum())))
            for model,a in pred.items():
                by_state={}
                for state,group in [('Regular',regular),('High',high)]:
                    values={k:np.empty((5,24)) for k in ['R2','MAE','RMSE','nRMSE']}
                    n_per_h=[]
                    for h in range(24):
                        use=group&mask[:,h,j];y=truth[use,h,j];n_per_h.append(int(use.sum()))
                        assert len(y)>1 and y.var()>0,(q,t,state,h)
                        e=a[:,use,h,j]-y;mse=(e**2).mean(1)
                        metrics=dict(R2=1-mse/y.var(),MAE=abs(e).mean(1),RMSE=np.sqrt(mse),nRMSE=np.sqrt(mse)/c['scale'][j])
                        for k,v in metrics.items():values[k][:,h]=v
                        detail.append(dict(Quantile=q,Target=t,Model=model,State=state,Horizon=h+1,N=len(y),
                            Per_seed=[dict(Seed=s,**{k:float(v[i]) for k,v in metrics.items()}) for i,s in enumerate(SEEDS)]))
                    means={k:v.mean(1) for k,v in values.items()}
                    records.append(dict(Quantile=q,Target=t,Model=model,State=state,
                        N=int((group&sample_valid).sum()),N_prediction_pairs=int(sum(n_per_h)),
                        Metrics={k:stats(v) for k,v in means.items()},
                        Per_seed=[dict(Seed=s,**{k:float(v[i]) for k,v in means.items()}) for i,s in enumerate(SEEDS)]))
                    by_state[state]=(values,n_per_h)
                for h in range(24):
                    y=truth[eligible[:,h],h,j];e=a[:,eligible[:,h],h,j]-y
                    r,nr_h=by_state['Regular'];b,nh_h=by_state['High']
                    np.testing.assert_allclose(r['MAE'][:,h]*nr_h[h]+b['MAE'][:,h]*nh_h[h],abs(e).sum(1),rtol=1e-12,atol=1e-12)
                    np.testing.assert_allclose(r['RMSE'][:,h]**2*nr_h[h]+b['RMSE'][:,h]**2*nh_h[h],(e**2).sum(1),rtol=1e-12,atol=1e-12)
    np.savez_compressed(OUT/'起报时刻高负荷分类.npz',Origins=origins,Complete_inflow=complete_origins,**classification)
    write('H1_H24分组性能.json',records);write('逐时距同seed指标.json',detail)
    write('样本数核对.json',counts);write('训练阈值与起报数.json',thresholds)
    write('分析协议.json',dict(Quantiles=QS,Training=False,New_inference=False,
        Inclusion='Train thresholds and Test groups both exclude any hour missing genuine inflow flow, COD or NH3-N. No imputation or baseline availability requirement.',
        Classification='At origin t, High iff either influent COD load or NH3-N load >=its own Train quantile; L=C*Q. Regular is the complement on included origins. No change-rate or prior3h criterion.',
        Alignment='One shared origin classification for four outflow targets, evaluating t+1 through t+24 on original genuine output masks.',
        Aggregation='Each metric separately in each target/state/horizon/seed, equal-weight arithmetic mean24 horizons within each seed, mean/sampleSD ddof1 across5 seed means.',
        nRMSE='RMSE divided by original target Train scaler SD; dimensionless.',
        Count_unit='Summary N counts unique forecast origins once, requiring at least one genuine target among H1–H24. N_prediction_pairs separately retains the number of evaluated origin-horizon pairs. Samples do not mean independent shock episodes.',
        Load_units='Original C*Q index, no unverified conversion to kg/h. No true shock-onset claim: groups indicate high-load levels only.'))
    for q in QS:
        lines=['| 污染物 | 时段 | 模型 | N（样本） | R² | MAE | RMSE | nRMSE |','|---|---|---|---:|---:|---:|---:|---:|']
        for t in TARGETS:
            for state in ['Regular','High']:
                for model in pred:
                    r=next(r for r in records if r['Quantile']==q and r['Target']==t and r['Model']==model and r['State']==state)
                    cells=[]
                    for k in ['R2','MAE','RMSE','nRMSE']:
                        d=4 if k in ['R2','nRMSE'] or t in ['TP','NH3-N'] else 3
                        v=r['Metrics'][k];cells.append(f"{v['Mean']:.{d}f} ± {v['SD']:.{d}f}")
                    lines.append('| '+' | '.join(['NH₃–N' if t=='NH3-N' else t,'常规' if state=='Regular' else '高负荷',model,str(r['N']),*cells])+' |')
        (OUT/f'Q{round(q*100)}性能表.md').write_text('\n'.join(lines)+'\n',encoding='utf-8')
        print('\nQ'+str(round(q*100))+'\n'+'\n'.join(lines))
    print('ORIGIN_COUNTS',thresholds)
    print('COUNTS',counts)
    for path,sha in HASHES.items():assert hashlib.sha256(Path(path).read_bytes()).hexdigest()==sha
    write('核验记录.json',dict(Passed=True,No_training=True,No_new_inference=True,Input_hashes_unchanged=True,Input_hashes=HASHES,
        Normal_plus_high_equals_complete_case_valid_pairs=True,Summary_N_counts_unique_origins=True,
        Regular_plus_high_sample_counts_reconcile=True,MAE_and_SSE_reconcile_each_horizon_seed=True,
        Same_masks_for_models_and_seeds=True,No_test_based_threshold_selection=True))

if __name__=='__main__':main()
