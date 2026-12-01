from pathlib import Path
import hashlib, json
import numpy as np
import pandas as pd

OUT=Path(__file__).resolve().parent
ROOT=OUT.parent
PROJECT=Path('D:/pc/pythonProject/污水加药量预测_2022-2024/WWTP_V2_72_8_20_Causal')
targets={'出水_COD':'COD','出水_总氮':'TN','出水_总磷':'TP','出水_氨氮':'NH₃–N'}
paths=[PROJECT/'26_multi_target_baselines/horizons.csv',ROOT/'Interpretability_20261021/cohorts.npz',PROJECT/'01_causal_processing/hourly_after_v2.parquet',ROOT/'source_data/S05_benchmark_seed.csv',PROJECT/'83_saved_combined_linear_comparison/full_H1_H24.csv']
old=pd.read_csv(paths[0]);old=old[old.Model.eq('Persistence')].copy()
assert len(old)==96 and not old.duplicated(['Target','Horizon']).any()
cohort=np.load(paths[1]);hourly=pd.read_parquet(paths[2])
last=hourly[list(targets)].to_numpy(np.float32)[cohort['origins']]
assert np.isfinite(last).all() and len(last)==3171
rows=[]
for j,(original,target) in enumerate(targets.items()):
    for h in range(24):
        valid=cohort['mask'][:,h,j]
        y=cohort['truth'][valid,h,j].astype(np.float64)
        pred=last[valid,j].astype(np.float64)
        err=pred-y
        mae=np.abs(err).mean();rmse=np.sqrt(np.square(err).mean())
        r2=1-np.square(err).sum()/np.square(y-y.mean()).sum()
        ref=old[(old.Target==original)&(old.Horizon==h+1)].iloc[0]
        assert valid.sum()==ref.N
        np.testing.assert_allclose([r2,mae,rmse],[ref.R2,ref.MAE,ref.RMSE],rtol=2e-6,atol=2e-7)
        rows.append(dict(Target=target,Horizon=h+1,N=int(valid.sum()),R2=r2,MAE=mae,RMSE=rmse,nRMSE=rmse/cohort['scale'][j]))
detail=pd.DataFrame(rows)
detail.to_csv(OUT/'Persistence_H1至H24逐小时结果.csv',index=False,encoding='utf-8-sig')
summary=detail.groupby('Target',sort=False)[['R2','MAE','RMSE','nRMSE']].mean().reset_index()
summary.to_csv(OUT/'Persistence_H1至H24平均结果.csv',index=False,encoding='utf-8-sig')

bench=pd.read_csv(paths[3]);bench['Target']=bench.Target.replace({'AN':'NH₃–N'})
bench=bench[bench.Model.isin(['LLF-former','PatchTST'])].copy()
assert bench.groupby(['Target','Horizon']).N.nunique().eq(1).all()
for row in detail.itertuples():
    assert bench[(bench.Target==row.Target)&(bench.Horizon==row.Horizon)].N.eq(row.N).all()
comparison=[];wins=[]
for model,grp in bench.groupby('Model',sort=False):
    per=grp.groupby(['Target','Seed'])[['R²','MAE','RMSE','RMSE_z']].mean()
    agg=per.groupby('Target').agg(['mean','std'])
    for target in targets.values():
        baseline=summary[summary.Target.eq(target)].iloc[0]
        record=dict(Target=target,Model=model,Persistence_RMSE=baseline.RMSE)
        for metric,column in [('R2','R²'),('MAE','MAE'),('RMSE','RMSE'),('nRMSE','RMSE_z')]:
            record[metric+'_mean']=agg.loc[target,(column,'mean')]
            record[metric+'_SD']=agg.loc[target,(column,'std')]
        record['RMSE_reduction_vs_Persistence_pct']=100*(1-record['RMSE_mean']/baseline.RMSE)
        comparison.append(record)
        curve=grp[grp.Target.eq(target)].groupby('Horizon')[['R²','MAE','RMSE']].mean()
        base=detail[detail.Target.eq(target)].set_index('Horizon')
        good=curve.index[curve.RMSE<base.RMSE].tolist()
        bad=curve.index[curve.RMSE>=base.RMSE].tolist()
        wins.append(dict(Model=model,Target=target,RMSE_better_horizons=good,RMSE_not_better_horizons=bad))
comparison=pd.DataFrame(comparison)
comparison.to_csv(OUT/'LLF及PatchTST相对Persistence比较.csv',index=False,encoding='utf-8-sig')
audit=dict(Plant='Primary plant: Dalate Banner',Forecast_origins=3171,Targets=4,Horizons=24,
           Definition='Forecast all future horizons using the final target value in the same causally processed input window.',
           Label_mask='Same genuine screened target masks as manuscript benchmark; labels not imputed.',
           nRMSE='Per-target RMSE / frozen training-target SD; no percentage.',
           Averaging='Calculate each horizon separately, then arithmetic mean H1-H24; learned model metrics averaged within seed, then mean/sample SD across seeds.',
           Persistence_seed_variability='None: deterministic baseline; not reported as five-seed SD.',
           Recomputed_against_original_cache=True,New_training=False,RMSE_horizon_comparisons=wins,
           Source_SHA256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths})
(OUT/'核查记录.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2),encoding='utf-8')
print('H1-H24 mean\n'+summary.to_string(index=False))
print('\nComparator summary\n'+comparison[['Target','Model','RMSE_mean','RMSE_reduction_vs_Persistence_pct']].to_string(index=False))
print('\nHorizon wins\n'+json.dumps(wins,ensure_ascii=False))
print('\nH1/H6/H12/H24\n'+detail[detail.Horizon.isin([1,6,12,24])].to_string(index=False))
print('\nFull horizon R2 and RMSE\n'+detail.pivot(index='Horizon',columns='Target',values=['R2','RMSE']).to_string())
