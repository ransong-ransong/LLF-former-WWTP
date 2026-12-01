"""Frozen-model Lag routing diagnostics, matched spectra and robustness tables."""
from pathlib import Path
import hashlib,json,sys,time,traceback
import numpy as np
import pandas as pd
import torch
from scipy.stats import spearmanr

OUT=Path(__file__).resolve().parent
PAPER=OUT.parent
PROJECT=Path(r'D:/pc/pythonProject/污水加药量预测_2022-2024/WWTP_V2_72_8_20_Causal')
sys.path.insert(0,str(PROJECT))
import run_combined_linear_shortcut as S
V=S.V
SEEDS=[2,12,22,32,42]
TARGETS=['COD','TN','TP','NH3-N']
VARS=['CODin','NH3in','Qin','CODout','NH3out','TNout','TPout','pHavg','pHmax','pHmin','Qout']
MAP={'出水_COD':'COD','出水_总氮':'TN','出水_总磷':'TP','出水_氨氮':'NH3-N'}
HASHES={}

def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def write(n,obj):(OUT/n).write_text(json.dumps(obj,ensure_ascii=False,indent=2,default=lambda v:v.item() if isinstance(v,np.generic) else str(v)),encoding='utf-8')
def csv(n,obj):pd.DataFrame(obj).to_csv(OUT/n,index=False,encoding='utf-8-sig')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def capture(p,expected=None):
    h=sha(p)
    if expected:assert h==expected,str(p)
    HASHES[str(p)]=h
def progress(stage,**kw):
    print(stage,kw,flush=True);write('progress.json',dict(Stage=stage,**kw))


def context():
    torch.set_num_threads(4);torch.set_grad_enabled(False)
    capture(__file__)
    spec=read(PROJECT/'83_saved_combined_linear_comparison/selected_configuration.json')
    previous=read(PROJECT/'87_llf_matched_ablation/manifest.json')
    for section in ['Source_hashes','Reference_hashes']:
        for p,h in previous[section].items():capture(p,h)
    for r in spec['Checkpoints']:
        capture(r['Checkpoint'],r['Checkpoint_SHA256']);capture(r['Prediction'],r['Prediction_SHA256'])
    for f in ['82_combined_linear_sensitivity/full_H1_H24.csv','82_combined_linear_sensitivity/plan.json','79_baseline_earlystop100_comparison/results.json']:
        capture(PROJECT/f)
    V.REFS={r['Model']:r for r in read(PROJECT/'29_innovation_research/retained_models.json')['Retained_models']}
    V.OUT=OUT;V.activate('PatchTST')
    ss,mu=V.scales()
    assert {k:len(b['x']) for k,b in V.RAW.items()}==dict(train=12330,validation=1187,test=3171)
    np.savez(OUT/'cohort.npz',truth=V.RAW['test']['y'],mask=V.RAW['test']['mask'],origins=V.RAW['test']['anchor_pos'],scale=ss,mean=mu)
    write('plan.json',dict(Material_passport=dict(Date='2026-10-21',Mode='inference and saved-prediction analysis',Model='frozen final LLF-former'),No_training=True,No_optimizer=True,Seeds=SEEDS,
        Lag='static target-variable-nominal-token-lag softmax; frozen feature-contribution removal with original weights, projection bias and all other contributions retained; no renormalization; not process causality or hydraulic residence time',
        Spectra='per target identical complete-real-label 24h windows; orthonormal rFFT; spectra not stitched across forecast origins; complete-cohort metrics reported separately',
        Spectral_bands=dict(DC=[0],Low=[1,2],Mid=[3,4,5,6],High=[7,8,9,10,11,12]),
        Sensitivity='existing 27x5 full factorial; per-seed equal-horizon average; marginalize other factors within seed before sampleSD; R²/MAE/RMSE/nRMSE=RMSE/Train SD; no raw-unit cross-target error averages',
        Randomness='same-seed full minus comparator R²; comparator minus full error metrics; positive favors full; descriptive sampleSD, no n5 p<.05 claims',
        Review_risks=['historically reused development Test and Test-selected full configuration','encoded token positions use global attention, not isolated raw-hour lags','frozen intervention not retrained ablation','complete label spectral cohort differs original horizon masks','spectral bins, windows and horizons are not independent events']))
    write('source_hashes_before.json',HASHES)
    return spec,ss,mu


def parameter_hash(net):
    h=hashlib.sha256()
    for k,v in net.state_dict().items():h.update(k.encode());h.update(v.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def lag_analysis(spec,ss,mu):
    checks=[]
    for record in spec['Checkpoints']:
        seed=record['Seed'];done=OUT/f'lag_done_seed{seed}.json'
        if done.exists():
            assert read(done)['Checkpoint_SHA256']==record['Checkpoint_SHA256'];checks.append(read(done));continue
        progress('Lag inference',Seed=seed)
        net=S.create('Combined_Linear').eval()
        cp=torch.load(record['Checkpoint'],map_location='cuda',weights_only=False)
        assert cp['Identity']['Seed']==seed and cp['Epoch']==record['Selected_epoch']
        net.load_state_dict(cp['state_dict']);before=parameter_hash(net)
        layer=net.combined.base.core.head[0].interaction
        step=net.combined.base.core.head[0].step
        assert step==3 and tuple(layer.lag_hours)==(0,3,6,12)
        weights=layer.bias.flatten(-2).softmax(-1).reshape(4,10,4).detach().cpu().numpy()
        aux=layer.aux.detach().cpu().numpy();wr=[]
        for j,t in enumerate(TARGETS):
            for a,v in enumerate(aux[j]):
                for k,h in enumerate(layer.lag_hours):wr.append(dict(Seed=seed,Target=t,Variable=VARS[v],Variable_index=int(v),Lag_hours=h,Weight=float(weights[j,a,k])))
        csv(f'lag_weights_seed{seed}.csv',wr)
        for split,name in [('validation','validation_prediction.npy'),('test','prediction.npy')]:
            got=V.predict(net,V.RAW[split])*ss+mu
            np.testing.assert_array_equal(got,np.load(Path(record['Prediction']).parent/name))
        baseline=np.load(record['Prediction'])
        # Use named target lookup because pandas group order need not equal output order.
        bm=V.E.horizon_metrics(V.RAW['test'],baseline).groupby('Target').RMSE.mean().to_dict()
        state=dict(variable=None,lag=None,active=False)
        observed_tokens=[]
        def hook(module,args,out):
            features=args[0];p=features.shape[2]
            if not observed_tokens:observed_tokens.append(p)
            if not state['active']:return out
            k=state['lag'];offset=module.lag_hours[k]/step
            assert offset.is_integer() and offset<=p-1
            values=features[:,module.aux,:, :][:,:,:,p-1-int(offset),:]
            query=features[:,module.targets,-1]
            wk=module.bias.flatten(-2).softmax(-1).reshape(4,10,4)[:,:,k]
            if state['variable'] is not None:wk=wk*(module.aux==state['variable'])
            mixed=(wk[None,:,:,None]*(values-query[:,:,None,:])).sum(2)
            # Do not remove the projection bias or renormalize remaining routes.
            delta=torch.nn.functional.linear(mixed,module.projection.weight,None)
            profile=torch.arange(1,p+1,device=features.device,dtype=features.dtype)/p
            result=out.clone();result[:,module.targets]-=delta[:,:,None,:]*profile[None,None,:,None]
            return result
        handle=layer.register_forward_hook(hook)
        np.testing.assert_array_equal(V.predict(net,V.RAW['test'])*ss+mu,baseline)
        effects=[];lag_effects=[]
        try:
            for variable in [None,*range(11)]:
                for k,h in enumerate(layer.lag_hours):
                    state.update(variable=variable,lag=k,active=True)
                    pred=V.predict(net,V.RAW['test'])*ss+mu
                    metrics=V.E.horizon_metrics(V.RAW['test'],pred).groupby('Target').RMSE.mean().to_dict()
                    for j,t in enumerate(TARGETS):
                        if variable==V.E.INDEX[j]:
                            np.testing.assert_allclose(pred[:,:,j],baseline[:,:,j],rtol=0,atol=0);continue
                        row=dict(Seed=seed,Target=t,Lag_hours=h,Variable='ALL' if variable is None else VARS[variable],Delta_RMSE=float(metrics[V.E.TARGETS[j]]-bm[V.E.TARGETS[j]]),Delta_nRMSE=float((metrics[V.E.TARGETS[j]]-bm[V.E.TARGETS[j]])/ss[j]),Mean_abs_output_change_z=float(np.abs(pred[:,:,j]-baseline[:,:,j]).mean()/ss[j]))
                        (lag_effects if variable is None else effects).append(row)
            state['active']=False
            np.testing.assert_array_equal(V.predict(net,V.RAW['test'])*ss+mu,baseline)
        finally:handle.remove()
        assert before==parameter_hash(net)
        assert observed_tokens==[8]
        csv(f'lag_effects_seed{seed}.csv',effects);csv(f'lag_marginal_seed{seed}.csv',lag_effects)
        check=dict(Seed=seed,Checkpoint_SHA256=record['Checkpoint_SHA256'],Val_Test_bitwise_replay=True,Noop_hook_bitwise=True,Parameters_unchanged=True,Tokens=8,Step_hours=step,Passed=True)
        write(done.name,check);checks.append(check)
        del net,cp;torch.cuda.empty_cache()
    weights=pd.concat([pd.read_csv(OUT/f'lag_weights_seed{s}.csv') for s in SEEDS],ignore_index=True)
    effects=pd.concat([pd.read_csv(OUT/f'lag_effects_seed{s}.csv') for s in SEEDS],ignore_index=True)
    lag=pd.concat([pd.read_csv(OUT/f'lag_marginal_seed{s}.csv') for s in SEEDS],ignore_index=True)
    csv('lag_weights_per_seed.csv',weights);csv('lag_effects_per_seed.csv',effects);csv('lag_marginal_per_seed.csv',lag)
    joined=weights.merge(effects,on=['Seed','Target','Variable','Lag_hours'],validate='one_to_one')
    cor=[]
    for (seed,t),d in joined.groupby(['Seed','Target']):
        cor.append(dict(Seed=seed,Target=t,Weight_response_Spearman=float(spearmanr(d.Weight,d.Mean_abs_output_change_z).statistic),Weight_error_Spearman=float(spearmanr(d.Weight,d.Delta_nRMSE).statistic)))
    csv('lag_weight_response_per_seed.csv',cor)
    write('lag_inference_audit.json',dict(Passed=True,Checks=checks,No_training=True,No_gradients=True,Interventions_per_seed=48,Nominal_lags=[0,3,6,12],No_weight_renormalization=True))


def spectra(ss,mu):
    truth=V.RAW['test']['y'];mask=V.RAW['test']['mask'];rows=[];bands=[];cohorts=[];time_rows=[];max_parseval=0.
    full_records=read(PROJECT/'87_llf_matched_ablation/reuse_map.json')
    new_records=read(PROJECT/'87_llf_matched_ablation/results.json')
    patch_records=read(PROJECT/'79_baseline_earlystop100_comparison/results.json')
    for seed in SEEDS:
        sources={'LLF-former':next(r for r in full_records if r['Ablation']=='LLF-former' and r['Seed']==seed),'w/o FreDF':next(r for r in new_records if r['Config_id']=='wo_FreDF' and r['Seed']==seed),'PatchTST':next(r for r in patch_records if r['Model']=='PatchTST' and r['Seed']==seed)}
        for model,record in sources.items():
            p=Path(record['Path'])/'prediction.npy';capture(p);pred=np.load(p)
            assert pred.shape==truth.shape==(3171,24,4)
            for j,t in enumerate(TARGETS):
                take=mask[:,:,j].all(1);assert int(take.sum())>0
                y=(truth[take,:,j]-mu[j])/ss[j];a=(pred[take,:,j]-mu[j])/ss[j]
                fy=np.fft.rfft(y,axis=1,norm='ortho');fa=np.fft.rfft(a,axis=1,norm='ortho')
                diff=fa-fy;hermitian=np.array([1]+[2]*11+[1])
                discrepancy=abs(np.mean(np.sum(abs(diff)**2*hermitian,axis=1)/24)-np.mean((a-y)**2))
                max_parseval=max(max_parseval,float(discrepancy));assert discrepancy<1e-12
                if seed==2 and model=='LLF-former':cohorts.append(dict(Target=t,N_complete=int(take.sum()),N_original=3171))
                for k in range(13):
                    rows.append(dict(Model=model,Seed=seed,Target=t,Bin=k,Cycles_per_24h=k,Period_h=np.nan if k==0 else 24/k,N=int(take.sum()),Amplitude=float(abs(fa[:,k]).mean()),Observed_amplitude=float(abs(fy[:,k]).mean()),Complex_error=float(abs(diff[:,k]).mean()),Amplitude_error=float(abs(abs(fa[:,k])-abs(fy[:,k])).mean()),Spectral_MSE_contribution=float((abs(diff[:,k])**2*hermitian[k]/24).mean())))
                for label,bins in [('DC',[0]),('Low',[1,2]),('Mid',[3,4,5,6]),('High',list(range(7,13)))]:
                    bands.append(dict(Model=model,Seed=seed,Target=t,Band=label,Complex_error=float(abs(diff[:,bins]).mean()),MSE_contribution=float((abs(diff[:,bins])**2*hermitian[bins]/24).sum(1).mean())))
                err=(pred[take,:,j]-truth[take,:,j])
                time_rows.append(dict(Model=model,Seed=seed,Target=t,N=int(take.sum()),RMSE_complete=float(np.sqrt((err**2).mean())),MAE_complete=float(abs(err).mean()),nRMSE_complete=float(np.sqrt((err**2).mean())/ss[j])))
    csv('spectra_per_seed.csv',rows);csv('spectral_bands_per_seed.csv',bands);csv('spectral_common_cohorts.csv',cohorts);csv('spectral_cohort_time_metrics.csv',time_rows)
    write('spectral_audit.json',dict(Passed=True,Parseval_max_abs_difference=max_parseval,Same_complete_label_cohort_per_pollutant=True,No_stitching=True,No_target_imputation=True,Normalization='ortho rFFT of Train-standardized sequences; complex error includes DC; amplitude figure omits DC; equivalent training-frequency error is sqrt24 times displayed error'))


def robustness(ss):
    data=pd.read_csv(PROJECT/'82_combined_linear_sensitivity/full_H1_H24.csv')
    assert len(data)==27*5*4*24
    data['Target']=data.Target.map(MAP);data['nRMSE']=data.RMSE/data.Target.map(dict(zip(TARGETS,ss)))
    data=data.rename(columns={'R2':'R²'})
    metrics=['R²','MAE','RMSE','nRMSE']
    per=data.groupby(['Config_id','Seed','Target','Linear_weight_decay','Frequency_lambda','Max_lag_hours'])[metrics].mean().reset_index()
    csv('sensitivity_config_per_seed.csv',per)
    factors={'Linear_weight_decay':[1e-5,1e-4,1e-3],'Frequency_lambda':[.1,.3,.5],'Max_lag_hours':[6,12,18]}
    parts=[]
    for factor,levels in factors.items():
        a=per.groupby(['Seed','Target',factor])[metrics].mean().reset_index().rename(columns={factor:'Level'})
        a['Factor']=factor;parts.append(a)
    marginal=pd.concat(parts,ignore_index=True);csv('sensitivity_marginal_per_seed.csv',marginal)
    summary=marginal.groupby(['Factor','Level','Target'])[metrics].agg(['mean','std','count']);summary.columns=['_'.join(c) for c in summary.columns];csv('sensitivity_marginal_mean_SD.csv',summary.reset_index())
    a=pd.read_csv(PROJECT/'87_llf_matched_ablation/full_H1_H24.csv').rename(columns={'R2':'R²'})
    a['Target']=a.Target.map(MAP);a['Model']=a.Model.replace({'wo_Lag':'w/o Lag','wo_FreDF':'w/o FreDF','wo_Linear':'w/o Linear'})
    b=pd.read_csv(PROJECT/'83_saved_combined_linear_comparison/full_H1_H24.csv');b=b[b.Model=='PatchTST'].copy();b['Target']=b.Target.map(MAP);b['nRMSE']=b.RMSE/b.Train_scale;b=b.rename(columns={'R2':'R²'})
    a=pd.concat([a,b],ignore_index=True);assert a.groupby(['Model','Seed','Target']).size().eq(24).all()
    assert a.groupby(['Target','Horizon']).N.nunique().eq(1).all()
    seed=a.groupby(['Model','Seed','Target'])[metrics].mean().reset_index();csv('models_per_seed_24h.csv',seed)
    full=seed[seed.Model=='LLF-former'].drop(columns='Model')
    paired=seed[seed.Model!='LLF-former'].merge(full,on=['Seed','Target'],suffixes=('','_full'),validate='many_to_one')
    for m in metrics:paired['Gain_'+m]=paired[m+'_full']-paired[m] if m=='R²' else paired[m]-paired[m+'_full']
    csv('paired_seed_gains.csv',paired)
    write('robustness_audit.json',dict(Passed=True,Configurations=27,Seeds=SEEDS,Complete_fits=135,Metrics=metrics,Marginalization='other factors averaged within each seed before mean/sampleSD',No_retuning=True,No_cross_target_raw_error_averaging=True))


def main():
    OUT.mkdir(exist_ok=True);start=time.perf_counter()
    spec,ss,mu=context();lag_analysis(spec,ss,mu);progress('Spectral and robustness summaries');spectra(ss,mu);robustness(ss)
    for p,h in HASHES.items():assert sha(p)==h,p
    write('source_hashes_after.json',HASHES)
    write('analysis_complete.json',dict(Complete=True,No_training=True,Weights_data_and_sources_unchanged=True,Elapsed_s=time.perf_counter()-start))
    progress('Analysis complete',Elapsed_s=round(time.perf_counter()-start,2))

if __name__=='__main__':
    try:main()
    except BaseException:
        write('failure.json',dict(Traceback=traceback.format_exc()));raise
