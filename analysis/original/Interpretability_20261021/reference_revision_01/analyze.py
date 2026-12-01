"""Frozen LLF-former interpretation: inference and saved-array analysis only."""
from pathlib import Path
import argparse, hashlib, json, sys, time, traceback
import numpy as np
import pandas as pd
import torch
from sklearn.neighbors import NearestNeighbors

OUT=Path(__file__).resolve().parent
ROOT=Path('D:/pc/pythonProject/污水加药量预测_2022-2024/WWTP_V2_72_8_20_Causal')
sys.path.insert(0,str(ROOT))
import run_combined_linear_shortcut as S
V=S.V
TARGETS=['COD','TN','TP','NH3-N'];SEEDS=[2,12,22,32,42]
VARIABLES=[('Influent COD',[0]),('Influent NH3-N',[1]),('Influent flow',[2]),
 ('Effluent COD',[3]),('Effluent NH3-N',[4]),('Effluent TN',[5]),('Effluent TP',[6]),
 ('Effluent pH (joint)',[7,8,9]),('Effluent flow',[10])]
BLOCKS=[('18-24 h',0,6),('12-18 h',6,12),('6-12 h',12,18),('0-6 h',18,24)]
HASHES={};START=time.perf_counter()

def read(p):return json.loads(Path(p).read_text(encoding='utf-8-sig'))
def write(n,x):
    (OUT/n).write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False,
      default=lambda v:v.item() if isinstance(v,np.generic) else str(v)),encoding='utf-8')
def csv(n,x):pd.DataFrame(x).to_csv(OUT/n,index=False,encoding='utf-8-sig')
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def capture(p,expected=None):
    h=sha(p)
    if expected is not None:assert h==expected,str(p)
    HASHES[str(p)]=h
def progress(phase,**kw):
    print(phase,kw,flush=True);write('progress.json',dict(Phase=phase,Elapsed_s=time.perf_counter()-START,**kw))

def context():
    torch.set_num_threads(4);torch.set_grad_enabled(False)
    cfg=read(ROOT/'83_saved_combined_linear_comparison/selected_configuration.json')
    for p,h in cfg['Model_sources'].items():capture(p,h)
    for r in cfg['Checkpoints']:
        capture(r['Checkpoint'],r['Checkpoint_SHA256']);capture(r['Prediction'],r['Prediction_SHA256'])
    capture(ROOT/'83_saved_combined_linear_comparison/selected_configuration.json')
    for p in ['00_data_split/split_manifest.json','01_causal_processing/hourly_after_v2.parquet',
              '29_innovation_research/retained_models.json']:capture(ROOT/p)
    V.REFS={r['Model']:r for r in read(ROOT/'29_innovation_research/retained_models.json')['Retained_models']}
    V.RAW,V.XS,V.YS=V.S.J.data(24)
    assert {k:len(b['x']) for k,b in V.RAW.items()}=={'train':12330,'validation':1187,'test':3171}
    ss,mu=V.scales();before,after,splits=V.E.hourly()
    raw=before[list(V.E.TARGETS)].to_numpy(float);end=splits['train']['end_pos_exclusive']
    thresholds=[]
    for j in range(4):
        a=raw[:end,j];d=np.diff(a);thresholds.append((np.nanquantile(a,.95),np.nanquantile(abs(d),.90)))
    states=np.empty((3171,4),dtype='<U12')
    for j,col in enumerate(V.E.INDEX):
        a=V.RAW['test']['x'][:,:,col];delta=a[:,-1]-a[:,-2];hi,change=thresholds[j]
        states[:,j]=np.where(delta>change,'rising',np.where(delta< -change,'falling',np.where(a[:,-1]>hi,'high_other','stable')))
    groups={}
    for j,col in enumerate(V.E.INDEX):
        groups[(j,'Target history')]=(col,)
        groups[(j,'Other effluent targets')]=tuple(i for i in V.E.INDEX if i!=col)
        groups[(j,'Influent quality/flow')]=(0,1,2)
        groups[(j,'Effluent pH/flow')]=(7,8,9,10)
    rng=np.random.default_rng(20261021)
    # Equal-sized ordered-index strata; weights retain the full origin distribution.
    bins=np.array_split(np.arange(3171),96)
    sample=np.array([rng.choice(b) for b in bins]);weights=np.array([len(b)/3171 for b in bins])
    np.savez(OUT/'cohorts.npz',origins=V.RAW['test']['anchor_pos'],truth=V.RAW['test']['y'],
       mask=V.RAW['test']['mask'],states=states,sample_index=sample,sample_weight=weights,scale=ss,mean=mu)
    write('plan.json',dict(Material_passport=dict(Mode='inference-only',Version='1.0',Date='2026-10-21'),
      No_training=True,Seeds=SEEDS,Model='frozen saved LLF-former',Parameters=84688,
      Data='V2; original cohorts, scalers, inputs, masks unchanged',Test_role='historical development Test',
      Common_sample='H17/H24 intersection per target; also all24 intersection; original results retained',
      Branch='same forward hooks; physical correction=standardized correction*Train target SD; no mean offset',
      States='origin-only last-hour change using genuine Train abs-difference Q90, and Train level Q95; mutually exclusive rising/falling/high_other/stable',
      Information_groups={TARGETS[j]+':'+g:list(c) for (j,g),c in groups.items()},
      Perturbation='all3171 origins; full24h blocks; 3 Train donors matched on unperturbed-channel summaries; no independent-hour shuffling',
      SHAP=dict(Method='Monte Carlo permutation Shapley of36 disjoint variable/block groups',
        Variables=VARIABLES,Blocks=BLOCKS,Origins=96,Sampling='one random origin from each ordered-index stratum, weighted by stratum size',
        Permutations=16,References='Train nearest32 in mean/last/slope standardized summaries; donor pool fixed per explained origin',
        Estimand='matched-reference replacement game; not conditional or causal SHAP',
        Sensitivity='32 spread origins; marginal Train references,8 permutations; plus8-vs16 permutation convergence',
        Missing_labels='predictions explained without labels; error checks only on real masks',
        Fidelity='same-size high/low/random groups; separate output displacement and label error changes'),
      Statistics='target-specific physical units; horizon metrics averaged within target then seed; sampleSD ddof1; MSE decomposition moments ddof0; no window-independent p-values',
      Selection='no checkpoint, hyperparameter or seed reselection',
      Non_goals='no new fits, no causal process inference, no external generalization claim'))
    write('source_hashes_before.json',HASHES)
    return cfg,ss,mu,states,groups,sample,weights,raw,before

def load_model(r):
    cp=torch.load(r['Checkpoint'],weights_only=False,map_location='cpu')
    assert cp['Epoch']==r['Selected_epoch']
    net=S.create('Combined_Linear').eval();net.load_state_dict(cp['state_dict'])
    # Preserve original requires_grad flags: changing them selects a different
    # attention inference kernel. All forward calls still run under no_grad.
    assert sum(p.numel() for p in net.parameters())==84688
    return net

def predict(net,x,components=False):
    values=[];mains=[];corrections=[];handles=[];cache={}
    if components:
        handles=[net.combined.register_forward_hook(lambda m,a,o:cache.update(main=o)),
                 net.temporal.register_forward_hook(lambda m,a,o:cache.update(correction=o.transpose(1,2)))]
    try:
        with torch.no_grad():
            for k in range(0,len(x),64):
                out=net(torch.from_numpy(x[k:k+64]).cuda())
                values.append(out.cpu().numpy())
                if components:
                    torch.testing.assert_close(out,cache['main']+cache['correction'],rtol=0,atol=0)
                    mains.append(cache['main'].cpu().numpy());corrections.append(cache['correction'].cpu().numpy())
    finally:
        for h in handles:h.remove()
    p=np.concatenate(values).astype(float)
    return (p,np.concatenate(mains).astype(float),np.concatenate(corrections).astype(float)) if components else p

def metrics(y,p):
    e=p-y;mean=float(y.mean());v=float(np.var(y));mse=float(np.mean(e*e))
    return dict(N=len(y),R2=1-mse/v if v>0 else np.nan,MAE=float(np.mean(abs(e))),RMSE=float(np.sqrt(mse)),
      RMAE_pct=float(100*np.mean(abs(e))/mean) if mean!=0 else np.nan,
      RRMSE_pct=float(100*np.sqrt(mse)/mean) if mean!=0 else np.nan)

def moments(y,p):
    cov=float(np.mean((y-y.mean())*(p-p.mean())))
    d=dict(Bias2=float((p.mean()-y.mean())**2),Prediction_variance=float(np.var(p)),
      Truth_variance=float(np.var(y)),Covariance=cov,Truth_mean=float(y.mean()),Prediction_mean=float(p.mean()))
    actual=float(np.mean((p-y)**2));recon=d['Bias2']+d['Prediction_variance']+d['Truth_variance']-2*cov
    assert np.isclose(actual,recon,rtol=1e-10,atol=1e-12)
    return dict(d,MSE=actual,Decomposition_residual=actual-recon)

def summaries(name,frame,keys,cols):
    a=frame.groupby(keys,sort=False)[cols].agg(['mean','std','count']);a.columns=['_'.join(c) for c in a.columns]
    csv(name,a.reset_index())

def summary_features(x):return np.concatenate([x.mean(1),x[:,-1],x[:,-1]-x[:,0]],axis=1)

def donors_for(columns,n=3):
    train=V.RAW['train']['x_scaled'];test=V.RAW['test']['x_scaled']
    remain=[c for c in range(11) if c not in columns]
    a=summary_features(train[:,:,remain]);b=summary_features(test[:,:,remain]);sd=a.std(0);sd[sd<1e-6]=1
    knn=NearestNeighbors(n_neighbors=32,n_jobs=1).fit(a/sd)
    distances,indices=knn.kneighbors(b/sd)
    rng=np.random.default_rng(730+sum(2**c for c in columns))
    chosen=np.stack([indices[np.arange(len(b)),rng.integers(0,32,len(b))] for _ in range(n)])
    return chosen,distances[:,0]

def phase1(cfg,ss,mu,states,groups,*_):
    test=V.RAW['test'];y=test['y'].astype(float);mask=test['mask'];x=test['x_scaled'];tr=V.RAW['train']['x_scaled']
    persistence=np.repeat(test['x'][:,-1,V.E.INDEX][:,None,:],24,1).astype(float)
    unique=list(dict.fromkeys(groups.values()));donors={c:donors_for(c)[0] for c in unique}
    np.savez(OUT/'information_donors.npz',**{','.join(map(str,c)):v for c,v in donors.items()})
    audits=[]
    for r in cfg['Checkpoints']:
        seed=r['Seed'];dest=OUT/f'seed{seed}';dest.mkdir(exist_ok=True)
        if (dest/'phase1_complete.json').exists():
            audits.append(read(dest/'phase1_complete.json'));continue
        progress('phase1',Seed=seed,Task='full Validation/Test replay and branch decomposition')
        net=load_model(r);p,main,corr=predict(net,x,True)
        physical=p*ss+mu;main=main*ss+mu;corr=corr*ss
        np.testing.assert_allclose(physical,main+corr,rtol=1e-6,atol=1e-6)
        np.testing.assert_array_equal(physical,np.load(r['Prediction']))
        vp=predict(net,V.RAW['validation']['x_scaled'])*ss+mu
        saved_val=Path(r['Prediction']).parent/'validation_prediction.npy';capture(saved_val)
        np.testing.assert_array_equal(vp,np.load(saved_val))
        np.savez_compressed(dest/'branch_predictions.npz',prediction=physical,main=main,correction=corr)
        rows=[];branches=[]
        for j,t in enumerate(TARGETS):
            common=mask[:,16,j]&mask[:,23,j];all24=mask[:,:,j].all(1)
            for h in range(24):
                for cohort,extra in [('original',np.ones(len(x),bool)),('common_H17_H24',common),('common_all24',all24)]:
                    m=mask[:,h,j]&extra
                    for method,pp in [('LLF-former',physical),('Persistence',persistence)]:
                        rows.append(dict(Seed=seed,Target=t,Horizon=h+1,Cohort=cohort,Model=method,
                             **metrics(y[m,h,j],pp[m,h,j]),**moments(y[m,h,j],pp[m,h,j])))
                for state in ['all','stable','rising','falling','high_other']:
                    m=mask[:,h,j] & ((states[:,j]==state) if state!='all' else True)
                    if not m.any():continue
                    yy=y[m,h,j];base=main[m,h,j];cc=corr[m,h,j];final=physical[m,h,j]
                    e=base-yy;delta=float(np.mean(e*e-(e+cc)**2))
                    np.testing.assert_allclose(delta,-2*np.mean(e*cc)-np.mean(cc**2),rtol=1e-6,atol=1e-8)
                    branches.append(dict(Seed=seed,Target=t,Horizon=h+1,State=state,N=int(m.sum()),
                      Delta_MSE=delta,Main_MSE=float(np.mean(e*e)),Final_MSE=float(np.mean((final-yy)**2)),
                      Main_MAE=float(np.mean(abs(e))),Final_MAE=float(np.mean(abs(final-yy))),
                      Main_RMSE=float(np.sqrt(np.mean(e*e))),Final_RMSE=float(np.sqrt(np.mean((final-yy)**2))),
                      Correction_mean=float(cc.mean()),Correction_abs_mean=float(abs(cc).mean()),
                      Helpful_fraction=float(np.mean(abs(e+cc)<abs(e))),Direction_correct_fraction=float(np.mean(e*cc<0)),
                      Cross_term=float(-2*np.mean(e*cc)),Correction_penalty=float(np.mean(cc**2))))
        csv(f'seed{seed}/common_moments.csv',rows);csv(f'seed{seed}/branch_metrics.csv',branches)
        csv(f'seed{seed}/linear_weights.csv',[dict(Seed=seed,Horizon=h+1,Historical_position=k-23,
          Weight=float(net.temporal.weight[h,k])) for h in range(24) for k in range(24)])
        a=[];noise=[]
        for ii,columns in enumerate(unique):
            relevant=[(j,g) for (j,g),c in groups.items() if c==columns]
            for rep,donor in enumerate(donors[columns]):
                z=x.copy();z[:,:,list(columns)]=tr[donor][:,:,list(columns)]
                changed=predict(net,z)*ss+mu
                for j,g in relevant:
                    for h in range(24):
                        m=mask[:,h,j];base=metrics(y[m,h,j],physical[m,h,j]);new=metrics(y[m,h,j],changed[m,h,j])
                        a.append(dict(Seed=seed,Target=TARGETS[j],Group=g,Donor_repeat=rep,Horizon=h+1,
                          **new,Delta_MAE=new['MAE']-base['MAE'],Delta_RMSE=new['RMSE']-base['RMSE'],
                          Delta_MSE=new['RMSE']**2-base['RMSE']**2,
                          Prediction_abs_change=float(np.mean(abs(changed[:,h,j]-physical[:,h,j])))))
                    for state in ['stable','rising','falling','high_other']:
                        for h in range(24):
                            m=mask[:,h,j]&(states[:,j]==state)
                            if m.any():noise.append(dict(Seed=seed,Target=TARGETS[j],Group=g,State=state,Donor_repeat=rep,Horizon=h+1,N=int(m.sum()),
                               Delta_MAE=float(np.mean(abs(changed[m,h,j]-y[m,h,j])-abs(physical[m,h,j]-y[m,h,j]))),
                               Delta_MSE=float(np.mean((changed[m,h,j]-y[m,h,j])**2-(physical[m,h,j]-y[m,h,j])**2)),
                               Prediction_abs_change=float(np.mean(abs(changed[m,h,j]-physical[m,h,j])))))
                progress('information perturbation',Seed=seed,Group=ii+1,Groups=len(unique),Repeat=rep+1)
        csv(f'seed{seed}/information_perturbation.csv',a);csv(f'seed{seed}/information_states.csv',noise)
        done=dict(Seed=seed,Validation_bitwise=True,Test_bitwise=True,Branch_reconstruction=True,No_optimizer_created=True,
          Selected_epoch=r['Selected_epoch'],Elapsed_s=time.perf_counter()-START)
        write(f'seed{seed}/phase1_complete.json',done);audits.append(done)
        del net;torch.cuda.empty_cache()
    for filename in ['common_moments','branch_metrics','linear_weights','information_perturbation','information_states']:
        csv(filename+'_per_seed.csv',pd.concat([pd.read_csv(OUT/f'seed{s}/{filename}.csv') for s in SEEDS],ignore_index=True))
    m=pd.read_csv(OUT/'common_moments_per_seed.csv')
    summaries('common_moments_mean_SD.csv',m,['Target','Horizon','Cohort','Model'],['N','R2','MAE','RMSE','RMAE_pct','RRMSE_pct','MSE','Bias2','Prediction_variance','Truth_variance','Covariance'])
    b=pd.read_csv(OUT/'branch_metrics_per_seed.csv')
    summaries('branch_mean_SD.csv',b,['Target','Horizon','State'],['Delta_MSE','Main_MAE','Final_MAE','Main_RMSE','Final_RMSE','Helpful_fraction','Direction_correct_fraction','Cross_term','Correction_penalty'])
    inf=pd.read_csv(OUT/'information_perturbation_per_seed.csv')
    inf=inf.groupby(['Seed','Target','Group','Horizon'],sort=False).mean(numeric_only=True).reset_index()
    csv('information_donor_mean_per_seed.csv',inf)
    summaries('information_mean_SD.csv',inf,['Target','Group','Horizon'],['Delta_MAE','Delta_RMSE','Delta_MSE','Prediction_abs_change'])
    write('phase1_complete.json',dict(Complete=True,Audits=audits,Elapsed_s=time.perf_counter()-START))

def shap_groups():
    return [(v,label,lo,hi,cols) for v,cols in VARIABLES for label,lo,hi in BLOCKS]

def permutation_shap(net,x,donor_pool,train,nperm,rng):
    groups=shap_groups();n=len(x);phi=np.zeros((n,36,24,4));half=np.zeros_like(phi);starts=[];ends=[]
    # One complete path per origin/reference/permutation, retaining full24h outputs.
    for i in range(n):
        origins=[];orders=[]
        for rep in range(nperm):
            order=rng.permutation(36);z=train[rng.choice(donor_pool[i])].copy();path=[z.copy()]
            for g in order:
                _,_,lo,hi,cols=groups[g];z[lo:hi,cols]=x[i][lo:hi,cols];path.append(z.copy())
            origins.extend(path);orders.append(order)
        output=predict(net,np.asarray(origins,np.float32)).reshape(nperm,37,24,4)
        difference=np.diff(output,axis=1)
        for rep,order in enumerate(orders):
            phi[i,order]+=difference[rep]/nperm
            if rep<nperm//2:half[i,order]+=difference[rep]/(nperm//2)
        starts.append(output[:,0].mean(0));ends.append(output[:,-1].mean(0))
        if (i+1)%16==0:progress('grouped permutation SHAP',Origin=i+1,Origins=n,Permutations=nperm)
    starts=np.array(starts);ends=np.array(ends)
    np.testing.assert_allclose(phi.sum(1),ends-starts,atol=2e-6,rtol=2e-5)
    return phi,starts,ends,half

def phase2(cfg,ss,mu,states,groups,sample,weights,*_):
    from scipy.stats import spearmanr
    x=V.RAW['test']['x_scaled'][sample];train=V.RAW['train']['x_scaled'];sg=shap_groups()
    a=summary_features(train);b=summary_features(x);sd=a.std(0);sd[sd<1e-6]=1
    distance,pool=NearestNeighbors(n_neighbors=32,n_jobs=1).fit(a/sd).kneighbors(b/sd)
    np.savez(OUT/'shap_design.npz',sample_index=sample,sample_weight=weights,matched_pool=pool,distance=distance)
    rows=[];fidelity=[];stability=[];coarse=[]
    for r in cfg['Checkpoints']:
        seed=r['Seed'];dest=OUT/f'seed{seed}';progress('phase2',Seed=seed)
        net=load_model(r)
        saved=dest/'grouped_shap.npz'
        if saved.exists():d=np.load(saved);phi=d['phi'];base=d['base'];end=d['end'];half=d['half']
        else:
            phi,base,end,half=permutation_shap(net,x,pool,train,16,np.random.default_rng(9601))
            np.savez_compressed(saved,phi=phi,base=base,end=end,half=half)
        phi=phi*ss;half=half*ss;base=base*ss+mu;end=end*ss+mu
        for gi,(v,lag,lo,hi,cols) in enumerate(sg):
            for j,t in enumerate(TARGETS):
                for h in range(24):rows.append(dict(Seed=seed,Variable=v,History=lag,Target=t,Horizon=h+1,
                    Mean_abs_SHAP=float(np.sum(weights*abs(phi[:,gi,h,j]))),Mean_signed_SHAP=float(np.sum(weights*phi[:,gi,h,j]))))
        # Compare matched reference against a marginal Train replacement game.
        sub=np.arange(0,96,3);alternative=dest/'grouped_shap_marginal.npz'
        if alternative.exists():alt=np.load(alternative)['phi']
        else:
            rr=np.random.default_rng(287);marginal=rr.integers(0,len(train),(len(sub),32))
            alt,ab,ae,_half=permutation_shap(net,x[sub],marginal,train,8,np.random.default_rng(9601))
            np.savez_compressed(alternative,phi=alt,base=ab,end=ae)
        alt=alt*ss
        for j,t in enumerate(TARGETS):
            for h in [0,5,11,16,23]:
                first=abs(phi[sub,:,:,j][:,:,h]).mean(0);second=abs(alt[:,:,:,j][:,:,h]).mean(0)
                stability.append(dict(Seed=seed,Target=t,Horizon=h+1,Comparison='matched_vs_marginal_reference',
                    Spearman=float(spearmanr(first,second).statistic),Top5_overlap=float(len(set(first.argsort()[-5:])&set(second.argsort()[-5:]))/5)))
                first=(abs(phi[:,:,h,j])*weights[:,None]).sum(0);second=(abs(half[:,:,h,j])*weights[:,None]).sum(0)
                stability.append(dict(Seed=seed,Target=t,Horizon=h+1,Comparison='permutations8_vs16',
                    Spearman=float(spearmanr(first,second).statistic),Top5_overlap=float(len(set(first.argsort()[-5:])&set(second.argsort()[-5:]))/5)))
        # Full sequence group removal preserves group size. Match results per origin.
        rr=np.random.default_rng(114)
        reference=train[pool[sub,0]]
        for j,t in enumerate(TARGETS):
            for h in [0,5,11,16,23]:
                score=abs(phi[sub,:,h,j]);order=score.argsort(1)
                for kind,chosen in [('high',order[:,-5:]),('low',order[:,:5]),
                                    ('random',np.array([rr.choice(36,5,replace=False) for _ in sub]))]:
                    z=x[sub].copy()
                    for ii,subset in enumerate(chosen):
                        for gi in subset:
                            _,_,lo,hi,cols=sg[gi];z[ii][lo:hi,cols]=reference[ii][lo:hi,cols]
                    new=predict(net,z)*ss+mu;original=end[sub]
                    yy=V.RAW['test']['y'][sample[sub],h,j].astype(float);valid=V.RAW['test']['mask'][sample[sub],h,j]
                    for ii,idx in enumerate(sub):
                        fidelity.append(dict(Seed=seed,Target=t,Horizon=h+1,Removal=kind,Test_index=int(sample[idx]),
                          Prediction_change=float(abs(new[ii,h,j]-original[ii,h,j])),Real_label=bool(valid[ii]),
                          Delta_absolute_error=float(abs(new[ii,h,j]-yy[ii])-abs(original[ii,h,j]-yy[ii])) if valid[ii] else np.nan))
        write(f'seed{seed}/phase2_complete.json',dict(Complete=True,Seed=seed,SHAP_efficiency_max_abs=float(abs(phi.sum(1)-(end-base)).max()),No_training=True))
        del net;torch.cuda.empty_cache()
    csv('grouped_SHAP_per_seed.csv',rows);csv('SHAP_reference_sensitivity.csv',stability);csv('SHAP_fidelity_per_origin.csv',fidelity)
    df=pd.DataFrame(rows);summaries('grouped_SHAP_mean_SD.csv',df,['Variable','History','Target','Horizon'],['Mean_abs_SHAP','Mean_signed_SHAP'])
    ff=pd.DataFrame(fidelity);f=ff.groupby(['Seed','Target','Horizon','Removal'],sort=False)[['Prediction_change','Delta_absolute_error']].mean().reset_index()
    csv('SHAP_fidelity_per_seed.csv',f);summaries('SHAP_fidelity_mean_SD.csv',f,['Target','Horizon','Removal'],['Prediction_change','Delta_absolute_error'])
    write('phase2_complete.json',dict(Complete=True,No_training=True,Elapsed_s=time.perf_counter()-START))

def main():
    OUT.mkdir(exist_ok=True);arg=argparse.ArgumentParser();arg.add_argument('--phase',choices=['1','2','all'],default='all');args=arg.parse_args()
    c=context()
    if args.phase in ['1','all']:phase1(*c)
    if args.phase in ['2','all']:phase2(*c)
    for p,h in HASHES.items():assert sha(p)==h,p
    write('source_hashes_after.json',HASHES)
    write('inference_audit.json',dict(Passed=True,Source_data_checkpoint_hashes_unchanged=True,
       No_optimizer_or_backward_or_training_called=True,Grad_enabled=torch.is_grad_enabled(),
       Phase=args.phase,Elapsed_s=time.perf_counter()-START))
    progress('analysis finished',Completed_phase=args.phase)

if __name__=='__main__':
    try:main()
    except Exception:
        write('failure.json',dict(Traceback=traceback.format_exc(),Elapsed_s=time.perf_counter()-START));raise
