"""First joint baseline round: frozen V2, 11 inputs -> 24 x 4, seed 42.

Run with --preflight first, then without arguments. --model runs one model.
No parameter search or five-seed repeats are started by this entry point.
"""
import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import argparse, gc, hashlib, importlib, json, sys, time
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace
import joblib
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from config import ROOT, SOURCE, INPUTS, TARGETS, V0, V1, MIN_DELTA
from joint_innovation_engine import hourly, frozen_scalers, data_for, seed_all, write_json
from run_residual_hybrid_diagnostic import isolate_tcn, frozen_config, frozen_path
import run_v2_tuning as training

OUT = ROOT/'26_multi_target_baselines'
LOOKBACK, PRED_LEN, MAX_EPOCHS, PATIENCE, SEED = 24, 24, 100, 10, 42
INDEX = [INPUTS.index(t) for t in TARGETS]
# One declared starting configuration per backbone. No development-test tuning yet.
CONFIGS = {
    'DLinear_shared': dict(individual=False,moving_avg=25,lr=.001,batch_size=256),
    'DLinear_individual': dict(individual=True,moving_avg=25,lr=.001,batch_size=256),
    'LSTM': dict(hidden_size=128,num_layers=2,dropout=.1,lr=.001,batch_size=128),
    'GRU': dict(hidden_size=128,num_layers=2,dropout=.1,lr=.001,batch_size=128),
    'PatchTST': dict(d_model=64,n_heads=4,e_layers=2,patch_len=8,dropout=.1,lr=.001,batch_size=128),
    'iTransformer': dict(d_model=64,n_heads=4,e_layers=2,dropout=.1,lr=.001,batch_size=256),
    'ModernTCN': dict(width=64,kernel=31,patch_size=8,dropout=.1,lr=.0001,batch_size=256),
    'TimesNet': dict(d_model=64,d_ff=128,e_layers=2,top_k=3,num_kernels=6,dropout=.1,lr=.001,batch_size=64),
    'S_Mamba': dict(d_model=128,d_ff=128,d_state=16,e_layers=2,dropout=.1,use_norm=True,lr=.0003,batch_size=128,weight_decay=0.),
    'TimeMachine': dict(n1=128,n2=16,d_state=16,ch_ind=0,dropout=.1,lr=.001,batch_size=128,weight_decay=0.),
    'CMamba': dict(d_model=128,d_ff=128,d_state=16,e_layers=3,patch_len=16,dropout=.1,head_dropout=.1,lr=.0005,batch_size=128,weight_decay=0.),
}

@lru_cache(maxsize=1)
def joint_data():
    before,after,splits=hourly()
    parts=[data_for(t,LOOKBACK)[0] for t in TARGETS]
    xs=frozen_scalers(TARGETS[0])['input_scaler']
    ys=[frozen_scalers(t)['target_scaler'] for t in TARGETS]
    values=after[list(INPUTS)].to_numpy(np.float32)
    truth=before[list(TARGETS)].to_numpy(np.float32)
    raw={}
    for split in ('train','validation','test'):
        pos=np.unique(np.concatenate([p[split]['anchor_pos'] for p in parts]))
        if split!='train':
            for p in parts:np.testing.assert_array_equal(pos,p[split]['anchor_pos'])
        ix=pos[:,None]-LOOKBACK+1+np.arange(LOOKBACK)
        iy=pos[:,None]+1+np.arange(PRED_LEN)
        x=values[ix];y=truth[iy];mask=np.isfinite(y)
        assert np.isfinite(x).all() and mask.any((1,2)).all()
        bounds=splits[split]
        assert (iy>=bounds['start_pos']).all() and (iy<bounds['end_pos_exclusive']).all()
        assert (ix<=pos[:,None]).all()
        scaled=np.zeros(y.shape,np.float32)
        for j,s in enumerate(ys):
            valid=mask[:,:,j]
            scaled[:,:,j][valid]=((y[:,:,j][valid]-s.mean_[0])/s.scale_[0]).astype(np.float32)
            # Every existing single-target origin retains exactly its real labels.
            ref=parts[j][split];take=np.searchsorted(pos,ref['anchor_pos'])
            np.testing.assert_array_equal(y[take,:,j],ref['y'])
            np.testing.assert_array_equal(mask[take,:,j],ref['mask'])
        raw[split]=dict(x=x,x_scaled=xs.transform(x.reshape(-1,11)).reshape(x.shape).astype(np.float32),
                        y=y,y_scaled=scaled,mask=mask,anchor_pos=pos)
    assert len(raw['test']['x'])==3171
    return raw,xs,ys

def isolate_tslib():
    for k in list(sys.modules):
        if k.split('.')[0] in ('models','model','layers','utils','RevIN'):del sys.modules[k]
    roots=[str(V0/'third_party/TSLib_official'),str(V1/'third_party/ModernTCN_official/ModernTCN-Long-term-forecasting')]
    sys.path[:]=[p for p in sys.path if p not in roots and '25_mamba_tuning/third_party' not in p.replace('\\','/')]
    sys.path.insert(0,roots[0]);importlib.invalidate_caches()

class JointModel(nn.Module):
    def __init__(self,name,cfg,xs,ys):
        super().__init__();self.name=name
        self.register_buffer('input_mean',torch.tensor(xs.mean_[INDEX],dtype=torch.float32))
        self.register_buffer('input_scale',torch.tensor(xs.scale_[INDEX],dtype=torch.float32))
        self.register_buffer('target_mean',torch.tensor([s.mean_[0] for s in ys],dtype=torch.float32))
        self.register_buffer('target_scale',torch.tensor([s.scale_[0] for s in ys],dtype=torch.float32))
        if name in ('LSTM','GRU'):
            self.core=getattr(nn,name)(11,cfg['hidden_size'],cfg['num_layers'],batch_first=True,
                                      dropout=cfg['dropout'] if cfg['num_layers']>1 else 0.)
            self.head=nn.Sequential(nn.Linear(cfg['hidden_size'],cfg['hidden_size']),nn.GELU(),
                                   nn.Dropout(cfg['dropout']),nn.Linear(cfg['hidden_size'],96))
        elif name=='ModernTCN':
            isolate_tcn();training.LOOKBACK=LOOKBACK
            from joint_innovation_models import MultiTaskForecast
            c=dict(backbone=cfg,rtpa=False,rank=0,decomp=None)
            self.core=MultiTaskForecast(c,xs,ys)
        elif name in ('S_Mamba','TimeMachine','CMamba'):
            from mamba_models import OfficialForecast
            wrapper=OfficialForecast(name,TARGETS[0],LOOKBACK,cfg)
            self.core=wrapper.core
        else:
            isolate_tslib()
            args=dict(task_name='long_term_forecast',seq_len=LOOKBACK,label_len=0,pred_len=24,
                enc_in=11,c_out=11,d_model=cfg.get('d_model',64),d_ff=cfg.get('d_ff',128),
                e_layers=cfg.get('e_layers',2),n_heads=cfg.get('n_heads',4),dropout=cfg.get('dropout',.1),
                factor=1,activation='gelu',embed='timeF',freq='h',use_norm=True,
                moving_avg=cfg.get('moving_avg',25),features='M',top_k=cfg.get('top_k',3),
                num_kernels=cfg.get('num_kernels',6),patch_len=cfg.get('patch_len',8))
            family='DLinear' if name.startswith('DLinear') else name
            cls=importlib.import_module('models.'+family).Model
            if family=='DLinear':self.core=cls(SimpleNamespace(**args),individual=cfg['individual'])
            elif family=='PatchTST':self.core=cls(SimpleNamespace(**args),patch_len=cfg['patch_len'],stride=cfg['patch_len']//2)
            else:self.core=cls(SimpleNamespace(**args))
    def forward(self,x):
        x=x.clone() # Author code may normalize input in place.
        if self.name in ('LSTM','GRU'):return self.head(self.core(x)[0][:,-1]).reshape(-1,24,4)
        if self.name=='ModernTCN':return self.core(x,None)
        y=self.core(x) if self.name=='TimeMachine' else self.core(x,None,None,None)
        y=y[:,:,INDEX]
        # Native forecasting output is in input-scaler space; convert with frozen statistics.
        return (y*self.input_scale+self.input_mean-self.target_mean)/self.target_scale

def masked_loss(pred,y,mask):
    error=torch.where(mask,pred-y,torch.zeros_like(pred)).square()
    count=mask.sum((0,1));means=error.sum((0,1))/count.clamp_min(1)
    return means.sum()

def predict(net,block):
    net.eval();out=[]
    with torch.no_grad():
        for first in range(0,len(block['x_scaled']),128):
            out.append(net(torch.from_numpy(block['x_scaled'][first:first+128]).cuda()).cpu().numpy())
    return np.concatenate(out)

def horizon_metrics(block,pred):
    rows=[]
    for j,target in enumerate(TARGETS):
        p0=np.repeat(block['x'][:,-1,INDEX[j],None],24,axis=1)
        ref=training.metrics_by_step(block['y'][:,:,j],p0,block['mask'][:,:,j]).RMSE.to_numpy()
        h=training.metrics_by_step(block['y'][:,:,j],pred[:,:,j],block['mask'][:,:,j],ref)
        h.insert(0,'Target',target);rows.append(h)
    return pd.concat(rows,ignore_index=True)

def fingerprint():
    paths=[SOURCE/'hourly_before.parquet',ROOT/'01_causal_processing/hourly_after_v2.parquet',
           ROOT/'00_data_split/split_manifest.json']
    paths+=list((ROOT/'06_final_baseline/scalers').glob('*/*train_scalers.joblib'))
    paths+=list((ROOT/'05_lookback_search/L024/windows').glob('*.npz'))
    paths+=[Path(__file__),ROOT/'joint_innovation_models.py',ROOT/'run_v2_tuning.py',ROOT/'mamba_models.py']
    paths+=list((V0/'third_party/TSLib_official').glob('models/*.py'))
    paths+=[V1/'third_party/ModernTCN_official/ModernTCN-Long-term-forecasting/models/ModernTCN.py']
    paths+=list((ROOT/'25_mamba_tuning/third_party').glob('*/models/*.py'))
    paths+=[ROOT/'25_mamba_tuning/third_party/S_Mamba/model/S_Mamba.py',
            ROOT/'25_mamba_tuning/third_party/TimeMachine/TimeMachine_supervised/models/TimeMachine.py',
            ROOT/'25_mamba_tuning/third_party/mamba_core/mamba_ssm/modules/mamba_simple.py',
            ROOT/'25_mamba_tuning/third_party/CMamba/layers/Pscan.py']
    return {str(p):training.sha256(p) for p in paths}

def run_trial(name):
    cfg=CONFIGS[name];dest=OUT/'runs'/name/'Seed42';dest.mkdir(parents=True,exist_ok=True)
    code_hash=training.sha256(Path(__file__))
    protocol=dict(Model=name,Config=cfg,Seed=SEED,Lookback=LOOKBACK,Pred_len=24,
                  Max_epochs=MAX_EPOCHS,Patience=PATIENCE,Min_delta=MIN_DELTA,
                  Optimizer='Adam',Loss='sum of four per-target masked MSE',Code_hash=code_hash,
                  Inputs=list(INPUTS),Targets=list(TARGETS),Phase='first fixed-config baseline round',
                  Checkpoint='minimum Validation masked MSE',Test_role='development test, evaluation after checkpoint loading')
    if (dest/'metrics.json').exists():
        saved=json.loads((dest/'config.json').read_text(encoding='utf-8'))
        if saved!=protocol:
            migration=json.loads((OUT/'postprocess_revision.json').read_text(encoding='utf-8'))
            assert migration['Previous_code_hash']==saved['Code_hash'] and migration['Current_code_hash']==code_hash
            saved=dict(saved,Code_hash=code_hash)
        assert saved==protocol,'Changed run configuration; use a new output version'
        return
    raw,xs,ys=joint_data();seed_all(SEED);torch.set_num_threads(4)
    net=JointModel(name,cfg,xs,ys).cuda()
    opt=torch.optim.Adam(net.parameters(),lr=cfg['lr'],weight_decay=cfg.get('weight_decay',0.))
    tr,va=raw['train'],raw['validation']
    fields=[torch.from_numpy(tr[k]) for k in ('x_scaled','y_scaled','mask')]
    loader=DataLoader(TensorDataset(*fields),batch_size=cfg['batch_size'],shuffle=True,generator=torch.Generator().manual_seed(SEED))
    write_json(dest/'config.json',protocol)
    best=stop_ref=float('inf');wait=best_epoch=0;logs=[];active=set();tic=time.perf_counter()
    torch.cuda.reset_peak_memory_stats()
    for epoch in range(1,MAX_EPOCHS+1):
        net.train();sse=np.zeros(4,np.float64);counts=np.zeros(4,np.int64)
        for bx,by,bm in loader:
            bx,by,bm=bx.cuda(),by.cuda(),bm.cuda();opt.zero_grad(set_to_none=True)
            out=net(bx);loss=masked_loss(out,by,bm)
            if not torch.isfinite(loss):raise FloatingPointError(name+' nonfinite loss')
            loss.backward()
            if not all(p.grad is None or torch.isfinite(p.grad).all() for p in net.parameters()):raise FloatingPointError(name+' nonfinite gradient')
            if epoch==1:active.update(n for n,p in net.named_parameters() if p.grad is not None)
            opt.step()
            sse+=torch.where(bm,out.detach()-by,torch.zeros_like(out)).square().sum((0,1)).cpu().numpy()
            counts+=bm.sum((0,1)).cpu().numpy()
        vp=predict(net,va);err=np.where(va['mask'],vp-va['y_scaled'],0.).astype(np.float64)
        per=(err**2).sum((0,1))/va['mask'].sum((0,1));vl=float(per.sum())
        if not np.isfinite(vl):raise FloatingPointError(name+' nonfinite validation')
        # Checkpoint always tracks the strict minimum; min_delta governs patience only.
        if vl<best:
            best=vl;best_epoch=epoch
            torch.save(dict(state_dict=net.state_dict(),Config=protocol,Best_epoch=epoch,Validation_masked_MSE=vl),dest/'checkpoint.pt')
        if vl<stop_ref-MIN_DELTA:stop_ref=vl;wait=0
        else:wait+=1
        logs.append(dict(Epoch=epoch,Train_masked_MSE=float((sse/counts).sum()),Validation_masked_MSE=vl,
                         Best_epoch=best_epoch,Patience_count=wait,Elapsed_s=time.perf_counter()-tic,
                         **{f'Validation_{t}_MSE':float(per[j]) for j,t in enumerate(TARGETS)}))
        pd.DataFrame(logs).to_csv(dest/'training_log.csv',index=False,encoding='utf-8-sig')
        print(f'{name} E{epoch}: train={logs[-1]["Train_masked_MSE"]:.6f} val={vl:.6f} best={best_epoch} wait={wait}',flush=True)
        if wait>=PATIENCE:break
    seconds=time.perf_counter()-tic
    cp=torch.load(dest/'checkpoint.pt',map_location='cuda',weights_only=False);net.load_state_dict(cp['state_dict'])
    torch.cuda.synchronize();t0=time.perf_counter();scaled=predict(net,raw['test']);torch.cuda.synchronize()
    inference=time.perf_counter()-t0
    pred=scaled.astype(np.float64)*np.array([s.scale_[0] for s in ys])+np.array([s.mean_[0] for s in ys])
    assert pred.shape==(3171,24,4) and np.isfinite(pred).all()
    hm=horizon_metrics(raw['test'],pred);hm.to_csv(dest/'horizon_metrics.csv',index=False,encoding='utf-8-sig')
    for f,v in [('prediction',pred),('truth',raw['test']['y']),('mask',raw['test']['mask']),
                ('origins',raw['test']['anchor_pos']),('train_origins',tr['anchor_pos'])]:np.save(dest/(f+'.npy'),v)
    scores={t:float(hm.loc[hm.Target==t,'RMSE_skill'].mean()) for t in TARGETS}
    write_json(dest/'metrics.json',dict(Model=name,Seed=SEED,Config=cfg,Lookback=LOOKBACK,
        Overall_skill=float(np.mean(list(scores.values()))),Target_skills=scores,
        Parameters=sum(p.numel() for p in net.parameters()),Active_parameters=sum(p.numel() for n,p in net.named_parameters() if n in active),
        Training_time_s=seconds,Inference_time_s=inference,Actual_epochs=epoch,Best_epoch=best_epoch,
        Stop_reason='early_stopping' if wait>=PATIENCE else 'max_epoch_100',Validation_best_MSE=best,
        Peak_GPU_GB=torch.cuda.max_memory_allocated()/1024**3,Wins_Persistence=int((hm.RMSE_skill>0).sum()),
        Short_skill=float(hm.loc[hm.Horizon<=6,'RMSE_skill'].mean()),Long_skill=float(hm.loc[hm.Horizon>=12,'RMSE_skill'].mean())))
    print(f'DONE {name}: Overall skill={np.mean(list(scores.values())):.4%}, {seconds:.1f}s',flush=True)
    del net,opt,loader,fields;gc.collect();torch.cuda.empty_cache()

def preflight():
    OUT.mkdir(parents=True,exist_ok=True);raw,xs,ys=joint_data();seed_all(SEED);torch.set_num_threads(4)
    manifest=dict(Stage='all joint base models, one starting config, seed42 only',Source_hashes=fingerprint(),
        Inputs=list(INPUTS),Targets=list(TARGETS),Lookback=LOOKBACK,Pred_len=24,Max_epochs=MAX_EPOCHS,
        Patience=PATIENCE,Min_delta=MIN_DELTA,Configs=CONFIGS,
        Input_scaler='reuse existing joint interface: frozen COD ModernTCN Train input scaler',
        Target_scalers='four existing frozen ModernTCN Train target scalers, no refit',
        Cohorts={p:dict(Windows=len(b['x']),True_labels_per_target=b['mask'].sum((0,1)).tolist()) for p,b in raw.items()},
        Test_role='development test, not an independent generalization test')
    write_json(OUT/'manifest.json',manifest)
    for j,t in enumerate(TARGETS):
        z=ys[j];a=(raw['test']['y_scaled'][:,:,j].astype(np.float64)*z.scale_[0]+z.mean_[0])
        np.testing.assert_allclose(a[raw['test']['mask'][:,:,j]],raw['test']['y'][:,:,j][raw['test']['mask'][:,:,j]],atol=2e-6,rtol=2e-6)
    # Loss must equal the sum of target means even under unequal masks.
    p=torch.randn(2,24,4,requires_grad=True);y=torch.randn_like(p);mask=torch.rand_like(p)>.4
    expected=sum(((p[:,:,j]-y[:,:,j])[mask[:,:,j]]**2).mean() for j in range(4))
    torch.testing.assert_close(masked_loss(p,y,mask),expected)
    y[~mask]=float('nan');loss=masked_loss(p,y,mask);loss.backward();assert (p.grad[~mask]==0).all()
    checks=[]
    for name,c in CONFIGS.items():
        seed_all(SEED);net=JointModel(name,c,xs,ys).cuda();x=torch.from_numpy(raw['train']['x_scaled'][:4]).cuda();orig=x.clone()
        out=net(x);assert out.shape==(4,24,4) and torch.isfinite(out).all();torch.testing.assert_close(x,orig)
        loss=masked_loss(out,torch.zeros_like(out),torch.ones_like(out,dtype=torch.bool));loss.backward()
        assert all(q.grad is None or torch.isfinite(q.grad).all() for q in net.parameters())
        if name.startswith('DLinear'):
            core=net.core;assert core.individual==c['individual']
            assert sum(q.numel() for q in core.parameters())==1200*(11 if c['individual'] else 1)
        checks.append(dict(Model=name,Shape=list(out.shape),Forward_gradient_input_unchanged=True))
        del net;gc.collect();torch.cuda.empty_cache()
        print('PREFLIGHT',name,'PASS',flush=True)
    write_json(OUT/'preflight.json',dict(Passed=True,Equal_target_loss=True,Invalid_target_zero_gradient=True,Checks=checks))

def collect():
    raw,_,_=joint_data();ranking=[];horizons=[]
    for name in CONFIGS:
        d=OUT/'runs'/name/'Seed42';r=json.loads((d/'metrics.json').read_text(encoding='utf-8'))
        h=pd.read_csv(d/'horizon_metrics.csv');h.insert(0,'Model',name);horizons.extend(h.to_dict('records'))
        ranking.append(dict(Model=name,Type='Joint',Lookback=LOOKBACK,Config=json.dumps(r['Config'],ensure_ascii=False),
            Parameters=r['Parameters'],Active_parameters=r['Active_parameters'],Training_time_s=r['Training_time_s'],
            Inference_time_s=r['Inference_time_s'],Overall_skill=r['Overall_skill'],
            **dict(zip(('COD','TN','TP','NH3-N'),[r['Target_skills'][t] for t in TARGETS])),
            Short_skill=r['Short_skill'],Long_skill=r['Long_skill'],Wins=r['Wins_Persistence'],
            Actual_epochs=r['Actual_epochs'],Best_epoch=r['Best_epoch'],Stop_reason=r['Stop_reason']))
    # Frozen independent controls: physical predictions on exactly the same real labels/masks/origins.
    for name in ('DLinear','ModernTCN'):
        hm=[];records=[];lengths={}
        for j,t in enumerate(TARGETS):
            d=frozen_path(name,t);r=json.loads((d/'metrics.json').read_text(encoding='utf-8'))
            c=frozen_config()[name][t];lengths[t]=c['Lookback']
            ref=data_for(t,c['Lookback'])[0]['test']
            np.testing.assert_array_equal(ref['anchor_pos'],raw['test']['anchor_pos'])
            np.testing.assert_array_equal(ref['y'],raw['test']['y'][:,:,j]);np.testing.assert_array_equal(ref['mask'],raw['test']['mask'][:,:,j])
            h=pd.read_csv(d/'test_horizon_metrics.csv')
            h=h[['Horizon','N','MAE','RMSE','R2','Persistence_RMSE','RMSE_skill']].copy()
            h.insert(0,'Target',t);hm.append(h);records.append(r)
        h=pd.concat(hm,ignore_index=True);h.insert(0,'Model','Independent_'+name);horizons.extend(h.to_dict('records'))
        skill={t:float(h.loc[h.Target==t,'RMSE_skill'].mean()) for t in TARGETS}
        ranking.append(dict(Model='Independent_'+name,Type='Frozen historical independent (30 epochs cap)',Lookback=json.dumps(lengths,ensure_ascii=False),
            Config=json.dumps(frozen_config()[name],ensure_ascii=False),Parameters=sum(r['Parameters'] for r in records),
            Active_parameters=None,Training_time_s=sum(r['Training_time_s'] for r in records),Inference_time_s=None,
            Overall_skill=float(np.mean(list(skill.values()))),**dict(zip(('COD','TN','TP','NH3-N'),[skill[t] for t in TARGETS])),
            Short_skill=float(h.loc[h.Horizon<=6,'RMSE_skill'].mean()),Long_skill=float(h.loc[h.Horizon>=12,'RMSE_skill'].mean()),Wins=int((h.RMSE_skill>0).sum()),
            Actual_epochs=None,Best_epoch=None,Stop_reason='existing controls reused'))
    ranking.sort(key=lambda r:r['Overall_skill'],reverse=True)
    # Persistence is the common denominator of every skill; expose its actual metric rows too.
    p0=np.repeat(raw['test']['x'][:,-1,INDEX][:,None,:],24,axis=1)
    h=horizon_metrics(raw['test'],p0);h.insert(0,'Model','Persistence');horizons.extend(h.to_dict('records'))
    data=dict(ranking=ranking,horizons=horizons,keyh=[r for r in horizons if r['Horizon'] in (1,3,6,12,24)])
    for k,v in data.items():pd.DataFrame(v).to_csv(OUT/(k+'.csv'),index=False,encoding='utf-8-sig')
    write_json(OUT/'workbook_data.json',data)
    table=pd.DataFrame(ranking).drop(columns=['Config','Active_parameters','Inference_time_s'])
    report='# 四污染物联合基础模型首轮比较\n\n'
    report+='本轮只运行全部基础模型的预声明起始配置，seed42、共同Lookback24、Pred_len24；没有调参、Lookback搜索或五seed重复。不能据此认定最终最优backbone。\n\n'
    report+='V2数据、因果输入、72/8/20划分、原始真实标签mask冻结。联合输入复用项目既有联合接口的COD Train input scaler，四个输出沿用各自冻结的Train target scaler；不重拟合。Train取四目标有效标签窗口起点的并集，缺失目标仍逐点mask，Validation/Test保持原共同起点，Test3171个。\n\n'
    report+='统一Adam、max_epoch100、patience10、min_delta1e-5。loss为四目标各自有效点MSE之和，避免标签数量差异改变目标权重。checkpoint追踪严格最低Validation masked MSE，min_delta仅控制patience。Test不参与训练、loss或epoch选择。Test已经用于模型开发筛选，因此属于development test，不作为独立泛化测试。\n\n'
    report+='## 结果\n\n'+table.to_markdown(index=False)+'\n\n'
    report+='## 结构与比较限制\n\nDLinear直接使用官方共享/individual两个版本，原生11通道输出中取四目标；不增加跨变量融合。individual=False仅共享时间映射参数，individual=True各通道独立，都不应被解释为显式跨污染物交互。PatchTST保留官方channel-independent结构；联合训练共享参数不等于使用辅助变量。ModernTCN复用已有一个encoder、四个目标head的MultiTaskForecast，关闭全部创新开关。LSTM/GRU为标准encoder与MLP decoder。iTransformer、TimesNet及三类Mamba直接复用官方结构，Mamba沿用已核验的Windows等价扫描后端，CMamba不使用标签Mixup。\n\n'
    report+='冻结Independent DLinear/ModernTCN只是历史参照：其Lookback按目标不同、上限30、输入scaler随原训练窗口不同，已独立调参；本轮Joint共同Lookback24、上限100且尚未调参。相同Test时间/真值/mask保证指标可对照，但性能差异不能全部归因于联合预测或污染物相关性；严格机制判断需之后匹配训练预算、Lookback和配置的独立对照。训练时间为本机实际值，Mamba扫描后端速度不是作者CUDA融合内核的最快速度。\n\n'
    report+='全部参数、checkpoint、prediction/truth/mask/origins及training_log在各模型run目录；详细96任务指标见horizon_metrics.xlsx。程序停止在首轮基础模型比较，不自动训练Top3或创新模块。\n'
    (OUT/'联合基础模型报告.md').write_text(report,encoding='utf-8')
    print(table.to_string(index=False),flush=True)

def audit():
    manifest=json.loads((OUT/'manifest.json').read_text(encoding='utf-8'))
    assert fingerprint()==manifest['Source_hashes']
    raw,_,_=joint_data();checks=[]
    for name in CONFIGS:
        d=OUT/'runs'/name/'Seed42';pred=np.load(d/'prediction.npy');r=json.loads((d/'metrics.json').read_text(encoding='utf-8'))
        for f,k in [('truth','y'),('mask','mask'),('origins','anchor_pos')]:np.testing.assert_array_equal(np.load(d/(f+'.npy')),raw['test'][k])
        np.testing.assert_array_equal(np.load(d/'train_origins.npy'),raw['train']['anchor_pos'])
        h=horizon_metrics(raw['test'],pred);saved=pd.read_csv(d/'horizon_metrics.csv')
        np.testing.assert_allclose(h[['MAE','RMSE','R2','RMSE_skill']],saved[['MAE','RMSE','R2','RMSE_skill']],atol=1e-10,rtol=1e-10)
        log=pd.read_csv(d/'training_log.csv');cp=torch.load(d/'checkpoint.pt',map_location='cpu',weights_only=False)
        assert abs(log.Validation_masked_MSE.min()-cp['Validation_masked_MSE'])<1e-10
        assert log.loc[log.Validation_masked_MSE.idxmin(),'Epoch']==cp['Best_epoch']
        assert int(log.Epoch.max())<=100 and abs(h.RMSE_skill.mean()-r['Overall_skill'])<1e-10
        checks.append(dict(Model=name,Passed=True,Epochs=r['Actual_epochs'],Stop_reason=r['Stop_reason']))
    write_json(OUT/'audit.json',dict(Passed=True,Data_and_scalers_unchanged=True,Same_3171_Test_origins=True,Checks=checks))
    print('AUDIT PASSED: 11 joint models, frozen data/scalers, true masks and minimum-validation checkpoints',flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--preflight',action='store_true');p.add_argument('--model',choices=list(CONFIGS));p.add_argument('--summarize',action='store_true');p.add_argument('--audit',action='store_true')
    a=p.parse_args()
    if a.preflight:preflight()
    elif a.summarize:collect()
    elif a.audit:audit()
    else:
        assert (OUT/'preflight.json').exists(),'Run --preflight first'
        for name in ([a.model] if a.model else CONFIGS):run_trial(name)
        if not a.model:
            collect();audit();write_json(OUT/'completion.json',dict(Complete=True,Stage='first base-model round',Models=11,Seeds=[42],Search=False,Five_seed=False))
