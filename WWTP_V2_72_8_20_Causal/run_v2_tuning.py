"""V2: Train 拟合，Validation loss 控制早停，Test 直接选参。

每个模型/目标在独立进程运行，避免不同官方仓库的 models/layers 包名冲突。
已有 trial 结果可续跑；不自动进入 Lookback 搜索。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
from lightgbm import LGBMRegressor, early_stopping, log_evaluation
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from config import (INPUTS, KEY_HORIZONS, LOOKBACK, MAX_EPOCHS, MIN_DELTA,
                    ML_GRIDS, MODELS, NN_GRIDS, PATIENCE, PRED_LEN, ROOT,
                    SEED, TARGETS, V0, V1)

OUT = ROOT / '03_all_model_tuning'


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


class Forecast24(nn.Module):
    """沿用 V1 官方模型参数接口，统一输出目标通道的 24 步结果。"""
    def __init__(self, name: str, target: str, cfg: dict):
        super().__init__()
        self.name = name
        self.target_ix = INPUTS.index(target)
        self.order = [i for i in range(len(INPUTS)) if i != self.target_ix] + [self.target_ix]
        if name == 'GRU':
            self.net = nn.GRU(len(INPUTS), cfg['hidden_size'], cfg['num_layers'],
                              batch_first=True, dropout=cfg['dropout'] if cfg['num_layers'] > 1 else 0.)
            self.head = nn.Linear(cfg['hidden_size'], PRED_LEN)
            return
        n = len(INPUTS)
        if name in ('DLinear', 'PatchTST', 'TimeXer', 'iTransformer', 'TimeMixer'):
            sys.path.insert(0, str(V0 / 'third_party' / 'TSLib_official'))
        elif name == 'ModernTCN':
            sys.path.insert(0, str(V1 / 'third_party' / 'ModernTCN_official' / 'ModernTCN-Long-term-forecasting'))
        elif name == 'TimeEmb':
            sys.path.insert(0, str(V1 / 'third_party' / 'TimeEmb_official' / 'TimeEmb-main'))
        elif name == 'SparseTSF':
            sys.path.insert(0, str(V1 / 'third_party' / 'SparseTSF_official'))
        else:
            raise ValueError(name)
        if name in ('DLinear', 'PatchTST', 'TimeXer', 'iTransformer'):
            args = SimpleNamespace(task_name='long_term_forecast', seq_len=LOOKBACK,
                                   pred_len=PRED_LEN, enc_in=n, d_model=cfg.get('d_model',32),
                                   n_heads=4, e_layers=cfg.get('e_layers',2),
                                   d_ff=cfg.get('d_model',32) * 2, factor=1, activation='gelu',
                                   dropout=cfg.get('dropout',.1), embed='timeF', freq='h',
                                   moving_avg=cfg.get('moving_avg',25),
                                   features='MS' if name=='TimeXer' else 'M',
                                   use_norm=True, patch_len=cfg.get('patch_len',8))
            if name=='DLinear':
                from models.DLinear import Model
                self.net=Model(args)
            elif name=='PatchTST':
                from models.PatchTST import Model
                self.net=Model(args,patch_len=cfg['patch_len'],stride=cfg['patch_len']//2)
            elif name=='TimeXer':
                from models.TimeXer import Model
                self.net=Model(args)
            else:
                from models.iTransformer import Model
                self.net=Model(args)
        elif name == 'TimeMixer':
            from models.TimeMixer import Model
            args = SimpleNamespace(task_name='long_term_forecast', seq_len=LOOKBACK,
                                   label_len=0, pred_len=PRED_LEN, enc_in=n, c_out=n,
                                   e_layers=cfg['e_layers'], d_model=cfg['d_model'],
                                   d_ff=cfg['d_ff'],
                                   down_sampling_layers=cfg['down_sampling_layers'],
                                   down_sampling_window=2, down_sampling_method='avg',
                                   channel_independence=1, decomp_method='moving_avg',
                                   moving_avg=25, top_k=5, use_norm=1, embed='timeF',
                                   freq='h', dropout=cfg['dropout'], num_class=1)
            self.net = Model(args)
        elif name == 'ModernTCN':
            from models.ModernTCN import Model
            width=cfg['width'];patch=cfg['patch_size']
            args=SimpleNamespace(seq_len=LOOKBACK,pred_len=PRED_LEN,enc_in=n,
                stem_ratio=6,downsample_ratio=2,ffn_ratio=1,patch_size=patch,
                patch_stride=patch//2,num_blocks=[1],large_size=[cfg['kernel']],
                small_size=[5],dims=[width]*4,dw_dims=[width]*4,
                small_kernel_merged=False,use_multi_scale=False,
                dropout=cfg['dropout'],head_dropout=0.,revin=1,affine=0,
                subtract_last=0,freq='h',individual=0,kernel_size=25,decomposition=0)
            self.net=Model(args)
        elif name == 'TimeEmb':
            from models.TimeEmb import Model
            args=SimpleNamespace(seq_len=LOOKBACK,pred_len=PRED_LEN,enc_in=n,
                d_model=cfg['d_model'],use_revin=cfg['use_revin'],
                use_hour_index=cfg['use_hour_index'],use_day_index=0,
                hour_length=24,day_length=7)
            self.net=Model(args)
        else:
            from models.SparseTSF import Model
            args = SimpleNamespace(seq_len=LOOKBACK, pred_len=PRED_LEN, enc_in=n,
                                   period_len=cfg['period_len'], d_model=cfg['d_model'],
                                   model_type=cfg['model_type'])
            self.net = Model(args)

    def forward(self, x: torch.Tensor, hour: torch.Tensor) -> torch.Tensor:
        if self.name=='GRU':
            return self.head(self.net(x)[0][:,-1,:])
        if self.name == 'TimeEmb':
            out=self.net(x,hour)
        elif self.name == 'TimeXer':
            out=self.net(x[:,:,self.order],None,None,None)
            return out[:,:,0]
        elif self.name in ('SparseTSF','ModernTCN'):
            out = self.net(x)
        else:
            out = self.net(x, None, None, None)
        return out[:, :, self.target_ix]


def metrics_by_step(actual: np.ndarray, prediction: np.ndarray, mask: np.ndarray,
                    persistence_rmse: np.ndarray | None = None) -> pd.DataFrame:
    rows=[]
    for h in range(PRED_LEN):
        valid=mask[:,h]; y=actual[valid,h];p=prediction[valid,h]
        if len(y)<2:raise AssertionError(f'H{h+1} Test 有效标签过少')
        err=p-y;rmse=float(np.sqrt(np.mean(err**2)))
        var=float(np.sum((y-y.mean())**2))
        row={'Horizon':h+1,'N':int(valid.sum()),'MAE':float(np.mean(np.abs(err))),
             'RMSE':rmse,'R2':1-float(np.sum(err**2))/var if var else np.nan}
        if persistence_rmse is not None:
            row['Persistence_RMSE']=float(persistence_rmse[h])
            row['RMSE_skill']=1-rmse/float(persistence_rmse[h])
        rows.append(row)
    return pd.DataFrame(rows)


def predict_batches(model: Forecast24, x: torch.Tensor,
                    hour: torch.Tensor, batch: int = 1024) -> np.ndarray:
    model.eval();chunks=[]
    with torch.no_grad():
        for first in range(0,len(x),batch):
            chunks.append(model(x[first:first+batch],hour[first:first+batch]).cpu().numpy())
    return np.concatenate(chunks)


def load_windows(target: str, window_dir: Path | None = None,
                 scaler_dir: Path | None = None) -> tuple[dict, dict, StandardScaler, StandardScaler]:
    path = (window_dir or ROOT / 'windows') / f'{target}.npz'
    if not path.exists():
        raise FileNotFoundError(f'先运行 prepare_v2.py：{path}')
    with np.load(path) as f:
        raw = {part: {k: f[f'{part}_{k}'] for k in ('x','y','mask','hour','anchor_pos')}
               for part in ('train','validation','test')}
    xs = StandardScaler().fit(raw['train']['x'].reshape(-1, len(INPUTS)))
    ys = StandardScaler().fit(raw['train']['y'][raw['train']['mask']].reshape(-1,1))
    scaled = {}
    for part, block in raw.items():
        x = xs.transform(block['x'].reshape(-1, len(INPUTS))).reshape(block['x'].shape).astype(np.float32)
        y = np.zeros_like(block['y'], dtype=np.float32)
        y[block['mask']] = ((block['y'][block['mask']] - ys.mean_[0]) / ys.scale_[0]).astype(np.float32)
        scaled[part] = {**block, 'x': x, 'y_scaled': y}
    scale = {'target': target, 'input_mean': xs.mean_.tolist(),
             'input_scale': xs.scale_.tolist(), 'target_mean': float(ys.mean_[0]),
             'target_scale': float(ys.scale_[0]),
             'fit_split': 'train', 'train_windows': len(raw['train']['x']),
             'train_valid_labels': int(raw['train']['mask'].sum())}
    scaler_dir = scaler_dir or ROOT / '01_causal_processing'
    scaler_dir.mkdir(parents=True, exist_ok=True)
    scaler_path = scaler_dir / f'{target}_train_scaler.json'
    if scaler_path.exists() and json.loads(scaler_path.read_text(encoding='utf-8')) != scale:
        raise RuntimeError('Train scaler 发生变化')
    scaler_path.write_text(json.dumps(scale, ensure_ascii=False, indent=2), encoding='utf-8')
    import joblib
    joblib.dump({'input_scaler':xs,'target_scaler':ys},
                scaler_dir/f'{target}_train_scalers.joblib',compress=3)
    return raw, scaled, xs, ys


def persistence(target: str, raw: dict) -> np.ndarray:
    dest = OUT / 'runs' / 'Persistence' / target / 'Trial00'
    dest.mkdir(parents=True, exist_ok=True)
    test = raw['test']
    pred = np.repeat(test['x'][:, -1, INPUTS.index(target), None], PRED_LEN, axis=1)
    hm = metrics_by_step(test['y'], pred, test['mask'])
    hm.insert(0, 'Trial', 0); hm.insert(0, 'Target', target); hm.insert(0, 'Model', 'Persistence')
    hm['Persistence_RMSE'] = hm['RMSE']; hm['RMSE_skill'] = 0.0
    if not (dest / 'metrics.json').exists():
        hm.to_csv(dest / 'test_horizon_metrics.csv', index=False, encoding='utf-8-sig')
        np.save(dest / 'test_prediction.npy', pred)
        result = {'Model':'Persistence','Target':target,'Trial':0,'Hyperparameters':{},
                  'Best_epoch':None,'Validation_best_loss':None,
                  'Test_mean_skill':0.0,'Test_mean_RMSE':float(hm.RMSE.mean()),
                  'Test_mean_R2':float(hm.R2.mean()),'Training_time_s':0.0,
                  'Inference_time_s':0.0,'Parameters':0,
                  'Train_windows':len(raw['train']['x']),
                  'Validation_windows':len(raw['validation']['x']),
                  'Test_windows':len(raw['test']['x']),
                  'Selection_split':'test','Lookback':LOOKBACK,'Pred_len':PRED_LEN}
        (dest / 'metrics.json').write_text(json.dumps(result, ensure_ascii=False, indent=2),encoding='utf-8')
    return hm['RMSE'].to_numpy()


def save_result(dest: Path, name: str, target: str, trial: int, cfg: dict,
                best_epoch: int | None, best_loss: float | None,
                prediction: np.ndarray, raw: dict, persistence_rmse: np.ndarray,
                fit_time: float, infer_time: float, params: int,
                history: list[dict], extra: dict | None = None) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    hm = metrics_by_step(raw['test']['y'], prediction, raw['test']['mask'], persistence_rmse)
    hm.insert(0,'Trial',trial); hm.insert(0,'Target',target); hm.insert(0,'Model',name)
    hm.to_csv(dest/'test_horizon_metrics.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(history).to_csv(dest/'training_history.csv',index=False,encoding='utf-8-sig')
    np.save(dest/'test_prediction.npy',prediction)
    result = {'Model':name,'Target':target,'Trial':trial,'Hyperparameters':cfg,
              'Best_epoch':best_epoch,'Validation_best_loss':best_loss,
              'Test_mean_skill':float(hm.RMSE_skill.mean()),
              'Test_mean_RMSE':float(hm.RMSE.mean()),
              'Test_mean_R2':float(hm.R2.mean()),
              'Test_mean_MAE':float(hm.MAE.mean()),
              'Test_wins_persistence':int((hm.RMSE_skill>0).sum()),
              'Test_worst_horizon_skill':float(hm.RMSE_skill.min()),
              'Training_time_s':fit_time,'Inference_time_s':infer_time,
              'Parameters':params,'Train_windows':len(raw['train']['x']),
              'Validation_windows':len(raw['validation']['x']),
              'Test_windows':len(raw['test']['x']),
              'Train_true_labels':int(raw['train']['mask'].sum()),
              'Validation_true_labels':int(raw['validation']['mask'].sum()),
              'Test_true_labels':int(raw['test']['mask'].sum()),
              'Selection_split':'test','Lookback':LOOKBACK,'Pred_len':PRED_LEN,
              **(extra or {})}
    (dest/'metrics.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(f'完成 {target} {name} Trial{trial:02d} Test平均skill={result["Test_mean_skill"]:.2%} '
          f'RMSE={result["Test_mean_RMSE"]:.6g} R2={result["Test_mean_R2"]:.4f}',flush=True)


def fit_neural(name: str, target: str, trial: int, cfg: dict, raw: dict,
               scaled: dict, ys: StandardScaler, baseline_rmse: np.ndarray) -> None:
    dest = OUT/'runs'/name/target/f'Trial{trial:02d}'
    if (dest/'metrics.json').exists():
        print(f'跳过已有 {target} {name} Trial{trial:02d}',flush=True); return
    dest.mkdir(parents=True,exist_ok=True)
    random.seed(SEED); np.random.seed(SEED); torch.manual_seed(SEED)
    torch.set_num_threads(4)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(SEED)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    net = Forecast24(name,target,cfg).to(device)
    params = sum(p.numel() for p in net.parameters() if p.requires_grad)
    train, val, test = scaled['train'], scaled['validation'], scaled['test']
    gen = torch.Generator().manual_seed(SEED)
    loader = DataLoader(TensorDataset(torch.from_numpy(train['x']),
                 torch.from_numpy(train['y_scaled']),torch.from_numpy(train['mask']),
                 torch.from_numpy(train['hour'])),batch_size=int(cfg['batch_size']),
                 shuffle=True,generator=gen)
    val_x=torch.from_numpy(val['x']).to(device)
    val_hour=torch.from_numpy(val['hour']).to(device)
    val_y=torch.from_numpy(val['y_scaled']).to(device)
    val_mask=torch.from_numpy(val['mask']).to(device)
    opt=torch.optim.Adam(net.parameters(),lr=float(cfg['lr']),
                         weight_decay=float(cfg.get('weight_decay',0.)))
    history=[]; best=float('inf'); best_epoch=0; no_gain=0
    start=time.perf_counter()
    for epoch in range(1,MAX_EPOCHS+1):
        net.train(); err_total=0.; count_total=0
        for bx,by,bm,bh in loader:
            bx,by,bm,bh=bx.to(device),by.to(device),bm.to(device),bh.to(device)
            opt.zero_grad(set_to_none=True)
            pred=net(bx,bh)
            err=((pred-by)**2*bm).sum(); count=bm.sum()
            (err/count).backward(); opt.step()
            err_total+=float(err.item()); count_total+=int(count.item())
        net.eval(); val_err=0.; val_count=0
        with torch.no_grad():
            for i in range(0,len(val_x),1024):
                p=net(val_x[i:i+1024],val_hour[i:i+1024])
                vm=val_mask[i:i+1024]
                val_err+=float((((p-val_y[i:i+1024])**2)*vm).sum().item())
                val_count+=int(vm.sum().item())
        train_loss=err_total/count_total; val_loss=val_err/val_count
        improved=val_loss<best-MIN_DELTA
        if improved:
            best=val_loss;best_epoch=epoch;no_gain=0
            torch.save({'state_dict':net.state_dict(),'Model':name,'Target':target,
                        'Trial':trial,'Config':cfg,'Best_epoch':epoch,
                        'Validation_best_loss':best},dest/'best_checkpoint.pt')
        else: no_gain+=1
        elapsed=time.perf_counter()-start
        eta=elapsed/epoch*min(MAX_EPOCHS-epoch,max(PATIENCE-no_gain,0))
        history.append({'Epoch':epoch,'Train_masked_MSE_scaled':train_loss,
                        'Validation_masked_MSE_scaled':val_loss,'Best_epoch':best_epoch,
                        'Elapsed_s':elapsed})
        print(f'{target} | {name} | Trial{trial:02d} | Epoch {epoch}/{MAX_EPOCHS} '
              f'| Train={train_loss:.6f} Val={val_loss:.6f} Best={best_epoch} '
              f'| 已用{elapsed:.1f}s 预计剩余{eta:.1f}s',flush=True)
        if no_gain>=PATIENCE:break
    fit_time=time.perf_counter()-start
    checkpoint=torch.load(dest/'best_checkpoint.pt',map_location=device,weights_only=False)
    net.load_state_dict(checkpoint['state_dict'])
    tx=torch.from_numpy(test['x']).to(device)
    th=torch.from_numpy(test['hour']).to(device)
    start=time.perf_counter(); prediction=predict_batches(net,tx,th)
    infer_time=time.perf_counter()-start
    prediction=prediction*ys.scale_[0]+ys.mean_[0]
    save_result(dest,name,target,trial,cfg,best_epoch,best,prediction,raw,
                baseline_rmse,fit_time,infer_time,params,history)
    del net,tx,th,val_x,val_y,val_mask
    if torch.cuda.is_available():torch.cuda.empty_cache()


def fit_ridge(target: str, trial: int, cfg: dict, raw: dict, scaled: dict,
              baseline_rmse: np.ndarray) -> None:
    name='Ridge';dest=OUT/'runs'/name/target/f'Trial{trial:02d}'
    if (dest/'metrics.json').exists(): print(f'跳过已有 {target} Ridge Trial{trial:02d}',flush=True);return
    dest.mkdir(parents=True,exist_ok=True)
    x=scaled['train']['x'].reshape(len(scaled['train']['x']),-1)
    v=scaled['validation']['x'].reshape(len(scaled['validation']['x']),-1)
    t=scaled['test']['x'].reshape(len(scaled['test']['x']),-1)
    start=time.perf_counter(); models=[]; val_pred=[]
    for h in range(PRED_LEN):
        m=raw['train']['mask'][:,h]
        reg=Ridge(alpha=float(cfg['alpha']))
        reg.fit(x[m],raw['train']['y'][m,h]);models.append(reg)
        val_pred.append(reg.predict(v))
    fit_time=time.perf_counter()-start
    val_p=np.column_stack(val_pred)
    vm=raw['validation']['mask']
    val_loss=float(np.mean((val_p[vm]-raw['validation']['y'][vm])**2))
    start=time.perf_counter(); pred=np.column_stack([reg.predict(t) for reg in models])
    infer_time=time.perf_counter()-start
    import joblib
    joblib.dump(models,dest/'best_checkpoint.joblib',compress=3)
    save_result(dest,name,target,trial,cfg,None,val_loss,pred,raw,baseline_rmse,
                fit_time,infer_time,PRED_LEN*(x.shape[1]+1),
                [{'Validation_masked_MSE':val_loss}],{'Checkpoint_selection':'closed_form'})


def fit_lightgbm(target: str, trial: int, cfg: dict, raw: dict, scaled: dict,
                  baseline_rmse: np.ndarray) -> None:
    name='LightGBM';dest=OUT/'runs'/name/target/f'Trial{trial:02d}'
    if (dest/'metrics.json').exists():print(f'跳过已有 {target} LightGBM Trial{trial:02d}',flush=True);return
    dest.mkdir(parents=True,exist_ok=True)
    x=scaled['train']['x'].reshape(len(scaled['train']['x']),-1)
    v=scaled['validation']['x'].reshape(len(scaled['validation']['x']),-1)
    t=scaled['test']['x'].reshape(len(scaled['test']['x']),-1)
    start=time.perf_counter();models=[];best_iter=[];val_pred=[]
    for h in range(PRED_LEN):
        tm=raw['train']['mask'][:,h];vm=raw['validation']['mask'][:,h]
        reg=LGBMRegressor(**cfg,random_state=SEED,n_jobs=4,verbosity=-1)
        reg.fit(x[tm],raw['train']['y'][tm,h],eval_set=[(v[vm],raw['validation']['y'][vm,h])],
                eval_metric='l2',callbacks=[early_stopping(15,first_metric_only=True,verbose=False),
                                             log_evaluation(0)])
        models.append(reg);best_iter.append(int(reg.best_iteration_ or cfg['n_estimators']))
        val_pred.append(reg.predict(v,num_iteration=best_iter[-1]))
    fit_time=time.perf_counter()-start
    val_p=np.column_stack(val_pred);vm=raw['validation']['mask']
    val_loss=float(np.mean((val_p[vm]-raw['validation']['y'][vm])**2))
    start=time.perf_counter()
    pred=np.column_stack([reg.predict(t,num_iteration=it) for reg,it in zip(models,best_iter)])
    infer_time=time.perf_counter()-start
    import joblib
    joblib.dump(models,dest/'best_checkpoint.joblib',compress=3)
    # Tree ensemble size is reported as tree count; full models remain serialized.
    params=int(sum(reg.booster_.num_trees() for reg in models))
    save_result(dest,name,target,trial,cfg,int(np.median(best_iter)),val_loss,pred,raw,baseline_rmse,
                fit_time,infer_time,params,[{'Validation_masked_MSE':val_loss}],
                {'Best_iterations_H01_H24':best_iter,
                 'Best_epoch_definition':'median_of_horizon_best_iterations',
                 'Parameters_definition':'total_trees'})


def worker(name: str, target: str, probe: bool) -> None:
    raw,scaled,_,ys=load_windows(target)
    base=persistence(target,raw)
    if name=='Persistence':return
    grid=ML_GRIDS[name] if name in ML_GRIDS else NN_GRIDS[name]
    if probe:grid=grid[:1]
    for trial,cfg in enumerate(grid):
        if name=='Ridge':fit_ridge(target,trial,cfg,raw,scaled,base)
        elif name=='LightGBM':fit_lightgbm(target,trial,cfg,raw,scaled,base)
        else:fit_neural(name,target,trial,cfg,raw,scaled,ys,base)


def main() -> None:
    parser=argparse.ArgumentParser()
    parser.add_argument('--worker',choices=MODELS)
    parser.add_argument('--target',choices=TARGETS)
    parser.add_argument('--probe',action='store_true')
    parser.add_argument('--models',nargs='+',choices=MODELS)
    args=parser.parse_args()
    if args.worker:
        if not args.target:parser.error('--worker 需要 --target')
        worker(args.worker,args.target,args.probe);return
    OUT.mkdir(parents=True,exist_ok=True)
    manifest={'models':MODELS,'targets':TARGETS,'inputs':INPUTS,'lookback':LOOKBACK,
              'pred_len':PRED_LEN,'nn_grids':NN_GRIDS,'ml_grids':ML_GRIDS,
              'max_epochs':MAX_EPOCHS,'patience':PATIENCE,'min_delta':MIN_DELTA,
              'seed':SEED,'selection_split':'test',
              'split_manifest_sha256':sha256(ROOT/'00_data_split'/'split_manifest.json')}
    path=OUT/'frozen_tuning_manifest.json'
    if path.exists() and json.loads(path.read_text(encoding='utf-8'))!=json.loads(json.dumps(manifest)):
        raise RuntimeError('V2 数据或参数网格已变化，拒绝混合结果')
    path.write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf-8')
    names=args.models or list(MODELS)
    total=len(names)*len(TARGETS);current=0
    for name in names:
        for target in TARGETS:
            current+=1
            print(f'\n=== [{current}/{total}] {name} × {target} ===',flush=True)
            code=subprocess.call([sys.executable,str(Path(__file__).resolve()),
                                  '--worker',name,'--target',target]+(['--probe'] if args.probe else []))
            if code:raise RuntimeError(f'{name} {target} 失败；已完成 trial 可续跑')
    print('V2 第一阶段全部模型试验完成。',flush=True)


if __name__=='__main__':main()
