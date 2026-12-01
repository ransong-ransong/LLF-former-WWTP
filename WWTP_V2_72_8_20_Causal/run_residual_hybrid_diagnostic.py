"""Experiment 1: frozen DLinear plus trainable official ModernTCN residual correction."""
from __future__ import annotations

import importlib
import json
import os
from pathlib import Path
import random
import sys
import time

os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')

import joblib
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset

from config import INPUTS, MAX_EPOCHS, MIN_DELTA, PATIENCE, ROOT, TARGETS, V0, V1
import run_v2_tuning as training
from run_frozen_model_fusion_diagnostic import val_inference


OUT = ROOT/'12_residual_hybrid_diagnostic'
BASE = ROOT/'06_final_baseline'
SEED = 42
LOOKBACKS = {'DLinear': dict(zip(TARGETS,(48,96,12,24))),
             'ModernTCN': dict(zip(TARGETS,(24,96,72,24)))}


def frozen_config():
    return json.loads((BASE/'frozen_final_configurations.json').read_text(encoding='utf-8'))['configurations']


def frozen_path(model,target):
    trial=frozen_config()[model][target]['Selected_trial']
    return BASE/'five_seeds'/'Seed42'/'runs'/model/target/f'Trial{trial:02d}'


def load_parts(model,target):
    lb=LOOKBACKS[model][target]
    with np.load(ROOT/'05_lookback_search'/f'L{lb:03d}'/'windows'/f'{target}.npz') as f:
        raw={split:{key:f[f'{split}_{key}'] for key in ('x','y','mask','hour','anchor_pos')}
             for split in ('train','validation','test')}
    scales=joblib.load(BASE/'scalers'/f'L{lb:03d}'/f'{target}_train_scalers.joblib')
    assert all(raw[part]['x'].shape[1:]==(lb,len(INPUTS)) for part in raw)
    return raw,scales['input_scaler'],scales['target_scaler']


def frozen_manifest():
    frozen=frozen_config()
    paths=[BASE/'frozen_final_configurations.json',ROOT/'config.py',ROOT/'run_v2_tuning.py',
        V0/'third_party'/'TSLib_official'/'models'/'DLinear.py',
        V0/'third_party'/'TSLib_official'/'layers'/'Autoformer_EncDec.py',
        V1/'third_party'/'ModernTCN_official'/'ModernTCN-Long-term-forecasting'/'models'/'ModernTCN.py']
    for model in LOOKBACKS:
        for target in TARGETS:
            lb=LOOKBACKS[model][target]
            assert frozen[model][target]['Lookback']==lb
            paths.extend([ROOT/'05_lookback_search'/f'L{lb:03d}'/'windows'/f'{target}.npz',
                BASE/'scalers'/f'L{lb:03d}'/f'{target}_train_scalers.joblib',
                frozen_path(model,target)/'best_checkpoint.pt',
                frozen_path(model,target)/'test_prediction.npy'])
    hashes={str(p):training.sha256(p) for p in dict.fromkeys(paths)}
    value={'experiment':'seed42 DLinear frozen + ModernTCN residual correction',
        'seed':SEED,'lookbacks':LOOKBACKS,'pred_len':24,'inputs':INPUTS,'targets':TARGETS,
        'frozen_hyperparameters':{m:{t:frozen[m][t]['Hyperparameters'] for t in TARGETS} for m in LOOKBACKS},
        'target_scale':'ModernTCN frozen Train target scaler',
        'dlinear_scale_conversion':'DLinear scaled forecast -> physical units -> ModernTCN target space',
        'residual_mask':'original true target mask only',
        'train_window_rule':'intersection of DLinear and ModernTCN forecast origins per target',
        'optimizer':'Adam','loss':'masked final-prediction scaled MSE',
        'max_epochs':MAX_EPOCHS,'patience':PATIENCE,'min_delta':MIN_DELTA,
        'checkpoint':'minimum Validation masked final-prediction MSE; no Test selection',
        'test_role':'evaluation only for this experiment; earlier V2 baseline selection used Test',
        'DLinear_frozen':True,'ModernTCN_frozen_hyperparameters':True,'source_hashes':hashes}
    OUT.mkdir(exist_ok=True)
    dest=OUT/'experiment_manifest.json'
    if dest.exists():
        existing=json.loads(dest.read_text(encoding='utf-8'))
        if existing!=json.loads(json.dumps(value)):
            raise RuntimeError('Frozen sources or protocol changed; refuse to mix residual experiments')
    dest.write_text(json.dumps(value,ensure_ascii=False,indent=2),encoding='utf-8')
    return value


def common_windows(target):
    dl,xs_dl,ys_dl=load_parts('DLinear',target)
    tc,xs_tc,ys_tc=load_parts('ModernTCN',target)
    aligned={}
    for split in ('train','validation','test'):
        p,q=dl[split],tc[split]
        origin,idx_dl,idx_tc=np.intersect1d(p['anchor_pos'],q['anchor_pos'],return_indices=True)
        assert np.array_equal(origin,p['anchor_pos'][idx_dl])
        assert np.array_equal(origin,q['anchor_pos'][idx_tc])
        assert len(origin)>0 and np.all(np.diff(origin)>0)
        np.testing.assert_array_equal(p['mask'][idx_dl],q['mask'][idx_tc])
        np.testing.assert_array_equal(p['y'][idx_dl],q['y'][idx_tc])
        np.testing.assert_array_equal(p['hour'][idx_dl],q['hour'][idx_tc])
        aligned[split]={'origin':origin,'dl':{k:v[idx_dl] for k,v in p.items()},
                         'tc':{k:v[idx_tc] for k,v in q.items()},
                         'dlinear_index':idx_dl,'tcn_index':idx_tc}
        if split!='train':
            assert len(origin)==len(p['x'])==len(q['x'])
    return aligned,xs_dl,ys_dl,xs_tc,ys_tc


def dlinear_baseline(target,paired,xs_dl,ys_dl,device):
    item=frozen_config()['DLinear'][target]
    path=frozen_path('DLinear',target)
    output={}
    for split,block in paired.items():
        raw=block['dl'];x=xs_dl.transform(raw['x'].reshape(-1,11)).reshape(raw['x'].shape).astype(np.float32)
        if split=='test':
            pred=np.load(path/'test_prediction.npy')[block['dlinear_index']]
        else:
            pred=val_inference(path,'DLinear',target,item,x,raw['hour'],ys_dl,device)
        assert pred.shape==raw['y'].shape and np.isfinite(pred).all()
        output[split]=pred
        dest=OUT/'dlinear_frozen_predictions'/target;dest.mkdir(parents=True,exist_ok=True)
        np.save(dest/f'{split}_prediction.npy',pred)
    return output


def prepare(target,device):
    paired,xs_dl,ys_dl,xs_tc,ys_tc=common_windows(target)
    dl=dlinear_baseline(target,paired,xs_dl,ys_dl,device)
    arrays={}
    for split,block in paired.items():
        raw=block['tc'];shape=raw['x'].shape
        x=xs_tc.transform(raw['x'].reshape(-1,11)).reshape(shape).astype(np.float32)
        y=np.zeros(raw['y'].shape,dtype=np.float32)
        mask=raw['mask']
        y[mask]=((raw['y'][mask]-ys_tc.mean_[0])/ys_tc.scale_[0]).astype(np.float32)
        baseline=((dl[split]-ys_tc.mean_[0])/ys_tc.scale_[0]).astype(np.float32)
        assert np.isfinite(x).all() and np.isfinite(y).all() and np.isfinite(baseline).all()
        arrays[split]={**raw,'x':x,'y_scaled':y,'dlinear_scaled':baseline,
                       'dlinear_raw':dl[split], 'origin':block['origin'],
                       'persistence_raw':np.repeat(raw['x'][:,-1,INPUTS.index(target),None],24,axis=1)}
    return arrays,ys_tc


def isolate_tcn():
    for key in list(sys.modules):
        if key in ('models','layers') or key.startswith(('models.','layers.')):
            del sys.modules[key]
    roots=(str(V0/'third_party'/'TSLib_official'),
           str(V1/'third_party'/'ModernTCN_official'/'ModernTCN-Long-term-forecasting'))
    sys.path[:]=[entry for entry in sys.path if entry not in roots]
    sys.path.insert(0,roots[1])
    importlib.invalidate_caches()


def forecast(net,x,hour,device):
    net.eval()
    with torch.no_grad():
        return training.predict_batches(net,torch.from_numpy(x).to(device),
                                        torch.from_numpy(hour).to(device))


def train_target(target,device):
    dest=OUT/'runs'/target
    if (dest/'metrics.json').exists():
        print(f'Skip completed {target}',flush=True);return
    dest.mkdir(parents=True,exist_ok=True)
    arrays,ys=prepare(target,device)
    frozen=frozen_config();cfg=frozen['ModernTCN'][target]['Hyperparameters']
    training.LOOKBACK=LOOKBACKS['ModernTCN'][target]
    random.seed(SEED);np.random.seed(SEED);torch.manual_seed(SEED)
    torch.set_num_threads(4)
    if device.type=='cuda':torch.cuda.manual_seed_all(SEED)
    isolate_tcn()
    net=training.Forecast24('ModernTCN',target,cfg).to(device)
    trainable=sum(p.numel() for p in net.parameters() if p.requires_grad)
    dl_params=json.loads((frozen_path('DLinear',target)/'metrics.json').read_text(encoding='utf-8'))['Parameters']
    gen=torch.Generator().manual_seed(SEED)
    tr=arrays['train'];va=arrays['validation'];te=arrays['test']
    loader=DataLoader(TensorDataset(torch.from_numpy(tr['x']),torch.from_numpy(tr['y_scaled']),
        torch.from_numpy(tr['mask']),torch.from_numpy(tr['hour']),torch.from_numpy(tr['dlinear_scaled'])),
        batch_size=int(cfg['batch_size']),shuffle=True,generator=gen)
    val={key:torch.from_numpy(va[key]).to(device) for key in ('x','y_scaled','mask','hour','dlinear_scaled')}
    opt=torch.optim.Adam(net.parameters(),lr=float(cfg['lr']),weight_decay=float(cfg.get('weight_decay',0.)))
    history=[];best=float('inf');best_epoch=0;no_gain=0
    start=time.perf_counter()
    for epoch in range(1,MAX_EPOCHS+1):
        net.train();err_total=0.;count_total=0
        for bx,by,bm,bh,bd in loader:
            bx,by,bm,bh,bd=(v.to(device) for v in (bx,by,bm,bh,bd))
            opt.zero_grad(set_to_none=True)
            final=bd+net(bx,bh)
            err=((final-by)**2*bm).sum();count=bm.sum()
            (err/count).backward();opt.step()
            err_total+=float(err.item());count_total+=int(count.item())
        net.eval();val_err=0.;val_count=0
        with torch.no_grad():
            for i in range(0,len(val['x']),1024):
                j=slice(i,i+1024)
                final=val['dlinear_scaled'][j]+net(val['x'][j],val['hour'][j])
                vm=val['mask'][j]
                val_err+=float((((final-val['y_scaled'][j])**2)*vm).sum().item())
                val_count+=int(vm.sum().item())
        train_loss=err_total/count_total;val_loss=val_err/val_count
        if val_loss<best-MIN_DELTA:
            best=val_loss;best_epoch=epoch;no_gain=0
            torch.save({'state_dict':net.state_dict(),'Model':'ModernTCN_residual_correction',
                'Target':target,'Seed':SEED,'Hyperparameters':cfg,
                'DLinear_lookback':LOOKBACKS['DLinear'][target],
                'ModernTCN_lookback':LOOKBACKS['ModernTCN'][target],
                'Best_epoch':epoch,'Validation_best_final_masked_MSE_scaled':best,
                'Frozen_DLinear_checkpoint':str(frozen_path('DLinear',target)/'best_checkpoint.pt'),
                'Frozen_DLinear_sha256':training.sha256(frozen_path('DLinear',target)/'best_checkpoint.pt')},
                dest/'best_checkpoint.pt')
        else:no_gain+=1
        elapsed=time.perf_counter()-start
        history.append({'Epoch':epoch,'Train_final_masked_MSE_scaled':train_loss,
            'Validation_final_masked_MSE_scaled':val_loss,'Best_epoch':best_epoch,'Elapsed_s':elapsed})
        print(f'{target} residual epoch {epoch}/{MAX_EPOCHS}: Train={train_loss:.6f} '
              f'Val={val_loss:.6f} Best={best_epoch}',flush=True)
        if no_gain>=PATIENCE:break
    train_time=time.perf_counter()-start
    checkpoint=torch.load(dest/'best_checkpoint.pt',map_location=device,weights_only=False)
    net.load_state_dict(checkpoint['state_dict'])
    correction={}
    start=time.perf_counter()
    for split,block in arrays.items():
        correction[split]=forecast(net,block['x'],block['hour'],device)
        assert correction[split].shape==block['y'].shape
    inference_time=time.perf_counter()-start
    corrected_raw=te['dlinear_raw']+correction['test'].astype(np.float64)*ys.scale_[0]
    assert np.isfinite(corrected_raw).all()
    np.save(dest/'test_prediction.npy',corrected_raw)
    np.save(dest/'test_correction_scaled.npy',correction['test'])
    np.save(dest/'test_correction_raw.npy',correction['test']*ys.scale_[0])
    for split,block in arrays.items():
        np.savez_compressed(dest/f'{split}_alignment.npz',origin=block['origin'],
            actual=block['y'],mask=block['mask'])
    baseline=te['persistence_raw']
    baseline_rmse=training.metrics_by_step(te['y'],baseline,te['mask']).RMSE.to_numpy()
    h=training.metrics_by_step(te['y'],corrected_raw,te['mask'],baseline_rmse)
    h.to_csv(dest/'test_horizon_metrics.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(history).to_csv(dest/'training_history.csv',index=False,encoding='utf-8-sig')
    result={'Model':'ResidualHybrid','Target':target,'Seed':SEED,'Hyperparameters':cfg,
        'DLinear_lookback':LOOKBACKS['DLinear'][target],
        'ModernTCN_lookback':LOOKBACKS['ModernTCN'][target],
        'Train_windows':len(tr['x']),'Validation_windows':len(va['x']),'Test_windows':len(te['x']),
        'Train_true_labels':int(tr['mask'].sum()),'Validation_true_labels':int(va['mask'].sum()),
        'Test_true_labels':int(te['mask'].sum()),'Best_epoch':best_epoch,
        'Validation_best_final_masked_MSE_scaled':best,
        'Training_time_s':train_time,'Inference_time_s':inference_time,
        'ModernTCN_trainable_parameters':trainable,'DLinear_frozen_parameters':dl_params,
        'Total_parameters':trainable+dl_params,'Test_mean_skill':float(h.RMSE_skill.mean()),
        'Test_mean_MAE':float(h.MAE.mean()),'Test_mean_RMSE':float(h.RMSE.mean()),
        'Test_mean_R2':float(h.R2.mean()),'Test_wins_persistence':int((h.RMSE_skill>0).sum()),
        'Checkpoint_selection':'Validation final y_hat masked MSE only',
        'Test_configuration_selection':False}
    (dest/'metrics.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(f'Completed {target}: Test mean skill {result["Test_mean_skill"]:.2%}, '
          f'Train windows {result["Train_windows"]}, best epoch {best_epoch}',flush=True)
    del net
    if device.type=='cuda':torch.cuda.empty_cache()


def main():
    frozen_manifest()
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    for target in TARGETS:train_target(target,device)
    frozen_manifest()
    print('PASS: four seed42 residual fits, DLinear frozen, no Test-based checkpoint or parameter selection.',flush=True)


if __name__=='__main__':main()
