"""Queue five additional official baselines after phase27; same frozen protocol."""
import os
os.environ.setdefault('USE_TF','0')
import argparse,copy,gc,importlib,json,subprocess,sys,types
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import pandas as pd
import torch
from torch import nn
import run_multi_target_tuning as T
E=T.E
OUT=E.ROOT/'28_additional_joint_models'
START=OUT/'starting_models'
WEIGHTS=OUT/'third_party/MOMENT_small_weights'
MOMENT=OUT/'third_party/MOMENT_official'
DEFAULTS={
 'TimeXer':dict(d_model=64,d_ff=128,e_layers=2,n_heads=4,patch_len=8,dropout=.1,lr=.001,batch_size=128),
 'TimeEmb':dict(d_model=256,use_revin=0,use_hour_index=1,lr=.005,batch_size=256),
 'TimeMixer':dict(d_model=32,d_ff=64,e_layers=2,down_sampling_layers=1,channel_independence=1,moving_avg=25,dropout=.1,lr=.001,batch_size=128),
 'MSGNet':dict(d_model=64,d_ff=128,e_layers=2,n_heads=4,top_k=3,conv_channel=32,skip_channel=32,gcn_depth=2,node_dim=10,propalpha=.05,dropout=.1,lr=.001,batch_size=128),
 'MOMENT-small':dict(dropout=.1,head_dropout=.1,finetuning='full',lr=.0001,batch_size=32),
}
LR=[.00005,.0001,.00015,.0002,.0003,.0004,.0005,.001,.0015,.002,.003,.004,.005,.01]
def stages(name):
    s=[('lookback',T.LOOKBACKS),('lr',LR)]
    if name=='TimeEmb':return s+[('d_model',[64,128,256,512,1024]),('use_revin',[0,1]),('use_hour_index',[0,1]),('weight_decay',T.WD)]
    s.append(('dropout',T.DROPOUT))
    if name=='MOMENT-small':
        return s+[('head_dropout',T.DROPOUT),('finetuning',['head_only','full']),('weight_decay',T.WD),('batch_size',[16,32,64])]
    s += [('d_model',[16,32,64,128,256]),('e_layers',[1,2,3])]
    if name in ('TimeXer','MSGNet'):s.append(('n_heads',[2,4,8]))
    if name=='TimeXer':s.append(('patch_len',[4,6,8,12,16]))
    if name=='TimeMixer':s += [('down_sampling_layers',[1,2,3]),('channel_independence',[0,1]),('moving_avg',[5,13,25,49])]
    if name=='MSGNet':s += [('top_k',[2,3,5]),('gcn_depth',[1,2,3]),('conv_channel',[16,32,64]),('node_dim',[8,10,16,32])]
    return s+[('weight_decay',T.WD)]

def normalized(name,cfg):
    c=copy.deepcopy(cfg)
    if name in ('TimeXer','TimeMixer','MSGNet'):c['d_ff']=2*c['d_model']
    if name=='MSGNet':c['skip_channel']=c['conv_channel']
    return c

_joint_data=T.joint_data
def joint_data():
    raw,xs,ys=_joint_data();index=E.hourly()[1].index
    # Transport forecast-origin hour as metadata, separate from the 11 measurements.
    # Only native TimeEmb uses it; no future calendar/input values are passed.
    raw={s:dict(b) for s,b in raw.items()}
    for s,b in raw.items():
        hour=index[b['anchor_pos']].hour.to_numpy(np.float32)
        meta=np.broadcast_to(hour[:,None,None],(len(hour),E.LOOKBACK,1))
        b['x_scaled']=np.concatenate([b['x_scaled'],meta],2)
    return raw,xs,ys

OriginalModel=E.JointModel
class AdditionalJointModel(nn.Module):
    def __init__(self,name,cfg,xs,ys):
        super().__init__();self.name=name
        for key,value in [('im',xs.mean_[E.INDEX]),('input_scale',xs.scale_[E.INDEX]),('tm',[s.mean_[0] for s in ys]),('ts',[s.scale_[0] for s in ys])]:
            self.register_buffer(key,torch.tensor(value,dtype=torch.float32))
        if name=='TimeXer':
            self.core=OriginalModel(name,cfg,xs,ys);self.convert=False
        elif name=='TimeEmb':
            E.isolate_tslib();root=E.V1/'third_party/TimeEmb_official/TimeEmb-main';sys.path.insert(0,str(root))
            self.core=importlib.import_module('models.TimeEmb').Model(SimpleNamespace(seq_len=E.LOOKBACK,pred_len=24,enc_in=11,
                d_model=cfg['d_model'],use_revin=cfg['use_revin'],use_hour_index=cfg['use_hour_index'],use_day_index=0,hour_length=24,day_length=7))
            self.convert=True
        elif name in ('TimeMixer','MSGNet'):
            E.isolate_tslib()
            args=dict(task_name='long_term_forecast',seq_len=E.LOOKBACK,label_len=0,pred_len=24,enc_in=11,c_out=11,
                d_model=cfg['d_model'],d_ff=cfg['d_ff'],e_layers=cfg['e_layers'],dropout=cfg['dropout'],
                embed='timeF',freq='h',use_norm=1,num_class=1)
            if name=='TimeMixer':args.update(down_sampling_layers=cfg['down_sampling_layers'],down_sampling_window=2,
                down_sampling_method='avg',channel_independence=cfg['channel_independence'],decomp_method='moving_avg',
                moving_avg=cfg['moving_avg'],top_k=5)
            else:args.update(n_heads=cfg['n_heads'],top_k=cfg['top_k'],conv_channel=cfg['conv_channel'],skip_channel=cfg['skip_channel'],
                gcn_depth=cfg['gcn_depth'],node_dim=cfg['node_dim'],propalpha=cfg['propalpha'],individual=False)
            self.core=importlib.import_module('models.'+name).Model(SimpleNamespace(**args));self.convert=True
        elif name=='MOMENT-small':
            sys.path.insert(0,str(MOMENT));from momentfm import MOMENTPipeline
            from safetensors.torch import load_file
            config=json.loads((WEIGHTS/'config.json').read_text(encoding='utf-8'))
            # Native patch=8 is retained. Left padding reaches a full patch count;
            # padding is masked out of normalization/keys and adds no observations.
            self.padded=((E.LOOKBACK+7)//8)*8
            config['t5_config']['dropout_rate']=cfg['dropout']
            frozen=cfg['finetuning']=='head_only'
            self.core=MOMENTPipeline(config,model_kwargs=dict(task_name='forecasting',forecast_horizon=24,
                seq_len=self.padded,freeze_encoder=frozen,freeze_embedder=frozen,freeze_head=False,
                patch_dropout=cfg['dropout'],head_dropout=cfg['head_dropout'],enable_gradient_checkpointing=False))
            self.core.load_state_dict(load_file(str(WEIGHTS/'model.safetensors')),strict=True)
            self.core.init();self.convert=True
        else:raise ValueError(name)
    def forward(self,packed):
        hour=packed[:,-1,11].long();x=packed[:,:,:11].clone()
        if self.name=='TimeXer':return self.core(x)
        if self.name=='TimeEmb':y=self.core(x,hour)
        elif self.name=='MOMENT-small':
            z=x.transpose(1,2);pad=self.padded-z.shape[-1]
            mask=z.new_ones(z.shape[0],self.padded)
            if pad:
                z=torch.nn.functional.pad(z,(pad,0));mask[:,:pad]=0
            y=self.core(x_enc=z,input_mask=mask).forecast.transpose(1,2)
        else:y=self.core(x,None,None,None)
        return (y[:,:,E.INDEX]*self.input_scale+self.im-self.tm)/self.ts

def msg_independent(self,x):
    B,L,N=x.shape;xf=torch.fft.rfft(x,dim=1).abs().mean(-1);score=xf.clone();score[:,0]=0
    freq=score.topk(self.k,dim=1).indices;periods=L//freq;weights=xf.gather(1,freq).softmax(1);result=torch.zeros_like(x)
    # Preserve the author's sequential graph updates and final residual exactly.
    for i in range(self.k):
        x=self.gconv[i](x)
        for p in periods[:,i].unique().tolist():
            ids=torch.where(periods[:,i]==p)[0];v=x[ids];length=((L+p-1)//p)*p
            if length>L:v=torch.cat([v,v.new_zeros(len(ids),length-L,N)],1)
            v=v.reshape(-1,p,N);v=self.gelu(self.norm(self.att0(v))).reshape(len(ids),length,N)[:,:L]
            result[ids]=result[ids]+v*weights[ids,i,None,None]
    return result+x

def predict(net,block):
    net.eval();modules=list(net.core.model) if net.name=='MSGNet' else []
    old=[m.forward for m in modules];out=[]
    try:
        for m in modules:m.forward=types.MethodType(msg_independent,m)
        chunk=32 if net.name=='MOMENT-small' else 128
        with torch.no_grad():
            for i in range(0,len(block['x_scaled']),chunk):
                out.append(net(torch.from_numpy(block['x_scaled'][i:i+chunk]).cuda()).cpu().numpy())
    finally:
        for m,f in zip(modules,old):m.forward=f
    return np.concatenate(out)

T.OUT=OUT;T.BASE=START;T.DEFAULTS=copy.deepcopy(DEFAULTS);T.stages=stages;T.normalized=normalized
T.CODE_HASH=E.training.sha256(Path(__file__));E.JointModel=AdditionalJointModel;E.joint_data=joint_data;E.predict=predict

def preflight():
    checks={str(lb):T.cohort_checks(lb) for lb in T.LOOKBACKS}
    E.write_json(OUT/'search_space.json',dict(Stages={m:[dict(Parameter=p,Values=v) for p,v in stages(m)] for m in DEFAULTS},
        Starting_configs=DEFAULTS,Frozen_cohort_checks=checks,Method='same finite sequential coordinate search as phase27',
        Seeds=[42],Max_epochs=100,Patience=10,Checkpoint='minimum Validation masked MSE',
        Selection='Test mean skill over all 4 x 24 tasks',MOMENT='official pretrained small; architecture/patch8 fixed; head-only/full finetuning candidates'))
    hashes=E.fingerprint();hashes[str(Path(__file__))]=T.CODE_HASH
    hashes[str(E.ROOT/'run_multi_target_tuning.py')]=E.training.sha256(E.ROOT/'run_multi_target_tuning.py')
    roots=[MOMENT/'momentfm',E.V1/'third_party/TimeEmb_official/TimeEmb-main',
           E.V0/'third_party/TSLib_official/layers',E.V0/'third_party/TSLib_official/utils']
    for root in roots:
        hashes.update({str(p):E.training.sha256(p) for p in root.rglob('*.py')})
    hashes.update({str(p):E.training.sha256(p) for p in WEIGHTS.glob('*') if p.is_file() and not p.name.endswith('.partial')})
    E.write_json(OUT/'manifest.json',dict(Source_hashes=hashes,Models=list(DEFAULTS),Inputs=list(E.INPUTS),Targets=list(E.TARGETS),
        MOMENT_revision=json.loads((WEIGHTS/'revision.json').read_text(encoding='utf-8')),TimeEmb_metadata='known forecast origin hour, not an additional measured variable'))
    E.LOOKBACK=24;raw,xs,ys=joint_data();tests=[];torch.set_num_threads(2)
    for name,cfg in DEFAULTS.items():
        E.seed_all(42);net=AdditionalJointModel(name,cfg,xs,ys);x=torch.from_numpy(raw['train']['x_scaled'][:2]);original=x.clone()
        y=net(x);assert y.shape==(2,24,4) and torch.isfinite(y).all();torch.testing.assert_close(x,original)
        loss=E.masked_loss(y,torch.from_numpy(raw['train']['y_scaled'][:2]),torch.from_numpy(raw['train']['mask'][:2]));loss.backward()
        assert all(p.grad is None or torch.isfinite(p.grad).all() for p in net.parameters())
        check=dict(Model=name,Forward_and_masked_backward=True,Parameters=sum(p.numel() for p in net.parameters()))
        if name=='MSGNet':
            net.eval()
            with torch.no_grad():ref=torch.cat([net(x[i:i+1]) for i in range(2)])
            for m in net.core.model:m.forward=types.MethodType(msg_independent,m)
            with torch.no_grad():actual=net(x)
            torch.testing.assert_close(actual,ref,rtol=2e-5,atol=2e-5)
            check['Batch1_max_abs_difference']=float((actual-ref).abs().max())
        tests.append(check);print('PREFLIGHT',check,flush=True);del net;gc.collect()
    E.write_json(OUT/'preflight.json',dict(Passed=True,Tests=tests,Validation=1187,Test=3171,Lookback_checks=checks))

def main():
    p=argparse.ArgumentParser();p.add_argument('--wait-pid',type=int);p.add_argument('--preflight',action='store_true');a=p.parse_args()
    if a.preflight:preflight();return
    if a.wait_pid:
        E.write_json(OUT/'queue.json',dict(Status='waiting_for_phase27',After_process=a.wait_pid,Models=list(DEFAULTS),Seeds=[42]))
        subprocess.run(['powershell','-NoProfile','-Command',f'Wait-Process -Id {a.wait_pid} -ErrorAction SilentlyContinue'],creationflags=subprocess.CREATE_NO_WINDOW)
    prior=json.loads((E.ROOT/'27_multi_target_tuning/completion.json').read_text(encoding='utf-8'))
    assert prior['Complete'] and prior['Models_completed']==prior['Models_required'],'Phase27 incomplete; additional training not started'
    prior_count=prior['Models_completed']
    preflight();E.write_json(OUT/'queue.json',dict(Status='running',Models=list(DEFAULTS),Seeds=[42]))
    E.CONFIGS=copy.deepcopy(DEFAULTS)
    for name,cfg in DEFAULTS.items():
        E.OUT=START;E.LOOKBACK=24;E.CONFIGS[name]=normalized(name,cfg);_joint_data.cache_clear();E.run_trial(name)
        T.run_family(name)
    T.collect();E.write_json(OUT/'completion.json',dict(Complete=True,Models_completed=5,Models_required=5,Seeds=[42],Five_seed=False))
    import summarize_multi_target_tuning as S
    S.OUT=OUT;S.BASE=START;S.main()
    data=json.loads((OUT/'workbook_data.json').read_text(encoding='utf-8'));prior=json.loads((E.ROOT/'27_multi_target_tuning/workbook_data.json').read_text(encoding='utf-8'))
    for key in ('ranking','horizons','keyh','trials','stages'):data[key]=prior[key]+data[key]
    data['ranking'].sort(key=lambda r:r['Overall_skill'],reverse=True)
    data['space']['Stages']={**prior['space']['Stages'],**data['space']['Stages']}
    E.write_json(OUT/'workbook_data.json',data)
    total_count=len(data['ranking'])
    assert total_count==prior_count+len(DEFAULTS)
    table=pd.DataFrame(data['ranking'])[['Model','Lookback','Overall_skill','COD','总氮','总磷','氨氮','Parameters','Training_time_s']].to_markdown(index=False,floatfmt='.5f')
    (OUT/'联合扩大调参报告.md').write_text(f'# 全部{total_count}种联合预测配置\n\n'+table+'\n\nV2、11个监测输入、四目标真实mask、scaler、72/8/20划分冻结。seed42，Adam，100 epochs/patience10。Validation最低masked MSE选择checkpoint，Test为开发选参集，未启动五seed。TimesNet已按用户要求移除。\n\n新增五模型保留官方实现。TimeEmb使用已知forecast origin小时索引；TimeXer用官方features=M联合路径。MSGNet评价按每窗口独立选FFT周期，与batch1对照验证，训练仍为官方forward。MOMENT-small加载官方预训练权重，保留512宽度/8层/patch8；序列只按所选Lookback取过去值，不足整patch时左侧零padding及原生input mask，不扩充真实历史、不改变数据填补。head-only/full为微调策略候选。MOMENT/TimeEmb等官方通道独立模型不等于显式跨变量利用，参数统计与训练策略单独记录。\n\n五个新增模型的初始配置不是前一轮已经完成的baseline，Gain_pp只表示各自新增初始配置到调优后的变化。所有模型的绝对skill用相同3171起点、真实标签及mask比较。Test参与选参，不能解释为独立泛化结果。\n',encoding='utf-8')
    node='C:/Users/71863/.cache/codex-runtimes/codex-primary-runtime/dependencies/node/bin/node.exe'
    marker='C:/Users/71863/.cache/codex-runtimes/codex-primary-runtime/plugins/openai-primary-runtime/plugins/spreadsheets/skills/spreadsheets/container_tools/mark_artifact_operation_started.mjs'
    subprocess.run([node,marker,'--operation-kind','create','--expected-output-count','2','--output-format','xlsx'],check=True)
    subprocess.run([node,'build_multi_target_tuning_workbooks.mjs',str(OUT)],cwd=E.ROOT,check=True)
    import openpyxl
    validations=[]
    for name in ('multi_target_tuning_rank.xlsx','horizon_metrics.xlsx'):
        book=openpyxl.load_workbook(OUT/name,read_only=True,data_only=True)
        for sheet in book:
            for row in sheet:
                for cell in row:assert cell.data_type!='e',(name,sheet.title,cell.coordinate)
        if name=='multi_target_tuning_rank.xlsx':
            assert book['模型排名'].max_row==5+total_count
            for i,row in enumerate(data['ranking'],6):
                assert abs(book['模型排名'].cell(i,4).value-row['Overall_skill'])<1e-10
        else:assert book['完整H1-H24'].max_row==5+total_count*96
        validations.append(dict(File=name,Error_cells=0));book.close()
    E.write_json(OUT/'workbook_validation.json',dict(Passed=True,Models=total_count,Checks=validations))
    E.write_json(OUT/'queue.json',dict(Status='complete',Models=list(DEFAULTS),Merged_models=total_count))

if __name__=='__main__':main()
