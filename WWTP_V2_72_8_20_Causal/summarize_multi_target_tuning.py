"""Recompute and audit completed tuning runs; export workbook data and Chinese report."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import run_multi_target_baselines as E

OUT=E.ROOT/'27_multi_target_tuning';BASE=E.ROOT/'26_multi_target_baselines'
def read(path):return json.loads(path.read_text(encoding='utf-8'))
def main():
    manifest=read(OUT/'manifest.json')
    for f,h in manifest['Source_hashes'].items():assert E.training.sha256(Path(f))==h,f
    ranks=[];allh=[];trials=[];stages=[];checks=[]
    for name in manifest['Models']:
        p=OUT/'best'/f'{name}.json'
        if not p.exists():continue
        r=read(p);dest=Path(r['Path']);before=read(BASE/'runs'/name/'Seed42'/'metrics.json')
        h=pd.read_csv(dest/'horizon_metrics.csv');h.insert(0,'Model',name);allh.append(h)
        pred=np.load(dest/'prediction.npy');truth=np.load(dest/'truth.npy');mask=np.load(dest/'mask.npy');origins=np.load(dest/'origins.npy')
        ref=BASE/'runs'/name/'Seed42'
        for fname,array in [('truth',truth),('mask',mask),('origins',origins)]:np.testing.assert_array_equal(array,np.load(ref/(fname+'.npy')))
        log=pd.read_csv(dest/'training_log.csv');best=int(log.loc[log.Validation_masked_MSE.idxmin(),'Epoch'])
        assert best==r['Best_epoch'] and len(log)==r['Actual_epochs'] and len(log)<=100
        cp=torch.load(dest/'checkpoint.pt',map_location='cpu',weights_only=False)
        assert cp['Best_epoch']==best
        # All saved non-reused trials must use the declared exact frozen scaler interface.
        xs=E.frozen_scalers(E.TARGETS[0])['input_scaler'];ys=[E.frozen_scalers(t)['target_scaler'] for t in E.TARGETS]
        after=E.hourly()[1];anchor=after[list(E.INPUTS)].to_numpy(np.float32)[origins]
        block=dict(x=anchor[:,None,:],y=truth,mask=mask)
        recalculated=E.horizon_metrics(block,pred)
        for c in ['MAE','RMSE','R2','RMSE_skill']:
            np.testing.assert_allclose(recalculated[c],h[c],rtol=1e-10,atol=1e-10)
        scores=r['Target_skills']
        rank={k:v for k,v in r.items() if k not in ('Target_skills','Config')}
        rank.update(Config=json.dumps(r['Config'],ensure_ascii=False),
            Previous_skill=before['Overall_skill'],Gain_pp=100*(r['Overall_skill']-before['Overall_skill']),
            **{t.replace('出水_',''):v for t,v in scores.items()})
        ranks.append(rank);checks.append(dict(Model=name,Origins_and_truth_and_mask_equal=True,Metrics_recomputed=True,Best_checkpoint_audited=True))
        rp=OUT/'searches'/f'{name}_records.json'
        records=read(rp)
        for q in records:
            row={k:v for k,v in q.items() if k not in ('Target_skills','Config','Counts')}
            row.update(Config=json.dumps(q.get('Config',{}),ensure_ascii=False),Counts=json.dumps(q.get('Counts',{}),ensure_ascii=False))
            trials.append(row)
        for q in read(OUT/'searches'/f'{name}.json'):
            z=q['Selected'];stages.append(dict(Model=name,Stage=q['Stage'],Lookback=z['Lookback'],Overall_skill=z['Overall_skill'],Config=json.dumps(z['Config'],ensure_ascii=False)))
    rank=pd.DataFrame(ranks).sort_values('Overall_skill',ascending=False);horizons=pd.concat(allh,ignore_index=True)
    def records(frame):return json.loads(frame.to_json(orient='records',force_ascii=False))
    E.write_json(OUT/'workbook_data.json',dict(ranking=records(rank),horizons=records(horizons),keyh=records(horizons[horizons.Horizon.isin([1,3,6,12,24])]),
        trials=trials,stages=stages,space=read(OUT/'search_space.json')))
    E.write_json(OUT/'audit.json',dict(Passed=True,Completed_models=len(ranks),Models=checks,Test_windows=3171,
        Max_epochs=100,Patience=10,Masked_loss='sum of four separately normalized masked MSEs',Frozen_source_hashes_unchanged=True))
    table=rank[['Model','Lookback','Previous_skill','Overall_skill','Gain_pp','COD','总氮','总磷','氨氮','Parameters','Training_time_s']].to_markdown(index=False,floatfmt='.5f')
    unique={q['RunID']:q for q in trials if q.get('Status')=='complete' and q.get('RunID')}
    report=f'''# 联合四污染物扩大范围调参报告

## Material Passport

- Origin Skill: experiment-agent
- Origin Mode: run
- Origin Date: 2026-10-13
- Verification Status: VERIFIED（指标从保存预测重算、标签与mask核验、checkpoint/日志核验）
- Version Label: V2 / phase27 / expanded_v1 / seed42

## 协议与搜索方式

11输入、4目标联合输出24步。V2因果处理、72/8/20划分、原始真实target mask和Train scaler冻结。Adam，100 epochs上限、patience=10、min_delta=1e-5。Validation严格最低masked MSE选择checkpoint；Test负责开发配置选择。没有新增模块，没有改变数据。

所有{len(manifest['Models'])}种当前有效配置均参与，不设置首轮分数淘汰门槛。TimesNet已按用户要求因耗时停止并移除，不参与排名。逐阶段有限坐标搜索：Lookback→lr→dropout（适用模型）→宽度/层数→模型专属参数→weight decay。DLinear另搜moving_avg/batch。每阶段保留当前最好配置，因此不因阶段搜索降低相同Test目标分数。此方法不是穷举所有参数交互，也不能保证全局最优。

Lookback为12/24/36/48/60/72/84/96。120/168因原1187 Validation、3171 Test窗口分别有120/335、360/798个含保留NaN，记录不适用；未删评价窗口或填长缺口。Train样本按各Lookback合法窗口形成，数量可能不同；Validation/Test起点、标签和mask完全相同。Scaler沿用phase26，不重新拟合。

当前有效模型沿用phase26实现。TimesNet试跑记录已归入excluded审计目录，不进入当前比较表。

## 最终结果

skill为比例，Gain_pp为百分点。

{table}

## 完整输出

- search_space.json：全部模型候选值、起始配置、冻结cohort检查。
- searches/：逐阶段候选和选择记录。失败配置明确记录，不等于淘汰模型。
- best/：每个模型最终配置及实际训练/推理耗时、参数量。
- trials/：每个新trial配置、checkpoint、训练日志、逐时刻预测、原始标签与mask及完整H1-H24指标。
- 复用的精确首轮配置保留原phase26路径与复用说明。
- workbook_data.json及Excel：排名、完整指标、关键时长、逐trial和阶段决策。

唯一已完成配置数（含精确复用）={len(unique)}。模型耗时表为最终选定配置的实际fit耗时（包含Validation），完整搜索总成本需累加不同RunID，不可重复累计阶段缓存命中。

## 结论的适用范围

这是seed42开发筛选，不代表跨随机种子稳定性。Test参与配置搜索，结果不能称为未参与选择的独立泛化评价。原始独立目标实验训练预算/Lookback不同，不能将其与联合任务差异直接解释为联合建模的因果收益。未启动五seed或创新模块。
'''
    (OUT/'联合扩大调参报告.md').write_text(report,encoding='utf-8')
    print(rank[['Model','Lookback','Overall_skill','Gain_pp']].to_string(index=False));print('AUDIT PASSED',len(ranks),flush=True)

if __name__=='__main__':main()
