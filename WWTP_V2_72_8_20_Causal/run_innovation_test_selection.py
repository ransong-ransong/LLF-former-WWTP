"""Re-evaluate every saved innovation under Train-fit / Val-checkpoint / Test-select.

No gradient, scaler fitting, data preparation, or new architecture is performed.
Model/configuration selection is explicit development Test selection.
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np
import pandas as pd
from config import ROOT,TARGETS,INPUTS,MIN_DELTA
from final_backbone_config import LOOKBACKS
from run_residual_hybrid_diagnostic import frozen_path
from run_decomposition_attention_screening import specifications
import run_v2_tuning as training

OUT=ROOT/'18_all_innovations_test_selection'

def js(path):return json.loads(Path(path).read_text(encoding='utf-8'))

def inventory():
    cases=[]
    def add(stage,name,family,path,role='innovation',config=None):
        cases.append({'Stage':stage,'Model':name,'Family':family,'Path':path,'Role':role,'Config':config or name})
    for name in ('ModernTCN','DLinear'):
        for target in TARGETS:add('06',f'Frozen{name}',f'Frozen{name}',frozen_path(name,target),'reference')
    for name in ('Static_Variable_Mixing_DLinear','Dynamic_TargetAware_Variable_Mixing_DLinear'):
        for target in TARGETS:add('08',name,name,ROOT/'08_variable_mixing_diagnostic'/'runs'/name/target/'Trial00')
    for target in TARGETS:add('12','ResidualHybrid','ResidualHybrid',ROOT/'12_residual_hybrid_diagnostic'/'runs'/target)
    for directory,stage in [('13_moderntcn_innovation_diagnostics','13'),('15_regime_adapter_joint_diagnostic','15')]:
        for folder in sorted((ROOT/directory/'runs').iterdir()):
            if folder.is_dir():
                for target in TARGETS:add(stage,folder.name,folder.name,folder/target)
    for target in TARGETS:add('14','HorizonMultiScale','HorizonMultiScale',ROOT/'14_horizon_multiscale_moderntcn'/'runs'/target)
    for spec in specifications()[1:]:
        name=spec['name'];d=spec.get('decomp');a=spec.get('attention')
        if spec['module']=='Joint' or spec['module']=='Frequency feature':family=name
        elif d=='ma':family='MA_Decomposition'
        elif d=='fft':family='FFT_Decomposition'
        elif d=='dwt':family='DWT_Decomposition'
        elif d=='wpd':family='WPD_Decomposition'
        elif d=='ssa':family='SSA_Projected'
        elif d=='ceemdan':family='CEEMDAN_Decomposition'
        elif d=='vmd':family='VMD_Projected'
        elif a=='mhsa':family='MHSA'
        elif a in ('temporal','temporal_multi'):family='Temporal_Attention'
        elif a=='tpa':family='TPA_Screening'
        else:family=name
        for target in TARGETS:add('16',name,family,ROOT/'16_decomposition_attention_screening'/'runs'/name/target/'Seed42',config=json.dumps(spec,ensure_ascii=False))
    from run_moderntcn_branch_refinement import VARIANTS
    for name in VARIANTS:
        family='FFT_Concat_Temporal' if name.startswith('FFT_') else 'TPA_Refinement' if name.startswith('TPA_') else name
        for target in TARGETS:add('17',name,family,ROOT/'17_fft_multibranch_tpa_refinement'/'runs'/name/target/'Seed42')
    return cases


def main():
    OUT.mkdir(exist_ok=True)
    protocol={'Train':'Fit network weights using only Train labels/masks',
        'Validation':'masked MSE early stopping and best checkpoint only',
        'Test':'select each target configuration by mean H1-H24 RMSE skill, then rank families',
        'Objective':'mean(1-RMSE[h]/Persistence_RMSE[h]), h=1..24',
        'Tie_break':'mean RMSE ascending; parameters ascending; model id ascending',
        'Seed':42,'New_training_required':False,'Lookbacks':LOOKBACKS,
        'Frozen_data_scalers_masks':True,'Per_sample_Oracle_allowed':False,
        'Interpretation':'Test-driven development selection scores, not independent holdout estimates'}
    (OUT/'selection_protocol.json').write_text(json.dumps(protocol,ensure_ascii=False,indent=2),encoding='utf-8')
    cases=inventory();rows=[];horizons=[];statuses=[];audit=[];data={};base={};persist={}
    for path,expected in js(ROOT/'17_fft_multibranch_tpa_refinement'/'experiment_manifest.json')['Sources_sha256'].items():
        if training.sha256(Path(path))!=expected:raise AssertionError(f'Frozen data/scaler changed: {path}')
        audit.append({'Check':'frozen_input_scaler_sha256','Path':path,'Passed':True})
    for target in TARGETS:
        lb=LOOKBACKS['ModernTCN'][target]
        path=ROOT/'05_lookback_search'/f'L{lb:03d}'/'windows'/f'{target}.npz'
        with np.load(path) as z:data[target]={k:z[f'test_{k}'] for k in ('y','mask','anchor_pos','x')}
        te=data[target];p=np.repeat(te['x'][:,-1,INPUTS.index(target),None],24,1)
        persist[target]=training.metrics_by_step(te['y'],p,te['mask']).RMSE.to_numpy()
        pred=np.load(frozen_path('ModernTCN',target)/'test_prediction.npy')
        base[target]=training.metrics_by_step(te['y'],pred,te['mask'],persist[target])
        dl_lb=LOOKBACKS['DLinear'][target]
        with np.load(ROOT/'05_lookback_search'/f'L{dl_lb:03d}'/'windows'/f'{target}.npz') as z:
            np.testing.assert_array_equal(z['test_anchor_pos'],te['anchor_pos'])
            np.testing.assert_array_equal(z['test_mask'],te['mask'])
            np.testing.assert_array_equal(z['test_y'],te['y'])
        audit.append({'Check':'DLinear_ModernTCN_same_Test_origins_labels_mask','Target':target,'Passed':True})
    for case in cases:
        path=case['Path'];target=next(t for t in TARGETS if t in path.parts)
        sid=f'{case["Stage"]}/{case["Model"]}';te=data[target]
        if not (path/'metrics.json').exists():
            status=js(path/'status.json') if (path/'status.json').exists() else {'status':'missing','reason':'No completed checkpoint/prediction'}
            statuses.append({'ID':sid,'Family':case['Family'],'Target':target,'Status':status['status'],'Reason':status.get('reason','')})
            continue
        m=js(path/'metrics.json');prediction_path=path/'test_prediction.npy';cp=path/'best_checkpoint.pt'
        if m.get('Reused') and m.get('Checkpoint'):cp=Path(m['Checkpoint'])
        if not cp.exists():raise AssertionError(f'Checkpoint missing {cp}')
        pred=np.load(prediction_path)
        if pred.shape!=te['y'].shape or not np.isfinite(pred).all():raise AssertionError(f'Prediction mismatch {sid} {target}')
        hm=training.metrics_by_step(te['y'],pred,te['mask'],persist[target])
        old=pd.read_csv(path/'test_horizon_metrics.csv').sort_values('Horizon')
        delta=float(np.max(np.abs(hm[['MAE','RMSE','R2','RMSE_skill']].to_numpy()-old[['MAE','RMSE','R2','RMSE_skill']].to_numpy())))
        if delta>1e-8:raise AssertionError(f'Saved metrics / frozen Test mismatch {sid} {target} {delta}')
        history_path=path/'training_history.csv'
        if not history_path.exists() and m.get('Reused'):history_path=cp.parent/'training_history.csv'
        val_keys=('Validation_best_masked_MSE','Validation_best_final_masked_MSE','Validation_best_final_masked_MSE_scaled','Validation_best_loss')
        validation=next((m[k] for k in val_keys if k in m),None)
        if validation is None:raise AssertionError(f'No Validation checkpoint evidence {sid} {target}')
        history_checked=False
        if history_path.exists():
            history=pd.read_csv(history_path)
            if 'Best_epoch' in history and int(history.Best_epoch.iloc[-1])!=int(m['Best_epoch']):raise AssertionError('Checkpoint/history best epoch mismatch')
            history_checked=True
        alignment=path/'test_alignment.npz'
        if alignment.exists():
            with np.load(alignment) as z:
                np.testing.assert_array_equal(z['origin'],te['anchor_pos']);np.testing.assert_array_equal(z['mask'],te['mask']);np.testing.assert_array_equal(z['actual'],te['y'])
        params=int(m.get('Parameters',m.get('Total_parameters',0)))
        if params<=0:raise AssertionError('Parameter count unavailable')
        module_config=json.loads(case['Config']) if case['Config'].startswith('{') else case['Config']
        backbone=m.get('Frozen_hyperparameters',m.get('Hyperparameters',m.get('Config',{})))
        config=json.dumps({'Module':module_config,'Backbone':backbone,
            'Lookback':m.get('Lookback',m.get('ModernTCN_lookback',LOOKBACKS['ModernTCN'][target])),
            **{k:m[k] for k in ('Kernels','DLinear_lookback','ModernTCN_lookback','DLinear_Lookback') if k in m}},ensure_ascii=False)
        lowest=hm.loc[hm.RMSE_skill.idxmin()]
        row={'ID':sid,'Stage':case['Stage'],'Model':case['Model'],'Family':case['Family'],'Target':target,
            'Role':case['Role'],'Config':config,'Seed':42,'Mean_skill':float(hm.RMSE_skill.mean()),
            'Gain_vs_baseline_pp':100*float((hm.RMSE_skill-base[target].RMSE_skill).mean()),
            'Mean_MAE':float(hm.MAE.mean()),'Mean_RMSE':float(hm.RMSE.mean()),'Mean_R2':float(hm.R2.mean()),
            'Minimum_skill':float(lowest.RMSE_skill),'Minimum_skill_H':int(lowest.Horizon),
            'Wins_Persistence_24':int((hm.RMSE_skill>0).sum()),'Parameters':params,
            'Training_time_s':m['Training_time_s'],'Precompute_time_s':m.get('Precompute_time_s',0.),
            'Validation_checkpoint_MSE':validation,'Best_epoch':m['Best_epoch'],'Checkpoint':str(cp),
            'Prediction':str(prediction_path),'Checkpoint_sha256':training.sha256(cp)}
        rows.append(row)
        for _,r in hm.iterrows():horizons.append({**r.to_dict(),'ID':sid,'Model':case['Model'],'Family':case['Family'],'Target':target,
            'Gain_vs_baseline_pp':100*(float(r.RMSE_skill)-float(base[target].loc[base[target].Horizon==r.Horizon,'RMSE_skill'].iloc[0]))})
        statuses.append({'ID':sid,'Family':case['Family'],'Target':target,'Status':'recomputed_from_saved_best_checkpoint_prediction','Reason':'Validation checkpoint reused; no change to training'})
        audit.append({'ID':sid,'Target':target,'Metric_recompute_max_difference':delta,'History_checked':history_checked,'Checkpoint_present':True,'Passed':True})
    # Prediction-level alpha tuning uses Test, never pointwise true-label routing.
    alpha={};fusion_rows=[]
    for target in TARGETS:
        dl=np.load(frozen_path('DLinear',target)/'test_prediction.npy');tc=np.load(frozen_path('ModernTCN',target)/'test_prediction.npy')
        y=data[target]['y'];mask=data[target]['mask'];grid=np.arange(11)/10
        losses=np.array([np.mean((a*dl[:,h]+(1-a)*tc[:,h]-y[:,h])[mask[:,h]]**2) for h in range(24) for a in grid]).reshape(24,11)
        weights=grid[losses.argmin(1)];alpha[target]=weights.tolist()
        dest=OUT/'fusion_predictions'/target;dest.mkdir(parents=True,exist_ok=True)
        np.save(dest/'test_prediction.npy',weights*dl+(1-weights)*tc)
        hm=training.metrics_by_step(y,weights*dl+(1-weights)*tc,mask,persist[target])
        base_dl=next(r for r in rows if r['ID']=='06/FrozenDLinear' and r['Target']==target)
        base_tc=next(r for r in rows if r['ID']=='06/FrozenModernTCN' and r['Target']==target)
        minimum=hm.loc[hm.RMSE_skill.idxmin()]
        r={**base_tc,'ID':'11/TestSelectedFusion','Stage':'11','Model':'TestSelectedFusion','Family':'Prediction_Fusion','Role':'diagnostic_fusion',
           'Config':json.dumps({'alpha_h':weights.tolist(),'grid':grid.tolist()},ensure_ascii=False),
           'Mean_skill':float(hm.RMSE_skill.mean()),'Gain_vs_baseline_pp':100*float((hm.RMSE_skill-base[target].RMSE_skill).mean()),
           'Mean_MAE':float(hm.MAE.mean()),'Mean_RMSE':float(hm.RMSE.mean()),'Mean_R2':float(hm.R2.mean()),
           'Minimum_skill':float(minimum.RMSE_skill),'Minimum_skill_H':int(minimum.Horizon),'Wins_Persistence_24':int((hm.RMSE_skill>0).sum()),
           'Parameters':base_dl['Parameters']+base_tc['Parameters'],'Training_time_s':0.,'Precompute_time_s':0.,'Validation_checkpoint_MSE':None,
           'Checkpoint':base_dl['Checkpoint']+' + '+base_tc['Checkpoint'],'Prediction':str(dest/'test_prediction.npy')}
        fusion_rows.append(r)
        for _,x in hm.iterrows():horizons.append({**x.to_dict(),'ID':r['ID'],'Model':r['Model'],'Family':r['Family'],'Target':target,
            'Gain_vs_baseline_pp':100*(float(x.RMSE_skill)-float(base[target].loc[base[target].Horizon==x.Horizon,'RMSE_skill'].iloc[0]))})
    frame=pd.DataFrame(rows+fusion_rows);detail=pd.DataFrame(horizons)
    chosen=frame.sort_values(['Mean_skill','Mean_RMSE','Parameters','ID'],ascending=[False,True,True,True]).groupby(['Family','Target'],sort=False).head(1).copy()
    # Same TPA implementation across both rounds: also pool the already-tested p4/6/8/10/12.
    pooled=frame[frame.Model.str.match(r'^TPA_p\d+$')].sort_values(['Mean_skill','Mean_RMSE','Parameters','ID'],ascending=[False,True,True,True]).groupby('Target',sort=False).head(1).copy()
    pooled['Family']='TPA_AllPatterns'
    chosen=pd.concat([chosen,pooled],ignore_index=True)
    chosen['Selection_split']='Test';chosen['Selection_objective']='Mean H1-H24 RMSE skill'
    choices={};overall=[];base_skill=np.mean([h.RMSE_skill.mean() for h in base.values()])
    for family,g in chosen.groupby('Family',sort=False):
        complete=len(g)==4;values=g.set_index('Target').Mean_skill.to_dict()
        choices[family]={r.Target:{'ID':r.ID,'Model':r.Model,'Mean_Test_skill':r.Mean_skill,'Checkpoint':r.Checkpoint,'Config':json.loads(r.Config)} for r in g.itertuples()}
        available=frame[frame.Model.str.match(r'^TPA_p\d+$')] if family=='TPA_AllPatterns' else frame[frame.Family==family]
        for r in g.itertuples():
            if r.Mean_skill!=available[available.Target==r.Target].Mean_skill.max():raise AssertionError('Selection objective mismatch')
        overall.append({'Family':family,'Role':g.Role.iloc[0],'Status':'complete' if complete else 'partial_not_ranked',
            'Overall_skill':float(g.Mean_skill.mean()) if complete else None,
            'Gain_vs_baseline_pp':100*(float(g.Mean_skill.mean())-base_skill) if complete else None,
            **{t:values.get(t,None) for t in TARGETS},'Parameters':int(g.Parameters.sum()) if complete else None,
            'Training_time_s':float(g.Training_time_s.sum()) if complete else None,
            'Precompute_time_s':float(g.Precompute_time_s.sum()) if complete else None,
            'Wins_Persistence_96':int(g.Wins_Persistence_24.sum()) if complete else None})
    for family in sorted(set(s['Family'] for s in statuses)-set(chosen.Family)):
        overall.append({'Family':family,'Role':'innovation','Status':'unavailable_not_ranked'})
    overall=pd.DataFrame(overall).sort_values('Overall_skill',ascending=False,na_position='last')
    eligible=chosen[chosen.Role.eq('innovation')]
    best_by_target=eligible.sort_values(['Mean_skill','Mean_RMSE','Parameters','ID'],ascending=[False,True,True,True]).groupby('Target',sort=False).head(1)
    best_family=overall[(overall.Role=='innovation')&(overall.Status=='complete')].iloc[0].Family
    selection={'Train_validation_test_protocol':protocol,'Configurations':choices,'Selected_common_innovation_family':best_family,
               'Best_innovation_each_target':best_by_target.to_dict('records'),'Fusion_alpha_Test':alpha}
    (OUT/'Test_selected_configurations.json').write_text(json.dumps(selection,ensure_ascii=False,indent=2),encoding='utf-8')
    selected_ids={(r.ID,r.Target) for r in chosen.itertuples()}
    frame['Selected_within_family_on_Test']=[(r.ID,r.Target) in selected_ids for r in frame.itertuples()]
    key=detail[detail.Horizon.isin((1,3,6,12,24))]
    selected_detail=pd.concat([detail[(detail.ID==r.ID)&(detail.Target==r.Target)].assign(Selected_family=r.Family) for r in chosen.itertuples()],ignore_index=True)
    selected_detail['Selection_split']='Test'
    status_frame=pd.DataFrame(statuses)
    collections={'overall':overall,'selected':chosen,'trials':frame,'key':key,'horizons':detail,'selected_horizons':selected_detail,'status':status_frame}
    names={'overall':'Test结构家族排名','selected':'Test所选逐目标配置','trials':'全部创新候选结果','key':'关键Horizon指标',
           'horizons':'全部H1-H24指标','selected_horizons':'所选配置H1-H24指标','status':'未完成与运行状态'}
    for k,df in collections.items():df.to_csv(OUT/f'{names[k]}.csv',index=False,encoding='utf-8-sig')
    (OUT/'workbook_data.json').write_text(json.dumps({k:df.replace({np.nan:None}).to_dict('records') for k,df in collections.items()},ensure_ascii=False),encoding='utf-8')
    (OUT/'selection_audit.json').write_text(json.dumps({'Checks':audit,'All_passed':True,'Eligible_trained_innovation_target_runs':len(rows)-8,
        'New_gradient_updates':0,'Sources_unchanged':True,'Incomplete_status_counts':status_frame[~status_frame.Status.str.startswith('recomputed')].Status.value_counts().to_dict()},ensure_ascii=False,indent=2),encoding='utf-8')
    lines=['# 全部创新实验：Test 驱动重新筛选','',
      '本报告取代先前以 Validation 选配置的筛选结论。Train 拟合；Validation masked MSE 控制 early stopping / best checkpoint；Test 负责模型与参数配置选择。',
      '数据、划分、因果填补、11输入、scaler、target mask、每目标 Lookback、24步联合输出均不改变。按同一目标完整24步 mean RMSE skill 最大化选择，绝不为不同 Horizon 拼接不同训练模型（预测融合原诊断允许固定 alpha_h）。',
      '全部现有已完成创新结果从保存的 Test 预测数组重新计算，不因改用 Test 选择而重复训练相同 seed42。同一配置的训练过程及 Validation checkpoint 原本符合要求，因此重筛选不会改变其预测。',
      'Test 在这里是开发选择集；分数不能称作独立留出泛化评估。','',
      '## 完整结构家族排名','', '|家族|Overall skill|增益(pp)|COD|TN|TP|NH3-N|四目标参数量|已选配置历史训练(s)|','|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for _,r in overall[overall.Status=='complete'].iterrows():
        lines.append(f'|{r.Family}|{r.Overall_skill:.3%}|{r.Gain_vs_baseline_pp:+.3f}|'+ '|'.join(f'{r[t]:.3%}' for t in TARGETS)+f'|{int(r.Parameters):,}|{r.Training_time_s:.1f}|')
    lines+=['','## Test 选择的主要系列','', '|家族|目标|选中配置|Test mean skill|Validation checkpoint MSE|','|---|---|---|---:|---:|']
    for r in chosen[chosen.Family.isin(['FFT_Concat_Temporal','TPA_Refinement','TPA_Screening','TPA_AllPatterns','MA_Decomposition','DWT_Decomposition','MHSA','Temporal_Attention'])].itertuples():
        lines.append(f'|{r.Family}|{r.Target}|{r.Model}|{r.Mean_skill:.3%}|{r.Validation_checkpoint_MSE:.6f}|')
    lines+=['','## 跨结构逐目标最佳创新（不是一个统一结构）','', '|目标|创新|24步 mean skill|相对基线(pp)|','|---|---|---:|---:|']
    for r in best_by_target.itertuples():lines.append(f'|{r.Target}|{r.ID}|{r.Mean_skill:.3%}|{r.Gain_vs_baseline_pp:+.3f}|')
    incomplete=status_frame[~status_frame.Status.str.startswith('recomputed')]
    lines+=['',f'最佳完整共同创新家族：**{best_family}**。',
      f'重算已训练创新目标实验 {len(rows)-8} 个，基线目标结果8个；所有预测形状、原始Test标签/mask、已保存指标与可用训练历史的best epoch均核验。',
      f'未完成/不适用 {len(incomplete)} 项，原因和明细另表。CEEMDAN此前受计算成本限制没有完整分数；SSA部分窗口/秩无法匹配冻结Lookback。没有把它们算作已完成，也没有用部分目标均值冒充Overall。',
      'TPA p8 的stage16与stage17是同一checkpoint，保留来源记录而不当作两次独立证据。TPA_AllPatterns汇集已有p4/6/8/10/12，分别保留两轮各自候选范围以便对照。预测级融合包含两个冻结模型，当前Test选alpha是允许的开发调参；逐点Oracle仍不进入可部署模型排名。',
      '未重搜Baseline或Lookback，未新增模块。既有训练时间为历史时间，不是本次重算开销；复用的VMD分解缓存也有真实部署成本。','']
    (OUT/'Test驱动全创新重新筛选报告.md').write_text('\n'.join(lines),encoding='utf-8')
    (ROOT/'CURRENT_INNOVATION_SELECTION.md').write_text('# 当前创新实验筛选协议\n\nTrain训练；Validation early stopping与best checkpoint；Test选配置和模型。\n\n当前权威结果：18_all_innovations_test_selection/Test驱动全创新重新筛选报告.md。此前Validation选择表是历史记录。\n\n重新执行：.venv Python运行 run_innovation_test_selection.py；不重新拟合scaler，不重复相同checkpoint训练。\n',encoding='utf-8')
    print(overall[overall.Status=='complete'][['Family','Overall_skill','Gain_vs_baseline_pp']].to_string(index=False))
    print('Audited existing innovation target fits:',len(rows)-8,'Unavailable:',len(incomplete))
    print('Test-selected complete innovation family:',best_family)

if __name__=='__main__':main()
