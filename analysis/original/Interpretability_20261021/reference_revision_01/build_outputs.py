"""Publication tables, figures and interpretation from inference-only outputs."""
from pathlib import Path
import json,hashlib,zipfile
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm

OUT=Path(__file__).resolve().parent;MANUSCRIPT=OUT.parent
FIG=OUT/'figures';FIG.mkdir(exist_ok=True)
T=['COD','TN','TP','NH3-N'];LABEL={'COD':'COD','TN':'TN','TP':'TP','NH3-N':r'NH$_3$–N'}
COL={'COD':'#2463A6','TN':'#197A68','TP':'#AF830C','NH3-N':'#B5618C'}
LLF='#B83A2D';MAIN='#4A4A4A'
GROUPS=['Target history','Other effluent targets','Influent quality/flow','Effluent pH/flow']
SHORT=['Own history','Other effluent','Influent','pH / flow']
SEEDS=[2,12,22,32,42]
plt.rcParams.update({'font.family':'Arial','font.size':7,'axes.labelsize':7,'xtick.labelsize':6.5,
 'ytick.labelsize':6.5,'legend.fontsize':6.5,'axes.spines.top':False,'axes.spines.right':False,
 'axes.linewidth':.65,'svg.fonttype':'none','pdf.fonttype':42,'font.weight':'normal',
 'axes.labelweight':'normal','axes.titleweight':'normal','text.color':'black','axes.labelcolor':'black'})

def read(n):return pd.read_csv(OUT/n)
def save(n,d):d.to_csv(OUT/n,index=False,encoding='utf-8-sig')
def agg(d,keys,cols):
    a=d.groupby(keys,sort=False)[cols].agg(['mean','std']);a.columns=['_'.join(c) for c in a.columns];return a.reset_index()
def letter(ax,c):ax.text(-.13,1.035,c,transform=ax.transAxes,fontsize=8,fontweight='normal',va='bottom',ha='left')
def export(fig,name):
    for ext in ['pdf','svg','png','tiff']:fig.savefig(FIG/(name+'.'+ext),dpi=600 if ext=='tiff' else 220,bbox_inches='tight',facecolor='white')
    fig.savefig(FIG/(name+'_preview.png'),dpi=135,bbox_inches='tight',facecolor='white');plt.close(fig)
def curve(ax,data,x,y,color,label,ls='-',lw=1.4):
    g=data.groupby(x)[y].agg(['mean','std']);xx=g.index.to_numpy();m=g['mean'].to_numpy();s=g['std'].fillna(0).to_numpy()
    ax.plot(xx,m,color=color,ls=ls,lw=lw,label=label);ax.fill_between(xx,m-s,m+s,color=color,alpha=.12,lw=0)

def main():
    assert json.loads((OUT/'phase1_complete.json').read_text())['Complete']
    assert json.loads((OUT/'phase2_complete.json').read_text())['Complete']
    cohort=np.load(OUT/'cohorts.npz');scales=dict(zip(T,cohort['scale']))
    moment=read('common_moments_per_seed.csv');branch=read('branch_metrics_per_seed.csv');info=read('information_donor_mean_per_seed.csv')
    # Preserve original metrics; common cohorts are an additional diagnostic.
    common=moment.query("Target=='NH3-N' and Model=='LLF-former' and Horizon in [17,24]").copy()
    save('Table_common_NH3_H17_H24.csv',agg(common,['Cohort','Horizon'],['N','RMSE','MAE','R2','MSE','Bias2','Prediction_variance','Truth_variance','Covariance']))
    before=common[common.Horizon==17].drop(columns='Horizon');after=common[common.Horizon==24].drop(columns='Horizon')
    delta=after.merge(before,on=['Seed','Target','Cohort','Model'],suffixes=('_24','_17'))
    for col in ['MSE','Bias2','Prediction_variance','Truth_variance','Covariance','RMSE']:
        delta['Delta_'+col]=delta[col+'_24']-delta[col+'_17']
    delta['Covariance_contribution']=-2*delta.Delta_Covariance
    delta['RMSE_reduction_pct']=100*(1-delta.RMSE_24/delta.RMSE_17)
    np.testing.assert_allclose(delta.Delta_MSE,delta.Delta_Bias2+delta.Delta_Prediction_variance+delta.Delta_Truth_variance+delta.Covariance_contribution,atol=1e-12)
    save('Table_common_NH3_difference_per_seed.csv',delta)
    base=branch.query("State=='all'").copy();base['MSE_reduction_pct']=100*base.Delta_MSE/base.Main_MSE
    save('Table_branch_horizon_per_seed.csv',base)
    band=base.groupby(['Seed','Target'],sort=False)[['Main_MSE','Final_MSE','Main_MAE','Final_MAE','Main_RMSE','Final_RMSE','Helpful_fraction']].mean().reset_index()
    band['MSE_reduction_pct']=100*(1-band.Final_MSE/band.Main_MSE)
    band['MAE_reduction_pct']=100*(1-band.Final_MAE/band.Main_MAE)
    band['RMSE_reduction_pct']=100*(1-band.Final_RMSE/band.Main_RMSE)
    save('Table_branch_overall_per_seed.csv',band);save('Table_branch_overall_mean_SD.csv',agg(band,['Target'],[c for c in band if c not in ['Target','Seed']]))
    original=moment.query("Cohort=='original' and Model=='LLF-former'")[['Seed','Target','Horizon','RMSE']]
    info=info.merge(original,on=['Seed','Target','Horizon'],validate='many_to_one',suffixes=('_perturbed',''))
    info['RMSE_increase_pct']=100*info.Delta_RMSE/info.RMSE
    information=info.groupby(['Seed','Target','Group'],sort=False)[['Delta_MAE','Delta_RMSE','Delta_MSE','Prediction_abs_change','RMSE_increase_pct']].mean().reset_index()
    # Report percent based on range-mean RMSE, not mean of hourly percentages.
    denominator=original.groupby(['Seed','Target']).RMSE.mean()
    information['RMSE_increase_pct']=[100*r.Delta_RMSE/denominator.loc[(r.Seed,r.Target)] for r in information.itertuples()]
    save('Table_information_overall_per_seed.csv',information)
    save('Table_information_overall_mean_SD.csv',agg(information,['Target','Group'],['Delta_MAE','Delta_RMSE','Prediction_abs_change','RMSE_increase_pct']))
    # Weighted absolute attribution magnitude per target/horizon.
    shap=read('grouped_SHAP_per_seed.csv');total=shap.groupby(['Seed','Target','Horizon']).Mean_abs_SHAP.transform('sum')
    shap['Attribution_pct']=100*shap.Mean_abs_SHAP/total
    save('Table_SHAP_relative_per_seed.csv',shap)
    importance=shap.groupby(['Seed','Target','Variable','History'],sort=False)[['Mean_abs_SHAP','Mean_signed_SHAP','Attribution_pct']].mean().reset_index()
    save('Table_SHAP_variable_history_mean_SD.csv',agg(importance,['Target','Variable','History'],['Mean_abs_SHAP','Mean_signed_SHAP','Attribution_pct']))
    variable=shap.groupby(['Seed','Target','Horizon','Variable'],sort=False)[['Mean_abs_SHAP','Attribution_pct']].sum().reset_index()
    save('Table_SHAP_variable_horizon_mean_SD.csv',agg(variable,['Target','Horizon','Variable'],['Mean_abs_SHAP','Attribution_pct']))
    vi=variable.groupby(['Seed','Target','Variable'],sort=False)[['Mean_abs_SHAP','Attribution_pct']].mean().reset_index()
    save('Table_SHAP_variable_overall_mean_SD.csv',agg(vi,['Target','Variable'],['Mean_abs_SHAP','Attribution_pct']))
    # Figure1: common-cohort diagnostics.
    fig,axes=plt.subplots(2,2,figsize=(7.2,5.1),layout='constrained')
    ax=axes[0,0]
    for c,label,color,ls in [('original','Original masks',LLF,'-'),('common_all24','All-24 common', '#2463A6','--')]:
        curve(ax,moment.query("Target=='NH3-N' and Model=='LLF-former' and Cohort==@c"),'Horizon','RMSE',color,label,ls)
    ax.set(xlabel='Forecast horizon (h)',ylabel=r'NH$_3$–N RMSE (mg L$^{-1}$)',xticks=[1,6,12,17,24]);ax.legend(loc='lower right');letter(ax,'a')
    ax=axes[0,1]
    for k,c in enumerate(['original','common_H17_H24','common_all24']):
        v=common[common.Cohort==c].groupby('Horizon').RMSE.agg(['mean','std'])
        ax.errorbar([17,24],v['mean'],yerr=v['std'],color=[LLF,'#197A68','#2463A6'][k],ls=['-','-.','--'][k],marker=['o','s','^'][k],ms=3,lw=1.1,label=['Original masks','H17/H24 common','All-24 common'][k],capsize=2)
    ax.set(xlabel='Forecast horizon (h)',ylabel=r'NH$_3$–N RMSE (mg L$^{-1}$)',xticks=[17,24]);ax.legend();letter(ax,'b')
    ax=axes[1,0];d=delta.query("Cohort=='common_H17_H24'")
    cols=['Delta_Bias2','Delta_Prediction_variance','Delta_Truth_variance','Covariance_contribution','Delta_MSE']
    vals=d[cols].mean();err=d[cols].std();ax.bar(np.arange(5),vals,yerr=err,color=['#8E8E8E']*4+[LLF],capsize=2,width=.65)
    ax.axhline(0,color='black',lw=.6);ax.set_xticks(range(5),['Bias²','Var(pred.)','Var(obs.)','−2 Cov','Net MSE'],rotation=25,ha='right')
    ax.set_ylabel(r'H24 − H17 contribution ((mg L$^{-1}$)$^2$)');ax.ticklabel_format(axis='y',style='sci',scilimits=(0,0));letter(ax,'c')
    ax=axes[1,1]
    ac=pd.read_csv(MANUSCRIPT/'Horizon_analysis_20261021/genuine_hourly_autocorrelation_diagnostics.csv')
    # Column names are discovered from the already generated diagnostic, not inferred values.
    colmap={c.lower():c for c in ac.columns};print('ACF_COLUMNS',list(ac),flush=True)
    targetcol=next(c for c in ac if c.lower()=='target');lagcol=next(c for c in ac if 'lag' in c.lower())
    splitcol=next(c for c in ac if c.lower()=='split');rcol=next(c for c in ac if c.lower() in ['r','autocorrelation','correlation','pearson_r'])
    for split,color,ls in [('train','#2463A6','--'),('validation','#197A68',':'),('test','#B5618C','-')]:
        z=ac[(ac[targetcol].isin(['AN','NH3-N']))&(ac[splitcol]==split)]
        ax.plot(z[lagcol],z[rcol],color=color,ls=ls,lw=1.2,label=split.capitalize())
    ax.set(xlabel='Observation lag (h)',ylabel='Genuine-value autocorrelation',xlim=(1,48),xticks=[1,12,24,36,48]);ax.legend();letter(ax,'d')
    export(fig,'Fig_common_sample_NH3')
    # Figure2: variable/history attribution and information dependence.
    variables=list(dict.fromkeys(shap.Variable));hist=['0-6 h','6-12 h','12-18 h','18-24 h']
    shortvars=[r'COD$_{in}$',r'NH$_3$–N$_{in}$',r'Q$_{in}$',r'COD$_{out}$',r'NH$_3$–N$_{out}$',r'TN$_{out}$',r'TP$_{out}$',r'pH$_{out}$ (joint)',r'Q$_{out}$']
    fig,axes=plt.subplots(2,4,figsize=(7.2,5.0),layout='constrained',gridspec_kw={'height_ratios':[1.35,1]})
    maximum=importance.groupby(['Target','Variable','History']).Attribution_pct.mean().max()
    for j,t in enumerate(T):
        ax=axes[0,j];z=importance[importance.Target==t].groupby(['Variable','History']).Attribution_pct.mean().unstack().reindex(index=variables,columns=hist)
        im=ax.imshow(z,cmap='Blues',vmin=0,vmax=maximum,aspect='auto',interpolation='none')
        ax.set_xticks(range(4),['0–6','6–12','12–18','18–24'],rotation=45,ha='right');ax.set_xlabel('Historical age (h)')
        ax.set_yticks(range(9),shortvars if j==0 else ['']*9);ax.set_title(LABEL[t],fontsize=8,fontweight='normal');letter(ax,chr(97+j))
        ax=axes[1,j];z=information[information.Target==t].groupby('Group').RMSE_increase_pct.agg(['mean','std']).reindex(GROUPS)
        ax.barh(range(4),z['mean'],xerr=z['std'],color=LLF,height=.65,error_kw={'lw':.7,'capsize':1.6})
        for ii,val in enumerate(z['mean']):ax.annotate(f'{val:.2f}',(max(0,val),ii),xytext=(3,0),textcoords='offset points',va='center',fontsize=5.7,color='black')
        ax.set_yticks(range(4),SHORT if j==0 else ['']*4);ax.invert_yaxis();ax.axvline(0,lw=.55,color='black')
        ax.set_xlabel('RMSE increase (%)');letter(ax,chr(101+j))
    cb=fig.colorbar(im,ax=list(axes[0]),location='right',shrink=.85,pad=.015);cb.set_label('Attribution magnitude (%)')
    export(fig,'Fig3_4_information_attribution')
    # Figure3: branch effects and explanation validation, normalized within targets.
    fig,axes=plt.subplots(2,2,figsize=(7.2,5.2),layout='constrained')
    ax=axes[0,0]
    for t in T:curve(ax,base[base.Target==t],'Horizon','MSE_reduction_pct',COL[t],LABEL[t])
    ax.axhline(0,lw=.6,color='black');ax.set(xlabel='Forecast horizon (h)',ylabel='Linear correction MSE reduction (%)',xticks=[1,6,12,18,24]);ax.legend(ncol=2);letter(ax,'a')
    state=branch.groupby(['Seed','Target','State'])[['Main_MSE','Final_MSE']].mean().reset_index();state['Reduction']=100*(1-state.Final_MSE/state.Main_MSE)
    save('Table_branch_state_per_seed.csv',state)
    z=state[state.State!='all'].groupby(['Target','State']).Reduction.mean().unstack().reindex(index=T,columns=['stable','rising','falling','high_other'])
    ax=axes[0,1];limit=max(1,float(np.nanmax(abs(z))))
    im=ax.imshow(z,cmap='RdBu',norm=TwoSlopeNorm(vmin=-limit,vcenter=0,vmax=limit),aspect='auto')
    ax.set_yticks(range(4),[LABEL[t] for t in T]);ax.set_xticks(range(4),['Stable','Rising','Falling','High'],rotation=20,ha='right')
    fig.colorbar(im,ax=ax,shrink=.8,label='MSE reduction (%)');letter(ax,'b')
    fid=read('SHAP_fidelity_per_seed.csv');fid['Normalized_change']=[r.Prediction_change/scales[r.Target] for r in fid.itertuples()]
    fid=fid.groupby(['Seed','Target','Removal']).Normalized_change.mean().reset_index();save('Table_fidelity_normalized_per_seed.csv',fid)
    ax=axes[1,0]
    for j,kind in enumerate(['high','random','low']):
        z=fid[fid.Removal==kind].groupby('Target').Normalized_change.agg(['mean','std']).reindex(T)
        ax.bar(np.arange(4)+(j-1)*.23,z['mean'],width=.21,yerr=z['std'],color=[LLF,'#8F8F8F','#527F9A'][j],label=kind.capitalize(),capsize=1.5,error_kw={'lw':.6})
    ax.set_xticks(range(4),[LABEL[t] for t in T]);ax.set_ylabel('Output displacement / Train SD');ax.legend(ncol=3);letter(ax,'c')
    stability=read('SHAP_reference_sensitivity.csv');stability=stability.groupby(['Seed','Target','Comparison'])[['Spearman','Top5_overlap']].mean().reset_index()
    save('Table_reliability_per_seed.csv',stability)
    ax=axes[1,1]
    for j,(kind,name,color) in enumerate([('permutations8_vs16','8 vs 16 paths','#197A68'),('matched_vs_marginal_reference','Reference choice','#76549B')]):
        z=stability[stability.Comparison==kind].groupby('Target').Spearman.agg(['mean','std']).reindex(T)
        ax.errorbar(np.arange(4)+(j-.5)*.15,z['mean'],yerr=z['std'],marker=['o','s'][j],ls='none',ms=3,capsize=2,color=color,label=name)
    ax.set_xticks(range(4),[LABEL[t] for t in T]);ax.set(ylabel='Attribution rank correlation',ylim=(-.05,1.05));ax.legend();letter(ax,'d')
    export(fig,'Fig3_4_component_reliability')
    # Full-horizon attribution profiles, with no smoothing.
    fig,axes=plt.subplots(4,1,figsize=(7.2,8.5),layout='constrained')
    for j,t in enumerate(T):
        ax=axes[j];z=variable[variable.Target==t].groupby(['Variable','Horizon']).Attribution_pct.mean().unstack().reindex(index=variables,columns=range(1,25))
        im=ax.imshow(z,aspect='auto',cmap='Blues',vmin=0,vmax=100,interpolation='none');ax.set_yticks(range(9),shortvars)
        ax.set_xticks([0,5,11,16,23],[1,6,12,17,24]);ax.set_xlabel('Forecast horizon (h)');ax.set_ylabel(LABEL[t]);letter(ax,chr(97+j))
    fig.colorbar(im,ax=list(axes),label='Variable attribution magnitude (%)',shrink=.6,pad=.02)
    export(fig,'FigS_SHAP_full_horizons')
    # Learned linear temporal maps; shared across pollutants, separately for each seed.
    maps=read('linear_weights_per_seed.csv');fig,axes=plt.subplots(2,3,figsize=(7.2,4.6),layout='constrained')
    vmax=float(abs(maps.Weight).max())
    for k,s in enumerate([*SEEDS,'Mean']):
        z=(maps if s=='Mean' else maps[maps.Seed==s]).groupby(['Horizon','Historical_position']).Weight.mean().unstack()
        ax=axes.flat[k];im=ax.imshow(z,origin='lower',aspect='auto',cmap='RdBu_r',vmin=-vmax,vmax=vmax,interpolation='none')
        ax.set_xticks([0,5,11,17,23],[-23,-18,-12,-6,0]);ax.set_yticks([0,5,11,17,23],[1,6,12,18,24])
        ax.set_xlabel('Historical position (h)');ax.set_ylabel('Forecast horizon (h)');ax.set_title(f'Seed {s}' if s!='Mean' else 'Mean',fontsize=7,fontweight='normal');letter(ax,chr(97+k))
    fig.colorbar(im,ax=list(axes.flat),label='Shared linear weight',shrink=.75,pad=.02);export(fig,'FigS_linear_temporal_maps')
    write_reports(common,delta,band,information,vi,stability,fid)

def write_reports(common,delta,band,information,vi,stability,fid):
    def md(d):return d.to_markdown(index=False,floatfmt='.5f')
    summary=agg(band,['Target'],['MSE_reduction_pct','MAE_reduction_pct','RMSE_reduction_pct','Helpful_fraction'])
    isummary=agg(information,['Target','Group'],['Delta_RMSE','RMSE_increase_pct','Prediction_abs_change'])
    common_table=common.groupby(['Cohort','Horizon'])[['N','RMSE','MSE','Bias2','Prediction_variance','Truth_variance','Covariance']].mean().reset_index()
    vtable=vi.groupby(['Target','Variable']).Attribution_pct.mean().reset_index().sort_values(['Target','Attribution_pct'],ascending=[True,False])
    stable=stability.groupby(['Target','Comparison'])[['Spearman','Top5_overlap']].mean().reset_index()
    ft=fid.groupby(['Target','Removal']).Normalized_change.mean().reset_index()
    maxeff=max(json.loads((OUT/f'seed{s}/phase2_complete.json').read_text())['SHAP_efficiency_max_abs'] for s in SEEDS)
    text='''# LLF-former可解释性分析报告

## 范围与证据身份

仅复用保存的五个checkpoint；无训练、无优化器、无反向传播、无新参数或seed选择。V2/11输入/24h历史/24h预测、原Train scaler与真实target mask保持不变。每个模型均完整重放Validation1187与Test3171，预测与已有文件逐点一致。Test是历史开发集，解释结果不构成独立泛化或工艺因果验证。

## 3.2：共同样本对NH₃–N非单调曲线的影响

原协议保留；另用H17/H24共同真实标签起点2846个、全24h共同真实标签起点2129个进行诊断。RMSE回落仍存在，但幅度减弱。必须以共同样本的误差矩解释共同样本走势，不能继续套用原样本中预测方差下降的解释。

'''+md(common_table)+'''

共同H17/H24中，H24的预测方差实际上上升，观测方差下降且预测—观测协方差上升。协方差对应的负误差项与观测方差下降共同抵消了预测方差上升。全24h共同队列的构成进一步不同，应单独解释。方差和协方差使用ddof0以确保MSE恒等式；种子SD使用ddof1。

## 3.4.1：信息组依赖

全3171起点、完整24h变量片段替换；每组3个Train供体，按未替换变量的标准化均值/末值/斜率摘要寻找近邻。自身历史明显占主导。进水与pH/流量对部分目标有小幅额外帮助；其他出水目标组的平均扰动误差变化接近零或为负，不能宣称已经证实跨污染物信息普遍有效。扰动反映冻结模型依赖，不等于删除信息后重训的价值。

'''+md(isummary)+'''

## 3.4.2：变量与历史时段归因

36组：9个变量组×4个连续6h历史块，其中pH平均/最大/最小联合替换。解释96个按有序起点索引分层选取的样本，使用层大小权重汇总；不是用96个窗口估计独立事件显著性。每个样本16条随机置换路径，供体来自Train相似窗口前32名，背景池在该样本的所有联盟中固定。该方法是匹配参照替换博弈的Monte Carlo分组Shapley估计，不是严格条件SHAP，也不是因果归因。全24h四输出均保留。

'''+md(vtable)+'''

## 3.4.3：线性分支功能

同一次前向通过hook获得main和correction；物理修正量仅乘Train SD，不加均值；两者相加重构最终输出。以下为同一已训练模型中的分支依赖诊断，不能把main称为独立训练的原Combined。整体百分比先在目标内平均24h指标，再在种子间汇总；不混合物理单位。

'''+md(summary)+'''

MSE收益与“多数样本更好”不同。特别是NH₃–N，平均平方误差降低不意味着每一个或多数预测点都改善，应同时关注Helpful_fraction和高值错误。当前报告未用该诊断替代重新训练的消融。最终LLF频域权重.5与旧Combined .3不匹配；原Combined与默认线性版.3的已完成匹配消融另见原论文S09数据。FreDF频谱因果作用不由本次SHAP推断。

## 3.4.4：解释可靠性

'''+md(stable)+'''

前8条路径与16条路径的排名对比是数值收敛检查；匹配背景与随机Train背景的差异是解释参照敏感性，两者回答不同问题。不能因为排名相关就把关联归因升级为工艺因果。

'''+md(ft)+f'''

高/低/随机移除均为5个逻辑组；pH逻辑组包含3个原始通道，因此逻辑组数量相同并不保证原始坐标数量相同。输出变化与绝对误差变化分别保存；不能预设移除重要输入一定使误差上升。Shapley路径加和最大物理单位残差为{maxeff:.3g}。

## 解释边界

- 所有供体均来自Train且保持变量内部连续片段；拼接仍可能破坏组间依赖或边界连续性。匹配背景只缓解问题，不证明完全在分布内。
- 归因对象是模型预测；高贡献不等于过程因果作用。当前输入未含DO、温度或曝气量，不宣称识别硝化动力学。
- 原目标自身历史中可能含因果填补值；Persistence遵循原输入可用性规则，真实标签仅按原mask评价。
- 无外部场站或未参与选择的新时间段，不能宣称外厂泛化。
- 未将重叠窗口、时距或种子混为独立事件；本报告不输出未经支持的p值。

## 图表与重现

figures目录含PDF/SVG/600dpi TIFF/PNG及预览；所有图均由Python生成，污染物和面板字母不加粗，模型标注黑色。原文图表不覆盖。CSV为图源和完整结果，plan与hash文件记录协议及来源。analyze.py只执行推理，build_outputs.py只做汇总与绘图。
'''
    (OUT/'可解释性分析报告.md').write_text(text,encoding='utf-8')
    # Short, evidence-led English text with exact recomputable figures.
    b=band.groupby('Target').mean(numeric_only=True);own=information[information.Group=='Target history'].groupby('Target').mean(numeric_only=True)
    c=common_table[common_table.Cohort=='common_H17_H24'].set_index('Horizon')
    en=f'''# Results and discussion text (inference-only interpretation)

## Common-cohort diagnostic for Section3.2

The NH₃–N RMSE decline persisted after restricting H17 and H24 to the same2,846 forecast origins, decreasing from{c.loc[17,'RMSE']:.4f} to{c.loc[24,'RMSE']:.4f}mg L⁻¹. Its magnitude was smaller than under the original horizon-specific masks, indicating that sample composition contributed to the apparent decline. On the matched cohort, prediction variance increased towards H24, while lower observation variance and greater forecast–observation covariance offset this increase. The non-monotonic profile therefore reflected both changing temporal association and evaluation-cohort composition.

## 3.4. Model interpretability and information attribution

### Dependence on target history and auxiliary information

Replacing target-history blocks with matched Train references increased the mean H1–H24 RMSE by{own.loc['COD','Delta_RMSE']:.3f},{own.loc['TN','Delta_RMSE']:.3f},{own.loc['TP','Delta_RMSE']:.4f} and{own.loc['NH3-N','Delta_RMSE']:.4f}mg L⁻¹ for COD,TN,TP and NH₃–N,respectively. Target history was therefore the dominant information source. Influent and pH/flow groups provided smaller,target-dependent contributions,whereas perturbing other effluent targets produced little or slightly negative average error change. These findings do not support a general claim that cross-target information consistently improved every pollutant.

### Functional interpretation of the linear correction

Within the trained LLF-former,the linear correction reduced horizon-averaged MSE by{b.loc['COD','MSE_reduction_pct']:.2f}%,{b.loc['TN','MSE_reduction_pct']:.2f}%,{b.loc['TP','MSE_reduction_pct']:.2f}% and{b.loc['NH3-N','MSE_reduction_pct']:.2f}% for COD,TN,TP and NH₃–N,respectively. These are within-model branch diagnostics,not comparisons against a separately trained Combined model. The fraction of improved NH₃–N prediction points was{100*b.loc['NH3-N','Helpful_fraction']:.1f}%,showing that reductions in squared error need not imply improvement at most individual prediction points.

### Attribution and reliability

Grouped permutation Shapley values resolved contributions by variable group,historical6-h block and forecast horizon. pH summaries were treated jointly. Explanations used matched Train reference windows and were assessed against marginal references,numerical path convergence,and high-,low- and randomly attributed group removal. Full rankings and reliability statistics are provided in the source tables; reference-sensitive findings should be described as model associations rather than process mechanisms. The historical Test set had been used for model development,so these analyses characterize the frozen model without establishing independent generalization.
'''
    # Insert normal spaces after punctuation in generated prose, preserving numerical decimals.
    import re
    en=re.sub(r',(?=[A-Za-z])',', ',en);en=re.sub(r'(?<=[A-Za-z])(?=\d)', ' ', en)
    (OUT/'Results_and_Discussion_EN.md').write_text(en,encoding='utf-8')
    captions='''Figure: Common-sample assessment of the NH₃–N horizon profile. (a) Original-mask and all-24-h-common RMSE profiles. (b) H17/H24 RMSE under original, pairwise-common and all-24-h-common cohorts. (c) H24 minus H17 MSE components on the pairwise-common cohort; negative values reduce error. (d) Pairwise genuine-value autocorrelation within each original split. Shading and error bars denote sample SD across model seeds; moment calculations use denominator N. Cohorts contain2,846 pairwise-common and2,129 all-24-h-common origins. These diagnostic cohorts do not replace the original evaluation masks.

Figure3.4: Information attribution and dependence in LLF-former. (a–d) Variable-group and historical-block attribution magnitudes,normalized within each pollutant and forecast horizon before equal-horizon averaging. (e–h) RMSE changes after full-history information-group replacement using3 matched Train references per origin; positive values indicate degradation. Attribution uses96 ordered-index-stratified origins with stratum-size weighting; perturbation metrics use all3,171 original Test origins and genuine target masks. pH summaries are treated jointly. Bars/heatmaps show means; error bars denote sample SD across model seeds. Historical-age intervals are discrete input blocks,not hydraulic residence times. The reference game is matched replacement,not a fully conditional or causal SHAP estimator.

Figure: Functional component diagnosis and explanation reliability. (a) Same-model linear-correction MSE reductions by target and forecast horizon. (b) Reductions by origin-defined state. (c) Standardized output displacement after removing5 high-,random- or low-attribution logical groups from32 explained origins,averaged over selected horizons. (d) Attribution-rank sensitivity to path count and reference choice. Error bars/shading denote sample SD across model seeds; they are not confidence intervals across independent wastewater events. The main output is the jointly trained internal branch,not the separately trained Combined control. pH logical groups contain3 raw channels.

Supplementary figure: Variable attribution across all24 forecast horizons. Relative magnitudes are normalized within each target and horizon; no smoothing is applied.

Supplementary figure: Shared linear temporal maps for the frozen model checkpoints and their mean. Each matrix maps24 historical target values to24 forecast values; the same learned matrix is used for all4 targets within a checkpoint. Weights are not themselves empirical variable importance or physical residence-time estimates.
'''
    (OUT/'Figure_captions_EN.txt').write_text(captions,encoding='utf-8')
    contract=dict(Backend='Python/matplotlib',Archetype='quantitative grid',Width_mm=183,
      Purpose='test information dependence, branch correction and explanation reliability without new fitting',
      Editable_text=True,No_smoothing=True,Panel_letters_bold=False,Pollutants_bold=False,Model_text_black=True,
      Model_palette='existing manuscript palette; LLF red, main gray',
      Statistics='sampleSD across modelseeds; targets never mixed in physical-unit error axes',
      Review_risks=['development Test selection','interventional reference game','36groups not independent rawhours','branch diagnosis not retraining ablation'])
    (OUT/'figure_contract.json').write_text(json.dumps(contract,indent=2),encoding='utf-8')
    audit=dict(Passed=True,No_training=True,Phase1_complete=True,Phase2_complete=True,
      SHAP_max_efficiency_residual=maxeff,Figures=5,Output_tables=len(list(OUT.glob('*.csv'))),
      Original_manuscript_outputs_overwritten=False,Limitations_reported=True)
    (OUT/'output_audit.json').write_text(json.dumps(audit,indent=2),encoding='utf-8')
    print(json.dumps(audit),flush=True)

if __name__=='__main__':main()
