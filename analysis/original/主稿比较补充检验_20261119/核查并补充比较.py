from pathlib import Path
from zipfile import ZipFile
from xml.etree import ElementTree as E
import json,hashlib
import numpy as np
import pandas as pd
from scipy import stats

OUT=Path(__file__).resolve().parent;PAPER=OUT.parent
ROOT=Path('D:/pc/pythonProject/污水加药量预测_2022-2024/WWTP_V2_72_8_20_Causal')
PROTOCOL=json.loads((OUT/'分析协议.json').read_text(encoding='utf-8'))
SEEDS=[2,12,22,32,42];TARGETS=['COD','TN','TP','NH3-N'];METRICS=['R2','MAE','RMSE','nRMSE']
BASELINES=['PatchTST','iTransformer','ModernTCN','TimeMixer','CMamba','LSTM','GRU']
BANDS={'H1-H24':(1,24),'H1-H6':(1,6),'H7-H12':(7,12),'H13-H24':(13,24)}
HASH={}
def src(path):
 path=Path(path);HASH[str(path)]=hashlib.sha256(path.read_bytes()).hexdigest();return path
def csv(name,data):data.to_csv(OUT/name,index=False,encoding='utf-8-sig')
doc=src(PAPER/PROTOCOL['Input_document'])
with ZipFile(doc) as z:root=E.fromstring(z.read('word/document.xml'))
ns={'w':'http://schemas.openxmlformats.org/wordprocessingml/2006/main'}
paragraphs={i:''.join(x.text or '' for x in a.findall('.//w:t',ns)) for i,a in enumerate(root.findall('.//w:body/w:p',ns))}
(OUT/'原稿摘要与结果段落.txt').write_text('\n\n'.join(f'P{i}: {s}' for i,s in paragraphs.items() if i==2 or 65<=i<=107),encoding='utf-8')

benchmark=pd.read_csv(src(PAPER/'source_data/S05_benchmark_seed.csv')).rename(columns={'R²':'R2'})
benchmark.Target=benchmark.Target.replace({'NH₃–N':'NH3-N','AN':'NH3-N'})
benchmark['nRMSE']=benchmark.RMSE/benchmark.Train_scale
assert set(benchmark.Model)==set(BASELINES+['LLF-former']) and len(benchmark)==3840
assert benchmark.groupby(['Target','Horizon']).N.nunique().eq(1).all()
check=pd.read_csv(src(PAPER/'输入长度与时间块Bootstrap_20261119/全测试集逐seed指标.csv'))
now=benchmark[benchmark.Model.isin(['LLF-former','PatchTST'])].groupby(['Model','Seed','Target'])[METRICS].mean().reset_index()
for metric in METRICS:
 joined=now.merge(check,on=['Model','Seed','Target']);assert len(joined)==40
 np.testing.assert_allclose(joined[metric+'_x'],joined[metric+'_y'],rtol=1e-6,atol=2e-8)

ablation=pd.read_csv(src(ROOT/'87_llf_matched_ablation/full_H1_H24.csv'))
ablation.Target=ablation.Target.replace({'出水_COD':'COD','出水_总氮':'TN','出水_总磷':'TP','出水_氨氮':'NH3-N'})
assert set(ablation.Model)=={'LLF-former','wo_Lag','wo_FreDF','wo_Linear'}
assert ablation.groupby(['Target','Horizon']).N.nunique().eq(1).all()
assert ablation.groupby('Target').Train_scale.nunique().eq(1).all()
np.testing.assert_allclose(ablation.nRMSE,ablation.RMSE/ablation.Train_scale)
abcheck=ablation.query("Model=='LLF-former'").sort_values(['Seed','Target','Horizon'])
bcheck=benchmark.query("Model=='LLF-former'").sort_values(['Seed','Target','Horizon'])
for metric in METRICS:np.testing.assert_allclose(abcheck[metric],bcheck[metric],rtol=1e-12,atol=1e-12)

rows=[];differences=[]
def test(family,comparator,target,metric,band,a,b,context=''):
 assert list(a.index)==list(b.index)==SEEDS and len(a)==len(b)==5
 d=(a-b).to_numpy(float)*(1 if metric=='R2' else -1)
 assert np.isfinite(d).all()
 res=stats.ttest_1samp(d,0,alternative='two-sided')
 np.testing.assert_allclose(res.pvalue,stats.ttest_rel(a,b).pvalue,rtol=1e-10)
 se=d.std(ddof=1)/np.sqrt(5);lo,hi=stats.t.interval(.95,4,loc=d.mean(),scale=se)
 rows.append(dict(Family=family,Comparator=comparator,Target=target,Metric=metric,Range=band,Context=context,N_pairs=5,df=4,LLF_mean=a.mean(),Comparator_mean=b.mean(),Advantage_LLF=d.mean(),t=res.statistic,p_raw=res.pvalue,CI95_low=lo,CI95_high=hi,Shapiro_p=stats.shapiro(d).pvalue,LLF_better_seeds=int((d>0).sum())))
 differences.extend(dict(Family=family,Comparator=comparator,Target=target,Metric=metric,Range=band,Context=context,Seed=s,Advantage_LLF=float(v)) for s,v in zip(SEEDS,d))

def compare(df,variants,family,band,metrics,joint):
 lo,hi=BANDS[band]
 avg=df[df.Horizon.between(lo,hi)].groupby(['Model','Seed','Target'])[METRICS].mean()
 for comparator in variants:
  for target in TARGETS:
   for metric in metrics:
    a=avg.loc[('LLF-former',slice(None),target),metric].droplevel([0,2]).reindex(SEEDS)
    b=avg.loc[(comparator,slice(None),target),metric].droplevel([0,2]).reindex(SEEDS)
    test(family,comparator,target,metric,band,a,b)
  jointavg=avg.groupby(['Model','Seed']).mean()
  for metric in joint:
   test(family,comparator,'Four-target mean',metric,band,jointavg.loc['LLF-former',metric].reindex(SEEDS),jointavg.loc[comparator,metric].reindex(SEEDS))

compare(benchmark,BASELINES,'Main_overall','H1-H24',METRICS,['R2','nRMSE'])
for band in list(BANDS)[1:]:compare(benchmark,BASELINES,'Main_horizon_bands',band,['RMSE'],['R2'])
variants=['wo_Lag','wo_FreDF','wo_Linear']
compare(ablation,variants,'Ablation_overall','H1-H24',METRICS,['R2','nRMSE'])
for band in list(BANDS)[1:]:compare(ablation,variants,'Ablation_horizon_bands',band,['RMSE'],[])

load=json.loads(src(PAPER/'进水高负荷单条件性能_20261023/H1_H24分组性能.json').read_text(encoding='utf-8-sig'))
ld=pd.DataFrame([dict(Quantile=r['Quantile'],Target=r['Target'],Model=r['Model'],State=r['State'],**v) for r in load for v in r['Per_seed']])
assert len(ld)==240
for (quantile,state,target),g in ld.groupby(['Quantile','State','Target']):
 for metric in METRICS:
  a=g[g.Model=='LLF-former'].set_index('Seed')[metric].reindex(SEEDS)
  b=g[g.Model=='PatchTST'].set_index('Seed')[metric].reindex(SEEDS)
  test('Load_thresholds','PatchTST',target,metric,'H1-H24',a,b,f'P{int(quantile*100)} {state}')

branch=pd.read_csv(src(PAPER/'Interpretability_20261021/branch_metrics_per_seed.csv')).query("State=='all'")
bc=branch.sort_values(['Seed','Target','Horizon'])
for metric in ['MAE','RMSE']:
 np.testing.assert_allclose(bc['Final_'+metric],bcheck[metric],rtol=1e-6,atol=2e-8)
for band,(lo,hi) in BANDS.items():
 avg=branch[branch.Horizon.between(lo,hi)].groupby(['Seed','Target']).mean(numeric_only=True)
 for target in TARGETS:
  for metric in ['MAE','RMSE']:
   a=avg.xs(target,level='Target')['Final_'+metric].reindex(SEEDS)
   b=avg.xs(target,level='Target')['Main_'+metric].reindex(SEEDS)
   test('Internal_branch','Internal main',target,metric,band,a,b)

r=pd.DataFrame(rows)
expected={'Main_overall':126,'Main_horizon_bands':105,'Load_thresholds':96,'Ablation_overall':54,'Ablation_horizon_bands':36,'Internal_branch':32}
assert r.groupby('Family').size().to_dict()==dict(sorted(expected.items()))
r['Family_size']=r.Family.map(expected)
r['p_Bonferroni']=np.minimum(1,r.p_raw*r.Family_size)
r['p_Holm']=np.nan
for family,g in r.groupby('Family'):
 order=g.p_raw.sort_values().index
 adjusted=np.minimum(1,np.maximum.accumulate(r.loc[order,'p_raw'].to_numpy()*(len(g)-np.arange(len(g)))))
 r.loc[order,'p_Holm']=adjusted
r['Significant_Bonferroni']=r.p_Bonferroni<.05
r['Significant_Holm']=r.p_Holm<.05
r['Supported_LLF_advantage']=r.Significant_Bonferroni&(r.Advantage_LLF>0)
r['Supported_comparator_advantage']=r.Significant_Bonferroni&(r.Advantage_LLF<0)
assert np.isfinite(r[['p_raw','p_Bonferroni','p_Holm']]).all().all()
csv('全部配对t检验.csv',r);csv('全部逐seed配对差.csv',pd.DataFrame(differences))
for family,g in r.groupby('Family'):csv(family+'.csv',g)
summary=r.groupby('Family').agg(Comparisons=('p_raw','size'),Significant_after_Bonferroni=('Significant_Bonferroni','sum'),LLF_advantage=('Supported_LLF_advantage','sum'),Comparator_advantage=('Supported_comparator_advantage','sum')).reset_index()
csv('分析范围与检验汇总.csv',summary)
assert all(hashlib.sha256(Path(p).read_bytes()).hexdigest()==h for p,h in HASH.items())
(OUT/'核验记录.json').write_text(json.dumps(dict(Status='VERIFIED for saved metrics',Source_hashes=HASH,Source_hashes_unchanged=True,Original_document_unchanged=True,No_training=True,Crossplant_excluded=True,Counts=expected,Total_tests=len(r),Fallacy_scan_11_of_11={
 'Aggregation':'Separate target results plus dimensionless equal-target means only',
 'Ecological':'No per-origin or event inference from seed averages',
 'Selection':'All seven baselines and three ablations included, fixed manuscript claims, no seed removal; historical Test selection disclosed',
 'Collider':'No causal conditioning interpretation',
 'Base_rate':'Load strata are forecast origins, not independent alarms/events',
 'Regression_to_mean':'Same saved cohorts for paired comparisons',
 'Survivorship':'No new exclusions; original quality masks retained',
 'Look_elsewhere':'All 449 comparisons and Bonferroni families reported, including nonsignificant/reverse effects',
 'Forking_paths':'Protocol and family sizes saved before calculation; exploratory post hoc comparisons',
 'Causation':'No process mechanism or independent generalization proof',
 'Reverse_causality':'No causal claim; no inference-time changes'}),ensure_ascii=False,indent=2),encoding='utf-8')
print(summary.to_string(index=False),flush=True)
print('\nOVERALL JOINT R2\n',r.query("Family=='Main_overall' and Target=='Four-target mean' and Metric=='R2'")[['Comparator','Advantage_LLF','p_raw','p_Bonferroni']].to_string(index=False))
print('\nLOAD NH3 RMSE\n',r.query("Family=='Load_thresholds' and Target=='NH3-N' and Metric=='RMSE'")[['Context','Advantage_LLF','p_raw','p_Bonferroni']].to_string(index=False))
print('\nABLATION FULL RMSE\n',r.query("Family=='Ablation_overall' and Metric=='RMSE'")[['Comparator','Target','Advantage_LLF','p_raw','p_Bonferroni']].to_string(index=False))
