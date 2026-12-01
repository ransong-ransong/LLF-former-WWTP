from pathlib import Path
import csv,hashlib,json

OUT=Path(__file__).resolve().parent
source=OUT/'全部配对t检验.csv'
before=hashlib.sha256(source.read_bytes()).hexdigest()
groups={
 'Main_overall':'A Overall benchmark comparisons',
 'Main_horizon_bands':'B Horizon-specific benchmark comparisons',
 'Load_thresholds':'C Load-stratified comparisons',
 'Ablation_overall':'D Overall ablation comparisons',
 'Ablation_horizon_bands':'E Horizon-specific ablation comparisons',
 'Internal_branch':'F Internal-branch comparisons'
}
with source.open(encoding='utf-8-sig',newline='') as f:rows=list(csv.DictReader(f))
assert len(rows)==449
order={name:i for i,name in enumerate(groups)}
rows.sort(key=lambda r:(order[r['Family']],r['Range'],r['Context'],r['Comparator'],r['Target'],r['Metric']))
headers=['Analysis','Comparator','Target','Forecast range','Load definition','Metric','Mean paired difference','95% CI lower','95% CI upper','t','Unadjusted p','Bonferroni-adjusted p']
with (OUT/'Table_S13_Combined_paired_t_tests.csv').open('w',encoding='utf-8-sig',newline='') as f:
 writer=csv.writer(f);writer.writerow(headers)
 for r in rows:
  comp={'wo_Lag':'w/o Lag','wo_FreDF':'w/o FreDF','wo_Linear':'w/o Linear'}.get(r['Comparator'],r['Comparator'])
  target=r['Target'].replace('NH3-N','NH₃–N')
  writer.writerow([groups[r['Family']],comp,target,r['Range'],r['Context'] or 'Not applicable',r['Metric'].replace('R2','R²'),r['Advantage_LLF'],r['CI95_low'],r['CI95_high'],r['t'],r['p_raw'],r['p_Bonferroni']])
assert before==hashlib.sha256(source.read_bytes()).hexdigest()
text='''Table S13. Seed-paired statistical comparisons of LLF-former with benchmark models, ablation variants, and its internal main branch.

Notes: Comparisons were based on five matched random-seed runs (2, 12, 22, 32, and 42) using two-sided paired t-tests (n = 5 pairs; df = 4). Metrics were averaged over the specified forecast horizons within each run before testing. Positive paired differences favour LLF-former: R² differences are LLF-former minus comparator, whereas MAE, RMSE, and nRMSE differences are comparator minus LLF-former. The reported 95% confidence intervals are unadjusted t-based intervals for the mean paired difference. Bonferroni adjustment was applied separately within the six analysis families: (A) overall benchmark comparisons, 126 tests; (B) horizon-specific benchmark comparisons, 105 tests; (C) load-stratified comparisons, 96 tests; (D) overall ablation comparisons, 54 tests; (E) horizon-specific ablation comparisons, 36 tests; and (F) internal-branch comparisons, 32 tests. Adjusted p < 0.05 indicates statistical significance within the corresponding analysis family. Four-target means were calculated only for the dimensionless R² and nRMSE metrics. These exploratory tests quantify training-run variability conditional on the fixed development test set and do not replace temporal-block uncertainty assessment.

建议位置：现有Table S12之后、Supplementary Methods S1之前，编号Table S13。合并表包含449行，可作为同一张多页续表（Table S13 continued），A–F为表内分析类别而非六个表号。若作为独立电子表提交，补充Word在该位置保留标题、表注和电子表文件指引。

正文方法2.5统一引用Table S13；3.1、3.2、3.3在首次出现对应统计结果时引用。FreDF示例：Removing FreDF significantly increased mean MAE for NH₃–N over H1–H24 (p = 0.018; Table S13).
'''
(OUT/'Table_S13_标题表注与放置位置.md').write_text(text,encoding='utf-8')
with (OUT/'Table_S13_Combined_paired_t_tests.csv').open(encoding='utf-8-sig',newline='') as f:check=list(csv.DictReader(f))
assert len(check)==449
for a,b in zip(rows,check):
 for old,new in [('Advantage_LLF','Mean paired difference'),('CI95_low','95% CI lower'),('CI95_high','95% CI upper'),('t','t'),('p_raw','Unadjusted p'),('p_Bonferroni','Bonferroni-adjusted p')]:
  assert float(a[old])==float(b[new])
print('Verified Table S13: 449 rows, 12 columns, all numerical values preserved.')
