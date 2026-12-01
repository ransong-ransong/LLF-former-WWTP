"""Create a separate NaN-marked copy and hourly missing-run statistics.

The six source workbooks are read only. No interpolation or value replacement is
performed. Q04 classifications come from the reviewed 2022-2024 audit release.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import re
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

PROJECT = Path(r'D:\pc\pythonProject\污水加药量预测_2022-2024')
sys.path.insert(0, str(PROJECT/'02_数据识别'/'程序_Q04事件级'))
from wwtp_identify import FILES, METRICS, missing, sheet_rows  # noqa: E402

SELECTED = [
    ('进水','COD'), ('进水','氨氮'), ('进水','流量'),
    ('出水','COD'), ('出水','氨氮'), ('出水','总氮'), ('出水','总磷'),
    ('出水','pH平均'), ('出水','pH最大'), ('出水','pH最小'),
    ('出水','流量'),
    ('出水','水温平均'), ('出水','水温最大'), ('出水','水温最小'),
]
Q04_FULL = {('出水',m):{'Q04-single','Q04-excursion','Q04-shift'}
            for m in ('COD','氨氮','总氮','总磷')}
Q04_PH = {('出水',m):{'Q04-single'}
          for m in ('pH平均','pH最大','pH最小')}
Q04_ALLOWED = {**Q04_FULL,**Q04_PH}
EXPLICIT_STATUS = re.compile(r'故障|维护|校准')
META = ['源文件','工作表','Excel行号','站点','时间']
VALUE_COLUMNS = [f'{site}_{metric}' for site,metric in SELECTED]
FULL_HOURS = pd.date_range('2022-01-01 00:00:00','2024-12-31 23:00:00',freq='h')
BUCKETS = [('1 h',1,1),('2 h',2,2),('3 h',3,3),('4–6 h',4,6),
           ('7–12 h',7,12),('13–24 h',13,24),('>24 h',25,10**9)]


def timestamp(v):
    t=pd.to_datetime(v,errors='coerce')
    return '' if pd.isna(t) else str(t)


def number(v):
    if missing(v):return float('nan')
    try:return float(v)
    except (ValueError,TypeError):return float('nan')


def physical_invalid(metric,value):
    return (math.isfinite(value) and
            (value<0 or metric.startswith('pH') and value>14 or
             metric.startswith('水温') and value>60))


def json_cell(v,cleaned=False):
    if isinstance(v,(float,np.floating)) and not math.isfinite(float(v)):
        return 'NaN' if cleaned else None
    if isinstance(v,(np.integer,)):return int(v)
    return v


def write_table(rows,columns,path,cleaned=False):
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.writer(f);writer.writerow(columns)
        for row in rows:
            writer.writerow([json_cell(row.get(column),cleaned) for column in columns])


def write_jsonl(rows,columns,path,cleaned=False):
    with path.open('w',encoding='utf-8') as f:
        for row in rows:
            f.write(json.dumps({c:json_cell(row.get(c),cleaned) for c in columns},
                               ensure_ascii=False,default=str,allow_nan=False)+'\n')


def read_sources(input_dir):
    rows=[];raw_rows=[];hashes=[]
    for filename in FILES:
        source=input_dir/filename
        if not source.exists():raise FileNotFoundError(source)
        hashes.append({'文件':filename,'SHA256':hashlib.sha256(source.read_bytes()).hexdigest()})
        site='出水' if '在线' in filename else '进水'
        for sheet_name,ncols,sheet in sheet_rows(source):
            if ncols not in (14,37):
                if any(any(not missing(v) for v in record) for record in sheet):
                    raise ValueError(f'Unexpected source layout: {filename}/{sheet_name}')
                continue
            for excel_row,record in enumerate(sheet[5:],6):
                record=(record+[None]*ncols)[:ncols]
                if not any(not missing(v) for v in record):continue
                output={'源文件':filename,'工作表':sheet_name,'Excel行号':excel_row,
                        '站点':site,'时间':timestamp(record[0])}
                for key_site,metric in SELECTED:
                    output[f'{key_site}_{metric}']=record[METRICS[site][metric][0]-1] if key_site==site else None
                rows.append(output);raw_rows.append(record)
    return rows,raw_rows,hashes


def read_q04(identified_dir):
    hits=defaultdict(list)
    with (identified_dir/'异常明细.csv').open(encoding='utf-8-sig',newline='') as f:
        for row in csv.DictReader(f):
            rule=row['判定规则']
            if not rule.startswith('Q04-'):continue
            key=(row['文件'],row['工作表'],int(row['Excel行号']),row['站点'],row['指标'])
            hits[key].append(row)
    return hits


def add_label(labels,row,metric,rule,kind,confidence,action,reason,status='',event_id=''):
    labels.append({'源文件':row['源文件'],'工作表':row['工作表'],
                   'Excel行号':row['Excel行号'],'站点':row['站点'],
                   '时间':row['时间'],'指标':metric,
                   '原始值':row[f'{row["站点"]}_{metric}'],
                   '规则ID':rule,'异常类型':kind,'置信度':confidence,
                   '原表状态':status,'Q04事件ID':event_id,
                   '处理动作':action,'处理依据':reason})


def label_and_copy(rows,source_rows,q04_hits):
    clean=[dict(row) for row in rows]
    labels=[];newly_nan=set();cleaned_cells=set()
    source_positions=defaultdict(dict)
    for index,(row,raw) in enumerate(zip(rows,source_rows)):
        site=row['站点'];stamp=pd.to_datetime(row['时间'],errors='coerce')
        if pd.notna(stamp) and stamp in FULL_HOURS:
            if stamp in source_positions[site]:raise ValueError(f'Duplicate source hour: {site} {stamp}')
            source_positions[site][stamp]=index
        for variable_site,metric in SELECTED:
            if variable_site!=site:continue
            column=f'{site}_{metric}'
            value=row[column];num=number(value)
            status=raw[METRICS[site][metric][1]-1]
            status_text='' if missing(status) else str(status).strip()
            triggered=[]
            if missing(value):
                add_label(labels,row,metric,'M01','监测值缺失','高','保持NaN','原始值为空或缺失占位符')
                triggered.append('M01')
            elif not math.isfinite(num):
                add_label(labels,row,metric,'M02','非数值监测值','高','保持NaN','原始文本不能解析为数值')
                triggered.append('M02')
            if status_text:
                explicit=bool(EXPLICIT_STATUS.search(status_text))
                add_label(labels,row,metric,'B01','已有设备/工况标记','中',
                          '置NaN' if explicit else '仅标记',
                          '原表明确记载故障/维护/校准' if explicit else '其他工况状态只作为辅助证据',
                          status_text)
                if explicit:triggered.append('B01')
            if physical_invalid(metric,num):
                add_label(labels,row,metric,'P01','物理越界','高','置NaN',
                          '浓度/流量<0；pH范围0–14；水温范围0–60')
                triggered.append('P01')
            if math.isfinite(num) and num==0:
                add_label(labels,row,metric,'Q02','零值异常','中','置NaN',
                          '用户确认：任意单个监测零值均进入本次置空副本')
                triggered.append('Q02')
            source_key=(row['源文件'],row['工作表'],int(row['Excel行号']),site,metric)
            for hit in q04_hits.get(source_key,()):
                rule=hit['判定规则']
                if rule not in Q04_ALLOWED.get((site,metric),set()):continue
                confidence=hit['置信度']
                should_nan=(rule=='Q04-shift' or confidence=='高')
                add_label(labels,row,metric,rule,hit['异常类型'],confidence,
                          '置NaN' if should_nan else '仅标记',
                          'Q04-shift仅置空已标记的过渡小时' if rule=='Q04-shift' else
                          'Q04高置信事件' if should_nan else 'Q04非高置信候选保留原值',
                          status_text,hit.get('事件ID',''))
                if should_nan:triggered.append(rule)
            if triggered:
                clean[index][column]=float('nan')
                cleaned_cells.add((index,column))
                if math.isfinite(num):newly_nan.add((index,column))
    return clean,labels,newly_nan,cleaned_cells,source_positions


def gap_tables(rows,clean,source_positions):
    overview=[];stats=[];runs=[]
    for site,metric in SELECTED:
        column=f'{site}_{metric}'
        source_index=source_positions[site]
        original=np.full(len(FULL_HOURS),np.nan)
        result=np.full(len(FULL_HOURS),np.nan)
        exists=np.zeros(len(FULL_HOURS),dtype=bool)
        for hour,idx in source_index.items():
            pos=FULL_HOURS.get_loc(hour)
            exists[pos]=True
            original[pos]=number(rows[idx][column])
            result[pos]=number(clean[idx][column])
        final_missing=~np.isfinite(result)
        old_missing=~np.isfinite(original)
        starts=np.flatnonzero(np.diff(np.r_[False,final_missing,False].astype(np.int8))==1)
        ends=np.flatnonzero(np.diff(np.r_[False,final_missing,False].astype(np.int8))==-1)
        lengths=ends-starts
        for start,end,length in zip(starts,ends,lengths):
            runs.append({'站点':site,'指标':metric,'开始时间':str(FULL_HOURS[start]),
                         '结束时间':str(FULL_HOURS[end-1]),'连续缺失小时':int(length),
                         '无源记录小时':int((~exists[start:end]).sum()),
                         '原本无效小时':int((old_missing[start:end]&exists[start:end]).sum()),
                         '本次新增置空小时':int((~old_missing[start:end]&final_missing[start:end]).sum())})
        for label,low,high in BUCKETS:
            selected=lengths[(lengths>=low)&(lengths<=high)]
            stats.append({'站点':site,'指标':metric,'连续缺失长度':label,
                          '缺失段数':int(len(selected)),'缺失点数':int(selected.sum()),
                          '统计轴小时':len(FULL_HOURS)})
        overview.append({'站点':site,'指标':metric,'源记录小时':int(exists.sum()),
                         '无源记录小时':int((~exists).sum()),
                         '原本缺失或无效点':int(old_missing.sum()),
                         '本次新增置空点':int((~old_missing&final_missing).sum()),
                         '最终缺失点':int(final_missing.sum()),
                         '最终缺失段':int(len(lengths)),
                         '最终有效点':int(np.isfinite(result).sum()),
                         '完整统计轴小时':len(FULL_HOURS)})
        if int(lengths.sum())!=int(final_missing.sum()):raise AssertionError((site,metric,'gap total mismatch'))
    return overview,stats,runs


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--input-dir',type=Path,default=PROJECT/'01_原始数据')
    parser.add_argument('--identified-dir',type=Path,default=PROJECT/'02_数据识别'/'识别成果_20260927')
    parser.add_argument('--output-dir',type=Path,default=PROJECT/'03_数据清洗'/'清洗成果_14变量_20260927')
    args=parser.parse_args();out=args.output_dir.resolve();out.mkdir(parents=True,exist_ok=True)
    logs=[]
    def log(step,parameters,affected,explanation):
        logs.append({'操作时间UTC':datetime.now(timezone.utc).isoformat(),
                     '步骤':step,'参数':parameters,'影响数量':affected,'说明':explanation})
    raw,source_rows,hashes=read_sources(args.input_dir)
    log('读取六份原始工作簿','只读；选定14变量',len(raw),'源文件哈希另存；没有改写源文件')
    q04=read_q04(args.identified_dir)
    clean,labels,newly_nan,cleaned_cells,source_positions=label_and_copy(raw,source_rows,q04)
    log('重建Q02','数值=0即Q02；不要求连续',sum(r['规则ID']=='Q02' for r in labels),'规则名：零值异常')
    log('异常标记与置空','M01/M02/P01/Q02；B01明确故障维护校准；Q04按14变量矩阵',
        len(newly_nan),f'新增NaN单元格；总涉及单元格{len(cleaned_cells)}')
    overview,stats,runs=gap_tables(raw,clean,source_positions)
    log('连续缺失长度统计','完整2022-2024小时轴；含无源记录小时',len(runs),'逐变量分段；没有构造原始记录')
    label_columns=['源文件','工作表','Excel行号','站点','时间','指标','原始值',
                   '规则ID','异常类型','置信度','原表状态','Q04事件ID','处理动作','处理依据']
    write_table(raw,META+VALUE_COLUMNS,out/'14变量原始数据副本.csv')
    write_table(clean,META+VALUE_COLUMNS,out/'14变量置空后副本.csv',cleaned=True)
    write_table(labels,label_columns,out/'异常标签表.csv')
    write_jsonl(raw,META+VALUE_COLUMNS,out/'14变量原始数据副本.jsonl')
    write_jsonl(clean,META+VALUE_COLUMNS,out/'14变量置空后副本.jsonl',cleaned=True)
    write_jsonl(labels,label_columns,out/'异常标签表.jsonl')
    pd.DataFrame(stats).to_csv(out/'连续缺失长度统计表.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(overview).to_csv(out/'逐变量缺失概览.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(runs).to_csv(out/'连续缺失段明细.csv',index=False,encoding='utf-8-sig')
    write_jsonl(stats,list(stats[0]),out/'连续缺失长度统计表.jsonl')
    write_jsonl(overview,list(overview[0]),out/'逐变量缺失概览.jsonl')
    rule_summary=[]
    for rule in ('M01','M02','B01','P01','Q02','Q04-single','Q04-excursion','Q04-shift'):
        relevant=[r for r in labels if r['规则ID']==rule]
        rule_summary.append({'规则ID':rule,'异常类型':relevant[0]['异常类型'] if relevant else '',
                             '标签行数':len(relevant),
                             '置NaN或保持NaN标签行数':sum(r['处理动作']!='仅标记' for r in relevant),
                             '仅标记行数':sum(r['处理动作']=='仅标记' for r in relevant)})
    pd.DataFrame(rule_summary).to_csv(out/'规则处理汇总.csv',index=False,encoding='utf-8-sig')
    config={'来源识别目录':str(args.identified_dir),'原始文件SHA256':hashes,
            '变量':[f'{s}_{m}' for s,m in SELECTED],
            'Q02':'任意单个数值0即零值异常；本次14变量均在副本中置NaN',
            'M01/M02':'原本缺失或无效，副本表示为NaN',
            'P01':'物理无效值置NaN',
            'B01':'仅原状态明确包含故障、维护、校准时置NaN；其他状态只标记',
            'Q04-single/Q04-excursion':'仅高置信置NaN；按变量矩阵启用',
            'Q04-shift':'仅出水COD、氨氮、总氮、总磷已标记的过渡小时置NaN；不扩展到后续新水平',
            '训练验证测试':'历史离线审核副本；若用于预测，阈值与参数应保持训练集拟合，先按时间划分数据',
            '缺失长度区间':[b[0] for b in BUCKETS],
            '缺失长度统计轴':[str(FULL_HOURS[0]),str(FULL_HOURS[-1])],
            '不执行':'插补、删除行、覆盖原始文件'}
    (out/'清洗规则配置.json').write_text(json.dumps(config,ensure_ascii=False,indent=2),encoding='utf-8')
    log('导出','独立CSV/JSONL、规则配置、段明细',len(raw),'Excel工作簿由独立构建程序生成')
    pd.DataFrame(logs).to_csv(out/'操作日志.csv',index=False,encoding='utf-8-sig')
    print(json.dumps({'原始记录':len(raw),'变量数':len(SELECTED),'标签行数':len(labels),
                      '新增NaN单元格':len(newly_nan),'缺失段数':len(runs),
                      'Q02零值标签':sum(r['规则ID']=='Q02' for r in labels)},ensure_ascii=False))


if __name__=='__main__':main()
