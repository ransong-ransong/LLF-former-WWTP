from pathlib import Path
import sys,json
import numpy as np
import torch
ROOT=Path('D:/pc/pythonProject/污水加药量预测_2022-2024/WWTP_V2_72_8_20_Causal')
sys.path.insert(0,str(ROOT))
import run_combined_linear_shortcut as S
V=S.V
torch.set_num_threads(4)
V.REFS={r['Model']:r for r in S.read(ROOT/'29_innovation_research/retained_models.json')['Retained_models']}
V.RAW,V.XS,V.YS=V.S.J.data(24)
print('cohorts', {s:{k:((v.shape,str(v.dtype)) if hasattr(v,'shape') else str(type(v))) for k,v in b.items()} for s,b in V.RAW.items()},flush=True)
print('index',V.E.INDEX,'scales',V.scales(),flush=True)
c=S.read(ROOT/'83_saved_combined_linear_comparison/selected_configuration.json')
r=c['Checkpoints'][0]
cp=torch.load(r['Checkpoint'],weights_only=False,map_location='cpu')
print('checkpoint',list(cp),'epoch',cp.get('Epoch'),flush=True)
net=S.create('Combined_Linear').eval();net.load_state_dict(cp['state_dict'])
ss,mu=V.scales();p=V.predict(net,V.RAW['test'])*ss+mu
old=np.load(r['Prediction'])
print('replay',np.array_equal(p,old),float(np.max(abs(p-old))), 'params',sum(v.numel() for v in net.parameters()),flush=True)
print('hourly',[(type(x).__name__,getattr(x,'shape',None)) for x in V.E.hourly()],flush=True)
