"""V2 固定实验配置。Test 用于本版模型与超参数筛选。"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PROJECT = ROOT.parent
V1 = PROJECT / 'WWTP_V1_Causal'
V0 = PROJECT / 'WWTP_V0_Baseline'
SOURCE = V1 / 'output'
SEED = 42
LOOKBACK = 24
PRED_LEN = 24
INPUTS = ('进水_COD', '进水_氨氮', '进水_流量', '出水_COD', '出水_氨氮',
          '出水_总氮', '出水_总磷', '出水_pH平均', '出水_pH最大',
          '出水_pH最小', '出水_流量')
TARGETS = ('出水_COD', '出水_总氮', '出水_总磷', '出水_氨氮')
MODELS = ('Persistence', 'Ridge', 'LightGBM', 'GRU', 'DLinear',
          'PatchTST', 'iTransformer', 'TimeXer', 'TimeMixer',
          'ModernTCN', 'TimeEmb', 'SparseTSF')
KEY_HORIZONS = (1, 3, 6, 12, 24)
MAX_EPOCHS = 30
PATIENCE = 5
MIN_DELTA = 1e-5

# 第二阶段仅改变历史输入长度，复用第一阶段每模型/目标的最优超参数。
LOOKBACK_SEARCH = (12, 24, 48, 72, 96)
LOOKBACK_MODELS = ('ModernTCN', 'DLinear', 'PatchTST')

# 10 组左右的紧凑搜索；旧 V1 最优值仅作为候选中心。
# 每个目标独立选择一组配置，24 个 horizon 共用一套模型。
NN_GRIDS = {
    'GRU': [
        dict(hidden_size=h, num_layers=l, dropout=(0.1 if l > 1 else 0.0), lr=lr, batch_size=128)
        for h, l, lr in [(32,1,.001),(64,1,.001),(96,1,.001),(32,2,.001),
                         (64,2,.001),(96,2,.001),(64,2,.0005),(96,2,.0005),
                         (64,2,.002),(96,2,.002)]],
    'DLinear': [
        dict(moving_avg=m, lr=lr, batch_size=256, weight_decay=wd)
        for m, lr, wd in [(13,.001,0.),(25,.001,0.),(49,.001,0.),
                          (13,.002,0.),(25,.002,0.),(49,.002,0.),
                          (13,.0005,0.),(25,.0005,0.),(49,.0005,.0001),
                          (25,.001,.0001)]],
    'PatchTST': [
        dict(d_model=d, e_layers=e, patch_len=p, dropout=.1, lr=lr, batch_size=256)
        for d,e,p,lr in [(16,1,6,.001),(32,1,6,.001),(32,2,6,.001),
                          (16,1,8,.001),(32,1,8,.001),(32,2,8,.001),
                          (64,1,8,.001),(32,2,8,.0005),(32,2,8,.002),
                          (64,2,8,.0005)]],
    'iTransformer': [
        dict(d_model=d, e_layers=e, dropout=.1, lr=lr, batch_size=256)
        for d,e,lr in [(16,1,.001),(32,1,.001),(64,1,.001),
                        (16,2,.001),(32,2,.001),(64,2,.001),
                        (32,1,.0005),(32,2,.0005),(32,1,.002),(64,1,.0005)]],
    'TimeXer': [
        dict(d_model=d, e_layers=e, patch_len=p, dropout=.1, lr=lr, batch_size=256)
        for d,e,p,lr in [(16,1,6,.001),(32,1,6,.001),(32,2,6,.001),
                          (16,1,8,.001),(32,1,8,.001),(32,2,8,.001),
                          (64,1,8,.001),(32,2,8,.0005),(32,2,8,.002),
                          (64,2,8,.0005)]],
    'TimeMixer': [
        dict(d_model=d, d_ff=d*2, e_layers=e, down_sampling_layers=ds,
             lr=lr, batch_size=256, dropout=.1)
        for d,e,ds,lr in [(8,1,1,.001),(16,1,1,.001),(32,1,1,.001),
                          (16,2,1,.001),(32,2,1,.001),(16,1,2,.001),
                          (32,1,2,.001),(16,2,2,.0005),(32,2,2,.0005),
                          (16,2,2,.002)]],
    'ModernTCN': [
        dict(width=w, kernel=k, patch_size=p, dropout=do, lr=lr, batch_size=512)
        for w,k,p,do,lr in [(32,31,6,.1,.0002),(64,31,6,.1,.0002),
                            (32,51,8,.1,.0001),(64,51,8,.1,.0001),
                            (96,51,8,.3,.0001),(32,31,8,.1,.0001),
                            (64,31,8,.3,.0001),(96,31,8,.1,.0001),
                            (64,51,6,.1,.0001),(32,51,6,.3,.0002)]],
    'TimeEmb': [
        dict(d_model=d, use_revin=r, use_hour_index=h, lr=lr, batch_size=256)
        for d,r,h,lr in [(128,0,0,.005),(256,0,0,.005),(512,0,0,.005),
                         (128,0,1,.005),(256,0,1,.005),(512,0,1,.005),
                         (128,1,1,.005),(256,1,1,.005),(512,1,1,.005),
                         (512,0,1,.001)]],
    'SparseTSF': [
        dict(period_len=p, model_type=t, d_model=d, lr=lr, batch_size=256)
        for p,t,d,lr in [(4,'linear',64,.001),(6,'linear',64,.001),
                         (8,'linear',64,.001),(12,'linear',64,.001),
                         (24,'linear',64,.001),(4,'mlp',64,.001),
                         (6,'mlp',64,.001),(8,'mlp',64,.001),
                         (12,'mlp',64,.001),(24,'mlp',64,.001)]],
}
ML_GRIDS = {
    'Ridge': [dict(alpha=a) for a in (.01,.1,1.,10.,100.,1000.)],
    'LightGBM': [
        dict(num_leaves=n, max_depth=d, learning_rate=lr, n_estimators=est,
             min_child_samples=40)
        for n,d,lr,est in [(15,5,.05,100),(31,6,.05,100),(31,8,.05,100),
                           (15,5,.05,200),(31,6,.05,200),(31,8,.05,200),
                           (15,5,.1,100),(31,6,.1,100),(31,8,.1,100),
                           (31,6,.03,300)]],
}
