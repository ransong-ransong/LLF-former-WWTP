"""第一阶段新增模型筛选的固定参数；不修改 V1 数据和既有基线。"""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
V0 = ROOT.parent / 'WWTP_V0_Baseline'
DATA = ROOT / 'output'
SCREENING_OUT = ROOT / '01_new_model_screening'

LOOKBACK = 24
HORIZONS = (1, 3, 6, 12, 24)
TARGETS = ('出水_COD', '出水_氨氮', '出水_总氮', '出水_总磷')
MODELS = ('TimeMixer', 'ModernTCN', 'TimeEmb', 'SparseTSF')
INPUTS = ('进水_COD', '进水_氨氮', '进水_流量', '出水_COD', '出水_氨氮',
          '出水_总氮', '出水_总磷', '出水_pH平均', '出水_pH最大',
          '出水_pH最小', '出水_流量')
SEED = 42
DEV_END_EXCLUSIVE = '2024-07-01'

# 官方脚本的模型设置。仅把 seq_len、通道数、目标时长适配到本数据。
# SparseTSF 用官方的 24 h 周期和 pred_len=24，取第 H 个输出训练/评价。
MODEL_SETTINGS = {
    'TimeMixer': dict(lr=0.01, batch_size=128, max_epochs=10, patience=10,
                      d_model=16, d_ff=32, e_layers=2,
                      down_sampling_layers=3, down_sampling_window=2),
    'ModernTCN': dict(lr=0.0001, batch_size=512, max_epochs=100, patience=20,
                      ffn_ratio=1, patch_size=8, patch_stride=4,
                      num_blocks=[1], large_size=[51], small_size=[5],
                      dims=[64, 64, 64, 64], dw_dims=[64, 64, 64, 64]),
    'TimeEmb': dict(lr=0.005, batch_size=256, max_epochs=30, patience=5,
                    d_model=512, use_revin=1, use_hour_index=1,
                    use_day_index=0),
    'SparseTSF': dict(lr=0.02, batch_size=256, max_epochs=30, patience=5,
                      period_len=24, model_type='linear', d_model=512),
}

# 第二个独立阶段：24 步联合预测的小范围搜索。以下每模型 10 组是事先固定的
# 紧凑候选，并非根据 Test 或第一阶段 Test 结果生成。
MULTISTEP_OUT = ROOT / '02_multistep_small_search'
PRED_LEN = 24
TUNE_MODELS = ('GRU', 'DLinear', 'PatchTST', 'TimeXer', 'ModernTCN', 'TimeEmb')
TUNE_MAX_EPOCHS = {'GRU': 45, 'DLinear': 45, 'PatchTST': 45,
                   'TimeXer': 45, 'ModernTCN': 50, 'TimeEmb': 45}
TUNE_PATIENCE = 8
TUNE_MIN_DELTA_RMSE = 1e-5

TUNE_GRID = {
    'GRU': [
        dict(lr=.001, batch_size=64, hidden_size=64, num_layers=2, dropout=.1),
        dict(lr=.0005, batch_size=64, hidden_size=64, num_layers=2, dropout=.1),
        dict(lr=.002, batch_size=64, hidden_size=64, num_layers=2, dropout=.1),
        dict(lr=.0005, batch_size=64, hidden_size=96, num_layers=1, dropout=0.),
        dict(lr=.001, batch_size=64, hidden_size=32, num_layers=2, dropout=.1),
        dict(lr=.001, batch_size=64, hidden_size=96, num_layers=2, dropout=.1),
        dict(lr=.001, batch_size=64, hidden_size=64, num_layers=1, dropout=0.),
        dict(lr=.001, batch_size=64, hidden_size=64, num_layers=2, dropout=.2),
        dict(lr=.0005, batch_size=64, hidden_size=96, num_layers=2, dropout=.1),
        dict(lr=.002, batch_size=64, hidden_size=32, num_layers=1, dropout=0.),
    ],
    'DLinear': [
        dict(lr=.001, batch_size=64, moving_avg=25, weight_decay=0.),
        dict(lr=.0005, batch_size=64, moving_avg=25, weight_decay=0.),
        dict(lr=.002, batch_size=64, moving_avg=25, weight_decay=0.),
        dict(lr=.0005, batch_size=64, moving_avg=13, weight_decay=0.),
        dict(lr=.001, batch_size=64, moving_avg=13, weight_decay=0.),
        dict(lr=.001, batch_size=64, moving_avg=49, weight_decay=0.),
        dict(lr=.001, batch_size=64, moving_avg=25, weight_decay=.0001),
        dict(lr=.002, batch_size=64, moving_avg=13, weight_decay=0.),
        dict(lr=.0005, batch_size=64, moving_avg=49, weight_decay=.0001),
        dict(lr=.002, batch_size=64, moving_avg=49, weight_decay=.0001),
    ],
    'PatchTST': [
        dict(lr=.001, batch_size=64, d_model=32, e_layers=2, dropout=.1, patch_len=8),
        dict(lr=.0005, batch_size=64, d_model=32, e_layers=2, dropout=.1, patch_len=8),
        dict(lr=.002, batch_size=64, d_model=32, e_layers=2, dropout=.1, patch_len=8),
        dict(lr=.0005, batch_size=64, d_model=16, e_layers=2, dropout=.1, patch_len=8),
        dict(lr=.001, batch_size=64, d_model=16, e_layers=2, dropout=.1, patch_len=8),
        dict(lr=.001, batch_size=64, d_model=64, e_layers=2, dropout=.1, patch_len=8),
        dict(lr=.001, batch_size=64, d_model=32, e_layers=1, dropout=.1, patch_len=8),
        dict(lr=.001, batch_size=64, d_model=32, e_layers=2, dropout=.2, patch_len=8),
        dict(lr=.001, batch_size=64, d_model=32, e_layers=2, dropout=.1, patch_len=6),
        dict(lr=.0005, batch_size=64, d_model=64, e_layers=1, dropout=.1, patch_len=6),
    ],
    'TimeXer': [
        dict(lr=.001, batch_size=64, d_model=32, e_layers=2, dropout=.1, patch_len=8),
        dict(lr=.0005, batch_size=64, d_model=32, e_layers=2, dropout=.1, patch_len=8),
        dict(lr=.002, batch_size=64, d_model=32, e_layers=2, dropout=.1, patch_len=8),
        dict(lr=.0005, batch_size=64, d_model=16, e_layers=2, dropout=.1, patch_len=8),
        dict(lr=.001, batch_size=64, d_model=16, e_layers=2, dropout=.1, patch_len=8),
        dict(lr=.001, batch_size=64, d_model=64, e_layers=2, dropout=.1, patch_len=8),
        dict(lr=.001, batch_size=64, d_model=32, e_layers=1, dropout=.1, patch_len=8),
        dict(lr=.001, batch_size=64, d_model=32, e_layers=2, dropout=.2, patch_len=8),
        dict(lr=.001, batch_size=64, d_model=32, e_layers=2, dropout=.1, patch_len=6),
        dict(lr=.0005, batch_size=64, d_model=64, e_layers=1, dropout=.1, patch_len=6),
    ],
    'ModernTCN': [
        dict(lr=.0001, batch_size=512, width=64, kernel=51, dropout=.3, patch_size=8),
        dict(lr=.00005, batch_size=512, width=64, kernel=51, dropout=.3, patch_size=8),
        dict(lr=.0002, batch_size=512, width=64, kernel=51, dropout=.3, patch_size=8),
        dict(lr=.00005, batch_size=512, width=32, kernel=51, dropout=.3, patch_size=8),
        dict(lr=.0001, batch_size=512, width=32, kernel=51, dropout=.3, patch_size=8),
        dict(lr=.0001, batch_size=512, width=96, kernel=51, dropout=.3, patch_size=8),
        dict(lr=.0001, batch_size=512, width=64, kernel=31, dropout=.3, patch_size=8),
        dict(lr=.0001, batch_size=512, width=64, kernel=51, dropout=.1, patch_size=8),
        dict(lr=.0001, batch_size=512, width=64, kernel=51, dropout=.3, patch_size=6),
        dict(lr=.0002, batch_size=512, width=32, kernel=31, dropout=.1, patch_size=6),
    ],
    'TimeEmb': [
        dict(lr=.005, batch_size=256, d_model=512, use_revin=1, use_hour_index=1),
        dict(lr=.001, batch_size=256, d_model=512, use_revin=1, use_hour_index=1),
        dict(lr=.01, batch_size=256, d_model=512, use_revin=1, use_hour_index=1),
        dict(lr=.001, batch_size=256, d_model=256, use_revin=1, use_hour_index=1),
        dict(lr=.005, batch_size=256, d_model=256, use_revin=1, use_hour_index=1),
        dict(lr=.005, batch_size=256, d_model=128, use_revin=1, use_hour_index=1),
        dict(lr=.005, batch_size=256, d_model=512, use_revin=0, use_hour_index=1),
        dict(lr=.005, batch_size=256, d_model=512, use_revin=1, use_hour_index=0),
        dict(lr=.01, batch_size=256, d_model=256, use_revin=1, use_hour_index=1),
        dict(lr=.01, batch_size=256, d_model=128, use_revin=1, use_hour_index=0),
    ],
}
