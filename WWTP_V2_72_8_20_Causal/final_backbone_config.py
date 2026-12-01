"""V2 第三阶段固定规则：先单seed局部精调，再冻结参数做5seed重复。"""
MODELS = ('DLinear', 'ModernTCN')
TUNING_SEED = 42
REPEAT_SEEDS = (42, 43, 44, 45, 46)
SEVERE_SKILL = -.25
# 用户指定：接近或DLinear小幅领先优先DLinear；ModernTCN须稳定领先至少1pp。
MODERNTCN_REQUIRED_GAIN = .01
LOOKBACKS = {
    'DLinear': {'出水_COD': 48, '出水_总氮': 96, '出水_总磷': 12, '出水_氨氮': 24},
    'ModernTCN': {'出水_COD': 24, '出水_总氮': 96, '出水_总磷': 72, '出水_氨氮': 24},
}


def local_grid(model: str, target: str, base: dict) -> list[dict]:
    """固定有限网格，不根据Test动态扩展；包含第二阶段的参照配置。"""
    grid = []
    def add(**updates):
        cfg = {**base, **updates}
        if cfg not in grid:
            grid.append(cfg)
    add()
    lb = LOOKBACKS[model][target]
    if model == 'DLinear':
        windows = {12: (3,5,7,9,11), 24: (3,7,13,19,23),
                   48: (7,13,25,37,47), 96: (13,25,49,73,95)}[lb]
        for m in windows: add(moving_avg=m)
        lr = base['lr']
        for rate in (lr*.5, lr*1.5, lr*2): add(lr=rate)
        for wd in (1e-5, 1e-4, 1e-3): add(weight_decay=wd)
        for batch in (128,512): add(batch_size=batch)
        # 三个预先固定的组合，检查窗口与优化器的小范围交互。
        add(moving_avg=windows[1],lr=lr*.5,weight_decay=1e-4)
        add(moving_avg=windows[2],lr=lr*1.5,batch_size=128)
        add(moving_avg=windows[-1],lr=lr,weight_decay=1e-4,batch_size=512)
    elif model == 'ModernTCN':
        # kernel对应官方large_size的活跃大核卷积。decomposition=0时
        # 官方configs.kernel_size仅用于未启用的分解，不能误将它作为活跃搜索参数。
        kernels = {24: (7,15,21,31), 72: (15,31,51,71), 96: (15,21,31,51)}[lb]
        for kernel in kernels: add(kernel=kernel)
        for patch in (4,8,12): add(patch_size=patch)
        widths = (16,48,64) if base['width']==32 else (32,48,96)
        for width in widths: add(width=width)
        lr = base['lr']
        for rate in (lr*.5,lr*1.5,lr*2): add(lr=rate)
        for drop in (0.,.2,.3): add(dropout=drop)
        add(kernel=kernels[1],patch_size=4)
        add(width=widths[0],lr=lr*2)
        add(patch_size=8,kernel=31,dropout=.2)
        add(width=widths[-1],patch_size=8,lr=lr*.5)
    else:
        raise ValueError(model)
    if not 12 <= len(grid) <= 20:
        raise AssertionError(f'{model} {target} 配置数={len(grid)}')
    return grid
