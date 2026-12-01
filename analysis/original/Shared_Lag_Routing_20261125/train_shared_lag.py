"""Five matched Shared Lag Routing fits using the original LLF-former trainer."""
import hashlib
import json
import logging
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import torch
from torch import nn

OUT = Path(__file__).resolve().parent
ROOT = Path('D:/pc/pythonProject/污水加药量预测_2022-2024/WWTP_V2_72_8_20_Causal')
sys.path.insert(0, str(ROOT))
import run_combined_linear_sensitivity as trainer
from run_llf_matched_ablation import early_stop
from universal_lag_fredf import LagFeatureInteraction

KEY = 'Shared_Lag_Routing'
BASE = 'LLF-former'
SEEDS = [2, 12, 22, 32, 42]
METRICS = ['R2', 'MAE', 'RMSE', 'nRMSE']
CONFIG = ROOT / '83_saved_combined_linear_comparison/selected_configuration.json'
BENCHMARK = ROOT / '87_llf_matched_ablation/full_H1_H24.csv'
S, V = trainer.S, trainer.V


class SharedLagInteraction(LagFeatureInteraction):
    def __init__(self, router):
        nn.Module.__init__(self)
        self.width = router.width
        self.channels = router.channels
        self.lag_hours = router.lag_hours
        self.register_buffer('targets', router.targets)
        self.register_buffer('aux', router.aux)
        # Index by original input channel, so the same physical variable shares
        # its score even when its position in the auxiliary list differs.
        self.bias = nn.Parameter(router.bias.new_zeros(self.channels, len(self.lag_hours)))
        self.projection = router.projection

    def scores(self, valid):
        return self.bias[self.aux].masked_fill(~valid[None, None, :], float('-inf'))

    def delta(self, query, values, valid):
        scores = self.scores(valid)
        weights = scores.flatten(-2).softmax(-1).reshape_as(scores)
        mixed = (weights[None, ..., None] * (values - query[:, :, None, None, :])).sum((2, 3))
        return self.projection(mixed)


def create(key):
    assert key == KEY
    net = S.create('Combined_Linear')
    head = net.combined.base.core.head[0]
    head.interaction = SharedLagInteraction(head.interaction)
    return net


def setup():
    selected = S.read(CONFIG)
    architecture = selected['Architecture']
    assert selected['Seeds'] == SEEDS and selected['Source_config_id'] == 'W1e-05_F0p5_L12'
    trainer.OUT = V.OUT = OUT
    trainer.SPECS = {KEY: dict(Linear_weight_decay=1e-5, Frequency_lambda=.5,
                               Max_lag_hours=12, Lag_hours=architecture['Lag_hours'])}
    trainer.create = create
    write = trainer.write

    def write_progress(name, obj):
        if name == 'queue.json':
            obj.update(Required_new_fits=5, Total_results=5)
        write(name, obj)

    trainer.write = write_progress
    V.REFS = {r['Model']: r for r in S.read(ROOT/'29_innovation_research/retained_models.json')['Retained_models']}
    assert V.REFS['PatchTST']['Config'] == architecture['Backbone_config']
    sources = dict(selected['Model_sources'])
    for path in [Path(__file__), Path(trainer.__file__), Path(V.__file__), Path(S.__file__)]:
        sources[str(path.resolve())] = S.sha(path)
    references = {str(path): S.sha(path) for path in [CONFIG, BENCHMARK]}
    for record in selected['Checkpoints']:
        references[record['Checkpoint']] = record['Checkpoint_SHA256']
        references[record['Prediction']] = record['Prediction_SHA256']
    trainer.CODE = hashlib.sha256(json.dumps(sources, sort_keys=True).encode()).hexdigest()
    manifest = dict(Source_hashes=sources, Reference_hashes=references, Code_hash=trainer.CODE,
                    Seeds=SEEDS, New_fits=5, Full_model_reference='five archived final LLF-former fits',
                    Change='11 input channels x 4 nominal lags shared across targets, with original target-self exclusion',
                    Training=selected['Training'], Specifications=trainer.SPECS)
    if (OUT/'manifest.json').exists():
        assert S.read(OUT/'manifest.json') == manifest
    else:
        trainer.write('manifest.json', manifest)
    trainer.verify()
    V.activate('PatchTST')
    assert {k: len(v['x']) for k, v in V.RAW.items()} == dict(train=12330, validation=1187, test=3171)
    trainer.RECORDS = S.read(OUT/'results.json') if (OUT/'results.json').exists() else []
    return selected


def preflight():
    V.E.seed_all(42)
    base = S.create('Combined_Linear').eval()
    V.E.seed_all(42)
    shared = create(KEY).eval()
    x = torch.from_numpy(V.RAW['validation']['x_scaled'][:8]).cuda()
    with torch.no_grad():
        torch.testing.assert_close(shared(x), base(x), atol=0, rtol=0)
    old = base.combined.base.core.head[0].interaction
    new = shared.combined.base.core.head[0].interaction
    assert old.bias.shape == (4, 10, 4) and new.bias.shape == (11, 4)
    assert (new.aux != new.targets[:, None]).all()
    torch.testing.assert_close(old.aux, new.aux, atol=0, rtol=0)
    assert sum(p.numel() for p in shared.parameters()) == 84572
    with torch.no_grad():
        new.bias.copy_(torch.arange(44, device=x.device).reshape(11, 4) / 20)
        old.bias.copy_(new.bias[new.aux])
        old.projection.weight.normal_()
        old.projection.bias.normal_()
        new.projection.load_state_dict(old.projection.state_dict())
        tokens = torch.randn(3, 11, 8, 64, device=x.device)
        torch.testing.assert_close(old(tokens, 3), new(tokens, 3), atol=0, rtol=0)
    new(tokens, 3).square().mean().backward()
    assert torch.isfinite(new.bias.grad).all() and (new.bias.grad.abs().sum(1) > 0).all()
    trainer.write('preflight.json', dict(Passed=True, Parameters=84572, Original_self_mask=True,
                                        Same_initial_forecasts=True, Tied_logit_equivalence=True,
                                        Shared_logits_receive_gradient=True))


def export(selected):
    full = pd.read_csv(BENCHMARK).query("Model == @BASE").copy()
    assert len(full) == 480 and sorted(full.Seed.unique()) == SEEDS
    scale = dict(zip(V.E.TARGETS, V.scales()[0]))
    assert sorted(record['Seed'] for record in trainer.RECORDS) == SEEDS
    frames = [full]
    for record in trainer.RECORDS:
        seed = record['Seed']
        folder = Path(record['Path'])
        best, stop = early_stop(pd.read_csv(folder.parent/'training_log.csv'))
        assert (best, stop) == (record['Selected_epoch'], record['Stop_epoch'])
        assert record['Parameters'] == 84572
        assert np.isfinite(np.load(folder/'prediction.npy')).all()
        base_path = next(Path(r['Prediction']) for r in selected['Checkpoints'] if r['Seed'] == seed)
        for prediction_path, model in [(folder/'prediction.npy', KEY), (base_path, BASE)]:
            prediction = np.load(prediction_path)
            assert prediction.shape == V.RAW['test']['y'].shape
            metrics = V.E.horizon_metrics(V.RAW['test'], prediction)
            saved = pd.read_csv(prediction_path.parent/'horizon_metrics.csv')
            np.testing.assert_allclose(metrics[['R2','MAE','RMSE']], saved[['R2','MAE','RMSE']], rtol=1e-10, atol=1e-10)
            if model == BASE:
                reference = full.loc[full.Seed == seed]
                np.testing.assert_array_equal(metrics[['Target','Horizon','N']], reference[['Target','Horizon','N']])
                np.testing.assert_allclose(metrics[['R2','MAE','RMSE']], reference[['R2','MAE','RMSE']], rtol=1e-10, atol=1e-10)
            else:
                metrics['Model'], metrics['Seed'] = KEY, seed
                metrics['Train_scale'] = metrics.Target.map(scale)
                metrics['nRMSE'] = metrics.RMSE/metrics.Train_scale
                frames.append(metrics)
    all_horizons = pd.concat(frames, ignore_index=True)
    assert len(all_horizons) == 960 and all_horizons.groupby(['Target','Horizon']).N.nunique().eq(1).all()
    assert all_horizons.groupby(['Model','Seed','Target']).Horizon.nunique().eq(24).all()
    assert all_horizons.groupby('Target').Train_scale.nunique().eq(1).all()
    np.testing.assert_allclose(all_horizons.nRMSE, all_horizons.RMSE/all_horizons.Train_scale)
    per_seed = all_horizons.groupby(['Model','Target','Seed'])[METRICS].mean()
    summary = per_seed.groupby(['Model','Target'])[METRICS].agg(['mean','std'])
    summary.columns = ['_'.join(col) for col in summary.columns]
    trainer.csv('H1_H24_per_seed.csv', per_seed.reset_index())
    trainer.csv('H1_H24_summary.csv', summary.reset_index())
    trainer.verify()
    trainer.write('completion.json', dict(Complete=True, New_fits=5, Audited_fits=10,
                                         Same_cohort_truth_mask=True, Same_train_scaler=True,
                                         Horizon_rows=len(all_horizons)))
    trainer.write('queue.json', dict(Status='complete', Completed_new_fits=5))
    print(summary.to_string(), flush=True)


if __name__ == '__main__':
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(message)s',
                        handlers=[logging.StreamHandler(), logging.FileHandler(OUT/'training.log', encoding='utf-8')])
    torch.set_num_threads(4)
    selected = setup()
    preflight()
    for seed in SEEDS:
        trainer.fit(KEY, seed)
        trainer.evaluate(KEY, seed)
    export(selected)
