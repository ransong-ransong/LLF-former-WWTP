"""Constraint-preserving nested path allocation of existing joint pH attributions.

Frozen weights only. Non-pH group attributions are reused verbatim. This is a
constrained hierarchical path decomposition, not unrestricted 44-group SHAP.
"""
from pathlib import Path
import importlib.util
import itertools
import json
import time
import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent
SOURCE = OUT.parent / 'Interpretability_20261021'
SPEC = importlib.util.spec_from_file_location('frozen_interpretation', SOURCE / 'analyze.py')
A = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(A)
A.OUT = OUT / '单变量归因'
A.OUT.mkdir(exist_ok=True)
PH = [7, 8, 9]  # mean, max, min in the frozen model input
PERMS = list(itertools.permutations(PH))
VARIABLES = ['In_COD', 'In_NH3-N', 'In_Flow', 'Out_COD', 'Out_NH3-N', 'Out_TN', 'Out_TP',
             'Out_pH_Mean', 'Out_pH_Max', 'Out_pH_Min', 'Out_Flow']


def ordered(v):
    return bool(v[9] <= v[7] + 1e-4 and v[7] <= v[8] + 1e-4)


def plans(pool):
    rng = np.random.default_rng(9601)
    return [[(rng.permutation(36), int(rng.choice(pool[i]))) for _ in range(16)] for i in range(96)]


def origin_paths(x, raw_x, train, raw_train, plan, origin):
    states, metadata = [], []
    # A separate RNG leaves the original outer orders/reference identities intact.
    rng = np.random.default_rng(20261030 + origin)
    for order, donor in plan:
        z, raw_z = train[donor].copy(), raw_train[donor].copy()
        for g in order:
            _, _, lo, hi, cols = A.shap_groups()[g]
            if g not in range(28, 32):
                z[lo:hi, cols] = x[lo:hi, cols]
                raw_z[lo:hi, cols] = raw_x[lo:hi, cols]
                continue
            first = len(states)
            states.append(z.copy())
            channels = []
            # Each hour's pH triple is an inner coalition; all intermediate
            # states preserve min<=mean<=max. No temporal values are shuffled.
            for hour in rng.permutation(np.arange(lo, hi)):
                allowed = []
                for perm in PERMS:
                    candidate = raw_z[hour].copy()
                    valid = True
                    for col in perm:
                        candidate[col] = raw_x[hour, col]
                        valid &= ordered(candidate)
                    if valid:
                        allowed.append(perm)
                assert allowed, (origin, g, hour)
                permutation = allowed[int(rng.integers(len(allowed)))]
                for col in permutation:
                    raw_z[hour, col] = raw_x[hour, col]
                    z[hour, col] = x[hour, col]
                    assert ordered(raw_z[hour])
                    channels.append(PH.index(col))
                    states.append(z.copy())
            assert len(channels) == 18
            metadata.append((first, int(g - 28), channels))
    assert len(metadata) == 64 and len(states) == 1216
    return np.asarray(states, dtype=np.float32), metadata


def main():
    start = time.perf_counter()
    context = A.context()
    cfg, scales, means = context[:3]
    sample, weights = context[5:7]
    design = np.load(SOURCE / 'shap_design.npz')
    np.testing.assert_array_equal(sample, design['sample_index'])
    np.testing.assert_array_equal(weights, design['sample_weight'])
    pool = design['matched_pool']
    x = A.V.RAW['test']['x_scaled'][sample]
    raw_x = A.V.RAW['test']['x'][sample]
    train, raw_train = A.V.RAW['train']['x_scaled'], A.V.RAW['train']['x']
    assert all(ordered(v) for v in raw_x.reshape(-1, 11))
    outer = plans(pool)
    A.capture(SOURCE / 'shap_design.npz')
    A.capture(SOURCE / 'analyze.py')
    for seed in A.SEEDS:
        A.capture(SOURCE / f'seed{seed}/grouped_shap.npz')
    A.write('新归因协议.json', dict(No_training=True, Frozen_model='saved LLF-former, same5 seeds',
        Estimand='Original36-group matched-reference outer game; pH joint group decomposed by nested, order-constrained within-hour paths.',
        Scope='96 original stratified origins, original weights, original16 outer permutations and original Train donor identities per path.',
        Physical_constraint='Every intermediate pH triple satisfies min<=mean<=max, tolerance1e-4; original observation and donor endpoints checked.',
        Allocation='Random hour-triplet order within each6-hour pH coalition; uniform feasible raw-channel order within each hour; aggregate marginal output changes back into three pH variable/block contributions.',
        Caveat='Not unrestricted single-variable SHAP. Attribution depends on the feasible-path convention. Signed pH suballocations sum to the original joint pH allocation within numerical replay tolerance; absolute magnitudes need not sum.',
        Reuse='All8 non-pH variables use exact previously saved attributions. New normalization over44 variable/block cells uses these8 variables plus three separately computed pH variables.',
        Model_selection='No fitting, optimizer, backward pass or checkpoint/seed reselection.'))
    rows, audits = [], []
    for checkpoint in cfg['Checkpoints']:
        seed = checkpoint['Seed']
        saved = np.load(SOURCE / f'seed{seed}/grouped_shap.npz')
        phi = saved['phi']
        dest = A.OUT / f'seed{seed}'
        dest.mkdir(exist_ok=True)
        partial = dest / 'pH分解断点.npz'
        nested = np.zeros((96, 3, 4, 24, 4))
        done = 0
        if partial.exists():
            resume = np.load(partial)
            nested, done = resume['phi'], int(resume['done'])
        if done < 96:
            net = A.load_model(checkpoint)
            for i in range(done, 96):
                states, metadata = origin_paths(x[i], raw_x[i], train, raw_train, outer[i], i)
                predictions = A.predict(net, states)
                for first, block, channels in metadata:
                    differences = np.diff(predictions[first:first + 19], axis=0)
                    for channel in range(3):
                        nested[i, channel, block] += differences[np.asarray(channels) == channel].sum(0) / 16
                np.testing.assert_allclose(nested[i].sum(0), phi[i, 28:32], atol=2e-6, rtol=2e-5)
                temporary = dest / 'pH分解断点.tmp.npz'
                np.savez_compressed(temporary, phi=nested, done=i + 1)
                temporary.replace(partial)
                if (i + 1) % 16 == 0:
                    print(f'Seed {seed}: {i + 1}/96 origins; elapsed {time.perf_counter() - start:.1f}s', flush=True)
            del net
            A.torch.cuda.empty_cache()
        eleven = np.concatenate([phi[:, :28], nested.reshape(96, 12, 24, 4), phi[:, 32:36]], axis=1)
        residual = float(np.max(np.abs(nested.sum(1) - phi[:, 28:32])))
        np.testing.assert_allclose(eleven.sum(1), phi.sum(1), atol=2e-6, rtol=2e-5)
        np.testing.assert_array_equal(eleven[:, :28], phi[:, :28])
        np.testing.assert_array_equal(eleven[:, 40:], phi[:, 32:])
        np.savez_compressed(dest / '十一变量归因.npz', phi=eleven, base=saved['base'], end=saved['end'])
        physical = eleven * scales
        absolute = (np.abs(physical) * weights[:, None, None, None]).sum(0)
        signed = (physical * weights[:, None, None, None]).sum(0)
        percentages = 100 * absolute / absolute.sum(0, keepdims=True)
        np.testing.assert_allclose(percentages.sum(0), 100, atol=1e-10)
        for vi, variable in enumerate(VARIABLES):
            for bi, (history, _, _) in enumerate(A.BLOCKS):
                for ti, target in enumerate(A.TARGETS):
                    for h in range(24):
                        gi = vi * 4 + bi
                        rows.append(dict(Seed=seed, Variable=variable, History=history, Target=target, Horizon=h + 1,
                            Mean_abs_attribution=float(absolute[gi, h, ti]), Mean_signed_attribution=float(signed[gi, h, ti]),
                            Attribution_pct=float(percentages[gi, h, ti])))
        audits.append(dict(Seed=seed, Complete=True, Origins=96, PH_signed_reconstruction_max_abs_z=residual,
                           NonPH_attributions_unchanged=True, PH_order_violations=0))
        pd.DataFrame(rows).to_csv(A.OUT / '十一变量归因逐seed逐时距.csv', index=False, encoding='utf-8-sig')
        A.write('进度与核验.json', dict(Completed_seeds=audits, Elapsed_s=time.perf_counter() - start))
    frame = pd.DataFrame(rows)
    history = frame.groupby(['Seed', 'Target', 'Variable', 'History']).Attribution_pct.mean().reset_index()
    history.to_csv(A.OUT / '十一变量归因历史分组逐seed.csv', index=False, encoding='utf-8-sig')
    for p, h in A.HASHES.items():
        assert A.sha(p) == h, p
    A.write('来源哈希.json', A.HASHES)
    A.write('归因完成.json', dict(Complete=True, Seeds=A.SEEDS, No_training=True, No_backward=True,
        No_original_file_changes=True, All_PH_intermediate_states_ordered=True, Audits=audits,
        Elapsed_s=time.perf_counter() - start, Attribution_method='constrained nested pH path allocation, reused outer grouped attribution'))
    print('All five frozen checkpoints complete; no training.', flush=True)


if __name__ == '__main__':
    main()
