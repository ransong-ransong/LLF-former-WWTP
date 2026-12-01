
"""Train and evaluate fixed LLF-former and benchmark configurations for either plant."""
import argparse
import itertools
import json
import os
from pathlib import Path
import sys

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("USE_TF", "0")

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
import torch
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "WWTP_V2_72_8_20_Causal"))
MODELS = ("LLF-former", "PatchTST", "iTransformer", "ModernTCN", "TimeMixer", "CMamba", "LSTM", "GRU")
ABLATIONS = ("wo_Lag", "wo_FreDF", "wo_Linear", "Shared_Lag_Routing")
SPLITS = ("train", "validation", "test")
HORIZON = 24

def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))

TRAINING = read(ROOT / "configs/training.json")
SPECS = read(ROOT / "configs/models.json")
TARGET_NAMES = ("COD", "TN", "TP", "NH3-N")

def prepare_main(model, length, part):
    folder = ROOT / "data/main"
    meta = read(folder / "split.json")
    targets, inputs = meta["targets"], meta["inputs"]
    loaded = [joblib.load(folder / "scalers" / f"{t}_train_scalers.joblib") for t in targets]
    xs = loaded[0]["input_scaler"]
    ys = [obj["target_scaler"] for obj in loaded]
    before = pd.read_parquet(folder / "hourly_before.parquet")
    after = pd.read_parquet(folder / "hourly_after_v2.parquet")
    assert before.index.equals(after.index) and len(before) == meta["total_hours"]
    name = model if part == "train" and model in SPECS else "PatchTST" if part == "train" else "common"
    origins = np.load(folder / "origins" / name / f"{part}_origins.npy", allow_pickle=False)
    interval = meta["splits"][part]
    return make_block(after[inputs].to_numpy(np.float32), before[targets].to_numpy(np.float32),
                      origins, length, interval["start_pos"], interval["end_pos_exclusive"], xs, ys), xs, ys

def prepare_east(length, part):
    folder = ROOT / "data/east_china"
    meta = read(folder / "split.json")
    data = pd.read_csv(folder / "data.csv")
    date = pd.to_datetime(data["日期"])
    hours = date.dt.minute.eq(0) & date.dt.second.eq(0)
    selected = data.loc[hours, list(meta["Mapping"].values())].rename(
        columns={source: dest for dest, source in meta["Mapping"].items()})
    selected["In_Flow"] *= 3600.
    values = selected[meta["Inputs"]].to_numpy(np.float64)
    assert len(values) == 4167 and date.loc[hours].diff().dropna().eq(pd.Timedelta(hours=1)).all()
    truth = selected[["Out_COD", "Out_TN", "Out_TP", "Out_NH3-N"]].to_numpy(np.float64)
    train_end = meta["Split_positions"]["train"][1]
    xs = StandardScaler().fit(values[:train_end])
    ys = [StandardScaler().fit(truth[:train_end, j, None]) for j in range(4)]
    first, end = meta["Split_positions"][part]
    origins = np.arange(max(71, first - 1), end - HORIZON)
    assert len(origins) == meta["Windows"][part]
    return make_block(values, truth, origins, length, first, end, xs, ys), xs, ys

def make_block(values, truth, origins, length, first, end, xs, ys):
    xrows = origins[:, None] - length + 1 + np.arange(length)
    yrows = origins[:, None] + 1 + np.arange(HORIZON)
    assert (xrows >= 0).all() and (yrows >= first).all() and (yrows < end).all()
    x, y = values[xrows], truth[yrows]
    mask = np.isfinite(y)
    assert np.isfinite(x).all() and mask.any((1, 2)).all()
    # Match the stored preprocessing dtype before scaling.
    scaled_x = xs.transform(x.reshape(-1, x.shape[-1])).reshape(x.shape).astype(np.float32)
    scaled_y = np.zeros(y.shape, np.float32)
    for j, scaler in enumerate(ys):
        ok = mask[:, :, j]
        scaled_y[:, :, j][ok] = (y[:, :, j][ok] - scaler.mean_[0]) / scaler.scale_[0]
    return dict(x=x, y=y, x_scaled=scaled_x, y_scaled=scaled_y, mask=mask, origins=origins)

def build(model, cfg, length, xs, ys, lags):
    import combined_linear_shortcut as linear
    import universal_backbone_adapters as native
    from universal_lag_fredf import LagFeatureInteraction
    if model == "wo_Linear":
        return native.UniversalForecast("PatchTST", cfg, length, xs, ys, lag=True)
    if model not in {"LLF-former", "wo_Lag", "wo_FreDF", "Shared_Lag_Routing"}:
        return native.UniversalForecast(model, cfg, length, xs, ys)
    net = linear.LinearShortcutForecast("Combined_Linear", cfg, xs, ys)
    core = net.combined.base.core
    if model == "wo_Lag":
        core.head = core.head[1]
    elif model == "Shared_Lag_Routing":
        from shared_lag import SharedLagInteraction
        core.head[0].interaction = SharedLagInteraction(core.head[0].interaction)
    elif lags != [0, 3, 6, 12]:
        state = torch.get_rng_state()
        core.head[0].interaction = LagFeatureInteraction(cfg["d_model"], len(xs.mean_), native.M.INDEX, lags)
        torch.set_rng_state(state)
    return net

@torch.no_grad()
def predict(net, block, device, batch):
    net.eval()
    x = torch.from_numpy(block["x_scaled"])
    return np.concatenate([net(chunk.to(device)).cpu().numpy() for chunk in x.split(batch)])

def evaluate(test, prediction, ys):
    rows = []
    for j, target in enumerate(TARGET_NAMES):
        for h in range(HORIZON):
            good = test["mask"][:, h, j]
            truth = test["y"][good, h, j].astype(np.float64)
            error = prediction[good, h, j] - truth
            variance = np.square(truth - truth.mean()).sum()
            rmse = float(np.sqrt(np.square(error).mean()))
            rows.append(dict(Target=target, Horizon=h + 1, N=int(good.sum()),
                             R2=1 - np.square(error).sum() / variance if variance else np.nan,
                             MAE=np.abs(error).mean(), RMSE=rmse, nRMSE=rmse / ys[j].scale_[0]))
    return rows

def run(args, model, seed):
    from run_multi_target_baselines import seed_all
    from universal_lag_fredf import masked_fredf
    plant_data = (lambda name, length, part: prepare_east(length, part)) if args.plant == "east_china" else prepare_main
    model_spec = SPECS.get(model, SPECS["PatchTST"])
    cfg, length = model_spec["Config"], model_spec["Lookback"]
    if model == "Persistence":
        test, _, ys = plant_data(model, length, "test")
        pred = np.repeat(test["x"][:, -1:, [3, 5, 6, 4]], HORIZON, axis=1)
        if args.check:
            assert pred.shape == test["y"].shape
            print(model, "check passed", flush=True)
            return
        output = args.output / args.plant / "Persistence"
        output.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(evaluate(test, pred, ys)).to_csv(output / "horizon_metrics.csv", index=False)
        return

    seed_all(seed)
    train, xs, ys = plant_data(model, length, "train")
    val, _, _ = plant_data(model, length, "validation")
    device = torch.device(args.device)
    net = build(model, cfg, length, xs, ys, args.lags).to(device)
    frequency = args.frequency if model in {"LLF-former","wo_Lag","wo_Linear","Shared_Lag_Routing"} else 0.
    weight_decay = cfg.get("weight_decay", 0.)
    if hasattr(net, "temporal"):
        parameters = [
            {"params": net.combined.parameters(), "weight_decay": weight_decay},
            {"params": net.temporal.parameters(), "weight_decay": args.linear_weight_decay},
        ]
    else:
        parameters = net.parameters()
    optimizer = torch.optim.Adam(parameters, lr=cfg["lr"], weight_decay=weight_decay)
    keys = ("x_scaled", "y_scaled", "mask")
    tensors = [torch.from_numpy(train[k]).to(device) for k in keys]
    if args.check:
        head = net(tensors[0][:8])
        assert head.shape == (8, HORIZON, 4)
        loss = masked_fredf(head, tensors[1][:8], tensors[2][:8], frequency)[0]
        loss.backward()
        assert torch.isfinite(loss) and all(p.grad is None or torch.isfinite(p.grad).all() for p in net.parameters())
        print(model, "check passed", len(train["origins"]), len(val["origins"]), flush=True)
        return

    output = args.output / args.plant / f"{model}__s{seed}"
    if (output / "horizon_metrics.csv").exists():
        raise FileExistsError(output)
    output.mkdir(parents=True, exist_ok=True)
    loader = DataLoader(TensorDataset(torch.arange(len(train["origins"]))), batch_size=cfg["batch_size"],
                        shuffle=True, generator=torch.Generator().manual_seed(seed))
    best, stop_reference, stale = float("inf"), float("inf"), 0
    history = []
    checkpoint = output / "best_val_mse.pt"
    eval_batch = 128 if args.plant == "main" and model in {"LSTM", "GRU"} else 64
    for epoch in range(1, args.epochs + 1):
        net.train()
        for (idx,) in loader:
            x, y, mask = (t[idx.to(device)] for t in tensors)
            optimizer.zero_grad(set_to_none=True)
            p = net(x)
            loss = masked_fredf(p, y, mask, frequency)[0]
            loss.backward()
            optimizer.step()
        vp = predict(net, val, device, eval_batch)
        if eval_batch != 128:
            vp = vp.astype(np.float64)
        err = np.where(val["mask"], vp - val["y_scaled"], 0.).astype(np.float64)
        score = float((np.square(err).sum((0, 1)) / val["mask"].sum((0, 1))).sum())
        if not np.isfinite(score):
            raise RuntimeError(f"Non-finite validation loss for {model}, seed {seed}, epoch {epoch}")
        if score < best:
            best = score
            torch.save({"state_dict": net.state_dict(), "model": model, "seed": seed, "epoch": epoch}, checkpoint)
        if score < stop_reference - TRAINING["min_delta"]:
            stop_reference, stale = score, 0
        else:
            stale += 1
        history.append(dict(epoch=epoch, validation_masked_mse=score))
        if stale == TRAINING["patience"]:
            break
    # The test cohort is read only after validation-based checkpoint selection.
    net.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True)["state_dict"])
    test, _, _ = plant_data(model, length, "test")
    pred = predict(net, test, device, eval_batch).astype(np.float64)
    pred *= np.array([s.scale_[0] for s in ys])
    pred += np.array([s.mean_[0] for s in ys])
    np.savez_compressed(output / "predictions.npz", prediction=pred, observations=test["y"],
                        mask=test["mask"], forecast_origins=test["origins"])
    pd.DataFrame(history).to_csv(output / "training_log.csv", index=False)
    pd.DataFrame(evaluate(test, pred, ys)).to_csv(output / "horizon_metrics.csv", index=False)
    print(model, seed, "completed", flush=True)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plant", choices=["main", "east_china"], default="main")
    parser.add_argument("--model", choices=[*MODELS, *ABLATIONS, "Persistence", "all"], default="LLF-former")
    parser.add_argument("--seed", type=int, choices=TRAINING["seeds"])
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--epochs", type=int, default=TRAINING["max_epochs"])
    parser.add_argument("--output", type=Path, default=ROOT / "outputs")
    parser.add_argument("--check", action="store_true", help="Check data and the model with one forward/backward batch.")
    parser.add_argument("--frequency", type=float, default=TRAINING["frequency_lambda"])
    parser.add_argument("--linear-weight-decay", type=float, default=TRAINING["linear_weight_decay"])
    parser.add_argument("--lags", type=int, nargs="+", default=TRAINING["nominal_lags_hours"])
    args = parser.parse_args()
    if args.epochs < 1 or (args.plant == "east_china" and args.model in ABLATIONS):
        parser.error("Use positive epochs and select the primary plant for ablations.")
    torch.set_num_threads(4)
    if args.plant == "east_china":
        from crossplant_adapter import install_adaptations
        install_adaptations()
    models = (*MODELS, "Persistence") if args.model == "all" else (args.model,)
    seeds = [args.seed] if args.seed is not None else TRAINING["seeds"][:1] if args.check else TRAINING["seeds"]
    for model, seed in itertools.product(models, seeds):
        if model == "Persistence" and seed != seeds[0]:
            continue
        run(args, model, seed)

if __name__ == "__main__":
    main()

