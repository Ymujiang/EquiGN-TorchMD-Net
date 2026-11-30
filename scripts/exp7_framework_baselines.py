import copy
import json
import math
import os
import sys
import time
import numpy as np
import torch
import torch.nn as nn
from scipy import stats

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)
from painn_model import build_framework_model

DATA_PATH = "/home/ymujdb/repos/torchmd_data/md17_aspirin_split.pt"
EXP1_JSON = "/home/ymujdb/torchmd_gn_exp/results/exp1_multiseed_and_parity.json"
OUT_JSON = "/home/ymujdb/torchmd_gn_exp/results/exp7_framework_baselines.json"
CKPT_DIR = "/home/ymujdb/torchmd_gn_exp/checkpoints"
os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
os.makedirs(CKPT_DIR, exist_ok=True)

BATCH_SIZE = 16
EPOCHS = 100
SEEDS = [42, 43, 44]
LR = 1e-3
MIN_LR = 1e-6
WARMUP_STEPS = 300
Y_WEIGHT = 0.2
NEG_DY_WEIGHT = 0.8
GRAD_CLIP = 40.0
ARCHS = ["painn_6l", "equign_4l", "torchmd_et_6l", "tensornet_2l"]


def evaluate_split(model, z_single, pos_all, y_all, f_all, device, batch_size=32):
    model.eval()
    n = pos_all.shape[0]
    n_atoms = z_single.shape[0]
    e_ae_sum, f_ae_sum, f_cnt = 0.0, 0.0, 0
    for st in range(0, n, batch_size):
        ed = min(st + batch_size, n)
        bs = ed - st
        z_b = z_single.repeat(bs)
        batch_b = torch.arange(bs, device=device).repeat_interleave(n_atoms)
        pos_b = pos_all[st:ed].reshape(-1, 3).clone().detach().requires_grad_(True)
        y_pred, f_pred = model(z_b, pos_b, batch=batch_b)
        with torch.no_grad():
            e_ae_sum += float(torch.abs(y_pred - y_all[st:ed]).sum().item())
            f_tgt = f_all[st:ed].reshape(-1, 3)
            f_ae_sum += float(torch.abs(f_pred - f_tgt).sum().item())
            f_cnt += int(f_tgt.numel())
    return e_ae_sum / n, f_ae_sum / f_cnt


def run_one(arch_key, seed, split, device, save_ckpt=False):
    t0 = time.time()
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)

    z_single = split["z"].to(device)
    n_atoms = z_single.shape[0]
    train_pos = split["train_pos"].to(device)
    train_y = split["train_y"].to(device)
    train_f_t = split["train_neg_dy"].to(device)
    val_pos = split["val_pos"].to(device)
    val_y = split["val_y"].to(device)
    val_f_t = split["val_neg_dy"].to(device)
    test_pos = split["test_pos"].to(device)
    test_y = split["test_y"].to(device)
    test_f_t = split["test_neg_dy"].to(device)

    tr_std = float(train_y.std().item())
    model = build_framework_model(arch_key, device, std_val=tr_std, max_num_neighbors=32)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.0)
    steps_per_epoch = math.ceil(train_pos.shape[0] / BATCH_SIZE)
    total_steps = EPOCHS * steps_per_epoch

    def lr_lambda(step):
        if step < WARMUP_STEPS:
            return float(step + 1) / float(max(1, WARMUP_STEPS))
        progress = float(step - WARMUP_STEPS) / float(max(1, total_steps - WARMUP_STEPS))
        cosine = 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))
        return (MIN_LR / LR) + (1.0 - MIN_LR / LR) * cosine

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    mse = nn.MSELoss()
    rng = torch.Generator(device=device)
    rng.manual_seed(seed)

    best_score = float("inf")
    best_state = None
    best_val_e, best_val_f = 0.0, 0.0
    history = []

    torch.cuda.reset_peak_memory_stats(device)
    for epoch in range(1, EPOCHS + 1):
        model.train()
        perm = torch.randperm(train_pos.shape[0], generator=rng, device=device)
        for st in range(0, train_pos.shape[0], BATCH_SIZE):
            idx = perm[st:st + BATCH_SIZE]
            bs = idx.shape[0]
            z_b = z_single.repeat(bs)
            batch_b = torch.arange(bs, device=device).repeat_interleave(n_atoms)
            pos_b = train_pos[idx].reshape(-1, 3)
            y_b = train_y[idx]
            f_b = train_f_t[idx].reshape(-1, 3)
            optimizer.zero_grad(set_to_none=True)
            y_pred, f_pred = model(z_b, pos_b, batch=batch_b)
            loss = Y_WEIGHT * mse(y_pred, y_b) + NEG_DY_WEIGHT * mse(f_pred, f_b)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            optimizer.step()
            scheduler.step()

        if epoch % 10 == 0 or epoch == EPOCHS:
            ve, vf = evaluate_split(model, z_single, val_pos, val_y, val_f_t, device)
            sc = Y_WEIGHT * ve + NEG_DY_WEIGHT * vf
            if sc < best_score:
                best_score = sc
                best_val_e, best_val_f = ve, vf
                best_state = copy.deepcopy(model.state_dict())
            history.append({"epoch": epoch, "val_E": round(ve, 5), "val_F": round(vf, 5)})

    peak_vram = torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0)
    model.load_state_dict(best_state)
    te, tf = evaluate_split(model, z_single, test_pos, test_y, test_f_t, device)
    elapsed = time.time() - t0
    if save_ckpt:
        ckpt_path = os.path.join(CKPT_DIR, f"aspirin_{arch_key}_ep{EPOCHS}_s{seed}.pt")
        torch.save(best_state, ckpt_path)
    del model, optimizer, best_state
    torch.cuda.empty_cache()
    return {
        "model": arch_key,
        "params": n_params,
        "seed": seed,
        "epochs": EPOCHS,
        "val_energy_mae": round(best_val_e, 5),
        "val_force_mae": round(best_val_f, 5),
        "test_energy_mae": round(te, 5),
        "test_force_mae": round(tf, 5),
        "peak_vram_mb": round(peak_vram, 1),
        "elapsed_sec": round(elapsed, 1),
        "history": history,
    }


def save_progress(runs):
    summary = {}
    equign_f = [0.5681, 0.5460, 0.5596]
    equign_e = [0.2070, 0.2108, 0.2067]
    if os.path.exists(EXP1_JSON):
        with open(EXP1_JSON) as f:
            d1 = json.load(f)
        eq_runs = [r for r in d1["runs"] if r["model"] == "equign_h128"]
        if len(eq_runs) == 3:
            equign_f = [r["test_force_mae"] for r in eq_runs]
            equign_e = [r["test_energy_mae"] for r in eq_runs]

    for arch_key in ARCHS:
        rs = [r for r in runs if r["model"] == arch_key]
        if not rs:
            continue
        ef = [r["test_force_mae"] for r in rs]
        ee = [r["test_energy_mae"] for r in rs]
        entry = {
            "params": rs[0]["params"],
            "n_seeds": len(rs),
            "test_force_mean": round(float(np.mean(ef)), 5),
            "test_force_sd": round(float(np.std(ef, ddof=1)), 5) if len(ef) > 1 else 0.0,
            "test_energy_mean": round(float(np.mean(ee)), 5),
            "test_energy_sd": round(float(np.std(ee, ddof=1)), 5) if len(ee) > 1 else 0.0,
            "mean_elapsed_sec": round(float(np.mean([r["elapsed_sec"] for r in rs])), 1),
            "mean_peak_vram_mb": round(float(np.mean([r["peak_vram_mb"] for r in rs])), 1),
        }
        if len(ef) == 3 and len(equign_f) == 3:
            tf_stat, pf_val = stats.ttest_ind(equign_f, ef, equal_var=False)
            te_stat, pe_val = stats.ttest_ind(equign_e, ee, equal_var=False)
            entry["welch_vs_equign_h128"] = {
                "force_t": round(float(tf_stat), 4),
                "force_p": float(pf_val),
                "energy_t": round(float(te_stat), 4),
                "energy_p": float(pe_val),
            }
        summary[arch_key] = entry

    with open(OUT_JSON, "w") as f:
        json.dump({"runs": runs, "summary": summary}, f, indent=2)


def main():
    device = torch.device("cuda")
    split = torch.load(DATA_PATH, weights_only=False)
    runs = []
    done_keys = set()
    if os.path.exists(OUT_JSON):
        with open(OUT_JSON) as f:
            prev = json.load(f)
            runs = prev.get("runs", [])
            done_keys = {(r["model"], r["seed"]) for r in runs}

    for arch_key in ARCHS:
        for seed in SEEDS:
            if (arch_key, seed) in done_keys:
                print(f"[SKIP] {arch_key} seed={seed} already done.", flush=True)
                continue
            print(f"[RUN] {arch_key} seed={seed}...", flush=True)
            res = run_one(arch_key, seed, split, device, save_ckpt=(seed == 42))
            runs.append(res)
            save_progress(runs)
            print(
                f"  -> {arch_key} s={seed}: test E={res['test_energy_mae']:.4f}, "
                f"F={res['test_force_mae']:.4f}, VRAM={res['peak_vram_mb']}MB, t={res['elapsed_sec']}s",
                flush=True,
            )
    print("Exp 7 framework baselines COMPLETE ->", OUT_JSON, flush=True)


if __name__ == "__main__":
    main()
