import argparse
import copy
import json
import math
import os
import subprocess
import sys
import time
import numpy as np
import torch
import torch.nn as nn

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)
from painn_model import build_framework_model

DATA_DIR = "/home/ymujdb/repos/torchmd_data"
OUT_JSON = "/home/ymujdb/torchmd_gn_exp/results/exp8_rmd17_convergence.json"
CKPT_DIR = "/home/ymujdb/torchmd_gn_exp/checkpoints"
os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
os.makedirs(CKPT_DIR, exist_ok=True)

EPOCHS = 500
BATCH_SIZE = 32
LR = 1e-3
MIN_LR = 1e-6
WARMUP_STEPS = 300
Y_WEIGHT = 0.2
NEG_DY_WEIGHT = 0.8
GRAD_CLIP = 40.0
SEED = 42

TASKS = [
    ("revised_aspirin", ["canonical_h128", "matched_h228", "equign_h128", "painn_6l", "torchmd_et_6l", "tensornet_2l"]),
    ("revised_salicylic_acid", ["canonical_h128", "matched_h228", "equign_h128"]),
    ("revised_uracil", ["canonical_h128", "matched_h228", "equign_h128"]),
]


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


def run_one(mol, arch_key, split, device):
    t0 = time.time()
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    np.random.seed(SEED)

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
    rng.manual_seed(SEED)

    best_score = float("inf")
    best_state = None
    best_ep = 0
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
                best_ep = epoch
                best_val_e, best_val_f = ve, vf
                best_state = copy.deepcopy(model.state_dict())
            history.append({"epoch": epoch, "val_E": round(ve, 5), "val_F": round(vf, 5)})

    peak_vram = torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0)
    model.load_state_dict(best_state)
    te, tf = evaluate_split(model, z_single, test_pos, test_y, test_f_t, device)
    elapsed = time.time() - t0
    if mol == "revised_aspirin":
        ckpt_path = os.path.join(CKPT_DIR, f"rmd17_aspirin_{arch_key}_ep{EPOCHS}_s{SEED}.pt")
        torch.save(best_state, ckpt_path)
    del model, optimizer, best_state
    torch.cuda.empty_cache()
    return {
        "molecule": mol,
        "model": arch_key,
        "params": n_params,
        "epochs": EPOCHS,
        "batch_size": BATCH_SIZE,
        "best_epoch": best_ep,
        "val_energy_mae": round(best_val_e, 5),
        "val_force_mae": round(best_val_f, 5),
        "test_energy_mae": round(te, 5),
        "test_force_mae": round(tf, 5),
        "peak_vram_mb": round(peak_vram, 1),
        "elapsed_sec": round(elapsed, 1),
        "history": history,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", nargs=2, metavar=("MOL", "ARCH"), default=None)
    args = parser.parse_args()

    if args.worker:
        mol, arch_key = args.worker
        device = torch.device("cuda")
        split = torch.load(os.path.join(DATA_DIR, f"{mol}_split.pt"), weights_only=False)
        res = run_one(mol, arch_key, split, device)
        results = {"runs": {}}
        if os.path.exists(OUT_JSON):
            with open(OUT_JSON) as f:
                results = json.load(f)
        results["runs"].setdefault(mol, {})[arch_key] = res
        with open(OUT_JSON, "w") as f:
            json.dump(results, f, indent=2)
        print(
            f"  -> {mol} | {arch_key}: test E={res['test_energy_mae']:.4f}, "
            f"F={res['test_force_mae']:.4f} (best@{res['best_epoch']}, {res['elapsed_sec']}s)",
            flush=True,
        )
        return

    results = {"runs": {}}
    if os.path.exists(OUT_JSON):
        with open(OUT_JSON) as f:
            results = json.load(f)

    for mol, arch_list in TASKS:
        if mol not in results["runs"]:
            results["runs"][mol] = {}
        for arch_key in arch_list:
            if arch_key in results["runs"][mol]:
                print(f"[SKIP] {mol} | {arch_key} already done.", flush=True)
                continue
            print(f"[RUN] {mol} | {arch_key} (500 ep, bs={BATCH_SIZE})...", flush=True)
            proc = subprocess.run(
                [sys.executable, os.path.abspath(__file__), "--worker", mol, arch_key],
                check=True,
            )
    print("Exp 8 rMD17 convergence COMPLETE ->", OUT_JSON, flush=True)


if __name__ == "__main__":
    main()
