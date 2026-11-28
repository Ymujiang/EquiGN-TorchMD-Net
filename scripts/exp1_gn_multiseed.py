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

DATA_PATH = "/home/ymujdb/repos/torchmd_data/md17_aspirin_split.pt"
OUT_JSON = "/home/ymujdb/torchmd_gn_exp/results/exp1_multiseed_and_parity.json"
CKPT_DIR = "/home/ymujdb/torchmd_gn_exp/checkpoints"
os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
os.makedirs(CKPT_DIR, exist_ok=True)

BATCH_SIZE = 16
LR = 1e-3
MIN_LR = 1e-6
WARMUP_STEPS = 300
Y_WEIGHT = 0.2
NEG_DY_WEIGHT = 0.8
GRAD_CLIP = 40.0


def build_model_from_wt(wt_path, h_dim, device, std_val):
    if wt_path in sys.path:
        sys.path.remove(wt_path)
    sys.path.insert(0, wt_path)
    for k in list(sys.modules):
        if k.startswith("torchmdnet"):
            del sys.modules[k]
    from torchmdnet.models.model import create_model
    args = dict(
        model="graph-network", num_layers=6, embedding_dimension=h_dim, num_filters=h_dim,
        num_rbf=50, rbf_type="expnorm", trainable_rbf=True, activation="silu",
        neighbor_embedding=True, cutoff_lower=0.0, cutoff_upper=5.0, max_z=100,
        max_num_neighbors=32, aggr="add", derivative=True, output_model="Scalar",
        reduce_op="add", prior_model=None, atom_filter=-1, precision=32,
        box_vecs=None, charge=False, spin=False,
    )
    std_t = torch.tensor(float(std_val), dtype=torch.float32)
    return create_model(args, std=std_t).to(device)


def find_matched_width(wt_baseline, target_params, device, std_val):
    best_h, best_diff, best_p = 224, 10**9, 0
    for h in range(192, 260, 4):
        m = build_model_from_wt(wt_baseline, h, device, std_val)
        p = sum(x.numel() for x in m.parameters() if x.requires_grad)
        del m
        if p >= target_params and abs(p - target_params) < best_diff:
            best_h, best_diff, best_p = h, abs(p - target_params), p
    return best_h, best_p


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


def run_one(wt_path, h_dim, model_name, seed, epochs, split, device, save_ckpt=False):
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
    model = build_model_from_wt(wt_path, h_dim, device, tr_std)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.0)
    steps_per_epoch = math.ceil(train_pos.shape[0] / BATCH_SIZE)
    total_steps = epochs * steps_per_epoch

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
    for epoch in range(1, epochs + 1):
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

        if epoch % 5 == 0 or epoch == epochs:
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
        ckpt_path = os.path.join(CKPT_DIR, f"aspirin_{model_name}_ep{epochs}_s{seed}.pt")
        torch.save(best_state, ckpt_path)
    res = {
        "model": model_name,
        "hidden_channels": h_dim,
        "params": n_params,
        "seed": seed,
        "epochs": epochs,
        "val_energy_mae": round(best_val_e, 5),
        "val_force_mae": round(best_val_f, 5),
        "test_energy_mae": round(te, 5),
        "test_force_mae": round(tf, 5),
        "peak_vram_mb": round(peak_vram, 1),
        "elapsed_sec": round(elapsed, 1),
        "history": history,
    }
    print(f"[{model_name} | h={h_dim} | ep={epochs} | s={seed}] params={n_params:,} test_F={tf:.4f}, test_E={te:.4f}, val_F={best_val_f:.4f}, vram={peak_vram:.0f}MB, t={elapsed:.1f}s", flush=True)
    return res


def main():
    device = torch.device("cuda")
    split = torch.load(DATA_PATH, weights_only=False)
    tr_std = float(split["train_y"].std().item())

    wt_base = "/home/ymujdb/repos/torchmd_gn_wt_baseline"
    wt_best = "/home/ymujdb/repos/torchmd_gn_wt_best"

    m_best = build_model_from_wt(wt_best, 128, device, tr_std)
    best_params = sum(p.numel() for p in m_best.parameters() if p.requires_grad)
    del m_best
    matched_h, matched_params = find_matched_width(wt_base, best_params, device, tr_std)
    print(f"EquiGN h=128 params={best_params:,}; Matched Canonical width h={matched_h} params={matched_params:,}", flush=True)

    results = {"runs": [], "summary": {}, "matched_width": matched_h, "matched_params": matched_params, "equign_params": best_params}
    if os.path.exists(OUT_JSON):
        with open(OUT_JSON) as f:
            results = json.load(f)

    done_keys = {(r["model"], r["epochs"], r["seed"]) for r in results["runs"]}
    models = [
        ("canonical_h128", wt_base, 128),
        (f"matched_h{matched_h}", wt_base, matched_h),
        ("equign_h128", wt_best, 128),
    ]

    for seed in [42, 43, 44]:
        for mname, wt, h in models:
            if (mname, 100, seed) in done_keys:
                continue
            r = run_one(wt, h, mname, seed, 100, split, device, save_ckpt=(seed == 42))
            results["runs"].append(r)
            with open(OUT_JSON, "w") as f:
                json.dump(results, f, indent=2)

    by_m = {}
    for mname, _, _ in models:
        sub = [r for r in results["runs"] if r["model"] == mname and r["epochs"] == 100]
        f_vals = [r["test_force_mae"] for r in sub]
        e_vals = [r["test_energy_mae"] for r in sub]
        by_m[mname] = {
            "params": sub[0]["params"],
            "force_mean": float(np.mean(f_vals)),
            "force_sd": float(np.std(f_vals, ddof=1)),
            "energy_mean": float(np.mean(e_vals)),
            "energy_sd": float(np.std(e_vals, ddof=1)),
            "force_vals": f_vals,
            "energy_vals": e_vals,
        }
    mat_key = f"matched_h{matched_h}"
    t_can_f, p_can_f = stats.ttest_ind(by_m["equign_h128"]["force_vals"], by_m["canonical_h128"]["force_vals"], equal_var=False)
    t_mat_f, p_mat_f = stats.ttest_ind(by_m["equign_h128"]["force_vals"], by_m[mat_key]["force_vals"], equal_var=False)
    t_can_e, p_can_e = stats.ttest_ind(by_m["equign_h128"]["energy_vals"], by_m["canonical_h128"]["energy_vals"], equal_var=False)
    t_mat_e, p_mat_e = stats.ttest_ind(by_m["equign_h128"]["energy_vals"], by_m[mat_key]["energy_vals"], equal_var=False)
    results["summary"] = {
        "100ep_3seed": by_m,
        "welch_force_vs_canonical": {"t": float(t_can_f), "p": float(p_can_f)},
        "welch_force_vs_matched": {"t": float(t_mat_f), "p": float(p_mat_f)},
        "welch_energy_vs_canonical": {"t": float(t_can_e), "p": float(p_can_e)},
        "welch_energy_vs_matched": {"t": float(t_mat_e), "p": float(p_mat_e)},
    }
    with open(OUT_JSON, "w") as f:
        json.dump(results, f, indent=2)
    print("Exp1 Summary:", json.dumps(results["summary"], indent=2), flush=True)


if __name__ == "__main__":
    main()
