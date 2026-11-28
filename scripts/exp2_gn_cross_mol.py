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

DATA_DIR = "/home/ymujdb/repos/torchmd_data"
EXP1_JSON = "/home/ymujdb/torchmd_gn_exp/results/exp1_multiseed_and_parity.json"
OUT_JSON = "/home/ymujdb/torchmd_gn_exp/results/exp2_cross_molecule_md17.json"
CKPT_DIR = "/home/ymujdb/torchmd_gn_exp/checkpoints"
MOLECULES = ["aspirin", "salicylic_acid", "naphthalene", "uracil", "ethanol", "malonaldehyde"]

EPOCHS = 100
BATCH_SIZE = 16
LR = 1e-3
MIN_LR = 1e-6
WARMUP_STEPS = 300
Y_WEIGHT = 0.2
NEG_DY_WEIGHT = 0.8
GRAD_CLIP = 40.0
SEED = 42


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
    return create_model(args, std=torch.tensor(float(std_val), dtype=torch.float32)).to(device)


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


def run_mol(mol, wt_path, h_dim, model_name, device):
    t0 = time.time()
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    np.random.seed(SEED)

    split = torch.load(os.path.join(DATA_DIR, f"md17_{mol}_split.pt"), weights_only=False)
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
    best_val_e, best_val_f = 0.0, 0.0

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

        if epoch % 5 == 0 or epoch == EPOCHS:
            ve, vf = evaluate_split(model, z_single, val_pos, val_y, val_f_t, device)
            sc = Y_WEIGHT * ve + NEG_DY_WEIGHT * vf
            if sc < best_score:
                best_score = sc
                best_val_e, best_val_f = ve, vf
                best_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    te, tf = evaluate_split(model, z_single, test_pos, test_y, test_f_t, device)
    elapsed = time.time() - t0
    ckpt_path = os.path.join(CKPT_DIR, f"{mol}_{model_name}_ep{EPOCHS}_s{SEED}.pt")
    torch.save(best_state, ckpt_path)
    res = {
        "molecule": mol, "n_atoms": int(n_atoms), "model": model_name,
        "params": n_params, "val_energy_mae": round(best_val_e, 5),
        "val_force_mae": round(best_val_f, 5), "test_energy_mae": round(te, 5),
        "test_force_mae": round(tf, 5), "elapsed_sec": round(elapsed, 1),
    }
    print(f"[{mol} | {model_name}] test_F={tf:.4f}, test_E={te:.4f}, t={elapsed:.1f}s", flush=True)
    return res


def main():
    device = torch.device("cuda")
    with open(EXP1_JSON) as f:
        e1 = json.load(f)
    matched_h = e1["matched_width"]
    mat_key = f"matched_h{matched_h}"

    results = {"runs": [], "summary": {}}
    if os.path.exists(OUT_JSON):
        with open(OUT_JSON) as f:
            results = json.load(f)

    existing_keys = {(r["molecule"], r["model"]) for r in results["runs"]}
    for r in e1.get("runs", []):
        if r["epochs"] == EPOCHS and r["seed"] == SEED and ("aspirin", r["model"]) not in existing_keys:
            results["runs"].append({
                "molecule": "aspirin", "n_atoms": 21, "model": r["model"],
                "params": r["params"], "val_energy_mae": r["val_energy_mae"],
                "val_force_mae": r["val_force_mae"], "test_energy_mae": r["test_energy_mae"],
                "test_force_mae": r["test_force_mae"], "elapsed_sec": r["elapsed_sec"],
            })

    done_keys = {(r["molecule"], r["model"]) for r in results["runs"]}
    wt_base = "/home/ymujdb/repos/torchmd_gn_wt_baseline"
    wt_best = "/home/ymujdb/repos/torchmd_gn_wt_best"
    models = [
        ("canonical_h128", wt_base, 128),
        (mat_key, wt_base, matched_h),
        ("equign_h128", wt_best, 128),
    ]
    for mol in MOLECULES:
        for mname, wt, h in models:
            if (mol, mname) in done_keys:
                continue
            r = run_mol(mol, wt, h, mname, device)
            results["runs"].append(r)
            with open(OUT_JSON, "w") as f:
                json.dump(results, f, indent=2)

    by_m = {}
    for mname, _, _ in models:
        sub = [next(r for r in results["runs"] if r["molecule"] == mol and r["model"] == mname) for mol in MOLECULES]
        f_vals = [r["test_force_mae"] for r in sub]
        e_vals = [r["test_energy_mae"] for r in sub]
        by_m[mname] = {
            "force_mean": float(np.mean(f_vals)), "force_sd": float(np.std(f_vals, ddof=1)),
            "energy_mean": float(np.mean(e_vals)), "energy_sd": float(np.std(e_vals, ddof=1)),
            "force_vals": f_vals, "energy_vals": e_vals,
        }
    f_geo = np.array(by_m["equign_h128"]["force_vals"])
    f_can = np.array(by_m["canonical_h128"]["force_vals"])
    f_mat = np.array(by_m[mat_key]["force_vals"])
    e_geo = np.array(by_m["equign_h128"]["energy_vals"])
    e_can = np.array(by_m["canonical_h128"]["energy_vals"])
    e_mat = np.array(by_m[mat_key]["energy_vals"])
    results["summary"] = {
        "by_model": by_m,
        "paired_force_vs_canonical": {"t": float(stats.ttest_rel(f_geo, f_can)[0]), "p": float(stats.ttest_rel(f_geo, f_can)[1]), "wilcoxon_p": float(stats.wilcoxon(f_geo, f_can).pvalue), "wins": int(np.sum(f_geo < f_can))},
        "paired_force_vs_matched": {"t": float(stats.ttest_rel(f_geo, f_mat)[0]), "p": float(stats.ttest_rel(f_geo, f_mat)[1]), "wilcoxon_p": float(stats.wilcoxon(f_geo, f_mat).pvalue), "wins": int(np.sum(f_geo < f_mat))},
        "paired_energy_vs_canonical": {"t": float(stats.ttest_rel(e_geo, e_can)[0]), "p": float(stats.ttest_rel(e_geo, e_can)[1]), "wilcoxon_p": float(stats.wilcoxon(e_geo, e_can).pvalue), "wins": int(np.sum(e_geo < e_can))},
        "paired_energy_vs_matched": {"t": float(stats.ttest_rel(e_geo, e_mat)[0]), "p": float(stats.ttest_rel(e_geo, e_mat)[1]), "wilcoxon_p": float(stats.wilcoxon(e_geo, e_mat).pvalue), "wins": int(np.sum(e_geo < e_mat))},
    }
    with open(OUT_JSON, "w") as f:
        json.dump(results, f, indent=2)
    print("Exp2 Summary:", json.dumps(results["summary"], indent=2), flush=True)


if __name__ == "__main__":
    main()
