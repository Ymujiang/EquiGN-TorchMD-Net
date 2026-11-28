import copy
import json
import math
import os
import sys
import time
import numpy as np
import torch
import torch.nn as nn

QM9_PATH = "/home/ymujdb/repos/torchmd_data/qm9/raw/qm9_v3.pt"
EXP1_JSON = "/home/ymujdb/torchmd_gn_exp/results/exp1_multiseed_and_parity.json"
OUT_JSON = "/home/ymujdb/torchmd_gn_exp/results/exp4_qm9_u0.json"
SEED = 42
N_TRAIN = 10000
N_VAL = 1000
N_TEST = 2000
EPOCHS = 60
BATCH_SIZE = 32
LR = 1e-3
MIN_LR = 1e-6
WARMUP_STEPS = 500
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
        max_num_neighbors=64, aggr="add", derivative=False, output_model="Scalar",
        reduce_op="add", prior_model=None, atom_filter=-1, precision=32,
        box_vecs=None, charge=False, spin=False,
    )
    return create_model(args, std=torch.tensor(float(std_val), dtype=torch.float32)).to(device)


def prepare_qm9_split():
    raw = torch.load(QM9_PATH, weights_only=False)
    rng = np.random.RandomState(SEED)
    perm = rng.permutation(len(raw))
    tr_idx = perm[:N_TRAIN]
    va_idx = perm[N_TRAIN:N_TRAIN + N_VAL]
    te_idx = perm[N_TRAIN + N_VAL:N_TRAIN + N_VAL + N_TEST]

    elems = [1, 6, 7, 8, 9]
    elem_map = {z: i for i, z in enumerate(elems)}
    X_tr = np.zeros((N_TRAIN, len(elems)), dtype=np.float64)
    y_tr = np.zeros(N_TRAIN, dtype=np.float64)
    for k, idx in enumerate(tr_idx):
        item = raw[int(idx)]
        for z in item["z"].numpy():
            X_tr[k, elem_map[int(z)]] += 1.0
        y_tr[k] = float(item["y"][0, 7].item()) * 1000.0
    coef, _, _, _ = np.linalg.lstsq(X_tr, y_tr, rcond=None)
    atomref = torch.zeros(100, dtype=torch.float64)
    for z, i in elem_map.items():
        atomref[z] = coef[i]

    def pack(indices):
        items = []
        for idx in indices:
            item = raw[int(idx)]
            z = item["z"].to(torch.long)
            pos = item["pos"].to(torch.float32)
            u0_mev = float(item["y"][0, 7].item()) * 1000.0
            ref_mev = float(atomref[z].sum().item())
            items.append((z, pos, torch.tensor([u0_mev - ref_mev], dtype=torch.float32)))
        return items

    return pack(tr_idx), pack(va_idx), pack(te_idx)


def collate_batch(items, device):
    zs, poss, ys, bs = [], [], [], []
    for i, (z, pos, y) in enumerate(items):
        zs.append(z); poss.append(pos); ys.append(y)
        bs.append(torch.full((len(z),), i, dtype=torch.long))
    return (
        torch.cat(zs, dim=0).to(device),
        torch.cat(poss, dim=0).to(device),
        torch.cat(bs, dim=0).to(device),
        torch.stack(ys, dim=0).to(device),
    )


def eval_items(model, items, device, batch_size=64):
    model.eval()
    ae, se, cnt = 0.0, 0.0, 0
    with torch.no_grad():
        for st in range(0, len(items), batch_size):
            zb, pb, bb, yb = collate_batch(items[st:st + batch_size], device)
            pred, _ = model(zb, pb, batch=bb)
            diff = pred - yb
            ae += float(diff.abs().sum().item())
            se += float((diff * diff).sum().item())
            cnt += len(yb)
    return ae / cnt, math.sqrt(se / cnt)


def run_model(wt_path, h_dim, mname, train_items, val_items, test_items, device):
    t0 = time.time()
    torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED); np.random.seed(SEED)

    y_std = float(torch.stack([it[2] for it in train_items]).std().item())
    model = build_model_from_wt(wt_path, h_dim, device, y_std)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.0)
    steps_per_epoch = math.ceil(len(train_items) / BATCH_SIZE)
    total_steps = EPOCHS * steps_per_epoch

    def lr_lambda(step):
        if step < WARMUP_STEPS:
            return float(step + 1) / float(max(1, WARMUP_STEPS))
        progress = float(step - WARMUP_STEPS) / float(max(1, total_steps - WARMUP_STEPS))
        cosine = 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))
        return (MIN_LR / LR) + (1.0 - MIN_LR / LR) * cosine

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    mse = nn.MSELoss()
    rng = np.random.RandomState(SEED)

    best_val, best_state = float("inf"), None
    for epoch in range(1, EPOCHS + 1):
        model.train()
        order = rng.permutation(len(train_items))
        for st in range(0, len(order), BATCH_SIZE):
            batch_it = [train_items[int(i)] for i in order[st:st + BATCH_SIZE]]
            zb, pb, bb, yb = collate_batch(batch_it, device)
            optimizer.zero_grad(set_to_none=True)
            pred, _ = model(zb, pb, batch=bb)
            loss = mse(pred / y_std, yb / y_std)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            optimizer.step(); scheduler.step()
        if epoch % 5 == 0 or epoch == EPOCHS:
            v_mae, _ = eval_items(model, val_items, device)
            if v_mae < best_val:
                best_val = v_mae; best_state = copy.deepcopy(model.state_dict())
            if epoch % 20 == 0 or epoch == EPOCHS:
                print(f"[QM9 {mname}] ep={epoch:02d} val_MAE={v_mae:.2f} meV (best={best_val:.2f})", flush=True)

    model.load_state_dict(best_state)
    t_mae, t_rmse = eval_items(model, test_items, device)
    elapsed = time.time() - t0
    res = {
        "model": mname, "params": n_params,
        "val_u0_mae_mev": round(best_val, 3),
        "test_u0_mae_mev": round(t_mae, 3),
        "test_u0_rmse_mev": round(t_rmse, 3),
        "elapsed_sec": round(elapsed, 1),
    }
    print(f"[QM9 {mname} DONE] params={n_params:,}, test_MAE={t_mae:.3f} meV, RMSE={t_rmse:.3f} meV, t={elapsed:.1f}s", flush=True)
    return res


def main():
    device = torch.device("cuda")
    matched_h = 224
    if os.path.exists(EXP1_JSON):
        with open(EXP1_JSON) as f:
            matched_h = json.load(f).get("matched_width", 224)
    train_items, val_items, test_items = prepare_qm9_split()
    results = {"runs": []}
    if os.path.exists(OUT_JSON):
        with open(OUT_JSON) as f:
            results = json.load(f)
    done = {r["model"] for r in results["runs"]}
    wt_base = "/home/ymujdb/repos/torchmd_gn_wt_baseline"
    wt_best = "/home/ymujdb/repos/torchmd_gn_wt_best"
    models = [
        ("canonical_h128", wt_base, 128),
        (f"matched_h{matched_h}", wt_base, matched_h),
        ("equign_h128", wt_best, 128),
    ]
    for mname, wt, h in models:
        if mname in done:
            continue
        r = run_model(wt, h, mname, train_items, val_items, test_items, device)
        results["runs"].append(r)
        with open(OUT_JSON, "w") as f:
            json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()
