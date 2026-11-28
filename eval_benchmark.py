import copy
import math
import os
import sys
import time
import numpy as np
import torch
import torch.nn as nn

SEED = 42
torch.manual_seed(SEED)
torch.cuda.manual_seed_all(SEED)
np.random.seed(SEED)

REPO_DIR = os.path.dirname(os.path.abspath(__file__))
if REPO_DIR not in sys.path:
    sys.path.insert(0, REPO_DIR)

from torchmdnet.models.model import create_model

DATA_PATH = "/home/ymujdb/repos/torchmd_data/md17_aspirin_split.pt"
EPOCHS = 100
BATCH_SIZE = 16
LR = 1e-3
MIN_LR = 1e-6
WARMUP_STEPS = 300
Y_WEIGHT = 0.2
NEG_DY_WEIGHT = 0.8
GRAD_CLIP = 40.0
MAX_PARAMS = 1_800_000
MAX_VRAM_MB = 4000.0

MODEL_ARGS = {
    "model": "graph-network",
    "num_layers": 6,
    "embedding_dimension": 128,
    "num_filters": 128,
    "num_rbf": 50,
    "rbf_type": "expnorm",
    "trainable_rbf": True,
    "activation": "silu",
    "neighbor_embedding": True,
    "cutoff_lower": 0.0,
    "cutoff_upper": 5.0,
    "max_z": 100,
    "max_num_neighbors": 32,
    "aggr": "add",
    "derivative": True,
    "output_model": "Scalar",
    "reduce_op": "add",
    "prior_model": None,
    "atom_filter": -1,
    "precision": 32,
    "box_vecs": None,
    "charge": False,
    "spin": False,
}


def verify_symmetries_and_c2(model, z_single, pos_single, device):
    model.eval()
    n_atoms = z_single.shape[0]
    batch0 = torch.zeros(n_atoms, dtype=torch.long, device=device)

    def run_single(z_in, pos_in):
        pos_req = pos_in.clone().detach().requires_grad_(True)
        y, f = model(z_in, pos_req, batch=batch0)
        return y.squeeze(), f

    e0, f0 = run_single(z_single, pos_single)

    # 1. Atom-index permutation equivariance
    perm = torch.randperm(n_atoms, device=device)
    e_p, f_p = run_single(z_single[perm], pos_single[perm])
    err_perm_e = float(torch.abs(e_p - e0).max().detach().item())
    err_perm_f = float(torch.abs(f_p - f0[perm]).max().detach().item())

    # 2. 3D translation invariance
    shift = torch.tensor([[3.7, -2.1, 5.4]], device=device, dtype=pos_single.dtype)
    e_t, f_t = run_single(z_single, pos_single + shift)
    err_trans_e = float(torch.abs(e_t - e0).max().detach().item())
    err_trans_f = float(torch.abs(f_t - f0).max().detach().item())

    # 3. O(3) rotation + improper reflection (det = -1)
    q_rand, _ = torch.linalg.qr(torch.randn(3, 3, device=device, dtype=pos_single.dtype))
    if torch.det(q_rand) > 0:
        q_rand[:, 0] = -q_rand[:, 0]
    e_r, f_r = run_single(z_single, pos_single @ q_rand.T)
    err_o3_e = float(torch.abs(e_r - e0).max().detach().item())
    err_o3_f = float(torch.abs(f_r - (f0 @ q_rand.T)).max().detach().item())

    # 4. C2 smoothness (finite second derivative dF/dR w.r.t. pos)
    model.train()
    pos_c2 = pos_single.clone().detach().requires_grad_(True)
    _, f_c2 = model(z_single, pos_c2, batch=batch0)
    g2 = torch.autograd.grad(f_c2[0, 0], pos_c2)[0]
    assert torch.isfinite(f_c2).all() and torch.isfinite(g2).all(), "Non-finite 2nd derivative!"

    # 5. Macromolecular scaling memory guard (1,500 atoms, density ~protein)
    model.eval()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(device)
    rng_cpu = torch.Generator().manual_seed(123)
    z_mac = torch.randint(1, 9, (1500,), generator=rng_cpu).to(device)
    pos_mac = (torch.randn(1500, 3, generator=rng_cpu) * 14.0).to(device).requires_grad_(True)
    b_mac = torch.zeros(1500, dtype=torch.long, device=device)
    _, f_mac = model(z_mac, pos_mac, batch=b_mac)
    assert torch.isfinite(f_mac).all(), "Non-finite force on 1,500-atom cluster!"
    if torch.cuda.is_available():
        mac_vram_mb = torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0)
        assert mac_vram_mb < MAX_VRAM_MB, f"1500-atom cluster VRAM exceeded {MAX_VRAM_MB} MB: {mac_vram_mb:.1f} MB"
        torch.cuda.reset_peak_memory_stats(device)
    del z_mac, pos_mac, b_mac, f_mac

    print(
        f"Symmetry check: perm=({err_perm_e:.2e},{err_perm_f:.2e}), "
        f"trans=({err_trans_e:.2e},{err_trans_f:.2e}), "
        f"O3=({err_o3_e:.2e},{err_o3_f:.2e}), C2=OK",
        flush=True,
    )
    assert max(err_perm_e, err_perm_f) < 1e-4, f"Permutation violation: {err_perm_e}, {err_perm_f}"
    assert max(err_trans_e, err_trans_f) < 1e-4, f"Translation violation: {err_trans_e}, {err_trans_f}"
    assert max(err_o3_e, err_o3_f) < 1e-4, f"O(3) violation: {err_o3_e}, {err_o3_f}"


def evaluate_split(model, z_single, pos_all, y_all, f_all, device, batch_size=32):
    model.eval()
    n = pos_all.shape[0]
    n_atoms = z_single.shape[0]
    e_ae_sum = 0.0
    f_ae_sum = 0.0
    f_cnt = 0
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


def main():
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    split = torch.load(DATA_PATH, weights_only=False)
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

    tr_std = torch.tensor(float(train_y.std().item()), dtype=torch.float32)
    model = create_model(MODEL_ARGS, std=tr_std).to(device)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"TorchMD_GN params: {n_params}", flush=True)
    assert n_params <= MAX_PARAMS, f"Parameter budget exceeded ({n_params} > {MAX_PARAMS})"

    verify_symmetries_and_c2(model, z_single, val_pos[0], device)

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

    best_score = float("inf")
    best_state = None
    best_val_e, best_val_f = 0.0, 0.0
    rng = torch.Generator(device=device)
    rng.manual_seed(SEED)

    if torch.cuda.is_available():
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

        if epoch % 5 == 0 or epoch == EPOCHS:
            val_e, val_f = evaluate_split(model, z_single, val_pos, val_y, val_f_t, device)
            score = Y_WEIGHT * val_e + NEG_DY_WEIGHT * val_f
            if score < best_score:
                best_score = score
                best_val_e, best_val_f = val_e, val_f
                best_state = copy.deepcopy(model.state_dict())
            if epoch % 20 == 0 or epoch == EPOCHS:
                print(f"Epoch {epoch:03d}: val_E={val_e:.4f}, val_F={val_f:.4f}, best_F={best_val_f:.4f}", flush=True)

    if torch.cuda.is_available():
        peak_vram_mb = torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0)
        print(f"Peak_VRAM_MB: {peak_vram_mb:.1f}", flush=True)
        assert peak_vram_mb < MAX_VRAM_MB, f"Peak VRAM exceeded {MAX_VRAM_MB} MB: {peak_vram_mb:.1f} MB"

    model.load_state_dict(best_state)
    test_e, test_f = evaluate_split(model, z_single, test_pos, test_y, test_f_t, device)
    print(f"Elapsed_Sec: {time.time() - t0:.1f}", flush=True)
    print(f"Val_Energy_MAE: {best_val_e:.4f}", flush=True)
    print(f"Val_Force_MAE: {best_val_f:.4f}", flush=True)
    print(f"Test_Energy_MAE: {test_e:.4f}", flush=True)
    print(f"Final_Test_MAE: {test_f:.4f}", flush=True)


if __name__ == "__main__":
    main()
