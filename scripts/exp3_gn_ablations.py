import copy
import json
import math
import os
import sys
import types
import time
import numpy as np
import torch
import torch.nn as nn

DATA_PATH = "/home/ymujdb/repos/torchmd_data/md17_aspirin_split.pt"
EXP1_JSON = "/home/ymujdb/torchmd_gn_exp/results/exp1_multiseed_and_parity.json"
OUT_JSON = "/home/ymujdb/torchmd_gn_exp/results/exp3_ablations.json"
BEST_WT = "/home/ymujdb/repos/torchmd_gn_wt_best"

EPOCHS = 100
BATCH_SIZE = 16
LR = 1e-3
MIN_LR = 1e-6
WARMUP_STEPS = 300
Y_WEIGHT = 0.2
NEG_DY_WEIGHT = 0.8
GRAD_CLIP = 40.0
SEED = 42


def disable_mod(mod):
    for p in mod.parameters():
        nn.init.zeros_(p)
        p.requires_grad = False


def build_variant(variant_name, device, std_val):
    if BEST_WT in sys.path:
        sys.path.remove(BEST_WT)
    sys.path.insert(0, BEST_WT)
    for k in list(sys.modules):
        if k.startswith("torchmdnet"):
            del sys.modules[k]
    from torchmdnet.models.model import create_model
    from torchmdnet.models.utils import scatter

    args = dict(
        model="graph-network", num_layers=6, embedding_dimension=128, num_filters=128,
        num_rbf=50, rbf_type="expnorm", trainable_rbf=True, activation="silu",
        neighbor_embedding=True, cutoff_lower=0.0, cutoff_upper=5.0, max_z=100,
        max_num_neighbors=32, aggr="add", derivative=True, output_model="Scalar",
        reduce_op="add", prior_model=None, atom_filter=-1, precision=32,
        box_vecs=None, charge=False, spin=False,
    )
    model = create_model(args, std=torch.tensor(float(std_val), dtype=torch.float32)).to(device)
    rep = model.representation_model

    if variant_name == "no_bessel_rbf":
        disable_mod(rep.bessel_expansion)
        def forward_no_bessel(self, z, pos, batch, box=None, s=None, q=None):
            x = self.embedding(z)
            edge_index, edge_weight, edge_vec = self.distance(pos, batch, box)
            edge_attr_0 = self.distance_expansion(edge_weight)
            zeros_extra = torch.zeros((edge_attr_0.shape[0], self.bessel_expansion.num_rbf + self.inv_powers),
                                      dtype=edge_attr_0.dtype, device=edge_attr_0.device)
            edge_attr = torch.cat([edge_attr_0, zeros_extra], dim=-1)
            if self.neighbor_embedding is not None:
                x = self.neighbor_embedding(z, x, edge_index, edge_weight, edge_attr_0)
            r_hat = edge_vec / (edge_weight.unsqueeze(-1) + 1e-8)
            v = torch.zeros((z.shape[0], self.hidden_channels, 3), dtype=x.dtype, device=x.device)
            for interaction in self.interactions:
                x, v = interaction(x, v, edge_index, edge_weight, r_hat, edge_attr, n_atoms=z.shape[0])
            nrm_final = torch.sqrt((v * v).sum(dim=-1) + 1e-8) - 1e-4
            self.extra_energy = self.energy_head(torch.cat([self.final_norm(x), nrm_final], dim=-1))
            return x, None, z, pos, batch
        rep.forward = types.MethodType(forward_no_bessel, rep)

    elif variant_name == "no_angular_gate":
        for l in rep.interactions:
            disable_mod(l.proj_v)
            disable_mod(l.ang_mlp)
            l.scale_ang.requires_grad = False

    elif variant_name == "no_ctx_gate":
        for l in rep.interactions:
            disable_mod(l.ctx_g)

    elif variant_name == "no_chem_vec_gate":
        def fwd_no_chem(self, x, v, edge_index, edge_weight, r_hat, edge_attr, n_atoms=None):
            x_n = self.norm(x)
            C = self.cutoff(edge_weight)
            v_i = v.index_select(0, edge_index[0])
            v_j = v.index_select(0, edge_index[1])
            vp_i = self.proj_v(v_i.transpose(-1, -2)).transpose(-1, -2)
            vp_j = self.proj_v(v_j.transpose(-1, -2)).transpose(-1, -2)
            s1 = (vp_i * r_hat.unsqueeze(-2)).sum(-1)
            s2 = (vp_j * r_hat.unsqueeze(-2)).sum(-1)
            s3 = (vp_i * vp_j).sum(-1)
            ang = torch.cat([s1, s2, s3, edge_weight.unsqueeze(-1)], dim=-1)
            ang_g = 1.0 + torch.tanh(self.ang_mlp(ang))
            g_ctx = self.ctx_g(x_n)
            ctx = g_ctx.index_select(0, edge_index[0]) + g_ctx.index_select(0, edge_index[1])
            W_rad = self.conv.net(edge_attr) * C.view(-1, 1)
            W = W_rad * (ang_g + torch.tanh(ctx))
            x_lin = self.conv.lin1(x_n)
            msg = W * x_lin.index_select(0, edge_index[1])
            ds_aggr = scatter(msg, edge_index[0], dim=0, dim_size=n_atoms, reduce=self.aggr)
            # Radial-only vector transport (without chem * ang_g)
            w_vv = self.lin_vv(edge_attr) * C.view(-1, 1)
            w_vr = self.lin_vr(edge_attr) * C.view(-1, 1)
            msg_v = v_j * w_vv.unsqueeze(-1) + r_hat.unsqueeze(-2) * w_vr.unsqueeze(-1)
            dv = scatter(msg_v, edge_index[0], dim=0, dim_size=n_atoms, reduce=self.aggr)
            v1 = self.vec1(v.transpose(-1, -2)).transpose(-1, -2)
            v2 = self.vec2(v.transpose(-1, -2)).transpose(-1, -2)
            v_norm = torch.sqrt((v1 * v1).sum(dim=-1) + 1e-8) - 1e-4
            v_dot = (v1 * v2).sum(dim=-1)
            ds_m, dsv, dvv = torch.split(self.mix_net(torch.cat([ds_aggr, v_norm], dim=-1)), self.hidden_channels, dim=-1)
            x = x + self.gamma * (ds_m + dsv * v_dot)
            U = 1.0 + torch.tanh(self.update_v(x_n))
            v = (v + dv + dvv.unsqueeze(-1) * v2) * U.unsqueeze(-1)
            return x, v
        for l in rep.interactions:
            l.forward = types.MethodType(fwd_no_chem, l)

    elif variant_name == "no_painn_mix":
        for l in rep.interactions:
            disable_mod(l.vec1)
            disable_mod(l.vec2)

    elif variant_name == "no_extra_head":
        disable_mod(rep.final_norm)
        disable_mod(rep.energy_head)

    elif variant_name == "no_vec_track":
        for l in rep.interactions:
            disable_mod(l.lin_vv)
            disable_mod(l.lin_vr)
            disable_mod(l.proj_v)
            disable_mod(l.ang_mlp)
            disable_mod(l.vec1)
            disable_mod(l.vec2)
            disable_mod(l.update_v)
            l.scale_ang.requires_grad = False

    return model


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


def run_variant(vname, split, device):
    t0 = time.time()
    torch.manual_seed(SEED); torch.cuda.manual_seed_all(SEED); np.random.seed(SEED)
    z_single = split["z"].to(device); n_atoms = z_single.shape[0]
    train_pos, train_y, train_f_t = split["train_pos"].to(device), split["train_y"].to(device), split["train_neg_dy"].to(device)
    val_pos, val_y, val_f_t = split["val_pos"].to(device), split["val_y"].to(device), split["val_neg_dy"].to(device)
    test_pos, test_y, test_f_t = split["test_pos"].to(device), split["test_y"].to(device), split["test_neg_dy"].to(device)

    tr_std = float(train_y.std().item())
    model = build_variant(vname, device, tr_std)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=LR, weight_decay=0.0)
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
    rng = torch.Generator(device=device); rng.manual_seed(SEED)
    best_score, best_state, best_val_e, best_val_f = float("inf"), None, 0.0, 0.0

    for epoch in range(1, EPOCHS + 1):
        model.train()
        perm = torch.randperm(train_pos.shape[0], generator=rng, device=device)
        for st in range(0, train_pos.shape[0], BATCH_SIZE):
            idx = perm[st:st + BATCH_SIZE]; bs = idx.shape[0]
            z_b = z_single.repeat(bs); batch_b = torch.arange(bs, device=device).repeat_interleave(n_atoms)
            pos_b = train_pos[idx].reshape(-1, 3); y_b = train_y[idx]; f_b = train_f_t[idx].reshape(-1, 3)
            optimizer.zero_grad(set_to_none=True)
            y_pred, f_pred = model(z_b, pos_b, batch=batch_b)
            loss = Y_WEIGHT * mse(y_pred, y_b) + NEG_DY_WEIGHT * mse(f_pred, f_b)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            optimizer.step(); scheduler.step()
        if epoch % 5 == 0 or epoch == EPOCHS:
            ve, vf = evaluate_split(model, z_single, val_pos, val_y, val_f_t, device)
            sc = Y_WEIGHT * ve + NEG_DY_WEIGHT * vf
            if sc < best_score:
                best_score, best_val_e, best_val_f = sc, ve, vf
                best_state = copy.deepcopy(model.state_dict())

    model.load_state_dict(best_state)
    te, tf = evaluate_split(model, z_single, test_pos, test_y, test_f_t, device)
    elapsed = time.time() - t0
    res = {
        "variant": vname, "active_params": n_params,
        "val_energy_mae": round(best_val_e, 5), "val_force_mae": round(best_val_f, 5),
        "test_energy_mae": round(te, 5), "test_force_mae": round(tf, 5),
        "elapsed_sec": round(elapsed, 1),
    }
    print(f"[Ablation {vname}] params={n_params:,}, test_F={tf:.4f}, test_E={te:.4f}, t={elapsed:.1f}s", flush=True)
    return res


def main():
    device = torch.device("cuda")
    split = torch.load(DATA_PATH, weights_only=False)
    results = {"runs": []}
    if os.path.exists(OUT_JSON):
        with open(OUT_JSON) as f:
            results = json.load(f)
    if os.path.exists(EXP1_JSON):
        with open(EXP1_JSON) as f:
            e1 = json.load(f)
        done = {r["variant"] for r in results["runs"]}
        for r in e1.get("runs", []):
            if r["model"] == "equign_h128" and r["seed"] == SEED and "full_equign" not in done:
                results["runs"].append({
                    "variant": "full_equign", "active_params": r["params"],
                    "val_energy_mae": r["val_energy_mae"], "val_force_mae": r["val_force_mae"],
                    "test_energy_mae": r["test_energy_mae"], "test_force_mae": r["test_force_mae"],
                    "elapsed_sec": r["elapsed_sec"],
                })
    done = {r["variant"] for r in results["runs"]}
    variants = ["no_bessel_rbf", "no_angular_gate", "no_ctx_gate", "no_chem_vec_gate", "no_painn_mix", "no_extra_head", "no_vec_track"]
    for v in variants:
        if v in done:
            continue
        r = run_variant(v, split, device)
        results["runs"].append(r)
        with open(OUT_JSON, "w") as f:
            json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()
