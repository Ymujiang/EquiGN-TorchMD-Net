import json
import math
import os
import sys
import time
import numpy as np
import torch
from ase.data import atomic_masses

DATA_PATH = "/home/ymujdb/repos/torchmd_data/md17_aspirin_split.pt"
EXP1_JSON = "/home/ymujdb/torchmd_gn_exp/results/exp1_multiseed_and_parity.json"
CKPT_DIR = "/home/ymujdb/torchmd_gn_exp/checkpoints"
OUT_JSON = "/home/ymujdb/torchmd_gn_exp/results/exp5_md_and_mechanistic.json"

KCAL_CONV = 2390.05736
KB_KCAL_MOL_K = 0.0019872041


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


def init_velocities(pos, masses_amu, temp_k=300.0, seed=42):
    rng = np.random.RandomState(seed)
    n = len(masses_amu)
    sigma = np.sqrt(KB_KCAL_MOL_K * temp_k / (masses_amu[:, None] * KCAL_CONV))
    v = rng.normal(0.0, 1.0, size=(n, 3)) * sigma
    p_tot = np.sum(masses_amu[:, None] * v, axis=0, keepdims=True)
    v -= p_tot / np.sum(masses_amu)
    ek = 0.5 * KCAL_CONV * np.sum(masses_amu[:, None] * v * v)
    t_cur = 2.0 * ek / (3.0 * n * KB_KCAL_MOL_K)
    v *= np.sqrt(temp_k / max(t_cur, 1e-8))
    return torch.tensor(v, dtype=torch.float32, device=pos.device)


def kabsch_rmsd(P, Q):
    Pc = P - P.mean(axis=0, keepdims=True)
    Qc = Q - Q.mean(axis=0, keepdims=True)
    H = Pc.T @ Qc
    U, S, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1.0, 1.0, d]) @ U.T
    P_aligned = Pc @ R.T
    return float(np.sqrt(np.mean(np.sum((P_aligned - Qc) ** 2, axis=1))))


def run_nve_and_nvt(model, z, pos0, masses_t, masses_np, device, n_steps=10000, dt=0.5):
    model.eval()
    batch = torch.zeros(len(z), dtype=torch.long, device=device)

    def get_ef(p):
        p_in = p.detach().requires_grad_(True)
        e, f = model(z, p_in, batch=batch)
        return float(e.item()), f.detach()

    # 1. NVE (5 ps)
    pos = pos0.clone()
    vel = init_velocities(pos, masses_np, temp_k=300.0, seed=42)
    ep, f = get_ef(pos)
    ek = float(0.5 * KCAL_CONV * torch.sum(masses_t * vel * vel).item())
    e0 = ep + ek
    etot_trace, t_ps_trace, rmsd_nve = [], [], []
    pos0_np = pos0.cpu().numpy()
    max_dr = 0.0
    for step in range(1, n_steps + 1):
        acc = f / (masses_t * KCAL_CONV)
        vel = vel + 0.5 * dt * acc
        pos = pos + dt * vel
        ep, f = get_ef(pos)
        acc = f / (masses_t * KCAL_CONV)
        vel = vel + 0.5 * dt * acc
        if step % 100 == 0:
            ek = float(0.5 * KCAL_CONV * torch.sum(masses_t * vel * vel).item())
            etot_trace.append((ep + ek) - e0)
            t_ps_trace.append(step * dt / 1000.0)
            p_np = pos.cpu().numpy()
            rmsd_nve.append(kabsch_rmsd(p_np, pos0_np))
            dmat = np.linalg.norm(p_np[:, None, :] - p_np[None, :, :], axis=-1)
            max_dr = max(max_dr, float(np.max(dmat)))

    nve_res = {
        "n_steps": n_steps, "dt_fs": dt, "total_ps": n_steps * dt / 1000.0,
        "etot_drift_rms_kcal": float(np.sqrt(np.mean(np.square(etot_trace)))),
        "etot_drift_max_abs_kcal": float(np.max(np.abs(etot_trace))),
        "etot_drift_slope_kcal_per_ps": float(np.polyfit(t_ps_trace, etot_trace, 1)[0]),
        "rmsd_mean_A": float(np.mean(rmsd_nve)),
        "max_pair_dist_A": max_dr,
        "t_ps": t_ps_trace,
        "delta_etot": [round(x, 5) for x in etot_trace],
    }

    # 2. NVT Langevin (5 ps, 300 K)
    pos = pos0.clone()
    vel = init_velocities(pos, masses_np, temp_k=300.0, seed=43)
    gamma = 0.001
    c1 = math.exp(-gamma * dt)
    c2 = math.sqrt(1.0 - c1 * c1)
    sigma_t = torch.sqrt(KB_KCAL_MOL_K * 300.0 / (masses_t * KCAL_CONV))
    gen = torch.Generator(device=device); gen.manual_seed(43)
    ep, f = get_ef(pos)
    temps_nvt, rmsd_nvt = [], []
    max_dr_nvt = 0.0
    for step in range(1, n_steps + 1):
        acc = f / (masses_t * KCAL_CONV)
        vel = vel + 0.5 * dt * acc
        pos = pos + 0.5 * dt * vel
        noise = torch.randn(vel.shape, generator=gen, device=device, dtype=vel.dtype)
        vel = c1 * vel + c2 * sigma_t * noise
        pos = pos + 0.5 * dt * vel
        ep, f = get_ef(pos)
        acc = f / (masses_t * KCAL_CONV)
        vel = vel + 0.5 * dt * acc
        if step % 100 == 0:
            ek = float(0.5 * KCAL_CONV * torch.sum(masses_t * vel * vel).item())
            temps_nvt.append(2.0 * ek / (3.0 * len(z) * KB_KCAL_MOL_K))
            p_np = pos.cpu().numpy()
            rmsd_nvt.append(kabsch_rmsd(p_np, pos0_np))
            dmat = np.linalg.norm(p_np[:, None, :] - p_np[None, :, :], axis=-1)
            max_dr_nvt = max(max_dr_nvt, float(np.max(dmat)))

    nvt_res = {
        "temp_mean_K": float(np.mean(temps_nvt)),
        "temp_sd_K": float(np.std(temps_nvt)),
        "rmsd_mean_A": float(np.mean(rmsd_nvt)),
        "rmsd_max_A": float(np.max(rmsd_nvt)),
        "max_pair_dist_A": max_dr_nvt,
        "rmsd_trace": [round(x, 4) for x in rmsd_nvt],
    }
    return nve_res, nvt_res


def run_mechanistic_probes(model, split, device):
    model.eval()
    rep = model.representation_model
    gamma_stats = {}
    scale_ang_vals = []
    for li, layer in enumerate(rep.interactions):
        g = float(layer.gamma.detach().item())
        sa = float(layer.scale_ang.detach().item())
        scale_ang_vals.append(round(sa, 4))
        gamma_stats[f"layer_{li}"] = {"gamma": round(g, 4), "scale_ang": round(sa, 4)}

    bessel_w = [round(float(x), 4) for x in rep.bessel_expansion.w.detach().cpu().numpy()]

    # Probe radial filter & angular/chemical vector gate norms across chemical bond regimes
    z = split["z"].to(device)
    pos_sample = split["test_pos"][:50].to(device)
    regimes = ["C-H_cov", "O-H_cov", "C-C_arom", "C-O_bond", "H-bond_1.7_2.5", "Nonbond_2.5_5.0"]
    ang_stats = {k: [] for k in regimes}
    chem_stats = {k: [] for k in regimes}
    vec_mag_by_layer = [[] for _ in range(len(rep.interactions))]

    with torch.no_grad():
        for ci in range(50):
            p = pos_sample[ci]
            batch = torch.zeros(len(z), dtype=torch.long, device=device)
            x = rep.embedding(z)
            edge_index, edge_weight, edge_vec = rep.distance(p, batch, None)
            edge_attr_0 = rep.distance_expansion(edge_weight)
            inv_pow = (1.0 / (edge_weight + 1.0)).unsqueeze(-1) ** torch.arange(1, rep.inv_powers + 1, dtype=edge_weight.dtype, device=edge_weight.device)
            edge_attr = torch.cat([edge_attr_0, rep.bessel_expansion(edge_weight), inv_pow], dim=-1)
            x = rep.neighbor_embedding(z, x, edge_index, edge_weight, edge_attr_0)
            r_hat = edge_vec / (edge_weight.unsqueeze(-1) + 1e-8)
            v = torch.zeros((z.shape[0], rep.hidden_channels, 3), dtype=x.dtype, device=x.device)
            zi = z[edge_index[0]].cpu().numpy()
            zj = z[edge_index[1]].cpu().numpy()
            d_np = edge_weight.cpu().numpy()

            for li, layer in enumerate(rep.interactions):
                if li == 1:  # Layer 1 has rich nonzero incoming v vectors!
                    x_n = layer.norm(x)
                    v_i = v.index_select(0, edge_index[0])
                    v_j = v.index_select(0, edge_index[1])
                    vp_i = layer.proj_v(v_i.transpose(-1, -2)).transpose(-1, -2)
                    vp_j = layer.proj_v(v_j.transpose(-1, -2)).transpose(-1, -2)
                    s1 = (vp_i * r_hat.unsqueeze(-2)).sum(-1)
                    s2 = (vp_j * r_hat.unsqueeze(-2)).sum(-1)
                    s3 = (vp_i * vp_j).sum(-1)
                    ang = torch.cat([s1, s2, s3, edge_weight.unsqueeze(-1)], dim=-1)
                    ang_dev = torch.tanh(layer.ang_mlp(ang)).abs().mean(dim=-1).cpu().numpy()
                    g_ctx = layer.ctx_g(x_n)
                    ctx = g_ctx.index_select(0, edge_index[0]) + g_ctx.index_select(0, edge_index[1])
                    x_lin = layer.conv.lin1(x_n)
                    chem_dev = torch.tanh(x_lin.index_select(0, edge_index[1]) + ctx).abs().mean(dim=-1).cpu().numpy()
                    for e in range(len(d_np)):
                        pair = tuple(sorted((int(zi[e]), int(zj[e]))))
                        d = float(d_np[e])
                        av, cv = float(ang_dev[e]), float(chem_dev[e])
                        if pair == (1, 6) and d < 1.25:
                            ang_stats["C-H_cov"].append(av); chem_stats["C-H_cov"].append(cv)
                        elif pair == (1, 8) and d < 1.25:
                            ang_stats["O-H_cov"].append(av); chem_stats["O-H_cov"].append(cv)
                        elif pair == (6, 6) and d < 1.60:
                            ang_stats["C-C_arom"].append(av); chem_stats["C-C_arom"].append(cv)
                        elif pair == (6, 8) and d < 1.55:
                            ang_stats["C-O_bond"].append(av); chem_stats["C-O_bond"].append(cv)
                        elif pair == (1, 8) and 1.6 <= d <= 2.5:
                            ang_stats["H-bond_1.7_2.5"].append(av); chem_stats["H-bond_1.7_2.5"].append(cv)
                        elif d > 2.5:
                            ang_stats["Nonbond_2.5_5.0"].append(av); chem_stats["Nonbond_2.5_5.0"].append(cv)
                x, v = layer(x, v, edge_index, edge_weight, r_hat, edge_attr, n_atoms=z.shape[0])
                vec_mag_by_layer[li].append(float(torch.sqrt((v * v).sum(dim=-1) + 1e-8).mean().item()))

    regime_summary = {
        k: {
            "count": len(ang_stats[k]),
            "ang_gate_mean": float(np.mean(ang_stats[k])) if ang_stats[k] else 0.0,
            "ang_gate_sd": float(np.std(ang_stats[k])) if ang_stats[k] else 0.0,
            "chem_gate_mean": float(np.mean(chem_stats[k])) if chem_stats[k] else 0.0,
            "chem_gate_sd": float(np.std(chem_stats[k])) if chem_stats[k] else 0.0,
        }
        for k in regimes
    }
    return {
        "layer_scales": gamma_stats,
        "bessel_weights": bessel_w,
        "vec_norm_by_layer": [round(float(np.mean(m)), 4) for m in vec_mag_by_layer],
        "regime_summary": regime_summary,
    }


def main():
    device = torch.device("cuda")
    split = torch.load(DATA_PATH, weights_only=False)
    tr_std = float(split["train_y"].std().item())
    matched_h = 224
    if os.path.exists(EXP1_JSON):
        with open(EXP1_JSON) as f:
            matched_h = json.load(f).get("matched_width", 224)

    z = split["z"].to(device)
    pos0 = split["test_pos"][0].to(device)
    masses_np = np.array([atomic_masses[int(zi)] for zi in split["z"].numpy()], dtype=np.float32)
    masses_t = torch.tensor(masses_np[:, None], dtype=torch.float32, device=device)

    wt_base = "/home/ymujdb/repos/torchmd_gn_wt_baseline"
    wt_best = "/home/ymujdb/repos/torchmd_gn_wt_best"
    configs = [
        ("canonical_h128", wt_base, 128),
        (f"matched_h{matched_h}", wt_base, matched_h),
        ("equign_h128", wt_best, 128),
    ]
    results = {"md": {}, "mechanistic": {}}
    for mname, wt, h in configs:
        ckpt_p = os.path.join(CKPT_DIR, f"aspirin_{mname}_ep100_s42.pt")
        model = build_model_from_wt(wt, h, device, tr_std)
        model.load_state_dict(torch.load(ckpt_p, map_location=device, weights_only=False))
        nve, nvt = run_nve_and_nvt(model, z, pos0, masses_t, masses_np, device, n_steps=10000, dt=0.5)
        results["md"][mname] = {"nve": nve, "nvt": nvt}
        print(f"[MD {mname}] NVE drift RMS={nve['etot_drift_rms_kcal']:.4f} kcal/mol, max={nve['etot_drift_max_abs_kcal']:.4f}; NVT T={nvt['temp_mean_K']:.1f}K, RMSD={nvt['rmsd_mean_A']:.3f}A", flush=True)
        if mname == "equign_h128":
            results["mechanistic"] = run_mechanistic_probes(model, split, device)
            print("[Mechanistic] regimes:", json.dumps(results["mechanistic"]["regime_summary"], indent=2), flush=True)

    with open(OUT_JSON, "w") as f:
        json.dump(results, f, indent=2)
    print("Saved ->", OUT_JSON)


if __name__ == "__main__":
    main()
