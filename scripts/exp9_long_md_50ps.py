import argparse
import json
import math
import os
import subprocess
import sys
import time
import numpy as np
import torch
from ase.data import atomic_masses

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)
from painn_model import build_framework_model

DATA_PATH = "/home/ymujdb/repos/torchmd_data/revised_aspirin_split.pt"
CKPT_DIR = "/home/ymujdb/torchmd_gn_exp/checkpoints"
OUT_JSON = "/home/ymujdb/torchmd_gn_exp/results/exp9_long_md_50ps.json"

KCAL_CONV = 2390.05736
KB_KCAL_MOL_K = 0.0019872041

MODELS = ["canonical_h128", "matched_h228", "equign_h128", "tensornet_2l"]
N_STEPS = 100000
DT_FS = 0.5
GAMMA_NVT = 0.005  # fs^-1 (= 5.0 ps^-1)
EQUIL_PS = 5.0
SAMPLE_EVERY = 200  # 0.1 ps


def remove_com_momentum(vel: torch.Tensor, masses_t: torch.Tensor) -> torch.Tensor:
    total_mass = torch.sum(masses_t)
    v_com = torch.sum(masses_t * vel, dim=0, keepdim=True) / total_mass
    return vel - v_com


def init_velocities(n_atoms: int, masses_t: torch.Tensor, temp_k: float, seed: int, device: torch.device) -> torch.Tensor:
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)
    sigma = torch.sqrt(KB_KCAL_MOL_K * temp_k / (masses_t * KCAL_CONV))
    v = torch.randn((n_atoms, 3), generator=gen, device=device, dtype=torch.float32) * sigma
    v = remove_com_momentum(v, masses_t)
    ek = float(0.5 * KCAL_CONV * torch.sum(masses_t * v * v).item())
    n_dof = 3 * n_atoms - 3
    t_cur = 2.0 * ek / (n_dof * KB_KCAL_MOL_K)
    v = v * math.sqrt(temp_k / max(t_cur, 1e-8))
    return v


def kabsch_rmsd(P: np.ndarray, Q: np.ndarray) -> float:
    Pc = P - P.mean(axis=0, keepdims=True)
    Qc = Q - Q.mean(axis=0, keepdims=True)
    H = Pc.T @ Qc
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1.0, 1.0, d]) @ U.T
    return float(np.sqrt(np.mean(np.sum((Pc @ R.T - Qc) ** 2, axis=1))))


def extract_covalent_bonds(z_np: np.ndarray, pos0_np: np.ndarray):
    dmat = np.linalg.norm(pos0_np[:, None, :] - pos0_np[None, :, :], axis=-1)
    bonds = []
    n = len(z_np)
    for i in range(n):
        for j in range(i + 1, n):
            pair = tuple(sorted((int(z_np[i]), int(z_np[j]))))
            d0 = float(dmat[i, j])
            if pair in ((1, 6), (1, 8)) and d0 < 1.25:
                bonds.append((i, j, f"{pair}", d0))
            elif pair in ((6, 6), (6, 8)) and d0 < 1.65:
                bonds.append((i, j, f"{pair}", d0))
    return bonds


def verify_compile_and_batch(model, z_single, pos0, device):
    n_at = len(z_single)
    b1 = torch.zeros(n_at, dtype=torch.long, device=device)
    p1 = pos0.detach().clone().requires_grad_(True)
    e_eager, f_eager = model(z_single, p1, batch=b1)
    e_eager = float(e_eager.item())
    f_eager = f_eager.detach()

    z2 = z_single.repeat(2)
    b2 = torch.arange(2, device=device).repeat_interleave(n_at)
    p2_init = torch.cat([pos0, pos0], dim=0)

    use_compiled = True
    try:
        run_fn = torch.compile(model, backend="inductor")
        for _ in range(3):
            e_c, f_c = run_fn(z2, p2_init.detach().clone().requires_grad_(True), batch=b2, num_systems=2)
        torch.cuda.synchronize()
        max_de = float(max(abs(float(e_c[0].item()) - e_eager), abs(float(e_c[1].item()) - e_eager)))
        max_df = float(max((f_c[:n_at].detach() - f_eager).abs().max().item(), (f_c[n_at:].detach() - f_eager).abs().max().item()))
        if max_de > 1e-4 or max_df > 1e-4:
            use_compiled = False
            run_fn = model
    except Exception as ex:
        print(f"  [compile fallback -> eager]: {ex}", flush=True)
        use_compiled = False
        run_fn = model
        max_de, max_df = 0.0, 0.0

    return run_fn, use_compiled, max_de, max_df


def run_50ps_pair(arch_key, split, device):
    t0 = time.time()
    z_single = split["z"].to(device)
    n_at = len(z_single)
    pos0 = split["test_pos"][0].to(device)
    tr_std = float(split["train_y"].std().item())
    masses_np = np.array([atomic_masses[int(zi)] for zi in split["z"].numpy()], dtype=np.float32)
    masses_t = torch.tensor(masses_np[:, None], dtype=torch.float32, device=device)
    n_dof = 3 * n_at - 3

    ckpt_p = os.path.join(CKPT_DIR, f"rmd17_aspirin_{arch_key}_ep500_s42.pt")
    model = build_framework_model(arch_key, device, std_val=tr_std, max_num_neighbors=32)
    model.load_state_dict(torch.load(ckpt_p, map_location=device, weights_only=False), strict=True)
    model.eval()

    run_fn, used_compile, max_de, max_df = verify_compile_and_batch(model, z_single, pos0, device)

    z2 = z_single.repeat(2)
    b2 = torch.arange(2, device=device).repeat_interleave(n_at)

    def get_ef2(p0, p1):
        p_cat = torch.cat([p0, p1], dim=0).detach().requires_grad_(True)
        e2, f2 = run_fn(z2, p_cat, batch=b2, num_systems=2)
        return (
            float(e2[0].item()),
            f2[:n_at].detach(),
            float(e2[1].item()),
            f2[n_at:].detach(),
        )

    pos_nve = pos0.clone()
    vel_nve = init_velocities(n_at, masses_t, 300.0, seed=42, device=device)

    pos_nvt = pos0.clone()
    vel_nvt = init_velocities(n_at, masses_t, 300.0, seed=43, device=device)

    c1 = math.exp(-GAMMA_NVT * DT_FS)
    c2 = math.sqrt(1.0 - c1 * c1)
    sigma_t = torch.sqrt(KB_KCAL_MOL_K * 300.0 / (masses_t * KCAL_CONV))
    gen_nvt = torch.Generator(device=device)
    gen_nvt.manual_seed(43)

    ep0, f_nve, _, f_nvt = get_ef2(pos_nve, pos_nvt)
    ek0 = float(0.5 * KCAL_CONV * torch.sum(masses_t * vel_nve * vel_nve).item())
    e0_nve = ep0 + ek0

    pos0_np = pos0.cpu().numpy()
    bonds = extract_covalent_bonds(split["z"].numpy(), pos0_np)

    t_trace = []
    nve_delta_e, nve_rmsd, nve_temp = [], [], []
    nvt_temp, nvt_rmsd = [], []
    max_pair_nve, max_pair_nvt = 0.0, 0.0
    max_bond_stretch_nve, max_bond_stretch_nvt = 0.0, 0.0

    inv_mass_conv = 1.0 / (masses_t * KCAL_CONV)

    for step in range(1, N_STEPS + 1):
        # Half kick both
        vel_nve = vel_nve + 0.5 * DT_FS * (f_nve * inv_mass_conv)
        vel_nvt = vel_nvt + 0.5 * DT_FS * (f_nvt * inv_mass_conv)

        # NVE drift full step; NVT BAOAB A-O-A
        pos_nve = pos_nve + DT_FS * vel_nve

        pos_nvt = pos_nvt + 0.5 * DT_FS * vel_nvt
        noise = torch.randn(vel_nvt.shape, generator=gen_nvt, device=device, dtype=vel_nvt.dtype)
        vel_nvt = c1 * vel_nvt + c2 * sigma_t * noise
        vel_nvt = remove_com_momentum(vel_nvt, masses_t)
        pos_nvt = pos_nvt + 0.5 * DT_FS * vel_nvt

        # Single compiled forward+backward for both ensembles
        ep_nve, f_nve, _, f_nvt = get_ef2(pos_nve, pos_nvt)

        # Second half kick
        vel_nve = vel_nve + 0.5 * DT_FS * (f_nve * inv_mass_conv)
        vel_nvt = vel_nvt + 0.5 * DT_FS * (f_nvt * inv_mass_conv)

        if step % SAMPLE_EVERY == 0:
            t_ps = step * DT_FS / 1000.0
            t_trace.append(round(t_ps, 2))

            ek_e = float(0.5 * KCAL_CONV * torch.sum(masses_t * vel_nve * vel_nve).item())
            nve_delta_e.append(round((ep_nve + ek_e) - e0_nve, 5))
            nve_temp.append(round(2.0 * ek_e / (n_dof * KB_KCAL_MOL_K), 2))

            ek_t = float(0.5 * KCAL_CONV * torch.sum(masses_t * vel_nvt * vel_nvt).item())
            nvt_temp.append(round(2.0 * ek_t / (n_dof * KB_KCAL_MOL_K), 2))

            pnve_np = pos_nve.cpu().numpy()
            pnvt_np = pos_nvt.cpu().numpy()
            nve_rmsd.append(round(kabsch_rmsd(pnve_np, pos0_np), 4))
            nvt_rmsd.append(round(kabsch_rmsd(pnvt_np, pos0_np), 4))

            dmat_e = np.linalg.norm(pnve_np[:, None, :] - pnve_np[None, :, :], axis=-1)
            dmat_t = np.linalg.norm(pnvt_np[:, None, :] - pnvt_np[None, :, :], axis=-1)
            max_pair_nve = max(max_pair_nve, float(np.max(dmat_e)))
            max_pair_nvt = max(max_pair_nvt, float(np.max(dmat_t)))
            for bi, bj, _, d0 in bonds:
                max_bond_stretch_nve = max(max_bond_stretch_nve, float(abs(dmat_e[bi, bj] - d0)))
                max_bond_stretch_nvt = max(max_bond_stretch_nvt, float(abs(dmat_t[bi, bj] - d0)))

    t_arr = np.array(t_trace)
    prod_mask = t_arr >= EQUIL_PS
    prod_nvt_t = np.array(nvt_temp)[prod_mask]
    prod_nvt_r = np.array(nvt_rmsd)[prod_mask]

    res = {
        "model": arch_key,
        "compiled": used_compile,
        "compile_max_dE": max_de,
        "compile_max_dF": max_df,
        "n_steps": N_STEPS,
        "dt_fs": DT_FS,
        "total_ps": N_STEPS * DT_FS / 1000.0,
        "equil_discard_ps": EQUIL_PS,
        "n_dof": n_dof,
        "elapsed_sec": round(time.time() - t0, 1),
        "nve": {
            "etot_drift_rms_kcal": round(float(np.sqrt(np.mean(np.square(nve_delta_e)))), 5),
            "etot_drift_max_abs_kcal": round(float(np.max(np.abs(nve_delta_e))), 5),
            "etot_drift_slope_kcal_per_ps": round(float(np.polyfit(t_arr, nve_delta_e, 1)[0]), 6),
            "temp_mean_K": round(float(np.mean(nve_temp)), 2),
            "rmsd_mean_A": round(float(np.mean(nve_rmsd)), 4),
            "rmsd_max_A": round(float(np.max(nve_rmsd)), 4),
            "max_pair_dist_A": round(max_pair_nve, 4),
            "max_covalent_dev_A": round(max_bond_stretch_nve, 4),
            "t_ps": t_trace,
            "delta_etot": nve_delta_e,
        },
        "nvt": {
            "prod_temp_mean_K": round(float(np.mean(prod_nvt_t)), 2),
            "prod_temp_sd_K": round(float(np.std(prod_nvt_t)), 2),
            "prod_rmsd_mean_A": round(float(np.mean(prod_nvt_r)), 4),
            "prod_rmsd_max_A": round(float(np.max(prod_nvt_r)), 4),
            "max_pair_dist_A": round(max_pair_nvt, 4),
            "max_covalent_dev_A": round(max_bond_stretch_nvt, 4),
            "rmsd_trace": nvt_rmsd,
            "temp_trace": nvt_temp,
        },
    }
    del model
    torch.cuda.empty_cache()
    return res


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", type=str, default=None)
    args = parser.parse_args()

    if args.worker:
        arch_key = args.worker
        device = torch.device("cuda")
        split = torch.load(DATA_PATH, weights_only=False)
        res = run_50ps_pair(arch_key, split, device)
        results = {"models": {}}
        if os.path.exists(OUT_JSON):
            with open(OUT_JSON) as f:
                results = json.load(f)
        results["models"][arch_key] = res
        with open(OUT_JSON, "w") as f:
            json.dump(results, f, indent=2)
        print(
            f"  -> {arch_key} ({res['elapsed_sec']}s, compiled={res['compiled']}): "
            f"NVE RMS={res['nve']['etot_drift_rms_kcal']:.4f} slope={res['nve']['etot_drift_slope_kcal_per_ps']:.5f} "
            f"max|dBond|={res['nve']['max_covalent_dev_A']:.3f}A | "
            f"NVT(5-50ps) T={res['nvt']['prod_temp_mean_K']:.1f}+-{res['nvt']['prod_temp_sd_K']:.1f}K "
            f"RMSD={res['nvt']['prod_rmsd_mean_A']:.3f}A",
            flush=True,
        )
        return

    results = {"models": {}}
    if os.path.exists(OUT_JSON):
        with open(OUT_JSON) as f:
            results = json.load(f)

    for arch_key in MODELS:
        if arch_key in results["models"]:
            print(f"[SKIP] {arch_key} already done.", flush=True)
            continue
        print(f"[RUN 50ps MD] {arch_key}...", flush=True)
        subprocess.run([sys.executable, os.path.abspath(__file__), "--worker", arch_key], check=True)
    print("Exp 9 50 ps MD COMPLETE ->", OUT_JSON, flush=True)


if __name__ == "__main__":
    main()
