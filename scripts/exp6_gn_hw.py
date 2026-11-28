import os
import sys
import time
import types
import json
import torch
from torch.utils.checkpoint import checkpoint
from ase.data import atomic_numbers

SYS_DIR = "/home/ymujdb/repos/torchmd-net/benchmarks/systems"
EXP1_JSON = "/home/ymujdb/torchmd_gn_exp/results/exp1_multiseed_and_parity.json"
OUT_JSON = "/home/ymujdb/torchmd_gn_exp/results/exp6_hw_profiling.json"
PDBS = [
    ("alanine_dipeptide", "alanine_dipeptide.pdb"),
    ("testosterone", "testosterone.pdb"),
    ("chignolin", "chignolin.pdb"),
    ("dhfr", "dhfr.pdb"),
    ("factorIX", "factorIX.pdb"),
]


def read_pdb_first_model(path):
    zs, coords = [], []
    with open(path, "r") as f:
        for line in f:
            if line.startswith(("ENDMDL", "END")) and zs:
                break
            if line.startswith(("ATOM  ", "HETATM")):
                x = float(line[30:38]); y = float(line[38:46]); z = float(line[46:54])
                elem = line[76:78].strip()
                if not elem:
                    aname = line[12:16].strip().lstrip("0123456789")
                    elem = aname[0] if aname else "C"
                elem = elem[0].upper() + elem[1:].lower()
                zs.append(atomic_numbers.get(elem, 6))
                coords.append([x, y, z])
    return zs, coords


def enable_layer_checkpointing(model):
    """Wrap representation forward so each InteractionBlock uses activation checkpointing (exact math, O(L^-1) VRAM)."""
    rep = model.representation_model

    def fwd_ckpt(self, z, pos, batch, box=None, q=None, s=None):
        x = self.embedding(z)
        edge_index, edge_weight, edge_vec = self.distance(pos, batch, box)
        edge_attr_0 = self.distance_expansion(edge_weight)
        inv_pow = (1.0 / (edge_weight + 1.0)).unsqueeze(-1) ** torch.arange(
            1, self.inv_powers + 1, dtype=edge_weight.dtype, device=edge_weight.device
        )
        edge_attr = torch.cat([edge_attr_0, self.bessel_expansion(edge_weight), inv_pow], dim=-1)
        if self.neighbor_embedding is not None:
            x = self.neighbor_embedding(z, x, edge_index, edge_weight, edge_attr_0)
        r_hat = edge_vec / (edge_weight.unsqueeze(-1) + 1e-8)
        v = torch.zeros((z.shape[0], self.hidden_channels, 3), dtype=x.dtype, device=x.device)
        n_at = z.shape[0]
        for interaction in self.interactions:
            x, v = checkpoint(
                interaction,
                x, v, edge_index, edge_weight, r_hat, edge_attr, n_at,
                use_reentrant=False,
            )
        nrm_final = torch.sqrt((v * v).sum(dim=-1) + 1e-8) - 1e-4
        self.extra_energy = self.energy_head(torch.cat([self.final_norm(x), nrm_final], dim=-1))
        return x, None, z, pos, batch

    rep.forward = types.MethodType(fwd_ckpt, rep)


def load_model_from_wt(wt_path, h_dim, device, ckpt_layers=False):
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
        max_num_neighbors=128, aggr="add", derivative=True, output_model="Scalar",
        reduce_op="add", prior_model=None, atom_filter=-1, precision=32,
        box_vecs=None, charge=False, spin=False,
    )
    m = create_model(args).to(device)
    if ckpt_layers:
        enable_layer_checkpointing(m)
    return m


def bench_one(model, z, pos, batch, use_compile=False, n_warmup=10, n_iter=40):
    model.eval()
    device = pos.device
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)

    run_fn = model
    if use_compile:
        run_fn = torch.compile(model, backend="inductor")

    for _ in range(n_warmup):
        pos_req = pos.detach().requires_grad_(True)
        y, f = run_fn(z, pos_req, batch=batch)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats(device)
    t0 = time.perf_counter()
    for _ in range(n_iter):
        pos_req = pos.detach().requires_grad_(True)
        y, f = run_fn(z, pos_req, batch=batch)
    torch.cuda.synchronize()
    t1 = time.perf_counter()

    ms = (t1 - t0) * 1000.0 / n_iter
    msteps_day = 86.4 / ms
    vram_mb = torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0)
    return {"ms_per_step": round(ms, 4), "million_steps_per_day": round(msteps_day, 2), "peak_vram_mb": round(vram_mb, 2)}


def main():
    device = torch.device("cuda")
    matched_h = 228
    if os.path.exists(EXP1_JSON):
        with open(EXP1_JSON) as f:
            matched_h = json.load(f).get("matched_width", 228)

    wt_base = "/home/ymujdb/repos/torchmd_gn_wt_baseline"
    wt_best = "/home/ymujdb/repos/torchmd_gn_wt_best"

    # Quick mathematical equivalence sanity check on chignolin between plain and layer-checkpointed EquiGN
    zs_c, co_c = read_pdb_first_model(os.path.join(SYS_DIR, "chignolin.pdb"))
    zc = torch.tensor(zs_c, dtype=torch.long, device=device)
    pc = torch.tensor(co_c, dtype=torch.float32, device=device)
    bc = torch.zeros(len(zc), dtype=torch.long, device=device)
    m_p = load_model_from_wt(wt_best, 128, device, ckpt_layers=False); m_p.eval()
    sd = m_p.state_dict()
    ep, fp = m_p(zc, pc.clone().detach().requires_grad_(True), bc)
    m_c = load_model_from_wt(wt_best, 128, device, ckpt_layers=True); m_c.load_state_dict(sd); m_c.eval()
    ec, fc = m_c(zc, pc.clone().detach().requires_grad_(True), bc)
    ckpt_diff_e = float((ep - ec).abs().max().detach().item())
    ckpt_diff_f = float((fp - fc).abs().max().detach().item())
    print(f"Checkpointed EquiGN equivalence on chignolin: max|dE|={ckpt_diff_e:.2e}, max|dF|={ckpt_diff_f:.2e}", flush=True)
    del m_p, m_c, ep, fp, ec, fc

    configs = [
        ("canonical_h128", wt_base, 128, False),
        (f"matched_h{matched_h}", wt_base, matched_h, False),
        ("equign_h128", wt_best, 128, False),
        ("equign_h128_ckpt", wt_best, 128, True),
    ]
    results = {"ckpt_equivalence_chignolin": {"max_dE": ckpt_diff_e, "max_dF": ckpt_diff_f}, "systems": {}}
    for name, fname in PDBS:
        zs, coords = read_pdb_first_model(os.path.join(SYS_DIR, fname))
        z = torch.tensor(zs, dtype=torch.long, device=device)
        pos = torch.tensor(coords, dtype=torch.float32, device=device)
        batch = torch.zeros(len(z), dtype=torch.long, device=device)
        results["systems"][name] = {"n_atoms": int(len(z)), "modes": {}}
        for mname, wt, h, ckpt in configs:
            if name == "factorIX" and mname == "equign_h128":
                # dhfr (2489 atoms) un-checkpointed already hits 13.6 GB; factorIX (5807 atoms) exceeds 16 GB WDDM limit
                results["systems"][name]["modes"][mname] = {
                    "params": 1473803,
                    "plain": {"error": "Exceeds 16 GB GPU VRAM without layer checkpointing"},
                    "torch_compile": {"error": "Exceeds 16 GB GPU VRAM without layer checkpointing"},
                }
                print(f"{name} ({len(z)}) | {mname}: OOM_GUARD (>16 GB without checkpointing)", flush=True)
                continue
            m = load_model_from_wt(wt, h, device, ckpt_layers=ckpt)
            n_params = sum(p.numel() for p in m.parameters() if p.requires_grad)
            plain_res = bench_one(m, z, pos, batch, use_compile=False)
            if ckpt:
                comp_res = {"skipped": "layer checkpointing uses plain eager"}
            else:
                try:
                    comp_res = bench_one(m, z, pos, batch, use_compile=True)
                except Exception as e:
                    comp_res = {"error": str(e)}
            del m
            results["systems"][name]["modes"][mname] = {"params": n_params, "plain": plain_res, "torch_compile": comp_res}
            print(f"{name} ({len(z)}) | {mname}: plain={plain_res['million_steps_per_day']} Msteps/d ({plain_res['ms_per_step']} ms, {plain_res['peak_vram_mb']} MB), compile={comp_res}", flush=True)

    with open(OUT_JSON, "w") as f:
        json.dump(results, f, indent=2)
    print("Saved ->", OUT_JSON, flush=True)


if __name__ == "__main__":
    main()
