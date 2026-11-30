import argparse
import json
import os
import subprocess
import sys
import time
import torch
from ase.data import atomic_numbers

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)
from painn_model import build_framework_model

SYS_DIR = "/home/ymujdb/repos/torchmd-net/benchmarks/systems"
OUT_JSON = "/home/ymujdb/torchmd_gn_exp/results/exp7_hw_pareto.json"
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


def bench_one(model, z, pos, batch, use_compile=False, n_warmup=10, n_iter=40):
    model.eval()
    device = pos.device
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    run_fn = torch.compile(model, backend="inductor") if use_compile else model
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
    return {
        "ms_per_step": round(ms, 4),
        "million_steps_per_day": round(86.4 / ms, 2),
        "peak_vram_mb": round(torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0), 2),
    }


def profile_single(sys_name, fname, label, ckpt):
    device = torch.device("cuda")
    zs, coords = read_pdb_first_model(os.path.join(SYS_DIR, fname))
    z = torch.tensor(zs, dtype=torch.long, device=device)
    pos = torch.tensor(coords, dtype=torch.float32, device=device)
    batch = torch.zeros(len(z), dtype=torch.long, device=device)

    arch_key = "equign_4l" if label == "equign_4l_ckpt" else label
    m = build_framework_model(arch_key, device, max_num_neighbors=128, layer_checkpointing=ckpt)
    n_params = sum(p.numel() for p in m.parameters() if p.requires_grad)

    try:
        plain_res = bench_one(m, z, pos, batch, use_compile=False)
    except Exception as e:
        plain_res = {"error": str(e)[:180]}
    torch.cuda.empty_cache()

    if ckpt:
        comp_res = {"skipped": "layer checkpointing uses plain eager"}
    else:
        try:
            comp_res = bench_one(m, z, pos, batch, use_compile=True)
        except Exception as e:
            comp_res = {"error": str(e)[:180]}

    return {
        "n_atoms": int(len(z)),
        "params": n_params,
        "plain": plain_res,
        "torch_compile": comp_res,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--worker", nargs=2, metavar=("SYS", "LABEL"), default=None)
    args = parser.parse_args()

    archs = [
        ("painn_6l", False),
        ("equign_4l", False),
        ("equign_4l_ckpt", True),
        ("torchmd_et_6l", False),
        ("tensornet_2l", False),
    ]
    pdb_map = dict(PDBS)
    ckpt_map = dict(archs)

    if args.worker:
        sys_name, label = args.worker
        res = profile_single(sys_name, pdb_map[sys_name], label, ckpt_map[label])
        print("__JSON_RESULT__" + json.dumps(res), flush=True)
        return

    results = {"systems": {}}
    if os.path.exists(OUT_JSON):
        with open(OUT_JSON) as f:
            results = json.load(f)

    for sys_name, fname in PDBS:
        if sys_name not in results["systems"]:
            zs, _ = read_pdb_first_model(os.path.join(SYS_DIR, fname))
            results["systems"][sys_name] = {"n_atoms": int(len(zs)), "modes": {}}
        for label, ckpt in archs:
            if label == "equign_4l_ckpt" and sys_name not in ("dhfr", "factorIX"):
                continue
            if label in results["systems"][sys_name]["modes"]:
                continue
            proc = subprocess.run(
                [sys.executable, os.path.abspath(__file__), "--worker", sys_name, label],
                capture_output=True, text=True,
            )
            parsed = None
            for ln in proc.stdout.splitlines():
                if ln.startswith("__JSON_RESULT__"):
                    parsed = json.loads(ln[len("__JSON_RESULT__"):])
            if parsed is None:
                parsed = {"params": 0, "plain": {"error": f"Worker crashed rc={proc.returncode}"}, "torch_compile": {"error": proc.stderr[-240:]}}
            results["systems"][sys_name]["n_atoms"] = parsed.pop("n_atoms", results["systems"][sys_name]["n_atoms"])
            results["systems"][sys_name]["modes"][label] = parsed
            with open(OUT_JSON, "w") as f:
                json.dump(results, f, indent=2)
            print(f"{sys_name} | {label}: plain={parsed['plain']} | compile={parsed['torch_compile']}", flush=True)

    print("Saved ->", OUT_JSON, flush=True)


if __name__ == "__main__":
    main()
