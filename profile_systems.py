import argparse
import os
import sys
import torch

REPO_ROOT = os.path.dirname(os.path.abspath(__file__))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)
SCRIPTS_DIR = os.path.join(REPO_ROOT, "scripts")
if SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, SCRIPTS_DIR)

import exp6_gn_hw as hw
from evaluate import build_equign


def main():
    parser = argparse.ArgumentParser(description="Profile EquiGN latency and peak VRAM across Table 2 benchmark PDB systems.")
    parser.add_argument("--system", type=str, default="chignolin", choices=["alanine_dipeptide", "testosterone", "chignolin", "dhfr", "factorIX"])
    parser.add_argument("--layer_checkpointing", action="store_true")
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--iters", type=int, default=40)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    pdb_path = os.path.join(REPO_ROOT, "benchmarks", "systems", f"{args.system}.pdb")
    zs, coords = hw.read_pdb_first_model(pdb_path)
    z = torch.tensor(zs, dtype=torch.long, device=device)
    pos = torch.tensor(coords, dtype=torch.float32, device=device)
    batch = torch.zeros(len(z), dtype=torch.long, device=device)

    model = build_equign(hidden_channels=128, max_num_neighbors=128, layer_checkpointing=args.layer_checkpointing).to(device)
    res = hw.bench_one(model, z, pos, batch, use_compile=args.compile, n_warmup=5, n_iter=args.iters)
    print(f"System={args.system} ({len(z)} atoms) | ckpt={args.layer_checkpointing} | compile={args.compile}: {res}")


if __name__ == "__main__":
    main()
