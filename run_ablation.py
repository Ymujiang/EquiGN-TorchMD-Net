import argparse
import os
import sys

REPO_ROOT = os.path.dirname(os.path.abspath(__file__))
SCRIPTS_DIR = os.path.join(REPO_ROOT, "scripts")
if SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, SCRIPTS_DIR)
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import torch
import exp3_gn_ablations as abl


def main():
    parser = argparse.ArgumentParser(description="Run single or full EquiGN ablation variant on frozen MD17 Aspirin.")
    parser.add_argument(
        "--variant",
        type=str,
        default="all",
        choices=["all", "full_equign", "no_bessel_rbf", "no_angular_gate", "no_ctx_gate", "no_chem_vec_gate", "no_painn_mix", "no_extra_head", "no_vec_track"],
    )
    parser.add_argument("--split", type=str, default=os.path.join(REPO_ROOT, "data", "md17_aspirin_split.pt"))
    args = parser.parse_args()

    abl.BEST_WT = REPO_ROOT
    abl.DATA_PATH = args.split
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    split = torch.load(args.split, weights_only=False)

    if args.variant == "all":
        for v in ["no_bessel_rbf", "no_angular_gate", "no_ctx_gate", "no_chem_vec_gate", "no_painn_mix", "no_extra_head", "no_vec_track"]:
            abl.run_variant(v, split, device)
    else:
        abl.run_variant(args.variant, split, device)


if __name__ == "__main__":
    main()
