import os
import subprocess
import numpy as np
import torch

OUT_DIR = "/home/ymujdb/repos/torchmd_data"
RAW_DIR = "/home/ymujdb/repos/torchmd_data/rmd17_raw"
os.makedirs(RAW_DIR, exist_ok=True)

URLS = {
    "revised_aspirin": ("rmd17_aspirin.npz", "https://ndownloader.figshare.com/files/62265757"),
    "revised_salicylic_acid": ("rmd17_salicylic.npz", "https://ndownloader.figshare.com/files/62265748"),
    "revised_uracil": ("rmd17_uracil.npz", "https://ndownloader.figshare.com/files/62265745"),
}


def main():
    orig = torch.load(os.path.join(OUT_DIR, "md17_aspirin_split.pt"), weights_only=False)
    print(f"Orig MD17 Aspirin reference |std(E)|={float(orig['train_y'].std()):.3f} kcal/mol, mean|F|={float(orig['train_neg_dy'].abs().mean()):.3f} kcal/(mol*A)")

    for key, (fname, url) in URLS.items():
        npz_path = os.path.join(RAW_DIR, fname)
        if os.path.exists(npz_path):
            try:
                _t = np.load(npz_path)
                _t.close()
            except Exception:
                os.remove(npz_path)
        if not os.path.exists(npz_path):
            print(f"Downloading {fname} from {url}...", flush=True)
            subprocess.check_call(["curl", "-fL", "-C", "-", "--retry", "5", "--retry-delay", "2", "-o", npz_path, url])
        data = np.load(npz_path)
        print(f"{key} keys={list(data.keys())}", flush=True)
        z = torch.tensor(data["nuclear_charges"], dtype=torch.long)
        coords = torch.tensor(data["coords"], dtype=torch.float32)
        energies = torch.tensor(data["energies"], dtype=torch.float64)
        forces = torch.tensor(data["forces"], dtype=torch.float32)
        print(f"  N_frames={len(energies)}, N_atoms={len(z)}, raw E std={float(energies.std()):.3f}, mean|F|={float(forces.abs().mean()):.3f}", flush=True)

        rng = np.random.RandomState(42)
        perm = rng.permutation(len(energies))
        tr_idx = perm[:950]
        va_idx = perm[950:1000]
        te_idx = perm[1000:2000]

        y_mean = float(energies[tr_idx].mean().item())
        tr_y = (energies[tr_idx] - y_mean).to(torch.float32).unsqueeze(-1)
        va_y = (energies[va_idx] - y_mean).to(torch.float32).unsqueeze(-1)
        te_y = (energies[te_idx] - y_mean).to(torch.float32).unsqueeze(-1)

        out_obj = {
            "dataset": key,
            "z": z,
            "train_pos": coords[tr_idx],
            "train_y": tr_y,
            "train_neg_dy": forces[tr_idx],
            "val_pos": coords[va_idx],
            "val_y": va_y,
            "val_neg_dy": forces[va_idx],
            "test_pos": coords[te_idx],
            "test_y": te_y,
            "test_neg_dy": forces[te_idx],
            "y_mean": y_mean,
            "seed": 42,
            "source_npz": fname,
        }
        out_path = os.path.join(OUT_DIR, f"{key}_split.pt")
        torch.save(out_obj, out_path)
        print(f"  Saved {out_path}: train_y std={float(tr_y.std()):.3f}, test_neg_dy abs mean={float(forces[te_idx].abs().mean()):.3f}", flush=True)


if __name__ == "__main__":
    main()
