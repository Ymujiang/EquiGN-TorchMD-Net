# EquiGN-TorchMD-Net

**$O(3)$-Equivariant Directional Graph Network for Energy-Conserving Molecular Force Fields**

EquiGN upgrades the canonical radial graph network (`TorchMD_GN`) in [TorchMD-Net 2.0](https://github.com/torchmd/torchmd-net) (*J. Chem. Theory Comput.* **2024**, *20*, 4076–4087) with polar $O(3)$-equivariant vector channels, chemically selective vector transport, bottleneck 3-body angular inner-product gating, trainable $C^2$-smooth spherical Bessel radial bases, and optional layer-wise activation checkpointing for macromolecular inference.

Across rigorous leak-free evaluations on **MD17** and **QM9 $U_0$** against both the canonical baseline (`508,133` parameters) and a width-matched parameter-parity control (`TorchMD_GN` widened to `h=228`, `1,509,233` parameters), **EquiGN** (`h=128`, `1,473,803` parameters — strictly fewer parameters than the matched control) achieves:
- **-73.0% Force MAE / -81.6% Energy MAE** vs. canonical `TorchMD_GN` and **-70.3% Force MAE / -79.5% Energy MAE** vs. parameter-matched `TorchMD_GN (h=228)` on MD17 Aspirin ($n=3$ seeds, Welch $p = 2.53 \times 10^{-6}$).
- **6 / 6 cross-molecule wins** across MD17 (`aspirin`, `salicylic_acid`, `naphthalene`, `uracil`, `ethanol`, `malonaldehyde`), paired $t$-test $p = 0.0036$ and Wilcoxon $p = 0.03125$ vs. parameter-matched control.
- **-22.9% $U_0$ MAE** (`29.800 meV` vs. `38.672 meV` matched and `42.942 meV` canonical) on out-of-distribution cross-dataset QM9 transfer (`10k / 1k / 2k`).
- **Lowest NVE energy drift** (`0.0282 kcal/mol` RMS over 5 ps / 10,000 steps) and tightest 300 K NVT conformational stability (`0.564 Å` RMSD).
- **Macromolecular scalability up to 5,807 atoms** (`factorIX` in `7.88 GB` VRAM with `--layer_checkpointing`, bit-exact equivalence verified to `max|ΔF| = 4.23e-06`).

---

## Key Summary Tables

### 1. MD17 Aspirin Parameter-Parity Control ($n=3$ Seeds: `42, 43, 44`, 100 Epochs)

| Model | Params | Force MAE (kcal/(mol·Å)) | Energy MAE (kcal/mol) | Welch $p$ vs. EquiGN (Force) |
| :--- | :---: | :---: | :---: | :---: |
| Canonical `TorchMD_GN` (`h=128`) | 508,133 | `2.0634 ± 0.0597` | `1.1311 ± 0.0546` | `3.54e-4` |
| Matched `TorchMD_GN` (`h=228`) | 1,509,233 | `1.8811 ± 0.0214` | `1.0132 ± 0.0115` | `2.53e-6` |
| **EquiGN (`h=128`, Ours)** | **1,473,803** | **`0.5579 ± 0.0111`** | **`0.2082 ± 0.0023`** | — |

### 2. Cross-Molecule MD17 & QM9 $U_0$ Generalization

| Dataset / Molecule | Canonical (`508k`) F / E | Matched (`1.51M`) F / E | EquiGN (`1.47M`) F / E | EquiGN vs. Matched |
| :--- | :---: | :---: | :---: | :---: |
| Aspirin (21 atoms) | `2.0018 / 1.0796` | `1.8862 / 1.0167` | **`0.5681 / 0.2070`** | `-69.9% F / -79.6% E` |
| Salicylic Acid (16 atoms) | `1.5456 / 0.6683` | `1.4410 / 0.5852` | **`0.3994 / 0.1338`** | `-72.3% F / -77.1% E` |
| Naphthalene (18 atoms) | `1.5612 / 0.7176` | `1.4881 / 0.7310` | **`0.2176 / 0.1171`** | `-85.4% F / -84.0% E` |
| Uracil (12 atoms) | `1.1868 / 0.4354` | `1.1063 / 0.4356` | **`0.3055 / 0.1121`** | `-72.4% F / -74.3% E` |
| Ethanol (9 atoms) | `0.5929 / 0.1598` | `0.4872 / 0.1220` | **`0.2844 / 0.0657`** | `-41.6% F / -46.1% E` |
| Malonaldehyde (9 atoms) | `1.2156 / 0.3723` | `1.1199 / 0.3437` | **`0.4551 / 0.1219`** | `-59.4% F / -64.5% E` |
| **QM9 $U_0$ (`10k/1k/2k`, meV)** | `42.942 MAE` (`70.150 RMSE`) | `38.672 MAE` (`65.171 RMSE`) | **`29.800 MAE` (`51.308 RMSE`)** | **`-22.9% MAE`** |

---

## Installation & Quick Verification

```bash
git clone https://github.com/Ymujiang/EquiGN-TorchMD-Net.git
cd EquiGN-TorchMD-Net
pip install -r requirements.txt
pip install -e . --no-build-isolation
```

### Run Symmetry, $C^2$ Autograd, Layer Checkpointing & TorchScript Tests
```bash
pytest -q tests/test_equign_symmetries.py
pytest -q tests/test_model.py -k "graph and torchscript and cpu"
```

### Print Parameter Ledger & Evaluate Bundled Checkpoint
```bash
python evaluate.py --list_params
python evaluate.py --checkpoint checkpoints/aspirin_equign_h128_ep100_s42.pt --split data/md17_aspirin_split.pt
```

### Run Ablations & Macromolecular Profiling
```bash
python run_ablation.py --variant no_chem_vec_gate
python profile_systems.py --system factorIX --layer_checkpointing
```

Full Stage-2 reproduction scripts (`exp1_gn_multiseed.py` through `exp6_gn_hw.py`) are archived in [`scripts/`](scripts/) and exact JSON metrics in [`results/`](results/).

---

## License & Citation

Released under the [MIT License](LICENSE). Built upon [TorchMD-Net 2.0](https://github.com/torchmd/torchmd-net).

```bibtex
@article{pelaez2024torchmdnet2,
  title={TorchMD-Net 2.0: Fast Neural Network Potentials for Molecular Simulations},
  author={Pel{\'a}ez, Ra{\'u}l P. and Simeon, Guillem and Galvelis, Raimondas and Mirarchi, Antonio and Eastman, Peter and Doerr, Stefan and Th{\"o}lke, Philipp and Markland, Thomas E. and De Fabritiis, Gianni},
  journal={Journal of Chemical Theory and Computation},
  volume={20},
  number={10},
  pages={4076--4087},
  year={2024},
  doi={10.1021/acs.jctc.4c00253}
}
```
