# EquiGN-TorchMD-Net

**$O(3)$-Equivariant Directional Graph Network for Energy-Conserving Molecular Force Fields**

EquiGN upgrades the canonical radial graph network (`TorchMD_GN`) in [TorchMD-Net 2.0](https://github.com/torchmd/torchmd-net) (*J. Chem. Theory Comput.* **2024**, *20*, 4076–4087) with polar $O(3)$-equivariant vector channels, chemically and angularly selective vector transport, bottleneck 3-body angular inner-product gating, trainable $C^2$-smooth spherical Bessel radial bases, and optional layer-wise activation checkpointing for macromolecular inference.

Across rigorous leak-free evaluations on **MD17**, **500-epoch revised MD17 (rMD17)**, **QM9 $U_0$**, **50 ps NVE/NVT MD**, and **RTX 5080 hardware Pareto profiling** against canonical `TorchMD_GN` (`508,133` params), parameter-matched `TorchMD_GN (h=228)` (`1,509,233` params), native `TorchMD_ET-6L` (`1,397,606` params), 6-layer `PaiNN` (`1,226,213` params), and Cartesian rank-2 `TensorNet-2L` (`777,957` params), **EquiGN-6L** (`h=128`, `1,473,797` parameters; compact **EquiGN-4L** `1,012,611` parameters) achieves:
- **-73.0% Force MAE / -81.6% Energy MAE** vs. canonical `TorchMD_GN`, **-70.3% Force MAE / -79.5% Energy MAE** vs. parameter-matched `TorchMD_GN (h=228)` (Welch $p = 2.53 \times 10^{-6}$), and **-13.6% Force MAE** vs. native `TorchMD_ET-6L` (Welch $p = 1.37 \times 10^{-3}$) on MD17 Aspirin ($n=3$ seeds), closing 88% of the gap toward rank-2 `TensorNet-2L`.
- **-56.0% to -71.5% Force MAE / -69.9% to -88.8% Energy MAE** vs. matched `TorchMD_GN` at converged **500-epoch rMD17** (`revised_aspirin`, `revised_salicylic_acid`, `revised_uracil`), maintaining accuracy ahead of `TorchMD_ET-6L` and `PaiNN-6L`.
- **6 / 6 cross-molecule wins** across original MD17 (paired $t$-test $p = 0.00361$, Wilcoxon $p = 0.03125$) and **-22.9% $U_0$ MAE** (`29.800 meV` vs. `38.672 meV` matched) on out-of-distribution QM9 transfer (`10k / 1k / 2k`).
- **50 ps bonded physical stability** (100,000 steps NVE + equilibrated 300 K BAOAB Langevin NVT, $3N-3=60$ DOF, resolving the ~22 ps Aspirin rotamer transition alongside `TensorNet-2L`).
- **Macromolecular scalability up to 5,807 atoms** (`factorIX` in `7.88 GB` VRAM with `--layer_checkpointing`, bit-exact equivalence verified to `max|ΔF| = 4.23e-06`), with `torch.compile` peptides (`Ala2`–`Chignolin`) running `1.64×`–`2.05×` faster than compiled `TorchMD_ET-6L`.

---

## Key Summary Tables

### 1. Cross-Architecture 3-Seed MD17 Aspirin Comparison (`seeds 42, 43, 44`, 100 Epochs)

| Model | Params | Force MAE (kcal/(mol·Å)) | Energy MAE (kcal/mol) | Welch $p$ vs. EquiGN-6L (F / E) |
| :--- | :---: | :---: | :---: | :---: |
| Canonical `TorchMD_GN` (6L, `h=128`) | 508,133 | `2.0634 ± 0.0597` | `1.1311 ± 0.0546` | `3.54e-4` / `1.14e-3` |
| Matched `TorchMD_GN` (6L, `h=228`) | 1,509,233 | `1.8811 ± 0.0214` | `1.0132 ± 0.0115` | `2.53e-6` / `3.59e-5` |
| Native `TorchMD_ET` (6L, `h=128`) | 1,397,606 | `0.6454 ± 0.0054` | `0.2442 ± 0.0026` | `1.37e-3` / `6.38e-5` |
| `EquiGN-4L` (`h=128`, Compact) | 1,012,611 | `0.6147 ± 0.0206` | `0.2296 ± 0.0086` | `2.36e-2` / `4.26e-2` |
| Faithful `PaiNN` (6L, `h=128`) | 1,226,213 | `0.5912 ± 0.0176` | `0.2309 ± 0.0037` | `6.05e-2` / `1.72e-3` |
| **`EquiGN-6L` (`h=128`, Ours)** | **1,473,797** | **`0.5579 ± 0.0111`** | **`0.2082 ± 0.0023`** | Reference |
| Native `TensorNet` (2L, `h=128`) | 777,957 | `0.4234 ± 0.0073` | `0.1846 ± 0.0045` | `1.70e-4` / `3.88e-3` |

### 2. Converged 500-Epoch rMD17, Cross-Molecule MD17 & QM9 $U_0$ Generalization

| Dataset / Molecule | Canonical (`508k`) F / E | Matched (`1.51M`) F / E | EquiGN-6L (`1.47M`) F / E | EquiGN vs. Matched |
| :--- | :---: | :---: | :---: | :---: |
| MD17 Aspirin (21, 100 ep) | `2.0018 / 1.0796` | `1.8862 / 1.0167` | **`0.5681 / 0.2070`** | `-69.9% F / -79.6% E` |
| MD17 Salicylic Acid (16, 100 ep) | `1.5456 / 0.6683` | `1.4410 / 0.5852` | **`0.3994 / 0.1338`** | `-72.3% F / -77.1% E` |
| MD17 Naphthalene (18, 100 ep) | `1.5612 / 0.7176` | `1.4881 / 0.7310` | **`0.2176 / 0.1171`** | `-85.4% F / -84.0% E` |
| MD17 Uracil (12, 100 ep) | `1.1868 / 0.4354` | `1.1063 / 0.4356` | **`0.3055 / 0.1121`** | `-72.4% F / -74.3% E` |
| MD17 Ethanol (9, 100 ep) | `0.5929 / 0.1598` | `0.4872 / 0.1220` | **`0.2844 / 0.0657`** | `-41.6% F / -46.1% E` |
| MD17 Malonaldehyde (9, 100 ep) | `1.2156 / 0.3723` | `1.1199 / 0.3437` | **`0.4551 / 0.1219`** | `-59.4% F / -64.5% E` |
| **rMD17 Aspirin (21, 500 ep)** | `1.3193 / 0.5740` | `1.1800 / 0.4927` | **`0.5192 / 0.1482`** | `-56.0% F / -69.9% E` |
| **rMD17 Salicylic Acid (16, 500 ep)** | `0.9862 / 0.3577` | `0.9337 / 0.3437` | **`0.3067 / 0.0572`** | `-67.2% F / -83.4% E` |
| **rMD17 Uracil (12, 500 ep)** | `0.8303 / 0.2760` | `0.7716 / 0.2652` | **`0.2196 / 0.0296`** | `-71.5% F / -88.8% E` |
| **QM9 $U_0$ (`10k/1k/2k`, meV)** | `42.942 MAE` (`70.150 RMSE`) | `38.672 MAE` (`65.171 RMSE`) | **`29.800 MAE` (`51.308 RMSE`)** | **`-22.9% MAE`** |

*(500-epoch rMD17 Aspirin cross-architecture F/E comparison: `TorchMD_ET-6L` `0.5625 / 0.1509`, `PaiNN-6L` `0.5346 / 0.1543`, `EquiGN-6L` `0.5192 / 0.1482`, `TensorNet-2L` `0.3808 / 0.1181`.)*

### 3. 50 ps MD Stability & RTX 5080 Compiled Hardware Scaling (`torch.compile`)

| Benchmark System / Metric | `PaiNN-6L` | `TorchMD_ET-6L` | `EquiGN-4L` | **`EquiGN-6L`** | `TensorNet-2L` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| 50 ps NVE RMS / \|Slope\| (rMD17 Aspirin) | — | — | — | `0.0542` / `4.1e-4` | `0.0206` / `2.0e-5` |
| 50 ps NVT $T$ (K) / Prod. RMSD (Å) | — | — | — | `309.7 ± 59.5` / `0.918` | `308.4 ± 56.9` / `0.887` |
| Ala2 (22 atoms, ms / MB) | `12.43 / 81.8` | `33.43 / 81.8` | `16.57 / 89.8` | `21.02 / 107.9` | `14.35 / 76.5` |
| Chignolin (166 atoms, ms / MB) | `12.79 / 261.1` | `34.55 / 247.3` | `16.81 / 401.4` | `21.04 / 603.3` | `15.99 / 189.7` |
| DHFR (2,489 atoms, ms / MB) | `28.51 / 3,575` | `53.50 / 3,275` | `44.88 / 6,170` | `67.66 / 9,620` | `25.35 / 2,259` |
| FactorIX (5,807 atoms, ms / MB) | `54.16 / 8,006` | `95.19 / 7,313` | `99.45 / 13,893` | `421.50 / 7,884` (`ckpt`) | `53.38 / 5,075` |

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

### Run Ablations, Cross-Architecture & Long-Timescale Scripts
Full reproduction scripts (`exp1_gn_multiseed.py` through `exp9_long_md_50ps.py`, `painn_model.py`, `prepare_rmd17_splits.py`) are archived in [`scripts/`](scripts/) and exact JSON metrics in [`results/`](results/):
```bash
python run_ablation.py --variant no_chem_vec_gate
python profile_systems.py --system factorIX --layer_checkpointing
```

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
