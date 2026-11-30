import argparse
import os
import sys
import torch

REPO_ROOT = os.path.dirname(os.path.abspath(__file__))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from torchmdnet.models.model import create_model


def build_equign(hidden_channels=128, num_layers=6, cutoff_upper=5.0, max_num_neighbors=32, std_val=1.0, layer_checkpointing=False):
    args = dict(
        model="graph-network",
        num_layers=num_layers,
        embedding_dimension=hidden_channels,
        num_filters=hidden_channels,
        num_rbf=50,
        rbf_type="expnorm",
        trainable_rbf=True,
        activation="silu",
        neighbor_embedding=True,
        cutoff_lower=0.0,
        cutoff_upper=cutoff_upper,
        max_z=100,
        max_num_neighbors=max_num_neighbors,
        aggr="add",
        derivative=True,
        output_model="Scalar",
        reduce_op="add",
        prior_model=None,
        atom_filter=-1,
        precision=32,
        box_vecs=None,
        charge=False,
        spin=False,
    )
    model = create_model(args, std=torch.tensor(float(std_val), dtype=torch.float32))
    model.representation_model.layer_checkpointing = layer_checkpointing
    return model


def list_parameters(model):
    total = 0
    print(f"{'Parameter Name':<55} {'Shape':<22} {'Count':>10}")
    print("-" * 90)
    for name, param in model.named_parameters():
        if param.requires_grad:
            cnt = param.numel()
            total += cnt
            print(f"{name:<55} {str(list(param.shape)):<22} {cnt:>10,}")
    print("-" * 90)
    print(f"{'Total Trainable Parameters':<78} {total:>10,}")


def evaluate_split(model, split_path, device, batch_size=32):
    split = torch.load(split_path, weights_only=False)
    z_single = split["z"].to(device)
    n_atoms = z_single.shape[0]
    pos_all = split["test_pos"].to(device)
    y_all = split["test_y"].to(device)
    f_all = split["test_neg_dy"].to(device)

    model.eval()
    e_ae_sum, f_ae_sum, f_cnt = 0.0, 0.0, 0
    for st in range(0, pos_all.shape[0], batch_size):
        ed = min(st + batch_size, pos_all.shape[0])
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
    return e_ae_sum / pos_all.shape[0], f_ae_sum / f_cnt


def main():
    parser = argparse.ArgumentParser(description="Evaluate EquiGN-TorchMD-Net checkpoint or print parameter ledger.")
    parser.add_argument("--list_params", action="store_true", help="Print parameter breakdown and exit.")
    parser.add_argument("--checkpoint", type=str, default=os.path.join(REPO_ROOT, "checkpoints", "aspirin_equign_h128_ep100_s42.pt"))
    parser.add_argument("--split", type=str, default=os.path.join(REPO_ROOT, "data", "md17_aspirin_split.pt"))
    parser.add_argument("--hidden_channels", type=int, default=128)
    parser.add_argument("--layer_checkpointing", action="store_true")
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()

    device = torch.device("cpu" if args.cpu or not torch.cuda.is_available() else "cuda")
    split = torch.load(args.split, weights_only=False)
    tr_std = float(split["train_y"].std().item())
    model = build_equign(hidden_channels=args.hidden_channels, std_val=tr_std, layer_checkpointing=args.layer_checkpointing).to(device)

    if args.list_params:
        list_parameters(model)
        return

    state = torch.load(args.checkpoint, map_location=device, weights_only=False)
    state = {k: v for k, v in state.items() if not k.endswith(".scale_ang")}
    model.load_state_dict(state, strict=True)
    e_mae, f_mae = evaluate_split(model, args.split, device)
    print(f"Checkpoint: {args.checkpoint}")
    print(f"Split:      {args.split}")
    print(f"Test_Energy_MAE: {e_mae:.4f} kcal/mol")
    print(f"Test_Force_MAE:  {f_mae:.4f} kcal/(mol*Ang)")


if __name__ == "__main__":
    main()
