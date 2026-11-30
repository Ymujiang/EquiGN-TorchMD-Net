import torch
from torch import nn, Tensor
from torchmdnet.models.model import TorchMD_Net, create_model
from torchmdnet.models.output_modules import Scalar
from torchmdnet.models.utils import (
    CosineCutoff,
    ExpNormalSmearing,
    OptimizedDistance,
    scatter,
)


class PaiNNInteraction(nn.Module):
    """Standard PaiNN interaction + mixing block (Schutt et al., ICML 2021)."""

    def __init__(self, hidden_channels: int, num_rbf: int, cutoff_upper: float):
        super().__init__()
        self.hidden_channels = hidden_channels
        self.cutoff = CosineCutoff(0.0, cutoff_upper)
        self.scalar_mlp = nn.Sequential(
            nn.Linear(hidden_channels, hidden_channels),
            nn.SiLU(),
            nn.Linear(hidden_channels, 3 * hidden_channels),
        )
        self.rbf_proj = nn.Linear(num_rbf, 3 * hidden_channels)
        self.vec_u = nn.Linear(hidden_channels, hidden_channels, bias=False)
        self.vec_v = nn.Linear(hidden_channels, hidden_channels, bias=False)
        self.update_mlp = nn.Sequential(
            nn.Linear(2 * hidden_channels, hidden_channels),
            nn.SiLU(),
            nn.Linear(hidden_channels, 3 * hidden_channels),
        )
        self.reset_parameters()

    def reset_parameters(self):
        for seq in (self.scalar_mlp, self.update_mlp):
            for m in seq:
                if isinstance(m, nn.Linear):
                    nn.init.xavier_uniform_(m.weight)
                    nn.init.zeros_(m.bias)
        nn.init.xavier_uniform_(self.rbf_proj.weight)
        nn.init.zeros_(self.rbf_proj.bias)
        nn.init.xavier_uniform_(self.vec_u.weight)
        nn.init.xavier_uniform_(self.vec_v.weight)

    def forward(
        self,
        s: Tensor,
        v: Tensor,
        edge_index: Tensor,
        edge_weight: Tensor,
        r_hat: Tensor,
        edge_attr: Tensor,
        n_atoms: int,
    ):
        # Message phase (purely radial filter conditioned on neighbor scalars)
        phi = self.scalar_mlp(s)
        W = self.rbf_proj(edge_attr) * self.cutoff(edge_weight).unsqueeze(-1)
        phi_j = phi.index_select(0, edge_index[1]) * W
        ds_j, dvv, dvr = torch.split(phi_j, self.hidden_channels, dim=-1)

        v_j = v.index_select(0, edge_index[1])
        dv_edge = v_j * dvv.unsqueeze(-1) + r_hat.unsqueeze(-2) * dvr.unsqueeze(-1)

        s = s + scatter(ds_j, edge_index[0], dim=0, dim_size=n_atoms, reduce="add")
        v = v + scatter(dv_edge, edge_index[0], dim=0, dim_size=n_atoms, reduce="add")

        # Update phase (local scalar-vector mixing)
        uv = self.vec_u(v.transpose(-1, -2)).transpose(-1, -2)
        vv = self.vec_v(v.transpose(-1, -2)).transpose(-1, -2)
        v_norm = torch.sqrt((vv * vv).sum(dim=-1) + 1e-8) - 1e-4
        upd = self.update_mlp(torch.cat([s, v_norm], dim=-1))
        a_vv, a_sv, a_ss = torch.split(upd, self.hidden_channels, dim=-1)

        v = v + uv * a_vv.unsqueeze(-1)
        s = s + a_ss + a_sv * (uv * vv).sum(dim=-1)
        return s, v


class PaiNNRep(nn.Module):
    """6-layer PaiNN representation inside TorchMD-Net's OptimizedDistance + ExpNormal harness."""

    def __init__(
        self,
        hidden_channels: int = 128,
        num_layers: int = 6,
        num_rbf: int = 50,
        cutoff_upper: float = 5.0,
        max_z: int = 100,
        max_num_neighbors: int = 32,
    ):
        super().__init__()
        self.hidden_channels = hidden_channels
        self.num_layers = num_layers
        self.embedding = nn.Embedding(max_z, hidden_channels)
        self.distance = OptimizedDistance(
            0.0,
            cutoff_upper,
            max_num_pairs=-max_num_neighbors,
            long_edge_index=True,
            return_vecs=True,
        )
        self.distance_expansion = ExpNormalSmearing(
            0.0, cutoff_upper, num_rbf, trainable=True
        )
        self.interactions = nn.ModuleList(
            [PaiNNInteraction(hidden_channels, num_rbf, cutoff_upper) for _ in range(num_layers)]
        )
        self.reset_parameters()

    def reset_parameters(self):
        self.embedding.reset_parameters()
        self.distance_expansion.reset_parameters()
        for blk in self.interactions:
            blk.reset_parameters()

    def forward(self, z: Tensor, pos: Tensor, batch: Tensor, box=None, s=None, q=None):
        x = self.embedding(z)
        edge_index, edge_weight, edge_vec = self.distance(pos, batch, box)
        assert edge_vec is not None
        edge_attr = self.distance_expansion(edge_weight)
        r_hat = edge_vec / (edge_weight.unsqueeze(-1) + 1e-8)
        v = torch.zeros((z.shape[0], self.hidden_channels, 3), dtype=x.dtype, device=x.device)
        for blk in self.interactions:
            x, v = blk(x, v, edge_index, edge_weight, r_hat, edge_attr, z.shape[0])
        return x, None, z, pos, batch


def build_framework_model(
    arch_key: str,
    device: torch.device,
    std_val: float = 1.0,
    max_num_neighbors: int = 32,
    wt_baseline: str = "/home/ymujdb/repos/torchmd_gn_wt_baseline",
    wt_best: str = "/home/ymujdb/repos/torchmd_gn_wt_best",
    layer_checkpointing: bool = False,
):
    """Instantiate any TorchMD-Net 2.0 baseline, PaiNN-6L, or EquiGN variant cleanly."""
    import sys

    std_t = torch.tensor(float(std_val), dtype=torch.float32)

    if arch_key in ("painn_6l", "painn_6l_128"):
        rep = PaiNNRep(
            hidden_channels=128,
            num_layers=6,
            num_rbf=50,
            cutoff_upper=5.0,
            max_z=100,
            max_num_neighbors=max_num_neighbors,
        )
        out = Scalar(128, activation="silu", reduce_op="add", dtype=torch.float32)
        return TorchMD_Net(rep, out, std=std_t, derivative=True, dtype=torch.float32).to(device)

    use_wt = wt_baseline if arch_key in ("canonical_h128", "matched_h228", "torchmd_et_6l", "tensornet_2l") else wt_best
    if use_wt in sys.path:
        sys.path.remove(use_wt)
    sys.path.insert(0, use_wt)
    for k in list(sys.modules):
        if k.startswith("torchmdnet"):
            del sys.modules[k]
    from torchmdnet.models.model import create_model as cm

    base = dict(
        num_rbf=50,
        rbf_type="expnorm",
        trainable_rbf=True,
        activation="silu",
        neighbor_embedding=True,
        cutoff_lower=0.0,
        cutoff_upper=5.0,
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
        attn_activation="silu",
        num_heads=8,
        distance_influence="both",
        equivariance_invariance_group="O(3)",
        static_shapes=False,
    )
    if arch_key == "canonical_h128":
        args = {**base, "model": "graph-network", "num_layers": 6, "embedding_dimension": 128}
    elif arch_key == "matched_h228":
        args = {**base, "model": "graph-network", "num_layers": 6, "embedding_dimension": 228}
    elif arch_key == "equign_h128":
        args = {**base, "model": "graph-network", "num_layers": 6, "embedding_dimension": 128}
    elif arch_key == "equign_4l":
        args = {**base, "model": "graph-network", "num_layers": 4, "embedding_dimension": 128}
    elif arch_key == "torchmd_et_6l":
        args = {**base, "model": "equivariant-transformer", "num_layers": 6, "embedding_dimension": 128}
    elif arch_key == "tensornet_2l":
        args = {**base, "model": "tensornet", "num_layers": 2, "embedding_dimension": 128}
    else:
        raise ValueError(f"Unknown arch_key: {arch_key}")

    m = cm(args, std=std_t).to(device)
    if layer_checkpointing and hasattr(m.representation_model, "layer_checkpointing"):
        m.representation_model.layer_checkpointing = True
    return m
