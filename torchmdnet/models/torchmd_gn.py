# Copyright Universitat Pompeu Fabra 2020-2023  https://www.compscience.org
# Distributed under the MIT License.
# (See accompanying file README.md file or copy at http://opensource.org/licenses/MIT)

from typing import Optional, Tuple
import math
import torch
from torch import Tensor, nn
from torchmdnet.models.utils import (
    NeighborEmbedding,
    CosineCutoff,
    OptimizedDistance,
    rbf_class_mapping,
    act_class_mapping,
    scatter,
)


class BesselRBF(nn.Module):
    """Trainable spherical Bessel radial basis (DimeNet-style).

    b_n(r) = sinc(n * pi * r / rc) * env(r) with the C2-smooth polynomial envelope
    env(r) = 1 - 10t^3 + 15t^4 - 6t^5, scaled by a trainable per-frequency weight.
    High-frequency radial modes give sharper d/dr resolution, directly targeting
    force accuracy (forces = -dE/dR).
    """

    def __init__(self, cutoff_upper=5.0, num_rbf=32, dtype=torch.float32):
        super().__init__()
        self.cutoff_upper = cutoff_upper
        self.num_rbf = num_rbf
        self.register_buffer(
            "freqs", math.pi * torch.arange(1, num_rbf + 1, dtype=dtype) / cutoff_upper
        )
        self.register_parameter("w", nn.Parameter(torch.ones(num_rbf, dtype=dtype)))

    def reset_parameters(self):
        self.w.data.fill_(1.0)

    def forward(self, dist):
        d = dist.unsqueeze(-1)
        t = d / self.cutoff_upper
        env = 1.0 - 10.0 * t**3 + 15.0 * t**4 - 6.0 * t**5  # C2 at 0 and rc
        env = env * (d < self.cutoff_upper)
        b = torch.sin(self.freqs * d) / (self.freqs * d + 1e-8)  # normalized sinc, C-inf
        return env * b * self.w


class TorchMD_GN(nn.Module):
    r"""Graph Network architecture.
        Code adapted from https://github.com/rusty1s/pytorch_geometric/blob/d7d8e5e2edada182d820bbb1eec5f016f50db1e0/torch_geometric/nn/models/schnet.py#L38
        and used at
        Machine learning coarse-grained potentials of protein thermodynamics; M. Majewski et al.
        Nature Communications (2023)

        .. math::
            \mathbf{x}^{\prime}_i = \sum_{j \in \mathcal{N}(i)} \mathbf{x}_j \odot
            h_{\mathbf{\Theta}} ( \exp(-\gamma(\mathbf{e}_{j,i} - \mathbf{\mu}))),

        here :math:`h_{\mathbf{\Theta}}` denotes an MLP and
        :math:`\mathbf{e}_{j,i}` denotes the interatomic distances between atoms.


    This function optionally supports periodic boundary conditions with arbitrary triclinic boxes.
    For a given cutoff, :math:`r_c`, the box vectors :math:`\vec{a},\vec{b},\vec{c}` must satisfy
    certain requirements:

    .. math::

      \begin{align*}
      a_y = a_z = b_z &= 0 \\
      a_x, b_y, c_z &\geq 2 r_c \\
      a_x &\geq 2  b_x \\
      a_x &\geq 2  c_x \\
      b_y &\geq 2  c_y
      \end{align*}

    These requirements correspond to a particular rotation of the system and reduced form of the vectors, as well as the requirement that the cutoff be no larger than half the box width.

    Args:
        hidden_channels (int, optional): Hidden embedding size.
            (default: :obj:`128`)
        num_filters (int, optional): The number of filters to use.
            (default: :obj:`128`)
        num_layers (int, optional): The number of interaction blocks.
            (default: :obj:`6`)
        num_rbf (int, optional): The number of radial basis functions :math:`\mu`.
            (default: :obj:`50`)
        rbf_type (string, optional): The type of radial basis function to use.
            (default: :obj:`"expnorm"`)
        trainable_rbf (bool, optional): Whether to train RBF parameters with
            backpropagation. (default: :obj:`True`)
        activation (string, optional): The type of activation function to use.
            (default: :obj:`"silu"`)
        neighbor_embedding (bool, optional): Whether to perform an initial neighbor
            embedding step. (default: :obj:`True`)
        cutoff_lower (float, optional): Lower cutoff distance for interatomic interactions.
            (default: :obj:`0.0`)
        cutoff_upper (float, optional): Upper cutoff distance for interatomic interactions.
            (default: :obj:`5.0`)
        max_z (int, optional): Maximum atomic number. Used for initializing embeddings.
            (default: :obj:`100`)
        max_num_neighbors (int, optional): Maximum number of neighbors to return for a
            given node/atom when constructing the molecular graph during forward passes.
            This attribute is passed to the torch_cluster radius_graph routine keyword
            max_num_neighbors, which normally defaults to 32. Users should set this to
            higher values if they are using higher upper distance cutoffs and expect more
            than 32 neighbors per node/atom. (default: :obj:`32`)
        aggr (str, optional): Aggregation scheme for continuous filter
            convolution ouput. Can be one of 'add', 'mean', or 'max' (see
            https://pytorch-geometric.readthedocs.io/en/latest/notes/create_gnn.html
            for more details). (default: :obj:`"add"`)
        box_vecs (Tensor, optional):
            The vectors defining the periodic box.  This must have shape `(3, 3)`,
            where `box_vectors[0] = a`, `box_vectors[1] = b`, and `box_vectors[2] = c`.
            If this is omitted, periodic boundary conditions are not applied.
            (default: :obj:`None`)

    """

    def __init__(
        self,
        hidden_channels=128,
        num_filters=128,
        num_layers=6,
        num_rbf=50,
        rbf_type="expnorm",
        trainable_rbf=True,
        activation="silu",
        neighbor_embedding=True,
        cutoff_lower=0.0,
        cutoff_upper=5.0,
        max_z=100,
        max_num_neighbors=32,
        aggr="add",
        dtype=torch.float32,
        box_vecs=None,
        layer_checkpointing: bool = False,
    ):
        super(TorchMD_GN, self).__init__()

        assert rbf_type in rbf_class_mapping, (
            f'Unknown RBF type "{rbf_type}". '
            f'Choose from {", ".join(rbf_class_mapping.keys())}.'
        )
        assert activation in act_class_mapping, (
            f'Unknown activation function "{activation}". '
            f'Choose from {", ".join(act_class_mapping.keys())}.'
        )
        assert aggr in [
            "add",
            "mean",
            "max",
        ], 'Argument aggr must be one of: "add", "mean", or "max"'

        self.hidden_channels = hidden_channels
        self.num_filters = num_filters
        self.num_layers = num_layers
        self.num_rbf = num_rbf
        self.rbf_type = rbf_type
        self.trainable_rbf = trainable_rbf
        self.activation = activation
        self.neighbor_embedding = neighbor_embedding
        self.cutoff_lower = cutoff_lower
        self.cutoff_upper = cutoff_upper
        self.max_z = max_z
        self.aggr = aggr
        self.layer_checkpointing = layer_checkpointing

        act_class = act_class_mapping[activation]

        self.embedding = nn.Embedding(self.max_z, hidden_channels, dtype=dtype)

        self.distance = OptimizedDistance(
            cutoff_lower,
            cutoff_upper,
            max_num_pairs=-max_num_neighbors,
            box=box_vecs,
            long_edge_index=True,
            return_vecs=True,  # edge displacement vectors for the vector channels
        )

        self.distance_expansion = rbf_class_mapping[rbf_type](
            cutoff_lower, cutoff_upper, num_rbf, trainable_rbf, dtype=dtype
        )
        self.bessel_expansion = BesselRBF(
            cutoff_upper, num_rbf=max(16, num_rbf // 2), dtype=dtype
        )
        self.inv_powers = 4
        self.neighbor_embedding = (
            NeighborEmbedding(
                hidden_channels,
                num_rbf,
                cutoff_lower,
                cutoff_upper,
                self.max_z,
                dtype=dtype,
            )
            if neighbor_embedding
            else None
        )

        self.interactions = nn.ModuleList()
        for _ in range(num_layers):
            block = InteractionBlock(
                hidden_channels,
                num_rbf,
                num_filters,
                act_class,
                cutoff_lower,
                cutoff_upper,
                aggr=self.aggr,
                dtype=dtype,
                num_rbf_in=self.num_rbf + self.bessel_expansion.num_rbf + self.inv_powers,
            )
            self.interactions.append(block)

        # second per-atom energy readout fusing smooth LayerNorm(x) + invariant
        # vector norms. model.py (TorchMD_Net) adds `representation_model.extra_energy`
        # after the Scalar output MLP; default init, C2-smooth and O(3)-invariant.
        self.extra_energy = torch.jit.Attribute(None, Optional[Tensor])
        self.final_norm = nn.LayerNorm(hidden_channels, dtype=dtype)
        self.energy_head = nn.Sequential(
            nn.Linear(2 * hidden_channels, hidden_channels // 2, dtype=dtype),
            nn.SiLU(),
            nn.Linear(hidden_channels // 2, 1, dtype=dtype),
        )

        self.reset_parameters()

    def reset_parameters(self):
        self.embedding.reset_parameters()
        self.distance_expansion.reset_parameters()
        self.bessel_expansion.reset_parameters()
        if self.neighbor_embedding is not None:
            self.neighbor_embedding.reset_parameters()
        for interaction in self.interactions:
            interaction.reset_parameters()
        self.final_norm.reset_parameters()
        for mod in self.energy_head:
            if isinstance(mod, nn.Linear):
                nn.init.xavier_uniform_(mod.weight)
                if mod.bias is not None:
                    mod.bias.data.fill_(0)

    @torch.jit.unused
    def _forward_layer_ckpt(
        self,
        interaction: nn.Module,
        x: Tensor,
        v: Tensor,
        edge_index: Tensor,
        edge_weight: Tensor,
        r_hat: Tensor,
        edge_attr: Tensor,
        n_atoms: int,
    ) -> Tuple[Tensor, Tensor]:
        return torch.utils.checkpoint.checkpoint(
            interaction,
            x,
            v,
            edge_index,
            edge_weight,
            r_hat,
            edge_attr,
            n_atoms,
            use_reentrant=False,
        )

    def forward(
        self,
        z: Tensor,
        pos: Tensor,
        batch: Tensor,
        box: Optional[Tensor] = None,
        s: Optional[Tensor] = None,
        q: Optional[Tensor] = None,
    ) -> Tuple[Tensor, Optional[Tensor], Tensor, Tensor, Tensor]:
        x = self.embedding(z)

        edge_index, edge_weight, edge_vec = self.distance(pos, batch, box)
        edge_attr_0 = self.distance_expansion(edge_weight)
        # dual RBF: expnorm + spherical Bessel + smooth inverse-distance powers
        inv_pow = (1.0 / (edge_weight + 1.0)).unsqueeze(-1) ** torch.arange(
            1, self.inv_powers + 1, dtype=edge_weight.dtype, device=edge_weight.device
        )
        edge_attr = torch.cat(
            [edge_attr_0, self.bessel_expansion(edge_weight), inv_pow], dim=-1
        )

        if self.neighbor_embedding is not None:
            x = self.neighbor_embedding(z, x, edge_index, edge_weight, edge_attr_0)

        # unit vectors along edges (equivariant under O(3), invariant under translation)
        assert edge_vec is not None
        r_hat = edge_vec / (edge_weight.unsqueeze(-1) + 1e-8)

        # per-atom equivariant vector features (PaiNN-style), zero-initialized
        v = torch.zeros(
            (z.shape[0], self.hidden_channels, 3), dtype=x.dtype, device=x.device
        )

        for interaction in self.interactions:
            if self.layer_checkpointing and not torch.jit.is_scripting():
                x, v = self._forward_layer_ckpt(
                    interaction,
                    x,
                    v,
                    edge_index,
                    edge_weight,
                    r_hat,
                    edge_attr,
                    z.shape[0],
                )
            else:
                x, v = interaction(
                    x, v, edge_index, edge_weight, r_hat, edge_attr, n_atoms=z.shape[0]
                )

        # per-atom extra energy: fused LayerNorm(x) + smooth O(3)-invariant
        # vector norms (C2-safe)
        nrm_final = torch.sqrt((v * v).sum(dim=-1) + 1e-8) - 1e-4
        feat = torch.cat([self.final_norm(x), nrm_final], dim=-1)
        self.extra_energy = self.energy_head(feat)  # (N, 1)

        return x, None, z, pos, batch

    def __repr__(self):
        return (
            f"{self.__class__.__name__}("
            f"hidden_channels={self.hidden_channels}, "
            f"num_filters={self.num_filters}, "
            f"num_layers={self.num_layers}, "
            f"num_rbf={self.num_rbf}, "
            f"rbf_type={self.rbf_type}, "
            f"trainable_rbf={self.trainable_rbf}, "
            f"activation={self.activation}, "
            f"neighbor_embedding={self.neighbor_embedding}, "
            f"cutoff_lower={self.cutoff_lower}, "
            f"cutoff_upper={self.cutoff_upper}, "
            f"aggr={self.aggr})"
        )


class InteractionBlock(nn.Module):
    """Interaction block for the TorchMD Graph Network architecture.

    :meta private:
    """

    def __init__(
        self,
        hidden_channels,
        num_rbf,
        num_filters,
        activation,
        cutoff_lower,
        cutoff_upper,
        aggr="add",
        dtype=torch.float32,
        num_rbf_in=None,
    ):
        super(InteractionBlock, self).__init__()
        self.aggr = aggr
        self.hidden_channels = hidden_channels
        if num_rbf_in is None:
            num_rbf_in = num_rbf
        self.num_rbf_in = num_rbf_in
        self.mlp = nn.Sequential(
            nn.Linear(num_rbf_in, 2 * num_filters, dtype=dtype),
            activation(),
            nn.Linear(2 * num_filters, num_filters, dtype=dtype),
        )
        self.conv = CFConv(
            hidden_channels,
            hidden_channels,
            num_filters,
            self.mlp,
            cutoff_lower,
            cutoff_upper,
            aggr=aggr,
            dtype=dtype,
            output_proj=False,
        )
        self.act = activation()
        # pre-normalization + LayerScale residual stabilization
        self.norm = nn.LayerNorm(hidden_channels, dtype=dtype)
        self.gamma = nn.Parameter(torch.tensor(0.5, dtype=dtype))
        # full local PaiNN mixing: [aggr_s, v_norm] -> (ds, dsv, dvv)
        self.mix_net = nn.Sequential(
            nn.Linear(2 * hidden_channels, 64, dtype=dtype),
            activation(),
            nn.Linear(64, 3 * hidden_channels, dtype=dtype),
        )
        # PaiNN-style vector path: vector message filters and a gated vector update
        self.cutoff = CosineCutoff(cutoff_lower, cutoff_upper)
        self.lin_vv = nn.Linear(num_rbf_in, hidden_channels, bias=False, dtype=dtype)
        self.lin_vr = nn.Linear(num_rbf_in, hidden_channels, bias=False, dtype=dtype)
        self.update_v = nn.Linear(hidden_channels, hidden_channels, dtype=dtype)
        # implicit 3-body angular gating (DimeNet-style): invariant inner products
        # <v_i, r_hat>, <v_j, r_hat>, <v_i, v_j> through a small bottleneck MLP
        ang_dim = 32
        self.proj_v = nn.Linear(hidden_channels, ang_dim, bias=False, dtype=dtype)
        self.ang_mlp = nn.Sequential(
            nn.Linear(3 * ang_dim + 1, num_filters, dtype=dtype),
            activation(),
            nn.Linear(num_filters, num_filters, dtype=dtype),
        )
        # factorized O(N) bidirectional center-neighbor context gating
        self.ctx_g = nn.Linear(hidden_channels, hidden_channels, dtype=dtype)
        # full PaiNN-style scalar-vector mixing projections
        self.vec1 = nn.Linear(hidden_channels, hidden_channels, bias=False, dtype=dtype)
        self.vec2 = nn.Linear(hidden_channels, hidden_channels, bias=False, dtype=dtype)

        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.mlp[0].weight)
        self.mlp[0].bias.data.fill_(0)
        nn.init.xavier_uniform_(self.mlp[2].weight)
        self.mlp[2].bias.data.fill_(0)
        self.conv.reset_parameters()
        # standard Xavier inits on the vector paths (rapid convergence within the
        # 100-epoch budget); modulation via 1.0 + tanh(...) keeps gates smooth
        nn.init.xavier_uniform_(self.lin_vv.weight)
        nn.init.xavier_uniform_(self.lin_vr.weight)
        nn.init.xavier_uniform_(self.update_v.weight)
        self.update_v.bias.data.fill_(0.0)
        nn.init.xavier_uniform_(self.proj_v.weight)
        nn.init.xavier_uniform_(self.ang_mlp[0].weight)
        self.ang_mlp[0].bias.data.fill_(0)
        nn.init.xavier_uniform_(self.ang_mlp[2].weight)
        self.ang_mlp[2].bias.data.fill_(0)
        nn.init.xavier_uniform_(self.ctx_g.weight)
        self.ctx_g.bias.data.fill_(0)
        nn.init.xavier_uniform_(self.vec1.weight)
        nn.init.xavier_uniform_(self.vec2.weight)
        nn.init.xavier_uniform_(self.mix_net[0].weight)
        self.mix_net[0].bias.data.fill_(0)
        nn.init.xavier_uniform_(self.mix_net[2].weight)
        self.mix_net[2].weight.data.mul_(0.1)
        self.mix_net[2].bias.data.fill_(0)

    def forward(
        self,
        x: Tensor,
        v: Tensor,
        edge_index: Tensor,
        edge_weight: Tensor,
        r_hat: Tensor,
        edge_attr: Tensor,
        n_atoms: Optional[int] = None,
    ) -> Tuple[Tensor, Tensor]:
        # pre-normalize the scalar stream before message construction
        x_n = self.norm(x)

        # shared angular gate and bidirectional center-neighbor context (O(N))
        C = self.cutoff(edge_weight)
        v_i = v.index_select(0, edge_index[0])
        v_j = v.index_select(0, edge_index[1])
        vp_i = self.proj_v(v_i.transpose(-1, -2)).transpose(-1, -2)  # (E, ang, 3)
        vp_j = self.proj_v(v_j.transpose(-1, -2)).transpose(-1, -2)
        s1 = (vp_i * r_hat.unsqueeze(-2)).sum(-1)   # <v_i, r_hat>
        s2 = (vp_j * r_hat.unsqueeze(-2)).sum(-1)   # <v_j, r_hat>
        s3 = (vp_i * vp_j).sum(-1)                  # <v_i, v_j>
        ang = torch.cat([s1, s2, s3, edge_weight.unsqueeze(-1)], dim=-1)
        ang_g = 1.0 + torch.tanh(self.ang_mlp(ang))
        g_ctx = self.ctx_g(x_n)
        ctx = g_ctx.index_select(0, edge_index[0]) + g_ctx.index_select(0, edge_index[1])

        # scalar message: radial filter gated by angular + context terms
        W_rad = self.conv.net(edge_attr) * C.view(-1, 1)
        W = W_rad * (ang_g + torch.tanh(ctx))
        x_lin = self.conv.lin1(x_n)
        msg = W * x_lin.index_select(0, edge_index[1])
        ds_aggr = scatter(msg, edge_index[0], dim=0, dim_size=n_atoms, reduce=self.aggr)

        # chemically-selective vector transport: filters modulated by neighbor
        # chemical identity (x_lin[j] + ctx) and the 3-body angular gate
        chem = 1.0 + torch.tanh(x_lin.index_select(0, edge_index[1]) + ctx)
        w_vv = self.lin_vv(edge_attr) * C.view(-1, 1) * chem * ang_g
        w_vr = self.lin_vr(edge_attr) * C.view(-1, 1) * chem * ang_g
        msg_v = v_j * w_vv.unsqueeze(-1) + r_hat.unsqueeze(-2) * w_vr.unsqueeze(-1)
        dv = scatter(msg_v, edge_index[0], dim=0, dim_size=n_atoms, reduce=self.aggr)

        # full local PaiNN mixing: [aggr_s, v_norm] -> (ds, dsv, dvv)
        v1 = self.vec1(v.transpose(-1, -2)).transpose(-1, -2)
        v2 = self.vec2(v.transpose(-1, -2)).transpose(-1, -2)
        v_norm = torch.sqrt((v1 * v1).sum(dim=-1) + 1e-8) - 1e-4
        v_dot = (v1 * v2).sum(dim=-1)
        ds_m, dsv, dvv = torch.split(
            self.mix_net(torch.cat([ds_aggr, v_norm], dim=-1)),
            self.hidden_channels, dim=-1,
        )
        x = x + self.gamma * (ds_m + dsv * v_dot)

        # vector update: exactly O(3)-equivariant (vectors are only multiplied by
        # invariant scalars; an additive constant would break equivariance)
        U = 1.0 + torch.tanh(self.update_v(x_n))
        v = (v + dv + dvv.unsqueeze(-1) * v2) * U.unsqueeze(-1)
        return x, v


class CFConv(nn.Module):
    """Continuous-filter convolution layer for the TorchMD Graph Network architecture.

    :meta private:
    """

    def __init__(
        self,
        in_channels,
        out_channels,
        num_filters,
        net,
        cutoff_lower,
        cutoff_upper,
        aggr="add",
        dtype=torch.float32,
        output_proj=True,
    ):
        super(CFConv, self).__init__()
        self.lin1 = nn.Linear(in_channels, num_filters, bias=False, dtype=dtype)
        self.output_proj = output_proj
        self.lin2 = (
            nn.Linear(num_filters, out_channels, bias=True, dtype=dtype)
            if output_proj
            else nn.Identity()
        )
        self.net = net
        self.cutoff = CosineCutoff(cutoff_lower, cutoff_upper)
        self.aggr = aggr
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.lin1.weight)
        if isinstance(self.lin2, nn.Linear):
            nn.init.xavier_uniform_(self.lin2.weight)
            self.lin2.bias.data.fill_(0)

    def forward(
        self,
        x: Tensor,
        edge_index: Tensor,
        edge_weight: Tensor,
        edge_attr: Tensor,
        n_atoms: Optional[int] = None,
    ) -> Tensor:
        C = self.cutoff(edge_weight)
        W = self.net(edge_attr) * C.view(-1, 1)

        x = self.lin1(x)
        msg = W * x.index_select(0, edge_index[1])
        x = scatter(msg, edge_index[0], dim=0, dim_size=n_atoms, reduce=self.aggr)
        if self.output_proj:
            x = self.lin2(x)
        return x
