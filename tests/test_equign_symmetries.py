import os
import sys
import torch
import pytest

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from torchmdnet.models.model import create_model
from torchmdnet.models.torchmd_gn import TorchMD_GN


def _build_equign(device, precision=32, layer_checkpointing=False):
    args = dict(
        model="graph-network",
        num_layers=6,
        embedding_dimension=128,
        num_filters=128,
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
        derivative=True,
        output_model="Scalar",
        reduce_op="add",
        prior_model=None,
        atom_filter=-1,
        precision=precision,
        box_vecs=None,
        charge=False,
        spin=False,
    )
    model = create_model(args).to(device)
    if layer_checkpointing:
        model.representation_model.layer_checkpointing = True
    return model


def test_o3_translation_permutation_and_c2():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(42)
    split = torch.load(os.path.join(REPO_ROOT, "data", "md17_aspirin_split.pt"), weights_only=False)
    z = split["z"].to(device)
    pos = split["val_pos"][0].to(device)
    batch = torch.zeros(len(z), dtype=torch.long, device=device)

    model = _build_equign(device, precision=32)
    model.eval()

    def run_single(z_in, pos_in):
        p_req = pos_in.clone().detach().requires_grad_(True)
        e, f = model(z_in, p_req, batch=batch)
        return e.squeeze(), f

    e0, f0 = run_single(z, pos)

    # 1. Permutation equivariance
    perm = torch.randperm(len(z), device=device)
    ep, fp = run_single(z[perm], pos[perm])
    assert float((ep - e0).abs().max().detach()) < 1e-4
    assert float((fp - f0[perm]).abs().max().detach()) < 1e-4

    # 2. Translation invariance
    shift = torch.tensor([[3.7, -2.1, 5.4]], device=device, dtype=pos.dtype)
    et, ft = run_single(z, pos + shift)
    assert float((et - e0).abs().max().detach()) < 1e-4
    assert float((ft - f0).abs().max().detach()) < 3e-4

    # 3. Proper SO(3) rotation + improper O(3) reflection (det Q = -1)
    for det_target in (1.0, -1.0):
        q, _ = torch.linalg.qr(torch.randn(3, 3, device=device, dtype=pos.dtype))
        if float(torch.det(q)) * det_target < 0:
            q[:, 0] = -q[:, 0]
        er, fr = run_single(z, pos @ q.T)
        assert float((er - e0).abs().max().detach()) < 1e-4
        assert float((fr - (f0 @ q.T)).abs().max().detach()) < 3e-4

    # 3b. Exact double-precision O(3) + translation check (< 1e-10)
    m64 = _build_equign(device, precision=64)
    m64.eval()
    p64 = pos.to(torch.float64)
    e64, f64 = m64(z, p64.clone().detach().requires_grad_(True), batch=batch)
    q64, _ = torch.linalg.qr(torch.randn(3, 3, device=device, dtype=torch.float64))
    if float(torch.det(q64)) > 0:
        q64[:, 0] = -q64[:, 0]
    shift64 = torch.tensor([[3.7, -2.1, 5.4]], device=device, dtype=torch.float64)
    er64, fr64 = m64(z, (p64 @ q64.T + shift64).clone().detach().requires_grad_(True), batch=batch)
    assert float((er64.squeeze() - e64.squeeze()).abs().max().detach()) < 1e-10
    assert float((fr64 - (f64 @ q64.T)).abs().max().detach()) < 1e-10

    # 4. C2 smoothness (finite second derivative dF/dR)
    model.train()
    pos_c2 = pos.clone().detach().requires_grad_(True)
    _, f_c2 = model(z, pos_c2, batch=batch)
    g2 = torch.autograd.grad(f_c2[0, 0], pos_c2)[0]
    assert torch.isfinite(f_c2).all() and torch.isfinite(g2).all()


def test_gradcheck_double_precision_c2():
    torch.manual_seed(123)
    device = torch.device("cpu")
    model = _build_equign(device, precision=64)
    model.train()  # create_graph=True is enabled in train() for second-derivative gradcheck
    z = torch.tensor([6, 6, 8, 1, 1], dtype=torch.long)
    pos = torch.tensor(
        [
            [0.0, 0.0, 0.0],
            [1.4, 0.1, -0.2],
            [2.5, -0.3, 0.4],
            [-0.5, 0.9, 0.3],
            [1.5, 0.9, 0.5],
        ],
        dtype=torch.float64,
        requires_grad=True,
    )
    batch = torch.zeros(5, dtype=torch.long)
    assert torch.autograd.gradcheck(model, (z, pos, batch), eps=1e-6, atol=1e-4, rtol=1e-3, nondet_tol=1e-4)


def test_torchscript_and_layer_checkpointing_equivalence():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(7)
    split = torch.load(os.path.join(REPO_ROOT, "data", "md17_uracil_split.pt"), weights_only=False)
    z = split["z"].to(device)
    pos = split["test_pos"][0].to(device)
    batch = torch.zeros(len(z), dtype=torch.long, device=device)

    m_plain = _build_equign(device)
    m_plain.eval()
    sd = m_plain.state_dict()
    e_p, f_p = m_plain(z, pos.clone().detach().requires_grad_(True), batch=batch)

    m_ckpt = _build_equign(device, layer_checkpointing=True)
    m_ckpt.load_state_dict(sd)
    m_ckpt.eval()
    e_c, f_c = m_ckpt(z, pos.clone().detach().requires_grad_(True), batch=batch)
    assert float((e_p - e_c).abs().max().detach()) < 1e-4
    assert float((f_p - f_c).abs().max().detach()) < 1e-4

    # TorchScript compile check
    scripted = torch.jit.script(m_plain)
    e_s, f_s = scripted(z, pos.clone().detach().requires_grad_(True), batch=batch)
    assert float((e_p - e_s).abs().max().detach()) < 1e-4
    assert float((f_p - f_s).abs().max().detach()) < 1e-4


def test_checkpoint_loads_strict():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_p = os.path.join(REPO_ROOT, "checkpoints", "aspirin_equign_h128_ep100_s42.pt")
    split = torch.load(os.path.join(REPO_ROOT, "data", "md17_aspirin_split.pt"), weights_only=False)
    m = _build_equign(device)
    m.load_state_dict(torch.load(ckpt_p, map_location=device, weights_only=False), strict=True)
    m.eval()
    z = split["z"].to(device)
    pos = split["test_pos"][0].to(device).requires_grad_(True)
    batch = torch.zeros(len(z), dtype=torch.long, device=device)
    e, f = m(z, pos, batch=batch)
    assert torch.isfinite(e).all() and torch.isfinite(f).all()
