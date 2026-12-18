"""Tests stricts de causalite (grad_futur == 0), garde-fou UTF-8 et flux de gradient."""

from __future__ import annotations

import pytest
import torch

from gbebyte.model import GbeByteConfig, GbeByteSLM
from gbebyte.patching import DeterministicKpoliPatcher, LearnedHNetKpoliPatcher
from gbebyte.utf8_fa import BYTE_IS_CONTINUATION, text_to_bytes


@pytest.mark.parametrize(
    "arch_type",
    ["byte_naive", "byte_patch_flat", "fabyte_det", "fabyte_learned"],
)
def test_strict_causal_autograd_zero_future_leakage(arch_type):
    """Verifie que d(logit_t)/d(e_in[t']) == 0 pour tout t' > t."""
    torch.manual_seed(0)
    cfg = GbeByteConfig(
        arch_type=arch_type,
        vocab_size=256,
        d_model=32,
        n_layers=2,
        n_heads=4,
        d_ff=64,
        max_seq_len=64,
        max_patch_len=5,
        target_ratio=4.0,
    )
    model = GbeByteSLM(cfg)
    model.eval()

    text = "L'école étudie l'été."
    raw = text_to_bytes(text)[:24]
    x = torch.tensor([raw, raw[::-1]], dtype=torch.long)

    for query_t in [0, 3, 7, 12, len(raw) - 2]:
        e_in = model.embed_input_tokens(x).detach().requires_grad_(True)
        logits, _ = model.forward_from_embeddings(x, e_in)
        target_scalar = logits[0, query_t].sum()
        target_scalar.backward()

        assert e_in.grad is not None
        future_grad = e_in.grad[0, query_t + 1 :].abs().max().item()
        assert future_grad == 0.0, f"Fuite du futur detectee pour {arch_type} a t={query_t} : {future_grad}"
        # Aucun gradient ne doit non plus fuir vers l'autre element du batch
        other_batch_grad = e_in.grad[1].abs().max().item()
        assert other_batch_grad == 0.0


@pytest.mark.parametrize("arch_type", ["byte_patch_flat", "fabyte_det", "fabyte_learned"])
def test_strict_discrete_invariance_to_future_bytes(arch_type):
    """Modifier les octets > t_cut ne change aucun logit <= t_cut."""
    torch.manual_seed(1)
    cfg = GbeByteConfig(
        arch_type=arch_type,
        vocab_size=256,
        d_model=32,
        n_layers=2,
        n_heads=4,
        d_ff=64,
        max_seq_len=64,
    )
    model = GbeByteSLM(cfg)
    model.eval()

    prefix = text_to_bytes("Bonjour l'équipe ")
    suffix_a = text_to_bytes("de recherche à Cotonou!")
    suffix_b = text_to_bytes("ZYXWVUT 9876543210 ???")
    x_a = torch.tensor([prefix + suffix_a[:12]], dtype=torch.long)
    x_b = torch.tensor([prefix + suffix_b[:12]], dtype=torch.long)

    with torch.no_grad():
        logits_a = model(x_a)
        logits_b = model(x_b)

    t_cut = len(prefix) - 1
    diff = (logits_a[:, : t_cut + 1] - logits_b[:, : t_cut + 1]).abs().max().item()
    assert diff < 1e-5


def test_continuation_bytes_never_start_patches():
    """Ni Version A (M3A) ni Version B (M3B) ne coupent un octet de continuation 10xx."""
    text = "éèêëàâäçœùûîïô ɛɔ"
    raw = text_to_bytes(text)
    x = torch.tensor([raw], dtype=torch.long)
    h = torch.randn(1, len(raw), 32)
    is_cont = torch.tensor([bool(BYTE_IS_CONTINUATION[b]) for b in raw], dtype=torch.bool).unsqueeze(0)

    det = DeterministicKpoliPatcher(max_patch_len=2)  # Meme avec max_patch_len=2 !
    mask_det, _, _, _ = det(x, h)
    assert not bool((mask_det & is_cont).any().item())

    learned = LearnedHNetKpoliPatcher(d_model=32, target_ratio=2.0)
    with torch.no_grad():
        learned.logit_bias.fill_(10.0)  # Pousse p_t vers 1.0 partout
    mask_learned, _, _, _ = learned(x, h)
    assert not bool((mask_learned & is_cont).any().item())


def test_fabyte_and_router_receive_gradients():
    """Verifie le flux de gradient complet vers FaByteEmbedding et le routeur H-Net."""
    cfg = GbeByteConfig(
        arch_type="fabyte_learned",
        vocab_size=256,
        d_model=32,
        n_layers=2,
        n_heads=4,
        d_ff=64,
        max_seq_len=64,
    )
    model = GbeByteSLM(cfg)
    raw = text_to_bytes("À Cotonou, l'intelligence artificielle progresse.")
    x = torch.tensor([raw[:-1]], dtype=torch.long)
    y = torch.tensor([raw[1:]], dtype=torch.long)

    logits, aux = model(x, return_aux=True)
    ce = torch.nn.functional.cross_entropy(logits.reshape(-1, 256), y.reshape(-1))
    loss = ce + 0.03 * aux["ratio_loss"]
    loss.backward()

    assert model.byte_emb is not None
    assert model.byte_emb.w_g.weight.grad is not None and model.byte_emb.w_g.weight.grad.abs().sum() > 0
    assert model.byte_emb.w_d.weight.grad is not None and model.byte_emb.w_d.weight.grad.abs().sum() > 0
    assert model.byte_emb.w_fa.weight.grad is not None and model.byte_emb.w_fa.weight.grad.abs().sum() > 0
    assert model.byte_emb.residual.weight.grad is not None and model.byte_emb.residual.weight.grad.abs().sum() > 0
    assert model.patcher.w_q.weight.grad is not None and model.patcher.w_q.weight.grad.abs().sum() > 0
    assert model.patcher.logit_bias.grad is not None and torch.isfinite(model.patcher.logit_bias.grad)


def test_hnet_ratio_loss_identity_and_direction():
    """Verifie L_ratio == 1.0 a l'equilibre F=G=1/N et le signe du gradient."""
    patcher = LearnedHNetKpoliPatcher(d_model=16, target_ratio=4.0)
    valid = torch.ones(1, 8, dtype=torch.bool)
    valid[:, 0] = False

    # Equilibre exact F = G = 0.25 -> ratio_loss == 1.0
    start_eq = torch.tensor([[True, True, False, False, False, True, False, False]])  # 2/7 ~ faux, utilisons 4 positions valides
    valid4 = torch.tensor([[False, True, True, True, True]])
    start4 = torch.tensor([[True, True, False, False, False]])  # F = 1/4 = 0.25
    g_eq = torch.tensor([[1.0, 0.25, 0.25, 0.25, 0.25]], requires_grad=True)
    loss_eq = patcher.compute_ratio_loss(start4, g_eq, valid4)
    assert abs(float(loss_eq.item()) - 1.0) < 1e-6

    # Si trop de coupures (F = 0.75 > 0.25), dL/dG doit etre positif pour reduire G
    start_hi = torch.tensor([[True, True, True, True, False]])  # F = 3/4 = 0.75
    g_hi = torch.tensor([[1.0, 0.5, 0.5, 0.5, 0.5]], requires_grad=True)
    loss_hi = patcher.compute_ratio_loss(start_hi, g_hi, valid4)
    loss_hi.backward()
    assert g_hi.grad is not None and float(g_hi.grad[0, 1:].mean().item()) > 0.0

    # Si trop peu de coupures (F = 0.0 < 0.25), dL/dG doit etre negatif pour augmenter G
    start_lo = torch.tensor([[True, False, False, False, False]])
    g_lo = torch.tensor([[1.0, 0.2, 0.2, 0.2, 0.2]], requires_grad=True)
    loss_lo = patcher.compute_ratio_loss(start_lo, g_lo, valid4)
    loss_lo.backward()
    assert g_lo.grad is not None and float(g_lo.grad[0, 1:].mean().item()) < 0.0


def test_generation_produces_expected_length():
    cfg = GbeByteConfig(arch_type="fabyte_det", d_model=32, n_layers=2, n_heads=4, d_ff=64, max_seq_len=64)
    model = GbeByteSLM(cfg)
    prompt = torch.tensor([text_to_bytes("Bonjour")], dtype=torch.long)
    out = model.generate(prompt, max_new_tokens=10, temperature=0.8, top_k=20)
    assert out.shape == (1, len(prompt[0]) + 10)
