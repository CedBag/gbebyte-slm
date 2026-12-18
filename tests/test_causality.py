"""Tests stricts de causalite (grad_futur == 0), garde-fou UTF-8 et flux de gradient."""

from __future__ import annotations

import pytest
import torch

from gbebyte.model import GbeByteConfig, GbeByteSLM, build_ablation_config
from gbebyte.patching import (
    DeterministicKpoliPatcher,
    LearnedHNetKpoliPatcher,
    compute_intra_patch_positions,
)
from gbebyte.transformer import LocalWindowTransformerBlock
from gbebyte.utf8_fa import BYTE_IS_CONTINUATION, BYTE_IS_NON_SPLITTABLE, text_to_bytes


@pytest.mark.parametrize(
    ("arch_type", "pooling_mode"),
    [
        ("byte_naive", "cross_attn"),
        ("byte_patch_flat", "mean"),
        ("byte_patch_flat", "gated"),
        ("byte_patch_flat", "cross_attn"),
        ("fabyte_det", "mean"),
        ("fabyte_det", "gated"),
        ("fabyte_det", "cross_attn"),
        ("fabyte_learned", "mean"),
        ("fabyte_learned", "gated"),
        ("fabyte_learned", "cross_attn"),
    ],
)
def test_strict_causal_autograd_zero_future_leakage(arch_type, pooling_mode):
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
        pooling_mode=pooling_mode,
        unpool_k=4,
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
@pytest.mark.parametrize("pooling_mode", ["mean", "gated", "cross_attn"])
def test_strict_discrete_invariance_to_future_bytes(arch_type, pooling_mode):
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
        pooling_mode=pooling_mode,
        unpool_k=4,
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


def test_local_window_attention_causality_and_locality():
    """Verifie causalite stricte (grad_futur == 0) et localite (t' <= t - W -> grad == 0)."""
    torch.manual_seed(7)
    window_size = 6
    blk = LocalWindowTransformerBlock(d_model=32, n_heads=4, d_ff=64, window_size=window_size, max_seq_len=64)
    blk.eval()

    seq_len = 20
    q = 14
    x = torch.randn(1, seq_len, 32, requires_grad=True)
    y = blk(x)
    y[0, q].sum().backward()

    assert x.grad is not None
    # Zéro fuite du futur (t' > q)
    assert x.grad[0, q + 1 :].abs().max().item() == 0.0
    # Zéro dependance au-dela de la fenetre [q - window_size + 1 .. q]
    assert x.grad[0, : q - window_size + 1].abs().max().item() == 0.0
    # Dependance active dans la fenetre locale
    assert x.grad[0, q - window_size + 1 : q + 1].abs().sum().item() > 0.0


def test_boundary_dropout_preserves_utf8_and_causality():
    """Verifie que boundary_dropout en mode train() ne coupe jamais 10xx et reste causal."""
    torch.manual_seed(11)
    cfg = GbeByteConfig(
        arch_type="fabyte_det",
        d_model=32,
        n_layers=2,
        n_heads=4,
        d_ff=64,
        max_seq_len=64,
        max_patch_len=6,
        local_window_size=12,
        boundary_dropout=0.50,
    )
    model = GbeByteSLM(cfg)
    raw = text_to_bytes("L'été étudie l'école à Cotonou : ɛ, ɔ!")
    x = torch.tensor([raw], dtype=torch.long)
    is_cont = torch.tensor([bool(BYTE_IS_CONTINUATION[b]) for b in raw], dtype=torch.bool).unsqueeze(0)

    model.train()
    for q in [2, 10, len(raw) - 2]:
        e_in = model.embed_input_tokens(x).detach().requires_grad_(True)
        logits, aux = model.forward_from_embeddings(x, e_in)
        assert not bool((aux["start_mask"] & is_cont).any().item())
        logits[0, q].sum().backward()
        assert e_in.grad is not None
        assert e_in.grad[0, q + 1 :].abs().max().item() == 0.0

    # En mode eval(), le patching est 100% deterministe
    model.eval()
    with torch.no_grad():
        l1, a1 = model(x, return_aux=True)
        l2, a2 = model(x, return_aux=True)
    assert torch.equal(a1["start_mask"], a2["start_mask"])
    assert torch.allclose(l1, l2, atol=1e-6)


@pytest.mark.parametrize("pooling_mode", ["cross_attn", "mean"])
def test_iso_parameter_alignment_option_a(pooling_mode):
    """Verifie Option A : ecart total < 5% et M3A/M3B < M1_Byte_Naive en parametres totaux et hors emb."""
    specs = ("bpe", "byte_naive", "byte_patch_flat", "fabyte_det", "fabyte_learned")
    counts = {}
    for arch in specs:
        cfg = build_ablation_config(
            arch_type=arch,
            vocab_size=8192,
            d_model=384,
            n_layers=6,
            n_heads=6,
            d_ff=1024,
            max_seq_len=2048,
            local_window_size=32,
            boundary_dropout=0.15,
            pooling_mode=pooling_mode,
            unpool_k=4,
            iso_params=True,
        )
        m = GbeByteSLM(cfg)
        counts[arch] = m.count_parameters()

    totals = [c["total_params"] for c in counts.values()]
    spread = (max(totals) - min(totals)) / float(min(totals))
    assert spread < 0.05, f"Ecart iso-parametres trop grand ({pooling_mode}) : {spread:.4f} ({counts})"
    assert counts["fabyte_det"]["total_params"] < counts["byte_naive"]["total_params"]
    assert counts["fabyte_det"]["non_emb_params"] < counts["byte_naive"]["non_emb_params"]
    assert counts["fabyte_learned"]["total_params"] < counts["byte_naive"]["total_params"]
    assert counts["fabyte_learned"]["non_emb_params"] < counts["byte_naive"]["non_emb_params"]


def test_intra_patch_positions_exact():
    """Verifie les offsets intra-patch causaux et le bornage a max_intra_pos - 1."""
    mask = torch.tensor(
        [
            [True, False, False, True, False, True],
            [True, False, False, False, False, False],
        ],
        dtype=torch.bool,
    )
    pos = compute_intra_patch_positions(mask, max_intra_pos=4)
    expected = torch.tensor(
        [
            [0, 1, 2, 0, 1, 0],
            [0, 1, 2, 3, 3, 3],
        ],
        dtype=torch.long,
    )
    assert torch.equal(pos, expected)


@pytest.mark.parametrize("arch_type", ["byte_patch_flat", "fabyte_det", "fabyte_learned"])
def test_cross_attn_seq_len_1_and_variable_patch_counts(arch_type):
    """Verifie les cas limites seq_len=1 et nombre variable de patches dans un lot."""
    torch.manual_seed(23)
    cfg = GbeByteConfig(
        arch_type=arch_type,
        vocab_size=256,
        d_model=32,
        n_layers=2,
        n_heads=4,
        d_ff=64,
        max_seq_len=64,
        max_patch_len=8,
        pooling_mode="cross_attn",
        unpool_k=4,
    )
    model = GbeByteSLM(cfg)
    model.eval()

    x_one = torch.tensor([[65]], dtype=torch.long)
    logits_one = model(x_one)
    assert logits_one.shape == (1, 1, 256)
    assert torch.isfinite(logits_one).all()

    s0 = text_to_bytes("a b c d e f g h")  # nombreux separateurs
    s1 = text_to_bytes("abcdefghijklmno")  # un ou deux patches longs
    n = min(len(s0), len(s1))
    x_var = torch.tensor([s0[:n], s1[:n]], dtype=torch.long)
    logits_var, aux = model(x_var, return_aux=True)
    assert logits_var.shape == (2, n, 256)
    assert torch.isfinite(logits_var).all()
    counts = aux["start_mask"].sum(dim=1).tolist()
    assert counts[0] != counts[1]
    if arch_type != "fabyte_learned":
        assert counts[0] > counts[1]


def test_cross_attn_pooler_and_unpooler_receive_gradients():
    """Verifie le flux de gradient vers pooler, unpooler, FaByteEmbedding et routeur."""
    torch.manual_seed(31)
    cfg = GbeByteConfig(
        arch_type="fabyte_learned",
        vocab_size=256,
        d_model=32,
        n_layers=2,
        n_heads=4,
        d_ff=64,
        max_seq_len=64,
        pooling_mode="cross_attn",
        unpool_k=4,
    )
    model = GbeByteSLM(cfg)
    raw = text_to_bytes("A Cotonou, l'intelligence artificielle progresse avec GbeByte.")
    x = torch.tensor([raw[:-1]], dtype=torch.long)
    y = torch.tensor([raw[1:]], dtype=torch.long)

    logits, aux = model(x, return_aux=True)
    ce = torch.nn.functional.cross_entropy(logits.reshape(-1, 256), y.reshape(-1))
    loss = ce + 0.03 * aux["ratio_loss"]
    loss.backward()

    assert model.patch_pooler is not None
    assert model.patch_unpooler is not None
    assert model.byte_emb is not None

    for param_name, param in (
        ("pooler.w_q", model.patch_pooler.w_q.weight),
        ("pooler.w_kv", model.patch_pooler.w_kv.weight),
        ("pooler.w_o", model.patch_pooler.w_o.weight),
        ("pooler.intra_pos_emb", model.patch_pooler.intra_pos_emb.weight),
        ("unpooler.w_q", model.patch_unpooler.w_q.weight),
        ("unpooler.w_kv", model.patch_unpooler.w_kv.weight),
        ("unpooler.w_o", model.patch_unpooler.w_o.weight),
        ("unpooler.intra_pos_emb", model.patch_unpooler.intra_pos_emb.weight),
        ("unpooler.patch_rel_bias", model.patch_unpooler.patch_rel_bias),
        ("byte_emb.w_g", model.byte_emb.w_g.weight),
        ("byte_emb.w_d", model.byte_emb.w_d.weight),
        ("byte_emb.w_fa", model.byte_emb.w_fa.weight),
        ("byte_emb.residual", model.byte_emb.residual.weight),
        ("patcher.w_q", model.patcher.w_q.weight),
        ("patcher.w_k", model.patcher.w_k.weight),
        ("patcher.logit_scale", model.patcher.logit_scale),
        ("patcher.logit_bias", model.patcher.logit_bias),
    ):
        assert param.grad is not None, f"Gradient manquant sur {param_name}"
        assert torch.isfinite(param.grad).all(), f"Gradient non fini sur {param_name}"
        assert param.grad.abs().sum().item() > 0.0, f"Gradient nul sur {param_name}"


def test_default_pooling_mode_is_mean():
    assert GbeByteConfig().pooling_mode == "mean"
    assert build_ablation_config("fabyte_det").pooling_mode == "mean"


def test_combining_tones_never_split_from_base_vowels():
    """Les diacritiques tonaux combinants (0xCC/0xCD) restent colles a leur voyelle."""
    text = "ɛ\u0301 ɔ\u0300 ẹ\u0301 ọ\u0300 ɖ\u0300"
    raw = text_to_bytes(text)
    x = torch.tensor([raw], dtype=torch.long)
    h = torch.randn(1, len(raw), 32)
    is_non_split = torch.tensor([bool(BYTE_IS_NON_SPLITTABLE[b]) for b in raw], dtype=torch.bool).unsqueeze(0)

    assert any(b in (0xCC, 0xCD) for b in raw)

    det = DeterministicKpoliPatcher(max_patch_len=2)
    mask_det, _, _, _ = det(x, h)
    assert not bool((mask_det & is_non_split).any().item())

    learned = LearnedHNetKpoliPatcher(d_model=32, target_ratio=2.0)
    with torch.no_grad():
        learned.logit_bias.fill_(10.0)
    mask_learned, _, _, _ = learned(x, h)
    assert not bool((mask_learned & is_non_split).any().item())


@pytest.mark.parametrize("arch_type", ["fabyte_det", "fabyte_learned"])
def test_causality_on_fongbe_and_yoruba_multibyte(arch_type):
    """Causalite stricte autograd (grad_futur == 0) sur texte reel fongbe et yoruba."""
    torch.manual_seed(42)
    cfg = GbeByteConfig(
        arch_type=arch_type,
        vocab_size=256,
        d_model=32,
        n_layers=2,
        n_heads=4,
        d_ff=64,
        max_seq_len=128,
        max_patch_len=8,
        pooling_mode="mean",
    )
    model = GbeByteSLM(cfg)
    model.eval()
    raw = text_to_bytes("Wěmàxòkplé ɖò Benɛɛto, Ìlera ní Yorùbá pè ní oògùn ọrọ̀.")[:36]
    x = torch.tensor([raw], dtype=torch.long)
    for query_t in [0, 5, 14, len(raw) - 2]:
        e_in = model.embed_input_tokens(x).detach().requires_grad_(True)
        logits, _ = model.forward_from_embeddings(x, e_in)
        logits[0, query_t].sum().backward()
        assert e_in.grad is not None
        assert e_in.grad[0, query_t + 1 :].abs().max().item() == 0.0


def test_gated_grad_checkpoint_zero_future_leakage():
    """Verifie causalite stricte avec pooling='gated' et grad_checkpoint=True en mode train()."""
    torch.manual_seed(43)
    cfg = GbeByteConfig(
        arch_type="fabyte_det",
        vocab_size=256,
        d_model=32,
        n_layers=2,
        n_heads=4,
        d_ff=64,
        max_seq_len=64,
        max_patch_len=6,
        pooling_mode="gated",
        boundary_dropout=0.0,
        grad_checkpoint=True,
    )
    model = GbeByteSLM(cfg)
    model.train()
    raw = text_to_bytes("Nǔkplɔ́nmɛ ɖò Benɛɛto mɛ ɔ!")[:24]
    x = torch.tensor([raw], dtype=torch.long)
    for query_t in [0, 6, 15, len(raw) - 2]:
        e_in = model.embed_input_tokens(x).detach().requires_grad_(True)
        logits, _ = model.forward_from_embeddings(x, e_in)
        logits[0, query_t].sum().backward()
        assert e_in.grad is not None
        assert e_in.grad[0, query_t + 1 :].abs().max().item() == 0.0


def test_gated_pooler_and_dechunk_receive_gradients():
    """Verifie les gradients non nuls sur tous les parametres de LightweightGatedPooler et PositionModulatedDechunk."""
    torch.manual_seed(51)
    cfg = GbeByteConfig(
        arch_type="fabyte_learned",
        vocab_size=256,
        d_model=32,
        n_layers=2,
        n_heads=4,
        d_ff=64,
        max_seq_len=64,
        pooling_mode="gated",
    )
    model = GbeByteSLM(cfg)
    raw = text_to_bytes("Nǔkplɔ́nmɛ ɖò Benɛɛto, Ìlera ní Yorùbá pè ní oògùn ọrọ̀.")
    x = torch.tensor([raw[:-1]], dtype=torch.long)
    y = torch.tensor([raw[1:]], dtype=torch.long)

    logits, aux = model(x, return_aux=True)
    ce = torch.nn.functional.cross_entropy(logits.reshape(-1, 256), y.reshape(-1))
    loss = ce + 0.03 * aux["ratio_loss"]
    loss.backward()

    assert model.gated_pooler is not None
    assert model.gated_dechunk is not None
    assert model.byte_emb is not None

    for param_name, param in (
        ("gated_pooler.gate_proj", model.gated_pooler.gate_proj.weight),
        ("gated_pooler.intra_pos_bias", model.gated_pooler.intra_pos_bias.weight),
        ("gated_pooler.mix_scale", model.gated_pooler.mix_scale),
        ("gated_dechunk.dec_proj", model.gated_dechunk.dec_proj.weight),
        ("gated_dechunk.pos_scale", model.gated_dechunk.pos_scale.weight),
        ("gated_dechunk.pos_shift", model.gated_dechunk.pos_shift.weight),
        ("byte_emb.w_g", model.byte_emb.w_g.weight),
        ("byte_emb.w_d", model.byte_emb.w_d.weight),
        ("byte_emb.w_fa", model.byte_emb.w_fa.weight),
        ("byte_emb.residual", model.byte_emb.residual.weight),
        ("patcher.w_q", model.patcher.w_q.weight),
        ("patcher.w_k", model.patcher.w_k.weight),
        ("patcher.logit_scale", model.patcher.logit_scale),
        ("patcher.logit_bias", model.patcher.logit_bias),
    ):
        assert param.grad is not None, f"Gradient manquant sur {param_name}"
        assert torch.isfinite(param.grad).all(), f"Gradient non fini sur {param_name}"
        assert param.grad.abs().sum().item() > 0.0, f"Gradient nul sur {param_name}"


def test_50m_iso_parameter_alignment_and_checkpoint_roundtrip(tmp_path):
    """Verifie l'echelle ~50M iso-parametres (vocab=16384) et la sauvegarde/chargement FP16."""
    specs = ("bpe", "byte_naive", "byte_patch_flat", "fabyte_det", "fabyte_learned")
    counts = {}
    for arch in specs:
        cfg = build_ablation_config(
            arch_type=arch,
            vocab_size=16384,
            d_model=640,
            n_layers=8,
            n_heads=10,
            d_ff=1792,
            max_seq_len=2048,
            local_window_size=32,
            boundary_dropout=0.15,
            pooling_mode="gated",
            grad_checkpoint=True,
            iso_params=True,
        )
        m = GbeByteSLM(cfg)
        counts[arch] = m.count_parameters()

    assert 48_000_000 <= counts["fabyte_det"]["total_params"] <= 52_000_000
    totals = [c["total_params"] for c in counts.values()]
    spread = (max(totals) - min(totals)) / float(min(totals))
    assert spread < 0.05, f"Ecart 50M trop grand : {spread:.4f} ({counts})"
    assert counts["fabyte_det"]["total_params"] < counts["byte_naive"]["total_params"]
    assert counts["fabyte_det"]["total_params"] < counts["bpe"]["total_params"]
    assert counts["fabyte_learned"]["total_params"] < counts["byte_naive"]["total_params"]
    assert counts["fabyte_learned"]["total_params"] < counts["bpe"]["total_params"]
    assert counts["fabyte_det"]["non_emb_params"] == counts["byte_patch_flat"]["non_emb_params"]
    assert counts["fabyte_det"]["non_emb_params"] < counts["byte_naive"]["non_emb_params"]

    torch.manual_seed(61)
    small_cfg = GbeByteConfig(
        arch_type="fabyte_det",
        vocab_size=256,
        d_model=32,
        n_layers=2,
        n_heads=4,
        d_ff=64,
        max_seq_len=64,
        pooling_mode="gated",
    )
    m_orig = GbeByteSLM(small_cfg)
    m_orig.eval()
    ckpt_path = tmp_path / "test_gated_fp16.pt"
    m_orig.save_checkpoint(ckpt_path, dtype=torch.float16, metadata={"tag": "unit"})

    m_loaded, payload = GbeByteSLM.from_checkpoint(ckpt_path, map_location="cpu")
    assert payload["dtype"] == "float16"
    assert payload["metadata"]["tag"] == "unit"
    assert m_loaded.config.pooling_mode == "gated"

    x = torch.tensor([text_to_bytes("GbeByte Benɛɛto 2026")], dtype=torch.long)
    with torch.no_grad():
        logits_orig = m_orig(x)
        logits_loaded = m_loaded(x)
    assert torch.allclose(logits_orig, logits_loaded, atol=1e-2)
