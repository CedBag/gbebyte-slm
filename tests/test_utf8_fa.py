"""Tests de l'isomorphisme exact Octet UTF-8 <-> Du Matrice-256."""

from __future__ import annotations

import numpy as np
import pytest
from bokono.core.fa_encoder import KPOLI_16
from bokono.core.fa_matrix import FaMatrix

from gbebyte.utf8_fa import (
    BYTE_FA_VEC,
    BYTE_IS_COMBINING_LEAD,
    BYTE_IS_CONTINUATION,
    BYTE_IS_MULTIBYTE_START,
    BYTE_IS_NON_SPLITTABLE,
    BYTE_IS_SEPARATOR,
    BYTE_LEFT_IDX,
    BYTE_RIGHT_IDX,
    KPOLI_HYPERCUBE,
    byte_to_du_info,
    bytes_to_text,
    text_to_bytes,
)


def test_kpoli_hypercube_vertices():
    assert KPOLI_HYPERCUBE.shape == (16, 4)
    assert set(np.unique(KPOLI_HYPERCUBE).tolist()) == {-1.0, 1.0}
    np.testing.assert_allclose(KPOLI_HYPERCUBE[0], [1.0, 1.0, 1.0, 1.0])
    np.testing.assert_allclose(KPOLI_HYPERCUBE[15], [-1.0, -1.0, -1.0, -1.0])


def test_256_byte_du_bijection_matches_bokono():
    rebuilt = BYTE_LEFT_IDX * 16 + BYTE_RIGHT_IDX
    np.testing.assert_array_equal(rebuilt, np.arange(256))
    expected_fa = FaMatrix().to_weight_tensor().reshape(256, 4).astype(np.float32)
    np.testing.assert_allclose(BYTE_FA_VEC, expected_fa, atol=1e-6)


def test_utf8_continuation_and_multibyte_masks():
    assert int(BYTE_IS_CONTINUATION.sum()) == 64
    assert all(BYTE_IS_CONTINUATION[b] for b in range(0x80, 0xC0))
    assert not any(BYTE_IS_CONTINUATION[b] for b in range(0x00, 0x80))
    assert not any(BYTE_IS_CONTINUATION[b] for b in range(0xC0, 0x100))

    for b in range(0x80, 0xC0):
        assert 8 <= BYTE_LEFT_IDX[b] <= 11
        assert str(KPOLI_16[BYTE_LEFT_IDX[b]]["nom"]) in {"SA", "KA", "TULA", "TURUKPE"}

    assert int(BYTE_IS_MULTIBYTE_START.sum()) == 64
    assert bool(BYTE_IS_SEPARATOR[ord(" ")])
    assert bool(BYTE_IS_SEPARATOR[ord("\n")])
    assert not bool(BYTE_IS_SEPARATOR[ord("a")])


@pytest.mark.parametrize(
    "byte_val,left_name,right_name,role",
    [
        (0x0A, "GBE", "TULA", "ascii_separator"),
        (0x20, "WOLI", "GBE", "ascii_separator"),
        (0x41, "ABLA", "YEKU", "ascii_content"),
        (0x61, "TRINMI", "YEKU", "ascii_content"),
        (0xC3, "KANA", "DI", "multibyte_start"),
        (0xA9, "TULA", "KA", "continuation"),
        (0xC9, "KANA", "KA", "multibyte_start"),
        (0x9B, "KA", "TURUKPE", "continuation"),
    ],
)
def test_specific_utf8_kpoli_mappings(byte_val, left_name, right_name, role):
    info = byte_to_du_info(byte_val)
    assert info["du_id"] == byte_val
    assert info["left_kpoli"] == left_name
    assert info["right_kpoli"] == right_name
    assert info["utf8_role"] == role


def test_text_bytes_roundtrip_french_and_african_chars():
    sample = "À Cotonou, l'été béninois étudie le Fâ : Gbè, Mèdji, œ, ç, ɛ, ɔ."
    ids = text_to_bytes(sample)
    assert bytes_to_text(ids) == sample


def test_combining_lead_and_non_splittable_masks():
    assert int(BYTE_IS_COMBINING_LEAD.sum()) == 2
    assert bool(BYTE_IS_COMBINING_LEAD[0xCC])
    assert bool(BYTE_IS_COMBINING_LEAD[0xCD])
    assert not bool(BYTE_IS_COMBINING_LEAD[0xC3])
    np.testing.assert_array_equal(BYTE_IS_NON_SPLITTABLE, BYTE_IS_CONTINUATION | BYTE_IS_COMBINING_LEAD)
    assert int(BYTE_IS_NON_SPLITTABLE.sum()) == 66
    assert byte_to_du_info(204)["is_combining_lead"] is True
    assert byte_to_du_info(205)["is_combining_lead"] is True
    assert byte_to_du_info(0x41)["is_combining_lead"] is False
