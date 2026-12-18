"""Isomorphisme binaire exact : 1 Octet UTF-8 <-> 1 Du de Matrice-256 (Fa).

Ce module construit de facon deterministe les tables d'indexation et de vecteurs
a partir du package `bokono>=4.3.0` (`KPOLI_16` et `FaMatrix`).
"""

from __future__ import annotations

from typing import Any, Sequence

import numpy as np
from bokono.core.fa_encoder import KPOLI_16
from bokono.core.fa_matrix import FaMatrix


def _build_kpoli_hypercube() -> np.ndarray:
    """Convertit les 16 codes binaires de KPOLI_16 en sommets de {-1, +1}^4.

    Dans `bokono`, bit '0' (GBE / ouvert) -> +1.0 et bit '1' (IKA / ferme) -> -1.0,
    aligne avec les polarites canoniques GBE = 1.0 et IKA = 0.0.
    """
    rows: list[list[float]] = []
    for idx in range(16):
        code = str(KPOLI_16[idx]["code"])
        rows.append([1.0 if ch == "0" else -1.0 for ch in code])
    return np.asarray(rows, dtype=np.float32)


def _build_tables() -> dict[str, np.ndarray]:
    """Construit les tables 256 octets <-> 256 Du depuis `bokono.core.FaMatrix`."""
    hypercube = _build_kpoli_hypercube()
    fa_tensor = FaMatrix().to_weight_tensor()  # (16, 16, 4)
    fa_vec = fa_tensor.reshape(256, 4).astype(np.float32, copy=True)

    byte_ids = np.arange(256, dtype=np.int64)
    left_idx = (byte_ids >> 4).astype(np.int64)
    right_idx = (byte_ids & 0x0F).astype(np.int64)

    left_vec = hypercube[left_idx]
    right_vec = hypercube[right_idx]

    # RFC 3629 (UTF-8) : bits de poids fort 10xx (0x80..0xBF) = SA..TURUKPE (8..11)
    is_continuation = (left_idx >= 8) & (left_idx <= 11)
    # 110x, 1110, 1111 (0xC0..0xFF) = KANA, OTURA, OKANRAN, IKA (12..15)
    is_multibyte_start = left_idx >= 12
    # 0xCC (204) et 0xCD (205) : octets d'entete des diacritiques combinants U+0300..U+036F (tons fongbe/yoruba)
    is_combining_lead = (left_idx == 12) & ((right_idx == 12) | (right_idx == 13))
    is_non_splittable = is_continuation | is_combining_lead

    # Separateurs grammaticaux ASCII pour le patching deterministe (Version A)
    separator_bytes = set([9, 10, 13, 32])
    separator_bytes.update(range(33, 48))  # ! " # $ % & ' ( ) * + , - . /
    separator_bytes.update(range(58, 64))  # : ; < = > ?
    is_separator = np.asarray([b in separator_bytes for b in range(256)], dtype=bool)

    return {
        "kpoli_hypercube": hypercube,
        "left_idx": left_idx,
        "right_idx": right_idx,
        "left_vec": left_vec,
        "right_vec": right_vec,
        "fa_vec": fa_vec,
        "is_continuation": is_continuation,
        "is_multibyte_start": is_multibyte_start,
        "is_combining_lead": is_combining_lead,
        "is_non_splittable": is_non_splittable,
        "is_separator": is_separator,
    }


_TABLES = _build_tables()

KPOLI_HYPERCUBE: np.ndarray = _TABLES["kpoli_hypercube"]
BYTE_LEFT_IDX: np.ndarray = _TABLES["left_idx"]
BYTE_RIGHT_IDX: np.ndarray = _TABLES["right_idx"]
BYTE_LEFT_VEC: np.ndarray = _TABLES["left_vec"]
BYTE_RIGHT_VEC: np.ndarray = _TABLES["right_vec"]
BYTE_FA_VEC: np.ndarray = _TABLES["fa_vec"]
BYTE_IS_CONTINUATION: np.ndarray = _TABLES["is_continuation"]
BYTE_IS_MULTIBYTE_START: np.ndarray = _TABLES["is_multibyte_start"]
BYTE_IS_COMBINING_LEAD: np.ndarray = _TABLES["is_combining_lead"]
BYTE_IS_NON_SPLITTABLE: np.ndarray = _TABLES["is_non_splittable"]
BYTE_IS_SEPARATOR: np.ndarray = _TABLES["is_separator"]


def text_to_bytes(text: str) -> list[int]:
    """Encode une chaine Unicode en liste d'octets UTF-8 dans [0, 255]."""
    return list(text.encode("utf-8"))


def bytes_to_text(byte_ids: Sequence[int]) -> str:
    """Decode une suite d'octets [0, 255] en texte UTF-8 (remplacement sur octets tronques)."""
    clamped = bytes(int(b) & 0xFF for b in byte_ids)
    return clamped.decode("utf-8", errors="replace")


def byte_to_du_info(byte_val: int) -> dict[str, Any]:
    """Retourne la correspondance exacte entre un octet 0..255 et son Du Matrice-256."""
    if not 0 <= int(byte_val) <= 255:
        raise ValueError(f"L'octet doit etre dans [0, 255], recu {byte_val}")
    b = int(byte_val)
    i = b >> 4
    j = b & 0x0F
    if bool(BYTE_IS_CONTINUATION[b]):
        utf8_role = "continuation"
    elif bool(BYTE_IS_MULTIBYTE_START[b]):
        utf8_role = "multibyte_start"
    elif bool(BYTE_IS_SEPARATOR[b]):
        utf8_role = "ascii_separator"
    else:
        utf8_role = "ascii_content"

    return {
        "byte": b,
        "hex": f"0x{b:02X}",
        "du_id": b,
        "left_idx": i,
        "right_idx": j,
        "left_kpoli": str(KPOLI_16[i]["nom"]),
        "right_kpoli": str(KPOLI_16[j]["nom"]),
        "left_code": str(KPOLI_16[i]["code"]),
        "right_code": str(KPOLI_16[j]["code"]),
        "fa_vector": BYTE_FA_VEC[b].tolist(),
        "utf8_role": utf8_role,
        "is_combining_lead": bool(BYTE_IS_COMBINING_LEAD[b]),
    }
