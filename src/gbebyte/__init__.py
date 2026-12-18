"""GbeByte (gbebyte-slm) : Petit Modele de Langage sans tokeniseur fonde sur Matrice-256."""

from gbebyte.utf8_fa import (
    BYTE_FA_VEC,
    BYTE_IS_COMBINING_LEAD,
    BYTE_IS_CONTINUATION,
    BYTE_IS_MULTIBYTE_START,
    BYTE_IS_NON_SPLITTABLE,
    BYTE_IS_SEPARATOR,
    BYTE_LEFT_IDX,
    BYTE_LEFT_VEC,
    BYTE_RIGHT_IDX,
    BYTE_RIGHT_VEC,
    KPOLI_HYPERCUBE,
    byte_to_du_info,
    bytes_to_text,
    text_to_bytes,
)
from gbebyte.model import GbeByteConfig, GbeByteSLM

__version__ = "0.4.0"

__all__ = [
    "__version__",
    "KPOLI_HYPERCUBE",
    "BYTE_LEFT_IDX",
    "BYTE_RIGHT_IDX",
    "BYTE_LEFT_VEC",
    "BYTE_RIGHT_VEC",
    "BYTE_FA_VEC",
    "BYTE_IS_CONTINUATION",
    "BYTE_IS_MULTIBYTE_START",
    "BYTE_IS_COMBINING_LEAD",
    "BYTE_IS_NON_SPLITTABLE",
    "BYTE_IS_SEPARATOR",
    "text_to_bytes",
    "bytes_to_text",
    "byte_to_du_info",
    "GbeByteConfig",
    "GbeByteSLM",
]
