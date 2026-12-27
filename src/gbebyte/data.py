"""Preparation de corpus francais et trilingues africains ouverts (FR/YO/FON) sans fuite."""

from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re
from typing import Any, Iterator, Sequence
import unicodedata

import numpy as np
import torch
from torch.utils.data import Dataset


_SYNTHETIC_FRENCH_PARAGRAPHS = [
    "L'intelligence artificielle neuro-symbolique associe des représentations algébriques rigoureuses à l'apprentissage profond moderne sur GPU.",
    "À Cotonou comme à Abomey-Calavi, la recherche technologique explore comment les mathématiques discrètes éclairent les modèles frugaux.",
    "Les caractères accentués du français tels que é, è, ê, ë, à, â, ç, œ, ù et ô exigent un encodage UTF-8 multi-octets sans coupure brutale.",
    "En agriculture de précision, le maïs, le riz et le niébé dépendent d'une mesure fiable de l'humidité du sol et des précipitations saisonnières.",
    "La géométrie de l'hypercube binaire à quatre dimensions relie exactement seize sommets canoniques pour former deux cent cinquante-six états.",
    "En santé communautaire, une probabilité bien calibrée aide le clinicien à interpréter un dépistage du diabète ou une alerte cardiologique.",
    "Supprimer le tokeniseur statique permet d'éliminer les biais lexicaux entre langues très dotées et langues africaines peu dotées.",
    "Lorsque le taux de compression moyen atteint quatre octets par segment latent, le coût quadratique de l'attention diminue d'un facteur seize.",
    "Une évaluation scientifique loyale repose sur le nombre de bits par octet réel, appelé Bits-Per-Byte, indépendant du découpage lexical.",
    "Les tests unitaires vérifient strictement qu'aucun gradient ne remonte depuis les octets futurs vers la prédiction de l'octet courant.",
    "La République du Bénin développe des infrastructures numériques souveraines orientées vers l'innovation et l'intelligence artificielle appliquée.",
    "Contrairement aux approches purement statistiques, un biais inductif géométrique améliore la généralisation sous bruit et décalage de domaine.",
]


def _doc_split_bucket(doc_bytes: bytes) -> str:
    """Split deterministe par empreinte SHA-256 du document (95% train / 2.5% val / 2.5% test)."""
    digest = hashlib.sha256(doc_bytes).digest()
    bucket = int.from_bytes(digest[:4], "little") % 1000
    if bucket < 950:
        return "train"
    if bucket < 975:
        return "val"
    return "test"


def prepare_synthetic_french_corpus(
    out_dir: str | Path, target_mb: float = 0.20, seed: int = 42
) -> dict[str, Any]:
    """Genere un petit corpus francais UTF-8 deterministe pour tests rapides hors-ligne."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    stats_path = out / "corpus_stats.json"
    if stats_path.exists() and (out / "train.bin").exists() and (out / "val.bin").exists() and (out / "test.bin").exists():
        return json.loads(stats_path.read_text(encoding="utf-8"))

    rng = np.random.default_rng(seed)
    target_bytes = max(int(target_mb * 1024 * 1024), 48_000)

    train_buf = bytearray()
    val_buf = bytearray()
    test_buf = bytearray()

    doc_idx = 0
    while (len(train_buf) + len(val_buf) + len(test_buf)) < target_bytes:
        perm = rng.permutation(len(_SYNTHETIC_FRENCH_PARAGRAPHS))
        doc_text = " ".join(_SYNTHETIC_FRENCH_PARAGRAPHS[i] for i in perm[:4]) + f" (Doc {doc_idx}).\n\n"
        doc_bytes = doc_text.encode("utf-8")
        split = _doc_split_bucket(doc_bytes)
        if split == "train":
            train_buf.extend(doc_bytes)
        elif split == "val":
            val_buf.extend(doc_bytes)
        else:
            test_buf.extend(doc_bytes)
        doc_idx += 1

    # Garantit au moins quelques kilo-octets en val et test
    if len(val_buf) < 4096:
        val_buf.extend(train_buf[:4096])
    if len(test_buf) < 4096:
        test_buf.extend(train_buf[4096:8192])

    (out / "train.bin").write_bytes(bytes(train_buf))
    (out / "val.bin").write_bytes(bytes(val_buf))
    (out / "test.bin").write_bytes(bytes(test_buf))

    stats = {
        "source": "synthetic_french_offline",
        "train_bytes": len(train_buf),
        "val_bytes": len(val_buf),
        "test_bytes": len(test_buf),
        "docs_total": doc_idx,
    }
    stats_path.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    return stats


def _extract_text_from_row(row: dict[str, Any], field_mode: str = "text") -> str:
    """Extrait le texte cible d'une ligne Hugging Face selon le schema du dataset."""
    if field_mode == "headline_text":
        raw_txt = row.get("text", "")
        if not isinstance(raw_txt, str):
            return ""
        headline = row.get("headline", "")
        if isinstance(headline, str) and headline.strip():
            return f"{headline.strip()}\n{raw_txt.strip()}"
        return raw_txt
    if field_mode == "fon_sentence":
        val = row.get("Fon_Sentence", "")
        return val if isinstance(val, str) else ""
    if field_mode == "messages_assistant":
        msgs = row.get("messages", [])
        if not isinstance(msgs, list):
            return ""
        parts = [
            str(m.get("content", "")).strip()
            for m in msgs
            if isinstance(m, dict) and m.get("role") == "assistant" and isinstance(m.get("content"), str)
        ]
        return "\n".join(p for p in parts if p)
    raw_txt = row.get("text", "")
    return raw_txt if isinstance(raw_txt, str) else ""


def _stream_hf_texts(
    dataset_name: str,
    config_name: str | None,
    min_len: int = 80,
    combine_headline: bool = False,
    field_mode: str = "text",
    group_target_chars: int = 0,
) -> Iterator[str]:
    from datasets import load_dataset  # type: ignore[import-not-found]

    eff_mode = "headline_text" if (combine_headline and field_mode == "text") else field_mode
    if config_name and config_name != "default":
        ds = load_dataset(dataset_name, config_name, split="train", streaming=True)
    else:
        ds = load_dataset(dataset_name, split="train", streaming=True)

    if group_target_chars <= 0:
        for row in ds:
            full_txt = _extract_text_from_row(row, field_mode=eff_mode)
            if not full_txt:
                continue
            txt = _normalize_doc(full_txt)
            if len(txt) >= min_len:
                yield txt + "\n\n"
        return

    buf: list[str] = []
    buf_len = 0
    for row in ds:
        full_txt = _extract_text_from_row(row, field_mode=eff_mode)
        if not full_txt:
            continue
        txt = _normalize_doc(full_txt)
        if len(txt) < 12:
            continue
        buf.append(txt)
        buf_len += len(txt) + 1
        if buf_len >= group_target_chars:
            joined = "\n".join(buf)
            buf = []
            buf_len = 0
            if len(joined) >= min_len:
                yield joined + "\n\n"
    if buf:
        joined = "\n".join(buf)
        if len(joined) >= min_len:
            yield joined + "\n\n"


def _normalize_doc(txt: str) -> str:
    return unicodedata.normalize("NFC", txt).strip()


_FONGBE_MARKERS = set("ɛɔɖàáèéìíòóùúěƐƆƉÀÁÈÉÌÍÒÓÙÚĚ")
_YORUBA_SUBDOTS = set("ẹọṣẸỌṢ\u0323")


def _is_clean_fongbe(txt: str) -> bool:
    if len(txt) < 100:
        return False
    hits = sum(
        1 for ch in txt if ch in _FONGBE_MARKERS or ("\u0300" <= ch <= "\u030c")
    )
    return (hits / float(len(txt))) >= 0.02


def _is_clean_yoruba(txt: str) -> bool:
    if len(txt) < 150:
        return False
    has_subdot = any(
        ch in _YORUBA_SUBDOTS or "\u0323" in unicodedata.normalize("NFD", ch)
        for ch in txt
    )
    if not has_subdot:
        return False
    diac_hits = sum(
        1
        for ch in txt
        if ord(ch) >= 128 and (
            ch in _YORUBA_SUBDOTS
            or any(unicodedata.category(c) == "Mn" for c in unicodedata.normalize("NFD", ch))
        )
    )
    return (diac_hits / float(len(txt))) >= 0.05


def _deduplicate_paragraphs(
    txt: str, seen_paragraphs: set[bytes], min_para_len: int = 40
) -> tuple[str, int, int]:
    """Supprime les paragraphes deja vus dans des documents precedents."""
    lines = [ln.strip() for ln in txt.splitlines() if ln.strip()]
    kept: list[str] = []
    dropped_count = 0
    for ln in lines:
        if len(ln) >= min_para_len:
            norm = re.sub(r"\s+", " ", ln.lower()).encode("utf-8", errors="ignore")
            h = hashlib.sha256(norm).digest()[:16]
            if h in seen_paragraphs:
                dropped_count += 1
                continue
            seen_paragraphs.add(h)
        kept.append(ln)
    cleaned = "\n".join(kept).strip()
    if txt.endswith("\n\n") and cleaned:
        cleaned += "\n\n"
    return cleaned, len(kept), dropped_count


def _doc_word_shingles(txt: str, k: int = 5) -> set[bytes]:
    """Calcule les empreintes 8 octets de k-shingles lexicaux normalises."""
    raw_words = [w.strip(".,;:!?\"'()[]{}-") for w in txt.lower().split()]
    words = [w for w in raw_words if w]
    if len(words) < k:
        return set()
    shingles: set[bytes] = set()
    for idx in range(len(words) - k + 1):
        gram = " ".join(words[idx : idx + k]).encode("utf-8", errors="ignore")
        shingles.add(hashlib.sha256(gram).digest()[:8])
    return shingles


def _has_excessive_internal_repetition(txt: str) -> bool:
    """Detecte les textes degeneres ou extremement repetitifs."""
    raw_words = [w.strip(".,;:!?\"'()[]{}-") for w in txt.lower().split()]
    words = [w for w in raw_words if w]
    if len(words) >= 30 and (len(set(words)) / float(len(words))) < 0.20:
        return True
    return False


_JW_MARKERS = ("jehovah", "jw.org", "watchtower", "wol.jw.org")


def _is_jw_boilerplate(txt: str) -> bool:
    """Detecte les modeles explicites de textes religieux repetitifs JW/Watchtower."""
    low = txt.lower()
    return any(marker in low for marker in _JW_MARKERS)


def _doc_split_bucket_trilingual(doc_bytes: bytes) -> str:
    """Split deterministe SHA-256 pour corpus trilingue (90% train / 5% val / 5% test)."""
    digest = hashlib.sha256(doc_bytes).digest()
    bucket = int.from_bytes(digest[:4], "little") % 1000
    if bucket < 900:
        return "train"
    if bucket < 950:
        return "val"
    return "test"


_SYNTHETIC_YORUBA_PARAGRAPHS = [
    "Ìmọ̀ sáyẹ́ǹsì àti ìwádìí ìmọ̀-ẹ̀rọ ní ilẹ̀ Áfíríkà ń gbòòrò sí i pẹ̀lú àwọn èdè abínibí wa.",
    "Ìlera ní Yorùbá pè ní oògùn ọrọ̀, àláfíà ẹni kọ̀ọ̀kan kò sì gbọdọ̀ jẹ́ ohun tí a óò fi ṣeré rárá.",
    "Ní ìlú Èkó àti Ìbàdàn, àwọn akẹ́kọ̀ọ́ ń kọ́ bí ẹ̀rọ ayélujára ṣe lè lóye àmì ohùn òkè, àárín àti ìsàlẹ̀.",
    "Ìdàgbàsókè iṣẹ́ àgbẹ̀ gẹ́gẹ́ bíi ọkà, iṣu àti ẹ̀gúsí nílò ìṣirò ojú-ọjọ́ tí ó péye lójoojúmọ́.",
    "Àṣà àti ìtàn Yorùbá níí ṣe pẹ̀lú ọgbọ́n àtẹnudẹ́nu, oge àti ìbáṣepọ̀ rere láàárín àwọn ènìyàn.",
    "Kíkọ́ èdè abínibí láì lo ìpínsọ̀rọ̀ BPE dúró gẹ́gẹ́ bíi ìṣẹ̀dá tuntun fún àwọn èdè tó ní àmì ohùn.",
    "Ọ̀rọ̀ kọ̀ọ̀kan nínú èdè Yorùbá ní ìtumọ̀ tó yàtọ̀ nígbà tí àmì ohùn àti àmì ìsàlẹ̀ bá yí padà.",
    "Ìfọwọ́sowọ́pọ̀ àwọn onímọ̀ ẹ̀rọ ní Ìwọ̀ Oòrùn Áfíríkà ń mú ìdàgbàsókè ìmọ̀-ẹ̀rọ bá gbogbo ènìyàn.",
]

_SYNTHETIC_FONGBE_PARAGRAPHS = [
    "Nǔkplɔ́nmɛ ɖò Benɛɛto mɛ ɔ, mǐ nɔ́ kplɔ́n lee mǐ ná zán nǔnywɛ xwítíxwítí ɖò gbe mǐtɔn mɛ gbɔn é.",
    "Wěmàxòkplé sùpípù tɔn ɔ tìtómɛ nù jíjlá tɔn ɖê nɔ́ kplé gbètóxwé gègě ɖò Benɛɛ kpo Tógó kpo.",
    "Fɔngbè nyí gbe ɖé bɔ gbèzǐn kpo wuntun lɛ́ kpo ɖò tàjí tɔn, bɔ è ɖó ná nyá ɖɛ̌ ɖò wěmà mɛ.",
    "Gbɛ̀tà gbɛ̀ ɔ́ bí tɔn ɖɔ xó dó acɛ gbɛ̀tɔ́ lɛ́ tɔn kpó sísí e è ɖó ná ɖó nú yě lɛ́ kpó wú.",
    "Ɖò Kutɔnu kpó Agbǒmɛ̀ kpó ɔ́, dɔ̌nkpɛvú lɛ́ ń wà nǔnywɛ xwítíxwítí sín azɔ̌ dó bló nǔ yɔ̀yɔ̌.",
    "Gletoxo lɛ́ ń kplɔ́n lee yě ná zán xókwín gbe tɔn lɛ́ gbɔn ɖò mɔ̀ ɛntɛnɛti tɔn jǐ.",
    "Azɔ̌xwé lɛ́ kpó wěmàxɔmɛ́ lɛ́ kpó ń gɔ́ alɔ nú nǔkplɔ́nmɛ gbe tɔn lɛ́ sín lìnlìn ɖò Benɛɛ.",
    "É nyí nǔ tàjì ɖɔ mɔ̀ ɔ́ ní mɔ̀nùjɛ̀ wuntun kpɛví lɛ́ mɛ ma gbà wekwin lɛ́ ɖò àmàcìnlìn mɛ ó.",
]


def _utf8_safe_cut(src: bytes | bytearray, pos: int, target_end: int) -> int:
    """Aligne une coupure d'octets sur une frontiere UTF-8 valide (preferentiellement fin de ligne)."""
    end = min(len(src), max(pos + 1, target_end))
    if end >= len(src):
        return len(src)
    search_start = min(end, pos + max(1, (end - pos) // 2))
    nl = src.rfind(b"\n", search_start, end)
    if nl >= pos:
        return nl + 1
    while end > pos + 1 and ((src[end] & 0xC0) == 0x80 or src[end] in (0xCC, 0xCD)):
        end -= 1
    return end


def _interleave_language_blocks(
    streams: dict[str, bytes],
    weights: dict[str, float],
    target_bytes: int,
    block_size: int = 4096,
) -> bytes:
    """Entrelace des blocs alignes UTF-8 entre langues selon des poids cibles."""
    langs = [k for k in streams if len(streams[k]) > 0 and weights.get(k, 0.0) > 0.0]
    if not langs:
        return b""
    w_sum = sum(weights[k] for k in langs)
    norm_w = {k: weights[k] / w_sum for k in langs}

    offsets = {k: 0 for k in langs}
    written = {k: 0 for k in langs}
    out = bytearray()
    total_written = 0

    while total_written < target_bytes:
        cur_tot = max(1, total_written)
        lang = max(langs, key=lambda k: norm_w[k] - (written[k] / float(cur_tot)))
        src = streams[lang]
        pos = offsets[lang]
        end = _utf8_safe_cut(src, pos, pos + block_size)
        chunk = src[pos:end]
        offsets[lang] = end if end < len(src) else 0
        if not chunk:
            end0 = _utf8_safe_cut(src, 0, block_size)
            chunk = src[:end0]
        out.extend(chunk)
        written[lang] += len(chunk)
        total_written += len(chunk)

    return bytes(out)


def prepare_synthetic_trilingual_corpus(
    out_dir: str | Path, target_mb: float = 0.24, seed: int = 42
) -> dict[str, Any]:
    """Genere un corpus trilingue FR/YO/FON deterministe hors-ligne pour tests et --quick."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    stats_path = out / "corpus_stats.json"
    if (
        stats_path.exists()
        and (out / "train.bin").exists()
        and (out / "test_fr.bin").exists()
        and (out / "test_yo.bin").exists()
        and (out / "test_fon.bin").exists()
    ):
        return json.loads(stats_path.read_text(encoding="utf-8"))

    rng = np.random.default_rng(seed)
    per_lang_bytes = max(int((target_mb / 3.0) * 1024 * 1024), 24_000)

    lang_pools = {
        "fr": _SYNTHETIC_FRENCH_PARAGRAPHS,
        "yo": _SYNTHETIC_YORUBA_PARAGRAPHS,
        "fon": _SYNTHETIC_FONGBE_PARAGRAPHS,
    }
    lang_splits: dict[str, dict[str, bytearray]] = {
        k: {"train": bytearray(), "val": bytearray(), "test": bytearray()}
        for k in lang_pools
    }
    docs_total = 0

    for lang, paras in lang_pools.items():
        bufs = lang_splits[lang]
        idx = 0
        while sum(len(b) for b in bufs.values()) < per_lang_bytes:
            perm = rng.permutation(len(paras))
            doc = _normalize_doc(" ".join(paras[i] for i in perm[:3]) + f" ({lang}-{idx}).") + "\n\n"
            doc_b = doc.encode("utf-8")
            bucket = _doc_split_bucket_trilingual(doc_b)
            bufs[bucket].extend(doc_b)
            idx += 1
            docs_total += 1
        # Garantit des splits non vides et UTF-8 valides en mode miniature
        if len(bufs["val"]) < 2048 and len(bufs["train"]) > 0:
            c1 = _utf8_safe_cut(bufs["train"], 0, 2048)
            bufs["val"].extend(bufs["train"][:c1])
        if len(bufs["test"]) < 2048 and len(bufs["train"]) > 0:
            c1 = _utf8_safe_cut(bufs["train"], 0, 2048)
            if len(bufs["train"]) > c1 + 512:
                c2 = _utf8_safe_cut(bufs["train"], c1, c1 + 2048)
                bufs["test"].extend(bufs["train"][c1:c2])
            else:
                bufs["test"].extend(bufs["train"][:c1])
        for sp in ("train", "val", "test"):
            (out / f"{sp}_{lang}.bin").write_bytes(bytes(bufs[sp]))

    train_bytes = _interleave_language_blocks(
        {k: bytes(lang_splits[k]["train"]) for k in ("fr", "yo", "fon")},
        {"fr": 0.40, "yo": 0.35, "fon": 0.25},
        target_bytes=sum(len(lang_splits[k]["train"]) for k in ("fr", "yo", "fon")),
        block_size=1024,
    )
    val_bytes = _interleave_language_blocks(
        {k: bytes(lang_splits[k]["val"]) for k in ("fr", "yo", "fon")},
        {"fr": 1.0 / 3.0, "yo": 1.0 / 3.0, "fon": 1.0 / 3.0},
        target_bytes=sum(len(lang_splits[k]["val"]) for k in ("fr", "yo", "fon")),
        block_size=1024,
    )
    test_bytes = _interleave_language_blocks(
        {k: bytes(lang_splits[k]["test"]) for k in ("fr", "yo", "fon")},
        {"fr": 1.0 / 3.0, "yo": 1.0 / 3.0, "fon": 1.0 / 3.0},
        target_bytes=sum(len(lang_splits[k]["test"]) for k in ("fr", "yo", "fon")),
        block_size=1024,
    )
    (out / "train.bin").write_bytes(train_bytes)
    (out / "val.bin").write_bytes(val_bytes)
    (out / "test.bin").write_bytes(test_bytes)

    stats = {
        "source": "synthetic_trilingual_offline (fr+yo+fon)",
        "seed": seed,
        "train_bytes": len(train_bytes),
        "val_bytes": len(val_bytes),
        "test_bytes": len(test_bytes),
        "docs_total": docs_total,
        "per_language": {
            lang: {
                "train_bytes": len(lang_splits[lang]["train"]),
                "val_bytes": len(lang_splits[lang]["val"]),
                "test_bytes": len(lang_splits[lang]["test"]),
            }
            for lang in ("fr", "yo", "fon")
        },
    }
    stats_path.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    return stats


def compute_balanced_train_weights(
    unique_train_bytes: dict[str, int],
    max_bytes_seen: int,
    sampling_alpha: float = 0.5,
    max_epochs_per_lang: float = 3.5,
    min_weight: float = 0.03,
) -> dict[str, float]:
    """Calcule des poids d'entrainement par temperature avec plafonnement d'epoques."""
    langs = [k for k, v in unique_train_bytes.items() if int(v) > 0]
    if not langs:
        return {}
    alpha = max(0.0, float(sampling_alpha))
    raw = {k: float(unique_train_bytes[k]) ** alpha for k in langs}
    raw_sum = sum(raw.values())
    if raw_sum <= 0.0:
        return {k: 1.0 / float(len(langs)) for k in langs}
    if max_bytes_seen <= 0 or max_epochs_per_lang <= 0:
        return {k: v / raw_sum for k, v in raw.items()}

    caps = {
        k: max(
            float(min_weight),
            (float(max_epochs_per_lang) * float(unique_train_bytes[k])) / float(max_bytes_seen),
        )
        for k in langs
    }
    cap_sum = sum(caps.values())
    if cap_sum <= 1.0 + 1e-12:
        return {k: v / cap_sum for k, v in caps.items()}

    fixed: set[str] = set()
    out = {k: 0.0 for k in langs}
    while True:
        changed = False
        rem_budget = 1.0 - sum(out[k] for k in fixed)
        free = [k for k in langs if k not in fixed]
        if not free:
            break
        free_raw_sum = sum(raw[k] for k in free)
        if free_raw_sum <= 0.0:
            for k in free:
                out[k] = rem_budget / float(len(free))
            break
        for k in free:
            cand = rem_budget * (raw[k] / free_raw_sum)
            if cand > caps[k] + 1e-12:
                out[k] = caps[k]
                fixed.add(k)
                changed = True
        if not changed:
            for k in free:
                out[k] = rem_budget * (raw[k] / free_raw_sum)
            break
    total = sum(out.values())
    return {k: round(v / total, 6) for k, v in out.items()}


def prepare_african_trilingual_corpus(
    out_dir: str | Path,
    target_fr_mb: float = 24.0,
    target_yo_mb: float = 24.0,
    target_fon_mb: float = 12.0,
    seed: int = 42,
    max_bytes_seen: int = 256_000_000,
    sampling_alpha: float = 0.5,
    max_epochs_per_lang: float = 3.5,
) -> dict[str, Any]:
    """Construit un corpus officiel FR + Yoruba + Fongbe filtre, deduplique et equilibre."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    stats_path = out / "corpus_stats.json"
    if (
        stats_path.exists()
        and (out / "train.bin").exists()
        and (out / "test_fr.bin").exists()
        and (out / "test_yo.bin").exists()
        and (out / "test_fon.bin").exists()
    ):
        return json.loads(stats_path.read_text(encoding="utf-8"))

    def _collect_filtered_lang(
        lang: str,
        target_bytes: int,
        sources: list[tuple[str, str, str, int]],
        filter_fn: Any | None,
        enable_dedup: bool = False,
        shingle_overlap_threshold: float = 0.55,
        max_jw_docs: int | None = None,
        min_cleaned_len: int = 100,
    ) -> tuple[dict[str, bytes], dict[str, Any]]:
        splits = {"train": bytearray(), "val": bytearray(), "test": bytearray()}
        seen: set[bytes] = set()
        seen_paragraphs: set[bytes] = set()
        seen_shingles: set[bytes] = set()
        docs_kept = 0
        docs_rejected = 0
        docs_dedup_rejected = 0
        docs_domain_capped = 0
        paragraphs_deduped = 0
        source_docs_kept: dict[str, int] = {}
        jw_kept = 0
        total_collected = 0

        iters: list[tuple[str, Iterator[str] | None]] = []
        for ds_name, cfg_name, field_mode, group_chars in sources:
            src_tag = f"{ds_name}:{cfg_name}"
            try:
                it = _stream_hf_texts(
                    ds_name,
                    cfg_name,
                    min_len=80,
                    field_mode=field_mode,
                    group_target_chars=group_chars,
                )
                first = next(it)

                def _prepend(f: str, r: Iterator[str]) -> Iterator[str]:
                    yield f
                    yield from r

                iters.append((src_tag, _prepend(first, it)))
                source_docs_kept[src_tag] = 0
            except Exception:
                continue

        def _process_candidate(src_tag: str, doc: str) -> None:
            nonlocal docs_kept, docs_rejected, docs_dedup_rejected, docs_domain_capped
            nonlocal paragraphs_deduped, jw_kept, total_collected
            if filter_fn is not None and not filter_fn(doc):
                docs_rejected += 1
                return

            cleaned = doc
            if enable_dedup:
                if _has_excessive_internal_repetition(cleaned):
                    docs_dedup_rejected += 1
                    return
                if max_jw_docs is not None and _is_jw_boilerplate(cleaned) and jw_kept >= max_jw_docs:
                    docs_domain_capped += 1
                    return

                shingles = _doc_word_shingles(cleaned, k=5)
                if len(shingles) >= 8:
                    hits = sum(1 for s in shingles if s in seen_shingles)
                    if (hits / float(len(shingles))) >= shingle_overlap_threshold:
                        docs_dedup_rejected += 1
                        return

                cleaned_p, kept_cnt, drop_cnt = _deduplicate_paragraphs(cleaned, seen_paragraphs, min_para_len=40)
                paragraphs_deduped += drop_cnt
                total_paras = kept_cnt + drop_cnt
                if drop_cnt > 0 and total_paras > 0 and (drop_cnt / float(total_paras)) > 0.70:
                    docs_dedup_rejected += 1
                    return
                if len(cleaned_p.strip()) < min_cleaned_len or _has_excessive_internal_repetition(cleaned_p):
                    docs_dedup_rejected += 1
                    return
                cleaned = cleaned_p
                if len(seen_shingles) < 2_500_000 and shingles:
                    seen_shingles.update(shingles)

            doc_b = cleaned.encode("utf-8", errors="ignore")
            h = hashlib.sha256(doc_b).digest()[:16]
            if h in seen:
                docs_dedup_rejected += 1
                return
            seen.add(h)
            if max_jw_docs is not None and _is_jw_boilerplate(cleaned):
                jw_kept += 1
            sp = _doc_split_bucket_trilingual(doc_b)
            splits[sp].extend(doc_b)
            total_collected += len(doc_b)
            docs_kept += 1
            source_docs_kept[src_tag] = source_docs_kept.get(src_tag, 0) + 1

        if lang == "fr" and len(iters) >= 2:
            turn = 0
            active = list(iters)
            while total_collected < target_bytes and active:
                idx = turn % len(active)
                src_tag, it = active[idx]
                assert it is not None
                try:
                    doc = next(it)
                except StopIteration:
                    active.pop(idx)
                    continue
                turn += 1
                _process_candidate(src_tag, doc)
        else:
            for src_tag, it in iters:
                if total_collected >= target_bytes or it is None:
                    continue
                for doc in it:
                    if total_collected >= target_bytes:
                        break
                    _process_candidate(src_tag, doc)

        if total_collected == 0:
            raise RuntimeError(f"Aucune donnee propre collectee pour la langue '{lang}'")
        for sp in ("train", "val", "test"):
            (out / f"{sp}_{lang}.bin").write_bytes(bytes(splits[sp]))
        lang_counts = {
            "docs_kept": docs_kept,
            "docs_rejected": docs_rejected,
            "docs_dedup_rejected": docs_dedup_rejected,
            "docs_domain_capped": docs_domain_capped,
            "paragraphs_deduped": paragraphs_deduped,
            "source_docs_kept": source_docs_kept,
        }
        return {sp: bytes(splits[sp]) for sp in ("train", "val", "test")}, lang_counts

    fr_splits, fr_counts = _collect_filtered_lang(
        "fr",
        int(target_fr_mb * 1024 * 1024),
        [
            ("wikimedia/wikipedia", "20231101.fr", "text", 0),
            ("HuggingFaceFW/fineweb-2", "fra_Latn", "text", 0),
        ],
        filter_fn=None,
    )
    yo_splits, yo_counts = _collect_filtered_lang(
        "yo",
        int(target_yo_mb * 1024 * 1024),
        [
            ("masakhane/masakhanews", "yor", "headline_text", 0),
            ("HuggingFaceFW/fineweb-2", "yor_Latn", "text", 0),
            ("wikimedia/wikipedia", "20231101.yo", "text", 0),
        ],
        filter_fn=_is_clean_yoruba,
        enable_dedup=True,
        shingle_overlap_threshold=0.65,
        max_jw_docs=None,
        min_cleaned_len=150,
    )
    fon_splits, fon_counts = _collect_filtered_lang(
        "fon",
        int(target_fon_mb * 1024 * 1024),
        [
            ("HuggingFaceFW/fineweb-2", "fon_Latn", "text", 0),
            ("wikimedia/wikipedia", "20231101.fon", "text", 0),
            ("cis-lmu/Glot500", "fon_Latn", "text", 750),
            ("FrancophonIA/Fon_French_Daily_Dialogues_Parallel_Data", "default", "fon_sentence", 600),
            ("Shads229/french-fongbe-corpus", "default", "messages_assistant", 750),
        ],
        filter_fn=_is_clean_fongbe,
        enable_dedup=True,
        shingle_overlap_threshold=0.55,
        max_jw_docs=250,
        min_cleaned_len=100,
    )

    per_lang_splits = {"fr": fr_splits, "yo": yo_splits, "fon": fon_splits}
    per_lang_counts = {"fr": fr_counts, "yo": yo_counts, "fon": fon_counts}
    unique_train_map = {k: len(per_lang_splits[k]["train"]) for k in ("fr", "yo", "fon")}
    train_weights = compute_balanced_train_weights(
        unique_train_map,
        max_bytes_seen=int(max_bytes_seen),
        sampling_alpha=float(sampling_alpha),
        max_epochs_per_lang=float(max_epochs_per_lang),
    )
    expected_epochs = {
        k: round((float(max_bytes_seen) * float(train_weights[k])) / float(max(1, unique_train_map[k])), 2)
        for k in ("fr", "yo", "fon")
    }
    target_train_total = int((target_fr_mb + target_yo_mb + target_fon_mb) * 0.90 * 1024 * 1024)
    raw_train_total = sum(unique_train_map.values())
    train_bytes = _interleave_language_blocks(
        {k: per_lang_splits[k]["train"] for k in ("fr", "yo", "fon")},
        train_weights,
        target_bytes=max(raw_train_total, target_train_total),
        block_size=4096,
    )
    val_total = sum(len(per_lang_splits[k]["val"]) for k in ("fr", "yo", "fon"))
    val_bytes = _interleave_language_blocks(
        {k: per_lang_splits[k]["val"] for k in ("fr", "yo", "fon")},
        {"fr": 1.0 / 3.0, "yo": 1.0 / 3.0, "fon": 1.0 / 3.0},
        target_bytes=val_total,
        block_size=4096,
    )
    test_total = sum(len(per_lang_splits[k]["test"]) for k in ("fr", "yo", "fon"))
    test_bytes = _interleave_language_blocks(
        {k: per_lang_splits[k]["test"] for k in ("fr", "yo", "fon")},
        {"fr": 1.0 / 3.0, "yo": 1.0 / 3.0, "fon": 1.0 / 3.0},
        target_bytes=test_total,
        block_size=4096,
    )
    (out / "train.bin").write_bytes(train_bytes)
    (out / "val.bin").write_bytes(val_bytes)
    (out / "test.bin").write_bytes(test_bytes)

    stats = {
        "source": "african_trilingual_official_v07 (FR: wiki+fw2 | YO: masakhanews+fw2+wiki | FON: fw2+wiki+glot500+ffr_daily+shads229)",
        "dedup_version": "v0.7",
        "seed": seed,
        "sampling_alpha": float(sampling_alpha),
        "max_epochs_per_lang": float(max_epochs_per_lang),
        "train_weights": train_weights,
        "expected_epochs": expected_epochs,
        "train_bytes": len(train_bytes),
        "val_bytes": len(val_bytes),
        "test_bytes": len(test_bytes),
        "docs_total": sum(per_lang_counts[lk]["docs_kept"] for lk in ("fr", "yo", "fon")),
        "per_language": {
            lk: {
                **per_lang_counts[lk],
                "train_bytes": len(per_lang_splits[lk]["train"]),
                "val_bytes": len(per_lang_splits[lk]["val"]),
                "test_bytes": len(per_lang_splits[lk]["test"]),
            }
            for lk in ("fr", "yo", "fon")
        },
    }
    stats_path.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    return stats


def prepare_french_corpus(
    out_dir: str | Path,
    target_mb: float = 80.0,
    mix_fineweb: bool = True,
    seed: int = 42,
) -> dict[str, Any]:
    """Telecharge en streaming 50% Wikipedia FR + 50% FineWeb-2 FR et ecrit train/val/test.bin."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    stats_path = out / "corpus_stats.json"
    if stats_path.exists() and (out / "train.bin").exists() and (out / "val.bin").exists() and (out / "test.bin").exists():
        return json.loads(stats_path.read_text(encoding="utf-8"))

    target_bytes = int(target_mb * 1024 * 1024)
    wiki_iter = _stream_hf_texts("wikimedia/wikipedia", "20231101.fr")

    fw_iter: Iterator[str] | None = None
    actual_source = "wikimedia/wikipedia:20231101.fr"
    if mix_fineweb:
        try:
            fw_iter = _stream_hf_texts("HuggingFaceFW/fineweb-2", "fra_Latn")
            first_fw = next(fw_iter)
            # Re-enchaine le premier element sans le perdre
            def _prepend_first(first: str, rest: Iterator[str]) -> Iterator[str]:
                yield first
                yield from rest

            fw_iter = _prepend_first(first_fw, fw_iter)
            actual_source = "50% wikimedia/wikipedia:20231101.fr + 50% HuggingFaceFW/fineweb-2:fra_Latn"
        except Exception:
            fw_iter = None

    train_f = (out / "train.bin").open("wb")
    val_f = (out / "val.bin").open("wb")
    test_f = (out / "test.bin").open("wb")

    counts = {"train_bytes": 0, "val_bytes": 0, "test_bytes": 0, "docs_total": 0}
    use_fw_turn = False
    try:
        while (counts["train_bytes"] + counts["val_bytes"] + counts["test_bytes"]) < target_bytes:
            doc_txt: str | None = None
            if fw_iter is not None and use_fw_turn:
                try:
                    doc_txt = next(fw_iter)
                except StopIteration:
                    fw_iter = None
            if doc_txt is None:
                try:
                    doc_txt = next(wiki_iter)
                except StopIteration:
                    if fw_iter is not None:
                        doc_txt = next(fw_iter, None)
                    if doc_txt is None:
                        break
            use_fw_turn = not use_fw_turn

            doc_bytes = doc_txt.encode("utf-8", errors="ignore")
            split = _doc_split_bucket(doc_bytes)
            if split == "train":
                train_f.write(doc_bytes)
                counts["train_bytes"] += len(doc_bytes)
            elif split == "val":
                val_f.write(doc_bytes)
                counts["val_bytes"] += len(doc_bytes)
            else:
                test_f.write(doc_bytes)
                counts["test_bytes"] += len(doc_bytes)
            counts["docs_total"] += 1
    finally:
        train_f.close()
        val_f.close()
        test_f.close()

    stats = {"source": actual_source, "seed": seed, **counts}
    stats_path.write_text(json.dumps(stats, indent=2), encoding="utf-8")
    return stats


class _BPEEncoding:
    """Conteneur compatible avec le champ .ids des tokeniseurs Hugging Face."""

    __slots__ = ("ids",)

    def __init__(self, ids: list[int]) -> None:
        self.ids = ids


def _merge_pair(seq: list[int], a: int, b: int, new_id: int) -> list[int]:
    out: list[int] = []
    i = 0
    n = len(seq)
    while i < n:
        if i + 1 < n and seq[i] == a and seq[i + 1] == b:
            out.append(new_id)
            i += 2
        else:
            out.append(seq[i])
            i += 1
    return out


class SimpleByteBPE:
    """Tokeniseur Byte-Level BPE pur Python avec repli sans <unk> sur 256 octets."""

    _PRETOK_RE = re.compile(r" ?[^\s\d\W]+| ?\d+|\s+|.", re.UNICODE)

    def __init__(self, merges: list[tuple[int, int, int]]) -> None:
        self.merges_list = merges
        self.merges: dict[tuple[int, int], int] = {(a, b): nid for a, b, nid in merges}
        self.token_bytes: dict[int, bytes] = {i: bytes([i]) for i in range(256)}
        for a, b, nid in merges:
            self.token_bytes[nid] = self.token_bytes[a] + self.token_bytes[b]
        self._word_cache: dict[str, list[int]] = {}

    def get_vocab_size(self) -> int:
        return len(self.token_bytes)

    def encode(self, text: str) -> _BPEEncoding:
        out_ids: list[int] = []
        for piece in self._PRETOK_RE.findall(text):
            cached = self._word_cache.get(piece)
            if cached is not None:
                out_ids.extend(cached)
                continue
            seq = list(piece.encode("utf-8", errors="ignore"))
            while len(seq) >= 2:
                best_pair: tuple[int, int] | None = None
                best_id = 1 << 30
                for j in range(len(seq) - 1):
                    cand = (seq[j], seq[j + 1])
                    nid = self.merges.get(cand)
                    if nid is not None and nid < best_id:
                        best_id = nid
                        best_pair = cand
                if best_pair is None:
                    break
                seq = _merge_pair(seq, best_pair[0], best_pair[1], best_id)
            if len(self._word_cache) < 200_000:
                self._word_cache[piece] = seq
            out_ids.extend(seq)
        return _BPEEncoding(out_ids)

    def decode(self, ids: Sequence[int]) -> str:
        raw = b"".join(self.token_bytes.get(int(idx), b"") for idx in ids)
        return raw.decode("utf-8", errors="replace")

    def save(self, path: str | Path) -> None:
        payload = {"format": "simple_byte_bpe_v1", "merges": [list(m) for m in self.merges_list]}
        Path(path).write_text(json.dumps(payload), encoding="utf-8")

    @classmethod
    def from_file(cls, path: str | Path) -> "SimpleByteBPE":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        merges = [(int(a), int(b), int(nid)) for a, b, nid in payload["merges"]]
        return cls(merges)

    @classmethod
    def train(cls, text: str, vocab_size: int = 8192, min_frequency: int = 2) -> "SimpleByteBPE":
        word_freq = Counter(cls._PRETOK_RE.findall(text))
        seqs: list[list[int]] = []
        counts: list[int] = []
        for piece, cnt in word_freq.items():
            b = list(piece.encode("utf-8", errors="ignore"))
            if b:
                seqs.append(b)
                counts.append(int(cnt))

        pair_counts: Counter[tuple[int, int]] = Counter()
        pair_words: dict[tuple[int, int], set[int]] = defaultdict(set)
        for wi, seq in enumerate(seqs):
            cnt = counts[wi]
            for j in range(len(seq) - 1):
                p = (seq[j], seq[j + 1])
                pair_counts[p] += cnt
                pair_words[p].add(wi)

        merges: list[tuple[int, int, int]] = []
        n_merges = max(0, int(vocab_size) - 256)
        for idx in range(n_merges):
            if not pair_counts:
                break
            best_pair, best_cnt = max(pair_counts.items(), key=lambda kv: kv[1])
            if best_cnt < min_frequency:
                break
            new_id = 256 + idx
            a, b = best_pair
            merges.append((a, b, new_id))

            affected = list(pair_words.pop(best_pair, ()))
            for wi in affected:
                seq = seqs[wi]
                cnt = counts[wi]
                for j in range(len(seq) - 1):
                    old_p = (seq[j], seq[j + 1])
                    if old_p in pair_counts:
                        pair_counts[old_p] -= cnt
                        if pair_counts[old_p] <= 0:
                            pair_counts.pop(old_p, None)
                    if old_p in pair_words:
                        pair_words[old_p].discard(wi)
                new_seq = _merge_pair(seq, a, b, new_id)
                seqs[wi] = new_seq
                for j in range(len(new_seq) - 1):
                    npair = (new_seq[j], new_seq[j + 1])
                    pair_counts[npair] += cnt
                    pair_words[npair].add(wi)
            pair_counts.pop(best_pair, None)

        return cls(merges)


def train_bpe_tokenizer(
    train_bin_path: str | Path, out_json_path: str | Path, vocab_size: int = 8192
) -> Any:
    """Entraine un tokeniseur ByteLevel BPE strictement sur train.bin."""
    out_path = Path(out_json_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.exists():
        raw_json = out_path.read_text(encoding="utf-8")
        if '"simple_byte_bpe_v1"' in raw_json:
            return SimpleByteBPE.from_file(out_path)
        from tokenizers import Tokenizer  # type: ignore[import-not-found]

        return Tokenizer.from_file(str(out_path))

    raw = Path(train_bin_path).read_bytes()
    try:
        from tokenizers import Tokenizer  # type: ignore[import-not-found]
        from tokenizers.decoders import ByteLevel as ByteLevelDecoder  # type: ignore[import-not-found]
        from tokenizers.models import BPE  # type: ignore[import-not-found]
        from tokenizers.pre_tokenizers import ByteLevel as ByteLevelPreTok  # type: ignore[import-not-found]
        from tokenizers.trainers import BpeTrainer  # type: ignore[import-not-found]

        tok = Tokenizer(BPE(unk_token="<unk>"))
        tok.pre_tokenizer = ByteLevelPreTok(add_prefix_space=False)
        tok.decoder = ByteLevelDecoder()
        trainer = BpeTrainer(
            vocab_size=int(vocab_size),
            min_frequency=2,
            special_tokens=["<unk>"],
            initial_alphabet=ByteLevelPreTok.alphabet(),
        )
        sample_text = raw[: min(len(raw), 40 * 1024 * 1024)].decode("utf-8", errors="ignore")
        lines = [ln for ln in sample_text.splitlines() if ln.strip()]
        tok.train_from_iterator(lines, trainer=trainer)
        tok.save(str(out_path))
        return tok
    except ImportError:
        sample_text = raw[: min(len(raw), 4 * 1024 * 1024)].decode("utf-8", errors="ignore")
        simple_tok = SimpleByteBPE.train(sample_text, vocab_size=int(vocab_size), min_frequency=2)
        simple_tok.save(out_path)
        return simple_tok


def encode_bin_with_bpe(
    bin_path: str | Path, tokenizer: Any, out_npy_path: str | Path
) -> tuple[np.ndarray, int]:
    """Encode un fichier UTF-8 .bin en ids BPE uint16 et retourne (ids, n_utf8_bytes)."""
    raw_bytes = Path(bin_path).read_bytes()
    n_bytes = len(raw_bytes)
    text = raw_bytes.decode("utf-8", errors="ignore")
    chunk_chars = 250_000
    all_ids: list[int] = []
    for start in range(0, len(text), chunk_chars):
        enc = tokenizer.encode(text[start : start + chunk_chars])
        all_ids.extend(enc.ids)
    arr = np.asarray(all_ids, dtype=np.int32)
    Path(out_npy_path).parent.mkdir(parents=True, exist_ok=True)
    np.save(str(out_npy_path), arr)
    return arr, n_bytes


class ByteChunkDataset(Dataset):
    """Jeu de fenetres d'octets mappe memoire (O(1) RAM) sur un fichier .bin."""

    def __init__(self, bin_path: str | Path, seq_len: int, stride: int | None = None) -> None:
        self.data = np.memmap(str(bin_path), dtype=np.uint8, mode="r")
        self.seq_len = int(seq_len)
        self.stride = int(stride) if stride is not None else self.seq_len
        usable = len(self.data) - (self.seq_len + 1)
        self.n_chunks = max(0, usable // self.stride + 1) if usable >= 0 else 0

    def __len__(self) -> int:
        return self.n_chunks

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        start = idx * self.stride
        chunk = np.asarray(self.data[start : start + self.seq_len + 1], dtype=np.int64)
        x = torch.from_numpy(chunk[:-1])
        y = torch.from_numpy(chunk[1:])
        return x, y


class BPEChunkDataset(Dataset):
    """Jeu de fenetres de tokens BPE mappe memoire."""

    def __init__(self, npy_path: str | Path, seq_len: int, stride: int | None = None) -> None:
        self.data = np.load(str(npy_path), mmap_mode="r")
        self.seq_len = int(seq_len)
        self.stride = int(stride) if stride is not None else self.seq_len
        usable = len(self.data) - (self.seq_len + 1)
        self.n_chunks = max(0, usable // self.stride + 1) if usable >= 0 else 0

    def __len__(self) -> int:
        return self.n_chunks

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        start = idx * self.stride
        chunk = np.asarray(self.data[start : start + self.seq_len + 1], dtype=np.int64)
        x = torch.from_numpy(chunk[:-1])
        y = torch.from_numpy(chunk[1:])
        return x, y
