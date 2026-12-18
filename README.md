# GbeByte (`gbebyte-slm`)

**Petit Modèle de Langage (SLM) Sans Tokeniseur fondé sur l'isomorphisme exact `1 Octet UTF-8 <-> 1 Du de Matrice-256`**

> **Statut :** Prototype de recherche Phase 2A en cours d'expérimentation GPU (premiers résultats reproductibles vérifiés sur Kaggle Tesla T4 `v0.1`).
> Compagnon de [Matrice-256 / bokono](https://github.com/CedBag/matrice-256), construit au-dessus du package PyPI `bokono>=4.3.0` (`pip install bokono`).
> *Origine du nom :* **Gbè** (premier Kpoli canonique `0000` et mot fongbè désignant la vie / la parole / le langage) + **Byte** (l'octet universel de 8 bits = 1 Du sur `16 x 16 = 256` états).

---

## Pourquoi GbeByte ?

Les grands modèles de langage classiques découpent le texte via des tokeniseurs statiques (BPE), ce qui engendre une "taxe de tokenisation" (jusqu'à 3x à 15x plus de tokens sur les langues africaines peu dotées) et mobilise des centaines de millions de paramètres dans une table de vocabulaire figée.

**GbeByte** supprime le tokeniseur et exploite une identité binaire exacte entre **UTF-8 (RFC 3629)** et **Matrice-256 (`bokono`)** :
- Tout octet `b in {0..255}` se factorise bijectivement en deux Kpoli 4 bits : `i = b >> 4` (Kpoli gauche) et `j = b & 0x0F` (Kpoli droit), avec `du_id = 16*i + j`.
- Le Kpoli gauche `i` encode directement la grammaire UTF-8 : `i in {8..11}` (`SA, KA, TULA, TURUKPE`) identifie **à coup sûr les 64 octets de continuation UTF-8**, interdisant toute coupure de patch au milieu d'un caractère accentué (`é`, `à`, `ç`) ou tonal africain (`ɛ`, `ɔ`).
- Un regroupement dynamique (*Patching* ~4x) réduit le coût de l'attention quadratique d'un facteur **~16x**.

---

## Protocole d'ablation contrôlée (Français d'abord, GPU Kaggle Tesla T4)

Cinq architectures sont évaluées à budget d'octets UTF-8 bruts comparables sur corpus ouvert français (`50 % wikimedia/wikipedia 20231101.fr` + `50 % HuggingFaceFW/fineweb-2 fra_Latn`, split strict par document, métrique équitable **Bits-Per-Byte** `BPB`) :

1. `M0_BPE_Baseline` : Transformer standard avec tokeniseur BPE 8k appris strictement sur `Train`.
2. `M1_Byte_Naive` : Même Transformer directement sur octets bruts sans patching (référence du mur `O(L^2)`).
3. `M2_Byte_Patch_Flat` : Architecture hiérarchique ~4x avec embedding octet standard et patching naïf sur espace.
4. `M3A_FaByte_Det` (Version A) : `FaByteEmbedding` plein rang + `Conv1D` causale `k=4` + patching déterministe protégé par Kpoli gauche (`i not in {8..11}`).
5. `M3B_FaByte_Learned` (Version B) : Même socle Fâ + routeur dynamique appris style H-Net avec perte de ratio et garde-fou Kpoli gauche.

---

## Premiers résultats vérifiés (Kaggle Tesla T4, `v0.1`)

Exécution complète en **`666,81 s` (`11 min 07 s`)** sur **Tesla T4**, `80,1 Mo` `Train` / `1,68 Mo` `Val` / `2,09 Mo` `Test` (`6 483` documents, `12,0 Mo` d'octets UTF-8 vus par modèle, ratio BPE `3,591` octets/token). Voir le [rapport brut complet](docs/benchmarks_v01_kaggle.md) et les [résultats CSV](docs/ablation_results_v01.csv) :

| Modèle | Params Totaux | Hors Emb. | Compression | `Val BPB` | `Test BPB` | `Continuation BPB` (`10xx`) | Bruit 5 % BPB | Débit (`octets/s`) |
|---|---|---|---|---|---|---|---|---|
| `M0_BPE_Baseline` | `13 767 552` | `10 621 824` | `3,591` | `2,0406` | `2,0061` | - | `2,8328` | **`335 576,3`** |
| `M1_Byte_Naive` | `10 720 128` | `10 621 824` | `1,000` | `1,8332` | `1,8108` | `0,8963` | **`2,6469`** | `96 689,8` |
| `M2_Byte_Patch_Flat` | `15 006 336` | `14 908 032` | `5,070` | `1,8372` | `1,8061` | `0,8836` | `2,7150` | `153 708,3` |
| **`M3A_FaByte_Det`** | `15 160 320` | `14 908 032` | `4,361` | **`1,8317`** | **`1,7982`** | `0,8695` | `2,7401` | `135 810,0` |
| **`M3B_FaByte_Learned`** | `15 455 234` | `15 202 946` | **`3,562`** | `1,8464` | `1,8155` | **`0,8198`** | `2,7334` | `124 626,1` |

![Ablation BPB et robustesse aux coquilles v0.1](https://raw.githubusercontent.com/CedBag/gbebyte-slm/main/docs/figures/fig1_bpb_and_noise.png)

![Débit d'inférence et fidélité multi-octets v0.1](https://raw.githubusercontent.com/CedBag/gbebyte-slm/main/docs/figures/fig2_efficiency_and_accents.png)

**Principaux constats et limites documentées (`v0.1` -> pistes `v0.2`) :**
- **`M3A_FaByte_Det` se classe 1er/5 en `Test BPB` (`1,7982`)**, battant `M0_BPE_Baseline` (`2,0061`) à quantité de texte lue égale (`12 Mo`), `M1_Byte_Naive` (`1,8108`) avec `+40,5 %` de débit en plus, et `M2_Byte_Patch_Flat` (`1,8061`) à nombre exactement égal de paramètres hors embedding (`14 908 032`).
- **`M3B_FaByte_Learned` obtient le meilleur score sur les octets de continuation UTF-8 (`0,8198` bit, `-8,5 %` vs `M1_Naive`)** et retrouve sans dictionnaire une granularité (`3,562`) proche du BPE (`3,591`).
- **Limites et chantiers `v0.2` :** (1) `M1_Naive` reste meilleur sous bruit typographique (car la suppression d'espaces décale les coupures de patches : correction prévue par *boundary dropout* + attention locale sur fenêtre), (2) égaliser strictement les paramètres totaux (`~10-12M`) et le temps GPU entre `M0_BPE` (`54,2 s`) et `M3A` (`133,8 s`), et (3) monter à `seq_len = 1024-2048` et `50-80 Mo` vus avant le banc d'essai Phase 2B sur langues africaines (fongbè, yoruba).

---

## Démarrage rapide (local CPU & Kaggle T4)

```bash
# Tests unitaires (isomorphisme UTF-8/Fâ, causalité autograd grad_futur == 0, métriques BPB)
pytest tests/ -v

# Smoke test local complet (corpus français synthétique offline, 6 runs dont M0_BPE_TimeMatched en mode --quick)
python -m gbebyte.train_benchmark --quick --device cpu --out-dir results_quick

# Protocole consolide v0.2 sur GPU Kaggle Tesla T4 (iso-parametres Option A, seq_len=1024, time-match BPE)
python -m gbebyte.train_benchmark --target-mb 100 --max-bytes-seen 48000000 --seq-len 1024 --batch-size 8 --grad-accum 2 --local-window 32 --boundary-dropout 0.15 --time-match-bpe --device cuda --out-dir results_gbebyte_v2 --zip-path results_gbebyte_v2.zip
```

### Exécution sur Kaggle

- **Dépôt public :** importez `kaggle/gbebyte_french_ablation_v2.ipynb` (protocole consolide `v0.2`) ou `v1.ipynb`, activez **GPU T4 x1** et **Internet**, puis lancez *Run All* (aucun token requis).
- **Si vous basculez le dépôt en privé :** ajoutez un token GitHub en lecture seule sous le secret Kaggle **`GITHUB_TOKEN`** (*Add-ons -> Secrets*), le notebook le lira puis nettoiera aussitôt `.git/config`.

---

## Licence

Ce prototype de recherche est régi par la **Licence de Recherche Académique et d'Évaluation** (voir [LICENSE](LICENSE)) : propriété intellectuelle réservée de Cedoque BAGBONON (Projet Matrice-256), respect explicite du patrimoine culturel immatériel du Fâ, usage académique et évaluation autorisés sans exploitation commerciale.
