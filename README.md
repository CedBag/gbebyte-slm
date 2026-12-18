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

## Résultats vérifiés `v0.2` (Kaggle Tesla T4, `iso-params`, `seq_len = 1024`, `48 Mo` vus)

Exécution complète en **`2 928,14 s` (`48 min 48 s`)** sur **Tesla T4** (`d_model = 384`, `n_layers = 6`, `seq_len = 1024`, `batch_size = 8`, `grad_accum = 2`, `local_window_size = 32`, `boundary_dropout = 0.15`, `iso_params = true`, `time_match_bpe = true`), corpus `50 % Wikipedia FR + 50 % FineWeb-2 FR` (`8 593` documents, `100,06 Mo` `Train` / `2,11 Mo` `Val` / `2,69 Mo` `Test`, `48,0 Mo` d'octets vus par modèle et `118,0 Mo` pour `M0_BPE_TimeMatched`, ratio BPE `3,589` octets/token). Voir le [rapport brut complet v0.2](docs/benchmarks_v02_kaggle.md), les [métadonnées JSON](docs/benchmarks_v02_metadata.json) et les [résultats CSV v0.2](docs/ablation_results_v02.csv) :

| Modèle | Params Totaux | Hors Emb. | Compression | `Val BPB` | `Test BPB` | `Accented BPB` (`>=128`) | `Continuation BPB` (`10xx`) | Bruit 5 % BPB | Débit (`octets/s`) | Temps GPU (s) | VRAM (Mo) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `M0_BPE_Baseline` (`48 Mo`) | `13 767 552` | `10 621 824` | `3,589` | `1,6880` | `1,6566` | - | - | `2,6294` | `310 698,8` | **`196,01`** | **`805,5`** |
| `M1_Byte_Naive` (`48 Mo`) | `14 260 608` | `14 162 304` | `1,000` | **`1,6050`** | **`1,5850`** | **`1,6280`** | **`0,6746`** | **`2,5553`** | `75 036,1` | `773,34` | `1 699,1` |
| `M2_Byte_Patch_Flat` (`48 Mo`) | `13 677 696` | `13 579 392` | `5,084` | `1,6801` | `1,6532` | `1,7285` | `0,7213` | `2,6432` | `163 607,8` | `432,89` | `1 338,6` |
| **`M3A_FaByte_Det`** (`48 Mo`) | `13 831 680` | `13 579 392` | `4,372` | `1,6597` | `1,6345` | `1,7555` | `0,7168` | `2,6625` | `148 053,1` | `478,13` | `1 461,9` |
| `M0_BPE_TimeMatched` (`118 Mo`) | `13 767 552` | `10 621 824` | `3,589` | `1,4276` | `1,4214` | - | - | `2,5232` | **`310 967,8`** | `478,85` | `818,1` |
| **`M3B_FaByte_Learned`** (`48 Mo`) | `14 126 594` | `13 874 306` | **`3,718`** | `1,6809` | `1,6607` | `1,7102` | `0,7017` | `2,6697` | `146 069,6` | `514,32` | `1 664,1` |

![Ablation BPB et robustesse aux coquilles v0.2](https://raw.githubusercontent.com/CedBag/gbebyte-slm/main/docs/figures/fig1_v02_bpb_and_noise.png)

![Débit d'inférence et fidélité multi-octets v0.2](https://raw.githubusercontent.com/CedBag/gbebyte-slm/main/docs/figures/fig2_v02_efficiency_and_accents.png)

**Principaux constats et limites honnêtes (`v0.2`) :**
- **L'apport intrinsèque de Matrice-256 fait plus que doubler à `48 Mo` :** à nombre strictement identique de paramètres hors embedding (`13 579 392`), **`M3A_FaByte_Det` (`1,6345`)** creuse son écart face à **`M2_Byte_Patch_Flat` (`1,6532`)** de `-0,0079` (`v0.1`) à **`-0,0187` BPB** (`x2,37`), et bat **`M0_BPE_Baseline` (`1,6566`)** à quantité égale de texte lu (`48 Mo`).
- **Efficacité réelle sur contexte long (`seq_len = 1024`) :** grâce à `LocalWindowAttention` (`w = 32`), **`M3A_FaByte_Det`** atteint **`1,97x` (`+97,3 %`) le débit d'inférence** de `M1_Byte_Naive` (`148 053,1` vs `75 036,1` octets/s), **`-38,2 %` de temps GPU** (`478,13 s` vs `773,34 s`) et **`-14,0 %` de VRAM pic** (`1 461,9` vs `1 699,1` Mo).
- **`M3B_FaByte_Learned`** obtient les meilleurs scores des modèles à patches sur les accents (`1,7102`) et les octets de continuation UTF-8 (`0,7017` bit), avec une compression apprise de `3,718`.
- **Critiques transparentes pour la suite :** (1) à temps GPU égal (`478,85 s`), **`M0_BPE_TimeMatched`** (`1,4214` BPB) lit `2,46x` plus de texte (`117,97 Mo`) en français propre, mais chute de **`+1,9186` BPB** dès 10 % de coquilles (`3,3400`) ; (2) **`M1_Byte_Naive`** (`1,5850`) reste devant `M3A` en précision pure (`-0,0495` BPB) car le *mean-pooling* intra-patch lisse les détails fins (chantier **`v0.3` : *cross-attention pooling* style BLT**) ; (3) l'avantage compétitif sans tokeniseur doit maintenant être mesuré en **Phase 2B (Fongbè + Yoruba + Français)**.

---

## Archive : Premiers résultats vérifiés (Kaggle Tesla T4, `v0.1`)

Exécution complète en **`666,81 s` (`11 min 07 s`)** sur **Tesla T4**, `80,1 Mo` `Train` / `1,68 Mo` `Val` / `2,09 Mo` `Test` (`6 483` documents, `12,0 Mo` d'octets UTF-8 vus par modèle, ratio BPE `3,591` octets/token). Voir le [rapport brut complet v0.1](docs/benchmarks_v01_kaggle.md) et les [résultats CSV v0.1](docs/ablation_results_v01.csv) :

| Modèle | Params Totaux | Hors Emb. | Compression | `Val BPB` | `Test BPB` | `Continuation BPB` (`10xx`) | Bruit 5 % BPB | Débit (`octets/s`) |
|---|---|---|---|---|---|---|---|---|
| `M0_BPE_Baseline` | `13 767 552` | `10 621 824` | `3,591` | `2,0406` | `2,0061` | - | `2,8328` | **`335 576,3`** |
| `M1_Byte_Naive` | `10 720 128` | `10 621 824` | `1,000` | `1,8332` | `1,8108` | `0,8963` | **`2,6469`** | `96 689,8` |
| `M2_Byte_Patch_Flat` | `15 006 336` | `14 908 032` | `5,070` | `1,8372` | `1,8061` | `0,8836` | `2,7150` | `153 708,3` |
| **`M3A_FaByte_Det`** | `15 160 320` | `14 908 032` | `4,361` | **`1,8317`** | **`1,7982`** | `0,8695` | `2,7401` | `135 810,0` |
| **`M3B_FaByte_Learned`** | `15 455 234` | `15 202 946` | **`3,562`** | `1,8464` | `1,8155` | **`0,8198`** | `2,7334` | `124 626,1` |

![Ablation BPB et robustesse aux coquilles v0.1](https://raw.githubusercontent.com/CedBag/gbebyte-slm/main/docs/figures/fig1_bpb_and_noise.png)

![Débit d'inférence et fidélité multi-octets v0.1](https://raw.githubusercontent.com/CedBag/gbebyte-slm/main/docs/figures/fig2_efficiency_and_accents.png)

---

## Démarrage rapide (local CPU & Kaggle T4)

```bash
# Tests unitaires (isomorphisme UTF-8/Fâ, causalité autograd grad_futur == 0, Cross-Attention pooling, métriques BPB)
pytest tests/ -v

# Smoke test local complet v0.3 (Cross-Attention BLT sur corpus synthétique offline, 6 runs avec M0_BPE_TimeMatched)
python -m gbebyte.train_benchmark --quick --pooling-mode cross_attn --unpool-k 4 --device cpu --out-dir results_quick

# Protocole consolide v0.3 sur GPU Kaggle Tesla T4 (Cross-Attention Patch Pooling style BLT + iso-params Option A + seq_len=1024)
python -m gbebyte.train_benchmark --target-mb 100 --max-bytes-seen 48000000 --seq-len 1024 --batch-size 8 --grad-accum 2 --pooling-mode cross_attn --unpool-k 4 --local-window 32 --boundary-dropout 0.15 --time-match-bpe --device cuda --out-dir results_gbebyte_v3 --zip-path results_gbebyte_v3.zip
```

### Exécution sur Kaggle

- **Dépôt public :** importez `kaggle/gbebyte_french_ablation_v3.ipynb` (`v0.3` avec Cross-Attention Patch Pooling style BLT), ou `v2.ipynb` / `v1.ipynb`, activez **GPU T4 x1** et **Internet**, puis lancez *Run All* (aucun token requis).
- **Si vous basculez le dépôt en privé :** ajoutez un token GitHub en lecture seule sous le secret Kaggle **`GITHUB_TOKEN`** (*Add-ons -> Secrets*), le notebook le lira puis nettoiera aussitôt `.git/config`.

---

## Licence

Ce prototype de recherche est régi par la **Licence de Recherche Académique et d'Évaluation** (voir [LICENSE](LICENSE)) : propriété intellectuelle réservée de Cedoque BAGBONON (Projet Matrice-256), respect explicite du patrimoine culturel immatériel du Fâ, usage académique et évaluation autorisés sans exploitation commerciale.
