# GbeByte (`gbebyte-slm`)

**Petit Modèle de Langage (SLM) Sans Tokeniseur fondé sur l'isomorphisme exact `1 Octet UTF-8 <-> 1 Du de Matrice-256`**

> **Statut :** Prototype de recherche Phase 2A/2B+/2C/2C+ avec résultats vérifiés sur GPU Kaggle Tesla T4 (`v0.1` à `v0.7`, jusqu'à **~50M paramètres** repris de manière équilibrée à **`320 Mo` cumulés** en Français + Yoruba + Fongbè, `FR 1,4288` / `YO 1,4358` / `FON 1,4436` / `Macro 1,4361` BPB, écart trilingue `0,0148` BPB sans surapprentissage, checkpoint FP16 `94,42 Mio` inférable sur CPU avec KV-cache hiérarchique).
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

## Résultats vérifiés Phase 2C+ (`v0.7` : Reprise équilibrée 50M à 320 Mo cumulés + Corpus Fongbè enrichi + `best_val.pt`)

Reprise propre du checkpoint `v0.5` (`63 995 904` octets déjà vus) pour lire **`255 997 952` octets supplémentaires (`319 993 856` cumulés)** sur **Tesla T4** en **`6 329,59 s` (`1 h 45 min 30 s`, dont `29,67 s` d'overhead)**. Corpus trilingue officiel enrichi et dédupliqué (`32 890` documents : `FR 91,40 Mo`, `YO 60,65 Mo`, `FON 6,09 Mo` sur **5 sources ouvertes**, `+60,6 %` d'octets et `2,80x` plus de documents qu'en `v0.6`), échantillonnage par température (`sampling_alpha = 0.5`, plafond `max_epochs_per_lang = 3.5`, poids `FR 50,52 % / YO 41,16 % / FON 8,32 %`, époques attendues `1,42 / 1,74 / 3,50`), suivi `val_bpb` par langue et sauvegarde automatique **`best_val.pt`** (step `15 620`). Voir le [rapport brut v0.7](docs/benchmarks_v07_50m_kaggle.md), les [métadonnées JSON v0.7](docs/benchmarks_v07_50m_metadata.json), les [résultats CSV v0.7](docs/ablation_results_v07_50m.csv) et les [courbes d'entraînement v0.7](docs/training_curves_v07_50m.csv).

| Version (`M3A_FaByte_Det 50M`) | Octets cumulés | `Val BPB` | `Macro BPB` | `FR BPB` | `YO BPB` | `FON BPB` | `ASCII BPB` | `Accent BPB` (`>=128`) | `Cont. BPB` (`10xx`) | Bruit 5 % BPB | Débit GPU (`octets/s`) | VRAM (Mo) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `v0.5` (référence `64 Mo`) | `63 995 904` | `1,5129` | `1,5573` | `1,6854` | `1,6661` | `1,3205*` | `1,8088` | `0,8533` | `0,4012` | `2,4498` | `51 668,7` | `1 468,1` |
| `v0.6` (reprise `384 Mo`, fixe) | `383 989 760` | `1,5816` (`1,4839` min.) | `1,6117` | `1,4641` | `1,4462` | `1,9247` | `1,7809` | `0,9683` | `0,3830` | `2,7443` | **`60 103,5`** | **`1 459,4`** |
| **`v0.7`** (reprise `320 Mo`, `best_val`) | **`319 993 856`** | **`1,3870`** | **`1,4361`** | **`1,4288`** | **`1,4358`** | **`1,4436`** | **`1,6198`** | **`0,7954`** | **`0,3547`** | **`2,4126`** | `58 880,1` | `1 471,3` |

*\*En `v0.5`, le split Fongbè n'était pas encore dédupliqué (corpus plus petit et répétitif). Depuis `v0.6`/`v0.7`, le split est strictement dédupliqué et élargi à 5 sources ouvertes en `v0.7`.*

![Ablation Trilingue 50M v0.7 BPB par langue](https://raw.githubusercontent.com/CedBag/gbebyte-slm/main/docs/figures/fig1_v07_50m_balanced_bpb.png)

![Débit et fidélité UTF-8 50M v0.7](https://raw.githubusercontent.com/CedBag/gbebyte-slm/main/docs/figures/fig2_v07_50m_balanced_efficiency.png)

**Principaux enseignements de Phase 2C+ (`v0.7`) :**
- **Équilibre trilingue remarquable et courbe monotone sans surapprentissage :** `FR 1,4288`, `YO 1,4358`, `FON 1,4436` (écart max-min de **`0,0148` BPB**, soit ~`1,0 %`, contre `0,4785` en `v0.6`). Sur les `11` points de `training_curves_v07_50m.csv`, `val_bpb`, `val_macro_bpb` (`1,6022 -> 1,4137`) et chacune des trois langues descendent sans remontée jusqu'au step `15 620`.
- **Records absolus sur les métriques clés :** `FON` récupère **`-0,4811` BPB** vs `v0.6`, `Macro` atteint **`1,4361` (`-0,1756` vs `v0.6`, `-0,1212` vs `v0.5`)**, `Accent >=128` passe sous `0,80` (**`0,7954`**) et les continuations UTF-8 `10xx` descendent à **`0,3547`**, avec `Bruit 5 %` amélioré à `2,4126`.
- **Inférence locale CPU vérifiée :** `gbebyte_50m_m3a_v7_best_fp16.pt` (`94,42 Mio`) se charge en `0,98 s` sur CPU et génère du français, du yoruba et du fongbè avec **`0` erreur UTF-8 interne** sur les 6 prompts testés via le KV-cache hiérarchique (`20,2` à `58,8` octets/s).

---

## Résultats vérifiés Phase 2C (`v0.6` : Reprise prolongée 50M à 384 Mo cumulés + Déduplication + KV-cache)

Reprise directe du checkpoint `v0.5` (`63 995 904` octets déjà vus) pour lire **`319 993 856` octets supplémentaires (`383 989 760` cumulés)** sur **Tesla T4** en **`7 714,58 s` (`2 h 08 min 35 s`, dont `26,65 s` d'overhead grâce au BPE paresseux)**. Corpus officiel dédupliqué (`30 160` documents conservés : `FR 91,40 Mo`, `YO 60,65 Mo` après `10 459` paragraphes dédupliqués, `FON 3,79 Mo` uniques après `431` rejets dedup et `378` docs JW plafonnés). Voir le [rapport brut v0.6](docs/benchmarks_v06_50m_kaggle.md), les [métadonnées JSON v0.6](docs/benchmarks_v06_50m_metadata.json), les [résultats CSV v0.6](docs/ablation_results_v06_50m.csv) et les [courbes d'entraînement v0.6](docs/training_curves_v06_50m.csv).

| Version (`M3A_FaByte_Det 50M`) | Octets cumulés | `Val BPB` | `Macro BPB` | `FR BPB` | `YO BPB` | `FON BPB` | `ASCII BPB` | `Accent BPB` (`>=128`) | `Cont. BPB` (`10xx`) | Bruit 5 % BPB | Débit GPU (`octets/s`) | VRAM (Mo) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `v0.5` (référence `64 Mo`) | `63 995 904` | `1,5129` | **`1,5573`** | `1,6854` | `1,6661` | **`1,3205`** | `1,8088` | **`0,8533`** | `0,4012` | **`2,4498`** | `51 668,7` | `1 468,1` |
| **`v0.6`** (reprise `384 Mo`) | **`383 989 760`** | `1,5816` (`1,4839` min.) | `1,6117` | **`1,4641`** | **`1,4462`** | `1,9247` | **`1,7809`** | `0,9683` | **`0,3830`** | `2,7443` | **`60 103,5`** | **`1 459,4`** |

![Ablation Trilingue 50M v0.6 BPB par langue](https://raw.githubusercontent.com/CedBag/gbebyte-slm/main/docs/figures/fig1_v06_50m_resume_bpb.png)

![Débit et fidélité UTF-8 50M v0.6](https://raw.githubusercontent.com/CedBag/gbebyte-slm/main/docs/figures/fig2_v06_50m_resume_efficiency.png)

**Principaux enseignements de Phase 2C (`v0.6`) :**
- **Gains massifs en Français et en Yoruba :** `FR BPB` chute de **`-0,2213` (`1,6854 -> 1,4641`)** et `YO BPB` de **`-0,2199` (`1,6661 -> 1,4462`)** ; `ASCII` descend à `1,7809` et les continuations UTF-8 `10xx` atteignent un record absolu à **`0,3830`**, avec **`+16,3 %`** de débit d'évaluation GPU (`60 103,5` octets/s).
- **Courbe en U transparente et surapprentissage Fongbè quantifié :** après déduplication chirurgicale, le Fongbè (`3,79 Mo` uniques) a été relu **`16,89` fois** (`64,0 Mo` vus en `v0.6` au poids fixe `20 %`). `val_bpb` atteint son optimum à **`1,4839`** au step `9 765` (`160 Mo` `v0.6` / `224 Mo` cumulés), puis remonte à `1,5816` (`train_bpb` chutant à `0,8417`). La prochaine étape (`v0.7`) devra donc combiner sauvegarde `best_val.pt`, échantillonnage par température / plafonnement d'époques Fongbè et enrichissement du corpus Fongbè ouvert.
- **Inférence locale CPU accélérée :** le KV-cache hiérarchique exact porte le `50M` FP16 (`94,42 Mio`) à **`50-80 octets/s`** sur CPU (`4,9x` à `5,9x` plus rapide que sans cache, `EXACT_80=True`, `0` erreur UTF-8 interne en FR/YO/FON).

---

## Résultats vérifiés Phase 2B+ (`v0.5` : Passage à l'échelle 50M Trilingue FR + Yoruba + Fongbè, Kaggle Tesla T4)

Exécution complète en **`5 720,4 s` (`1 h 35 min 20 s`)** sur **Tesla T4** (`d_model = 640`, `n_layers = 8`, `n_heads = 10`, `d_ff = 1792`, `bpe_vocab = 16 384`, `pooling_mode = gated` via `LightweightGatedPooler + PositionModulatedDechunk`, `grad_checkpoint = True`, `seq_len = 1024`, `batch_size = 4 x 4`, `64,0 Mo` d'octets vus par modèle) sur `13 846` documents officiels filtrés (`wikimedia/wikipedia` FR/YO/FON, `HuggingFaceFW/fineweb-2` `fra_Latn`/`yor_Latn`/`fon_Latn`, `masakhane/masakhanews` `yor` ; `1 007` documents bruités rejetés). Voir le [rapport brut complet v0.5](docs/benchmarks_v05_50m_kaggle.md), les [métadonnées JSON v0.5](docs/benchmarks_v05_50m_metadata.json) et les [résultats CSV v0.5](docs/ablation_results_v05_50m.csv).

**Taxe BPE 16k mesurée sur les langues africaines :** `M0_BPE_FR_Transfer` (`16 384` tokens) chute de `4,0436` octets/token en français à **`1,6831` en yoruba (`2,40x` plus de tokens)** et **`1,5463` en fongbè (`2,62x` plus de tokens)**, contre `3,7875` / `4,1454` / `3,7322` pour `M0_BPE_Trilingual`.

| Modèle | Params Totaux | Hors Emb. | Comp. | `Val BPB` | `Macro BPB` | `FR BPB` | `YO BPB` | `FON BPB` | `Accent BPB` (`>=128`) | `Cont. BPB` (`10xx`) | Bruit 5 % BPB | Débit (`octets/s`) | Temps GPU (s) | VRAM (Mo) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `M0_BPE_FR_Transfer` (`64 Mo`) | `51 128 960` | `40 643 200` | `2,169` | `1,3878*` | **`1,5056`** | `1,7170` | **`1,6093`** | **`1,1906`** | - | - | **`2,3609`** | `44 766,2` | `1 525,12` | `1 302,2` |
| `M0_BPE_Trilingual` (`64 Mo`) | `51 128 960` | `40 643 200` | `3,877` | `1,5236` | `1,5221` | `1,7012` | `1,6419` | `1,2232` | - | - | `2,4098` | **`78 030,6`** | **`956,21`** | **`1 116,1`** |
| `M2_Byte_Patch_Flat` (`64 Mo`) | `49 062 080` | `48 898 240` | `4,977` | `1,5294` | `1,5678` | `1,6975` | `1,6667` | `1,3390` | `0,8759` | `0,4136` | `2,4328` | `57 654,7` | `1 508,28` | `1 394,2` |
| **`M3A_FaByte_Det`** (`64 Mo`) | `49 482 560` | `48 898 240` | `4,431` | **`1,5129`** | `1,5573` | **`1,6854`** | `1,6661` | `1,3205` | **`0,8533`** | **`0,4012`** | `2,4498` | `51 668,7` | `1 615,57` | `1 468,1` |

*\*Note méthodologique : le `Val BPB = 1,3878` de `M0_BPE_FR_Transfer` reflète l'usage de `bpt_train` (`2,1686`) sur `val.bin` (`1/3 FR, 1/3 YO, 1/3 FON`) au lieu de la fertilité exacte du split val (~`2,016`) ; en revanche `Macro BPB` (`1,5056`) et tous les scores `Test` par langue utilisent la fertilité exacte mesurée sur chaque langue.*

![Ablation Trilingue 50M FR / Yoruba / Fongbè BPB par langue v0.5](https://raw.githubusercontent.com/CedBag/gbebyte-slm/main/docs/figures/fig1_v05_50m_trilingual_bpb.png)

![Débit d'inférence et fidélité multi-octets v0.5 50M](https://raw.githubusercontent.com/CedBag/gbebyte-slm/main/docs/figures/fig2_v05_50m_efficiency_and_accents.png)

**Principaux enseignements du passage à l'échelle 50M (`v0.5`) :**
- **Plus forte pente de scaling et victoire en Français :** en passant de `14M` (`v0.4`) à `50M` (`v0.5`), `M3A_FaByte_Det` gagne **`-0,1270` Macro BPB** (`1,6843 -> 1,5573`, contre `-0,0978` pour `M0_BPE_Trilingual`), réduit de **`-45,3 %`** son écart face au BPE trilingue (`+0,0644 -> +0,0352`), passe **1er sur 4 en français (`1,6854`)** ainsi qu'en `Val BPB` face à `M0_BPE_Trilingual` (`1,5129` vs `1,5236`), et libère **`+20,3 %`** de paramètres actifs hors embedding (`48,90M` vs `40,64M` pour le BPE 16k dont `20,5 %` des poids sont figés dans la table de tokens).
- **Validation de `LightweightGatedPooler + PositionModulatedDechunk` :** l'erreur de `M3A` sur les octets accentués/tonals (`>=128`) chute de **`1,0315` (`v0.4 mean`) à `0,8533` (`-0,1782` BPB)** et les continuations `10xx` descendent à **`0,4012`**, dépassant `M2` sur ces deux métriques (`-0,0226` et `-0,0124` BPB).
- **5 victoires sur 5 pour Matrice-256 :** à paramètres hors embedding strictement égaux (`48 898 240`), `M3A_FaByte_Det` bat `M2_Byte_Patch_Flat` sur les **8 métriques propres sur 8** (`Val -0,0165`, `Macro -0,0105`, `FR -0,0121`, `YO -0,0006`, `FON -0,0185`, `ASCII -0,0147`, `Accent -0,0226`, `Cont -0,0124`).
- **Inversion de débit et empreinte VRAM maîtrisée :** `--grad-checkpoint` maintient le `50M` à **`1 468,1 Mo` de VRAM** (`-8,4 %` sous le `14M` `v0.4`), et `M3A` (`51 668,7` octets/s) devient **`+15,4 %` plus rapide en évaluation que `M0_BPE_FR_Transfer` (`44 766,2` octets/s)**. Sur `64 Mo`, `M3A` termine à `train = 1,5181` vs `val = 1,5129` (**zéro surapprentissage**), confirmant que le modèle `50M` reste sous-entraîné et dispose d'une importante marge sur un pré-entraînement prolongé (`v0.6`). Le checkpoint FP16 (`94,42 Mio`) est inférable en local sur CPU via `python -m gbebyte.infer` (chargement `0,62 s`, `~15,4` octets/s sans KV-cache, `0` octet UTF-8 interne cassé en FR/YO/FON).

---

## Résultats vérifiés Phase 2B (`v0.4` : Trilingue Africain Fongbè + Yoruba + Français, Kaggle Tesla T4)

Exécution complète en **`3 415,92 s` (`56 min 56 s`)** sur **Tesla T4** (`pooling_mode = mean` optimal `v0.2` + garde-fou Kpoli tons combinants `0xCC`/`0xCD`, `seq_len = 1024`, `d_model = 384`, `n_layers = 6`, `48,0 Mo` d'octets vus par modèle) sur `10 951` documents officiels filtrés (`wikimedia/wikipedia` FR/YO/FON, `HuggingFaceFW/fineweb-2` `fra_Latn`/`yor_Latn`/`fon_Latn`, `masakhane/masakhanews` `yor` ; `734` docs YO bruités rejetés, split SHA-256 90/5/5). Voir le [rapport brut complet v0.4](docs/benchmarks_v04_african_kaggle.md), les [métadonnées JSON v0.4](docs/benchmarks_v04_african_metadata.json) et les [résultats CSV v0.4](docs/ablation_results_v04_african.csv).

**Taxe BPE mesurée sur les langues africaines :** le tokeniseur français `M0_BPE_FR_Transfer` (`8 192` tokens) chute de `3,6471` octets/token en français à **`1,5702` en yoruba (`2,32x` plus de tokens)** et **`1,4986` en fongbè (`2,43x` plus de tokens)**, contre `3,3607` / `3,8482` / `3,4979` pour `M0_BPE_Trilingual`.

| Modèle | Params Totaux | Hors Emb. | Comp. | `Macro BPB` | `FR BPB` | `YO BPB` | `FON BPB` | `Cont. BPB` (`10xx`) | Bruit 10 % BPB | Débit (`octets/s`) | Temps GPU (s) | VRAM (Mo) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| `M0_BPE_FR_Transfer` (`48 Mo`) | `13 767 552` | `10 621 824` | `2,031` | `1,6290` | `1,8150` | `1,6875` | `1,3845` | - | `3,0651` | `161 981,7` | `332,05` | `1 220,9` |
| `M0_BPE_Trilingual` (`48 Mo`) | `13 767 552` | `10 621 824` | `3,542` | `1,6199` | `1,7942` | `1,6905` | `1,3749` | - | `3,0831` | `267 825,0` | **`210,91`** | `816,9` |
| **`M1_Byte_Naive`** (`48 Mo`) | `14 260 608` | `14 162 304` | `1,000` | **`1,5870`** | **`1,7152`** | **`1,6560`** | `1,3899` | **`0,4366`** | **`3,0171`** | `70 604,8` | `832,16` | `1 701,2` |
| `M2_Byte_Patch_Flat` (`48 Mo`) | `13 677 696` | `13 579 392` | `4,985` | `1,6933` | `1,8227` | `1,7615` | `1,4959` | `0,4935` | `3,1419` | `158 949,1` | `439,60` | `1 325,9` |
| **`M3A_FaByte_Det`** (`48 Mo`) | `13 831 680` | `13 579 392` | `4,450` | `1,6843` | `1,8082` | `1,7623` | `1,4824` | `0,4816` | `3,1777` | `148 452,8` | `476,35` | `1 602,0` |
| `M0_BPE_Tri_TimeMatched` (`113,5 Mo`) | `13 767 552` | `10 621 824` | `3,542` | `1,4167` | `1,5742` | `1,5043` | `1,1715` | - | `3,1089` | **`286 430,6`** | `477,12` | **`813,8`** |
| **`M3B_FaByte_Learned`** (`48 Mo`) | `14 126 594` | `13 874 306` | `4,312` | `1,7150` | `1,8410` | `1,7757` | `1,5283` | `0,5156` | `3,1991` | `141 683,7` | `507,71` | `1 723,4` |

![Ablation Trilingue FR / Yoruba / Fongbè BPB par langue v0.4](https://raw.githubusercontent.com/CedBag/gbebyte-slm/main/docs/figures/fig1_v04_trilingual_bpb.png)

![Débit d'inférence et fidélité multi-octets v0.4 Phase 2B](https://raw.githubusercontent.com/CedBag/gbebyte-slm/main/docs/figures/fig2_v04_african_efficiency_and_accents.png)

**Principaux enseignements de Phase 2B (`v0.4`) :**
- **Taxe BPE africaine & génération trilingue sans tokeniseur :** `M0_BPE_FR_Transfer` subit `+57,4 %` de temps GPU (`332,05 s` vs `210,91 s`), `+49,5 %` de VRAM (`1 220,9` Mo), `-39,5 %` de débit et casse l'UTF-8 en yoruba, alors que **`M3A_FaByte_Det`** génère du français, du yoruba tonal et du fongbè béninois sans aucun octet cassé à **`2,10x` le débit de `M1_Byte_Naive`** (`148 452,8` vs `70 604,8` octets/s, `-42,8 %` de temps GPU, sans table BPE).
- **4 victoires sur 4 pour Matrice-256 :** à paramètres hors embedding identiques (`13 579 392`), `M3A_FaByte_Det` devance `M2_Byte_Patch_Flat` sur `Macro BPB` (`-0,0090`), `FR` (`-0,0145`), `FON` (`-0,0135`) et `Continuation 10xx` (`-0,0119`).
- **Efficacité statistique et limites honnêtes :** à données égales (`48 Mo`), `M1_Byte_Naive` (`1,5870`) bat `M0_BPE_Trilingual` (`1,6199`) et `M0_BPE_FR_Transfer` (`1,6290`), et résiste le mieux aux 10 % de coquilles tonales (`3,0171` vs `3,1089` pour `M0_BPE_Tri_TimeMatched`). L'écart résiduel de `M3A` face à `M1_Naive` (`+0,0973` BPB) reflète la perte d'information du *mean-pooling* sur les tons denses, en échange du gain de vitesse `2,10x`.

---

## Référence optimale 14M : Résultats vérifiés `v0.2` (Kaggle Tesla T4, `mean`, `seq_len = 1024`, `48 Mo` vus)

Exécution complète en **`2 928,14 s` (`48 min 48 s`)** sur **Tesla T4** (`d_model = 384`, `n_layers = 6`, `seq_len = 1024`, `batch_size = 8`, `grad_accum = 2`, `pooling_mode = mean`, `local_d_ff = 384`, `local_window_size = 32`, `boundary_dropout = 0.15`, `iso_params = true`, `time_match_bpe = true`), corpus `50 % Wikipedia FR + 50 % FineWeb-2 FR` (`8 593` documents, `100,06 Mo` `Train` / `2,11 Mo` `Val` / `2,69 Mo` `Test`, `48,0 Mo` d'octets vus par modèle et `118,0 Mo` pour `M0_BPE_TimeMatched`, ratio BPE `3,589` octets/token). Voir le [rapport brut complet v0.2](docs/benchmarks_v02_kaggle.md), les [métadonnées JSON v0.2](docs/benchmarks_v02_metadata.json) et les [résultats CSV v0.2](docs/ablation_results_v02.csv) :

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
- **Critiques transparentes pour la suite :** (1) à temps GPU égal (`478,85 s`), **`M0_BPE_TimeMatched`** (`1,4214` BPB) lit `2,46x` plus de texte (`117,97 Mo`) en français propre, mais chute de **`+1,9186` BPB** dès 10 % de coquilles (`3,3400`) ; (2) **`M1_Byte_Naive`** (`1,5850`) reste devant `M3A` en précision pure (`-0,0495` BPB) à cause du lissage par *mean-pooling* ; (3) l'avantage compétitif sans tokeniseur doit maintenant être mesuré en **Phase 2B (Fongbè + Yoruba + Français)**.

---

## Ablation négative documentée : `v0.3` Cross-Attention BLT (Kaggle Tesla T4, `unpool_k = 4`, `local_d_ff = 160`)

Exécution contrôlée en **`3 178,17 s` (`52 min 58 s`)** sur **Tesla T4** dans les conditions exactes de `v0.2` (`seed = 42`, `100,06 Mo` corpus, `seq_len = 1024`, `48,0 Mo` vus). Voir le [rapport brut complet v0.3](docs/benchmarks_v03_kaggle.md), les [métadonnées JSON v0.3](docs/benchmarks_v03_metadata.json) et les [résultats CSV v0.3](docs/ablation_results_v03.csv) :

| Modèle | Params Totaux | Hors Emb. | Compression | `Val BPB` | `Test BPB` | `Accented BPB` (`>=128`) | `Continuation BPB` (`10xx`) | Bruit 5 % BPB | Débit (`octets/s`) | Temps GPU (s) | VRAM (Mo) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `M0_BPE_Baseline` (`48 Mo`) | `13 767 552` | `10 621 824` | `3,589` | `1,6880` | `1,6567` | - | - | `2,6293` | `303 811,0` | **`196,39`** | **`805,5`** |
| `M1_Byte_Naive` (`48 Mo`) | `14 260 608` | `14 162 304` | `1,000` | **`1,6066`** | **`1,5848`** | **`1,6178`** | **`0,6685`** | **`2,5545`** | `74 214,4` | `777,82` | `1 699,1` |
| `M2_Byte_Patch_Flat` (`48 Mo`) | `13 703 832` | `13 605 528` | `5,084` | `1,7513` | `1,7206` | `1,8662` | `0,7765` | `2,7020` | `156 382,0` | `493,07` | `1 363,1` |
| **`M3A_FaByte_Det`** (`48 Mo`) | `13 857 816` | `13 605 528` | `4,372` | `1,7224` | `1,6919` | `1,7564` | `0,7253` | `2,7077` | `142 265,6` | `540,56` | `1 796,2` |
| `M0_BPE_TimeMatched` (`134 Mo`) | `13 767 552` | `10 621 824` | `3,589` | `1,4082` | `1,4024` | - | - | `2,5129` | **`303 768,9`** | `541,23` | `818,1` |
| **`M3B_FaByte_Learned`** (`48 Mo`) | `14 152 730` | `13 900 442` | **`3,524`** | `1,7246` | `1,6956` | `1,7603` | `0,7481` | `2,7162` | `136 621,6` | `571,77` | `1 657,4` |

![Ablation BPB et robustesse aux coquilles v0.3](https://raw.githubusercontent.com/CedBag/gbebyte-slm/main/docs/figures/fig1_v03_bpb_and_noise.png)

![Débit d'inférence et fidélité multi-octets v0.3](https://raw.githubusercontent.com/CedBag/gbebyte-slm/main/docs/figures/fig2_v03_efficiency_and_accents.png)

**Leçon scientifique de l'ablation `v0.3` :**
- **Résultat négatif net à `14M` paramètres :** les baselines non-hiérarchiques reproduisent `v0.2` au dix-millième près (`M0` `1,6567` vs `1,6566` ; `M1` `1,5848` vs `1,5850`), mais `v0.3` (`cross_attn` + réduction `local_d_ff : 384 -> 160` et retrait du shortcut linéaire `dec_proj`) dégrade les trois modèles à patches (`M3A` `1,6345 -> 1,6919`, `+0,0574` BPB ; `M2` `1,6532 -> 1,7206`, `+0,0674` BPB) avec `+13,1 %` de temps GPU (`540,56 s`) et `+22,9 %` de VRAM (`1 796,2 Mo`). Le *mean pooling* `v0.2` (`local_d_ff = 384`) demeure donc la référence optimale à cette échelle.
- **L'apport structurel Matrice-256 s'accentue encore :** à paramètres hors embedding strictement égaux (`13 605 528`), **`M3A_FaByte_Det`** porte son avance sur **`M2_Byte_Patch_Flat`** de `-0,0187` (`v0.2`) à **`-0,0287` BPB** global, **`-0,1098` BPB** sur les caractères multi-octets (`1,7564` vs `1,8662`) et **`-0,0512` BPB** sur les continuations `10xx` (`0,7253` vs `0,7765`). `M3B_FaByte_Learned` (`1,6956`) recolle à `+0,0037` BPB de `M3A` tout en apprenant une compression de `3,524`.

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
# Tests unitaires (isomorphisme UTF-8/Fa, garde-fou tons combinants, causalite gated/50M, checkpoint FP16)
pytest tests/ -v

# Smoke test local v0.6 (LightweightGatedPooler + KV-cache CPU + reprise --resume-checkpoint)
python -m gbebyte.train_benchmark --quick --task african_trilingual --pooling-mode gated --grad-checkpoint --models M3A_FaByte_Det --save-checkpoint-model M3A_FaByte_Det --save-every-bytes 12000 --checkpoint-path quick_m3a.pt --device cpu --out-dir results_quick_v6
python -m gbebyte.train_benchmark --quick --task african_trilingual --pooling-mode gated --grad-checkpoint --models M3A_FaByte_Det --resume-checkpoint quick_m3a.pt --resume-model M3A_FaByte_Det --save-checkpoint-model M3A_FaByte_Det --checkpoint-path quick_m3a_resumed.pt --device cpu --out-dir results_quick_v6_resumed
python -m gbebyte.infer --checkpoint quick_m3a_resumed.pt --prompt "Nǔkplɔ́nmɛ ɖò Benɛɛto" --max-new-bytes 80 --stats --device cpu

# Passage a l'echelle 50M sur GPU Kaggle Tesla T4 (~49,5M params, gradient checkpointing, checkpoint FP16 ~95 Mo)
python -m gbebyte.train_benchmark --task african_trilingual --target-fr-mb 32 --target-yo-mb 32 --target-fon-mb 12 --max-bytes-seen 64000000 --d-model 640 --n-layers 8 --n-heads 10 --d-ff 1792 --seq-len 1024 --batch-size 4 --grad-accum 4 --bpe-vocab 16384 --pooling-mode gated --local-window 32 --boundary-dropout 0.15 --grad-checkpoint --lr 3e-4 --models M0_BPE_FR_Transfer,M0_BPE_Trilingual,M2_Byte_Patch_Flat,M3A_FaByte_Det --save-checkpoint-model M3A_FaByte_Det --checkpoint-path gbebyte_50m_m3a_fp16.pt --device cuda --out-dir results_gbebyte_v5_50m --zip-path results_gbebyte_v5_50m.zip

# Reprise prolongee v0.6 a 384 Mo cumules (64 Mo v0.5 + 320 Mo v0.6, deduplication Fongbe, sauvegarde toutes les 64 Mo)
python -m gbebyte.train_benchmark --task african_trilingual --target-fr-mb 96 --target-yo-mb 64 --target-fon-mb 16 --max-bytes-seen 320000000 --d-model 640 --n-layers 8 --n-heads 10 --d-ff 1792 --seq-len 1024 --batch-size 4 --grad-accum 4 --bpe-vocab 16384 --pooling-mode gated --local-window 32 --boundary-dropout 0.15 --grad-checkpoint --lr 1.5e-4 --seed 1042 --models M3A_FaByte_Det --resume-checkpoint gbebyte_50m_m3a_fp16.pt --resume-model M3A_FaByte_Det --save-checkpoint-model M3A_FaByte_Det --save-every-bytes 64000000 --checkpoint-path gbebyte_50m_m3a_v6_fp16.pt --device cuda --out-dir results_gbebyte_v6_50m --zip-path results_gbebyte_v6_50m.zip

# Reprise equilibree v0.7 depuis v0.5 (corpus Fongbe enrichi 5 sources, temperature sampling alpha=0.5, plafonnement 3.5 epoques, best_val.pt)
python -m gbebyte.train_benchmark --task african_trilingual --target-fr-mb 96 --target-yo-mb 64 --target-fon-mb 20 --max-bytes-seen 256000000 --sampling-alpha 0.5 --max-epochs-per-lang 3.5 --d-model 640 --n-layers 8 --n-heads 10 --d-ff 1792 --seq-len 1024 --batch-size 4 --grad-accum 4 --bpe-vocab 16384 --pooling-mode gated --local-window 32 --boundary-dropout 0.15 --grad-checkpoint --lr 1.5e-4 --seed 2042 --eval-points 10 --models M3A_FaByte_Det --resume-checkpoint gbebyte_50m_m3a_fp16.pt --resume-model M3A_FaByte_Det --save-checkpoint-model M3A_FaByte_Det --save-every-bytes 64000000 --checkpoint-path gbebyte_50m_m3a_v7_last_fp16.pt --best-checkpoint-path gbebyte_50m_m3a_v7_best_fp16.pt --eval-best-checkpoint --device cuda --out-dir results_gbebyte_v7_50m --zip-path results_gbebyte_v7_50m.zip
```

### Exécution sur Kaggle

- **Reprise équilibrée 50M (`v0.7.0`, recommandée) :** importez `kaggle/gbebyte_50m_balanced_v7.ipynb` sur Kaggle, attachez le checkpoint **`v0.5`** (`gbebyte_50m_m3a_fp16.pt`, 64 Mo vus) via **Add Input**, activez **GPU T4 x1** et **Internet**, puis lancez *Run All*. Le notebook enrichit le Fongbè (`fineweb-2`, `wikipedia`, `Glot500`, `Fon_French_Daily_Dialogues_Parallel_Data`, `Shads229/french-fongbe-corpus`), plafonne chaque langue à `3,5` époques (`--sampling-alpha 0.5`), suit `val_bpb` par langue et exporte `gbebyte_50m_m3a_v7_best_fp16.pt` (évalué automatiquement via `--eval-best-checkpoint`).
- **Reprise prolongée 50M (`v0.6.0`, 384 Mo cumulés) :** `kaggle/gbebyte_50m_resume_v6.ipynb`.
- **Passage à l'échelle 50M (`v0.5.0`) :** `kaggle/gbebyte_50m_african_v5.ipynb` (`~49,5M` paramètres, `LightweightGatedPooler` + `PositionModulatedDechunk`, `--grad-checkpoint`, export `gbebyte_50m_m3a_fp16.pt`).
- **Campagnes antérieures :** `kaggle/gbebyte_african_trilingual_v4.ipynb` (Phase 2B `14M` `mean`), `v2.ipynb` (Français `14M` optimal `mean`), `v3.ipynb` (`cross_attn`), `v1.ipynb`.
- **Si vous basculez le dépôt en privé :** ajoutez un token GitHub en lecture seule sous le secret Kaggle **`GITHUB_TOKEN`** (*Add-ons -> Secrets*), le notebook le lira puis nettoiera aussitôt `.git/config`.

---

## Licence

Ce prototype de recherche est régi par la **Licence de Recherche Académique et d'Évaluation** (voir [LICENSE](LICENSE)) : propriété intellectuelle réservée de Cedoque BAGBONON (Projet Matrice-256), respect explicite du patrimoine culturel immatériel du Fâ, usage académique et évaluation autorisés sans exploitation commerciale.
