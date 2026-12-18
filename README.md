# GbeByte (`gbebyte-slm`)

**Petit Modèle de Langage (SLM) Sans Tokeniseur fondé sur l'isomorphisme exact `1 Octet UTF-8 <-> 1 Du de Matrice-256`**

> Projet compagnon de recherche Phase 2A pour [Matrice-256 / bokono](https://github.com/CedBag/matrice-256), construit au-dessus du package PyPI `bokono>=4.3.0` (`pip install bokono`).
> *Nom :* **Gbe** (premier Kpoli canonique `0000` et mot fongbè désignant la vie / la parole / le langage) + **Byte** (l'octet universel de 8 bits = 1 Du sur `16 x 16 = 256` états).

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

## Démarrage rapide (local CPU & Kaggle T4)

```bash
# Tests unitaires (isomorphisme UTF-8/Fâ, causalité autograd grad_futur == 0, métriques BPB)
pytest tests/ -v

# Smoke test local complet (corpus français synthétique offline, 5 modèles en mode --quick)
python -m gbebyte.train_benchmark --quick --device cpu --out-dir results_quick

# Exécution complète sur GPU Kaggle Tesla T4 (voir kaggle/gbebyte_french_ablation_v1.ipynb)
python -m gbebyte.train_benchmark --target-mb 80 --max-bytes-seen 12000000 --device cuda --out-dir results_gbebyte_v1 --zip-path results_gbebyte_v1.zip
```

### Exécution sur Kaggle depuis ce dépôt privé

1. Créez un *Fine-grained Personal Access Token* GitHub en **lecture seule** (`Contents: Read-only` sur `gbebyte-slm` uniquement).
2. Dans Kaggle (*Add-ons -> Secrets*), enregistrez ce token sous le nom **`GITHUB_TOKEN`** et activez-le pour le notebook.
3. Importez `kaggle/gbebyte_french_ablation_v1.ipynb`, activez **GPU T4 x1** et **Internet**, puis lancez *Run All* : le notebook clone le dépôt via le secret puis nettoie aussitôt l'URL distante dans `.git/config`.

---

## Licence

Ce prototype de recherche est régi par la **Licence de Recherche Académique et d'Évaluation** (voir [LICENSE](LICENSE)) : propriété intellectuelle réservée de Cedoque BAGBONON (Projet Matrice-256), respect explicite du patrimoine culturel immatériel du Fâ, usage académique et évaluation autorisés sans exploitation commerciale.
