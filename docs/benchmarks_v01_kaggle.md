# Rapport d'ablation GbeByte v0.1 (Francais sans tokeniseur)

- Date : 2026-12-18 12:10:31 | Device : Tesla T4 | Duree : 666.81 s
- Corpus : 50% wikimedia/wikipedia:20231101.fr + 50% HuggingFaceFW/fineweb-2:fra_Latn (Train: 80119988 octets, Val: 1675812, Test: 2094785)
- Ratio moyen BPE : 3.591 octets UTF-8 / token

| Modele | Params Total | Hors Emb. | Compression | Val BPB | Test BPB | Accent BPB | Bruit 5% BPB | Bruit 10% BPB | Octets/s | Temps (s) | VRAM (Mo) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| M0_BPE_Baseline | 13767552 | 10621824 | 3.591 | 2.0406 | 2.0061 | nan | 2.8328 | 3.4354 | 335576.3 | 54.21 | 746.9 |
| M1_Byte_Naive | 10720128 | 10621824 | 1.0 | 1.8332 | 1.8108 | 1.8814 | 2.6469 | 3.3126 | 96689.8 | 157.92 | 1247.2 |
| M2_Byte_Patch_Flat | 15006336 | 14908032 | 5.07 | 1.8372 | 1.8061 | 1.9428 | 2.715 | 3.4171 | 153708.3 | 121.66 | 1288.8 |
| M3A_FaByte_Det | 15160320 | 14908032 | 4.361 | 1.8317 | 1.7982 | 1.9772 | 2.7401 | 3.4611 | 135810.0 | 133.77 | 1821.2 |
| M3B_FaByte_Learned | 15455234 | 15202946 | 3.562 | 1.8464 | 1.8155 | 1.916 | 2.7334 | 3.4485 | 124626.1 | 144.27 | 1499.0 |

## Echantillons de generation libre

- **M0_BPE_Baseline** : `La recherche scientifique de l'espace, l’eau, la première ligne de la France.  En France, il n’`
- **M1_Byte_Naive** : `La recherche scientifique, la révolution comme en 1954. L'emprunt au passe ne parfaite p`
- **M2_Byte_Patch_Flat** : `La recherche scientifique de l'armée humaine de Camisor Nicolas Connerne. Le format prop`
- **M3A_FaByte_Det** : `La recherche scientifique de croyances de certains modifications de l'enseignement d'autr`
- **M3B_FaByte_Learned** : `La recherche scientifique de croissance de la mieux de champs du Congrès. Le fond d'autr`