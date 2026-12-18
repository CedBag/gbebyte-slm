# Rapport d'ablation GbeByte v0.3 (Francais sans tokeniseur - pooling=cross_attn, unpool_k=4)

- Date : 2026-12-18 20:42:33 | Device : Tesla T4 | Duree : 3178.17 s
- Corpus : 50% wikimedia/wikipedia:20231101.fr + 50% HuggingFaceFW/fineweb-2:fra_Latn (Train: 100055338 octets, Val: 2111868, Test: 2694387)
- Configuration : seq_len=1024, batch=8x2, iso_params=True, pooling=cross_attn, unpool_k=4, window=32, boundary_dropout=0.15
- Ratio moyen BPE : 3.589 octets UTF-8 / token

| Modele | Params Total | Hors Emb. | Compression | Val BPB | Test BPB | Accent BPB | Continuation BPB | Bruit 5% BPB | Bruit 10% BPB | Octets/s | Temps (s) | VRAM (Mo) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| M0_BPE_Baseline | 13767552 | 10621824 | 3.589 | 1.688 | 1.6567 | nan | nan | 2.6293 | 3.3472 | 303811.0 | 196.39 | 805.5 |
| M1_Byte_Naive | 14260608 | 14162304 | 1.0 | 1.6066 | 1.5848 | 1.6178 | 0.6685 | 2.5545 | 3.3067 | 74214.4 | 777.82 | 1699.1 |
| M2_Byte_Patch_Flat | 13703832 | 13605528 | 5.084 | 1.7513 | 1.7206 | 1.8662 | 0.7765 | 2.702 | 3.4469 | 156382.0 | 493.07 | 1363.1 |
| M3A_FaByte_Det | 13857816 | 13605528 | 4.372 | 1.7224 | 1.6919 | 1.7564 | 0.7253 | 2.7077 | 3.4481 | 142265.6 | 540.56 | 1796.2 |
| M0_BPE_TimeMatched | 13767552 | 10621824 | 3.589 | 1.4082 | 1.4024 | nan | nan | 2.5129 | 3.3411 | 303768.9 | 541.23 | 818.1 |
| M3B_FaByte_Learned | 14152730 | 13900442 | 3.524 | 1.7246 | 1.6956 | 1.7603 | 0.7481 | 2.7162 | 3.4854 | 136621.6 | 571.77 | 1657.4 |

## Echantillons de generation libre

- **M0_BPE_Baseline** : `La recherche scientifique de l'entreprise, il est d'abord une autre œuvre de l'université de Paris, et il n'`
- **M1_Byte_Naive** : `La recherche scientifique de croissance de la circulation des sports de maintenir certain`
- **M2_Byte_Patch_Flat** : `La recherche scientifique sont liées au projet, et cela sa température, les voisins de `
- **M3A_FaByte_Det** : `La recherche scientifique sous lieu de base « carronnel » est capable que si ce fascism`
- **M0_BPE_TimeMatched** : `La recherche scientifique de l'espace, l’espace, la matière, la géométrie et l’injectivité de l’`
- **M3B_FaByte_Learned** : `La recherche scientifique de croyance. Selon Bales sont remplacées au niveau de la rési`