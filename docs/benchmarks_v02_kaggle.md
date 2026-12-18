# Rapport d'ablation GbeByte v0.2 (Francais sans tokeniseur)

- Date : 2026-12-18 18:07:53 | Device : Tesla T4 | Duree : 2928.14 s
- Corpus : 50% wikimedia/wikipedia:20231101.fr + 50% HuggingFaceFW/fineweb-2:fra_Latn (Train: 100055338 octets, Val: 2111868, Test: 2694387)
- Configuration : seq_len=1024, batch=8x2, iso_params=True, window=32, boundary_dropout=0.15
- Ratio moyen BPE : 3.589 octets UTF-8 / token

| Modele | Params Total | Hors Emb. | Compression | Val BPB | Test BPB | Accent BPB | Continuation BPB | Bruit 5% BPB | Bruit 10% BPB | Octets/s | Temps (s) | VRAM (Mo) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| M0_BPE_Baseline | 13767552 | 10621824 | 3.589 | 1.688 | 1.6566 | nan | nan | 2.6294 | 3.3472 | 310698.8 | 196.01 | 805.5 |
| M1_Byte_Naive | 14260608 | 14162304 | 1.0 | 1.605 | 1.585 | 1.628 | 0.6746 | 2.5553 | 3.3061 | 75036.1 | 773.34 | 1699.1 |
| M2_Byte_Patch_Flat | 13677696 | 13579392 | 5.084 | 1.6801 | 1.6532 | 1.7285 | 0.7213 | 2.6432 | 3.3957 | 163607.8 | 432.89 | 1338.6 |
| M3A_FaByte_Det | 13831680 | 13579392 | 4.372 | 1.6597 | 1.6345 | 1.7555 | 0.7168 | 2.6625 | 3.4431 | 148053.1 | 478.13 | 1461.9 |
| M0_BPE_TimeMatched | 13767552 | 10621824 | 3.589 | 1.4276 | 1.4214 | nan | nan | 2.5232 | 3.34 | 310967.8 | 478.85 | 818.1 |
| M3B_FaByte_Learned | 14126594 | 13874306 | 3.718 | 1.6809 | 1.6607 | 1.7102 | 0.7017 | 2.6697 | 3.4336 | 146069.6 | 514.32 | 1664.1 |

## Echantillons de generation libre

- **M0_BPE_Baseline** : `La recherche scientifique de l'entreprise, il est d'abord une autre œuvre de l'université de Paris, et il n'`
- **M1_Byte_Naive** : `La recherche scientifique de l'armée humanitait l'instrument du Conservation de l'Organi`
- **M2_Byte_Patch_Flat** : `La recherche scientifique sous l’art de constructions autorisées et fermes de l’éco`
- **M3A_FaByte_Det** : `La recherche scientifique sont liées au pays.  Le capitaine Montapellier est le seul ach`
- **M0_BPE_TimeMatched** : `La recherche scientifique de l'espace, l’espace de la philosophie est en effet le plus élevé que celui de la philosophie. Le`
- **M3B_FaByte_Learned** : `La recherche scientifique de croyance en présence des champs de bonne née. Le concréti`