# Rapport d'ablation GbeByte v0.5 (Trilingue Africain FR/YO/FON - pooling=gated, d=640, L=8)

- Date : 2026-12-19 01:10:21 | Device : Tesla T4 | Duree : 5720.4 s
- Corpus : african_trilingual_official (FR: wiki+fw2 | YO: masakhanews+fw2+wiki | FON: fw2+wiki) (Train: 71724454 octets, Val: 2826579, Test: 2882287)
- Configuration : seq_len=1024, batch=4x4, iso_params=True, pooling=gated, unpool_k=4, window=32, boundary_dropout=0.15, grad_checkpoint=True
- Fertilite BPE : {"fr_transfer": {"train": 2.1686, "test_fr": 4.0436, "test_yo": 1.6831, "test_fon": 1.5463}, "trilingual": {"train": 3.8766, "test_fr": 3.7875, "test_yo": 4.1454, "test_fon": 3.7322}}

| Modele | Params Total | Hors Emb. | Comp. | Val BPB | Macro BPB | FR BPB | YO BPB | FON BPB | Accent BPB | Cont. BPB | Bruit 5% BPB | Octets/s | Temps (s) | VRAM (Mo) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| M0_BPE_FR_Transfer | 51128960 | 40643200 | 2.169 | 1.3878 | 1.5056 | 1.717 | 1.6093 | 1.1906 | nan | nan | 2.3609 | 44766.2 | 1525.12 | 1302.2 |
| M0_BPE_Trilingual | 51128960 | 40643200 | 3.877 | 1.5236 | 1.5221 | 1.7012 | 1.6419 | 1.2232 | nan | nan | 2.4098 | 78030.6 | 956.21 | 1116.1 |
| M2_Byte_Patch_Flat | 49062080 | 48898240 | 4.977 | 1.5294 | 1.5678 | 1.6975 | 1.6667 | 1.339 | 0.8759 | 0.4136 | 2.4328 | 57654.7 | 1508.28 | 1394.2 |
| M3A_FaByte_Det | 49482560 | 48898240 | 4.431 | 1.5129 | 1.5573 | 1.6854 | 1.6661 | 1.3205 | 0.8533 | 0.4012 | 2.4498 | 51668.7 | 1615.57 | 1468.1 |

## Echantillons de generation libre

- **M0_BPE_FR_Transfer** : `[FR] La recherche scientifique de l’ensemble, l’économie de la langue, et la mise au long de la part | [YO] Ìmọ̀ sáyẹ̀wò fún ọdún yìí | [FON] Nǔkplɔ́nmɛ tutoblonunu Jehovah tɔn tɔn l`
- **M0_BPE_Trilingual** : `[FR] La recherche scientifique des arts, etc.  La recherche de cinéma  Le réseau d'une influence de | [YO] Ìmọ̀ sáyẹ́ǹsì àti àwọn ọmọ tí ó ń lérí fún àwọn ojú-ẹ̀kọ́ tí wọ́n ń | [FON] Nǔkplɔ́nmɛ ɖò Benɛɛto mɛ  Alɔnuwema  Kɔn tɔn   Sénido `
- **M2_Byte_Patch_Flat** : `[FR] La recherche scientifique de faire permettra des évêchés par une production pe | [YO] Ìmọ̀ sáyẹ́ǹsì àti àwọn fífín ọ̀kan nínú ìwà àìsàn tí ó f | [FON] Nǔkplɔ́nmɛ ɖò Benɛɛto mɛ.  E lɛ lɛ́ nyi axi ɖokpo wɛ nyi tokpɔnla ɖe `
- **M3A_FaByte_Det** : `[FR] La recherche scientifique de faire permettre des statuts et désormais déjà de  | [YO] Ìmọ̀ sáyẹ́ǹsì àti àwọn ìpèsè tí kò fún míràn náà yí gbé oh | [FON] Nǔkplɔ́nmɛ ɖò Benɛɛto mɛ.  E wli lɛnkpɔn lɛ  Bo sin xwè 2003 tɔn mɛ  D`