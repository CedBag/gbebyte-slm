# Rapport d'ablation GbeByte v0.4 (Trilingue Africain FR/YO/FON - pooling=mean)

- Date : 2026-12-18 22:46:47 | Device : Tesla T4 | Duree : 3415.92 s
- Corpus : african_trilingual_official (FR: wiki+fw2 | YO: masakhanews+fw2+wiki | FON: fw2+wiki) (Train: 56625808 octets, Val: 2324072, Test: 2287483)
- Configuration : seq_len=1024, batch=8x2, iso_params=True, pooling=mean, unpool_k=4, window=32, boundary_dropout=0.15
- Fertilite BPE : {"fr_transfer": {"train": 2.0308, "test_fr": 3.6471, "test_yo": 1.5702, "test_fon": 1.4986}, "trilingual": {"train": 3.5417, "test_fr": 3.3607, "test_yo": 3.8482, "test_fon": 3.4979}}

| Modele | Params Total | Hors Emb. | Comp. | Val BPB | Macro BPB | FR BPB | YO BPB | FON BPB | Accent BPB | Cont. BPB | Bruit 5% BPB | Octets/s | Temps (s) | VRAM (Mo) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| M0_BPE_FR_Transfer | 13767552 | 10621824 | 2.031 | 1.5095 | 1.629 | 1.815 | 1.6875 | 1.3845 | nan | nan | 2.4155 | 161981.7 | 332.05 | 1220.9 |
| M0_BPE_Trilingual | 13767552 | 10621824 | 3.542 | 1.6451 | 1.6199 | 1.7942 | 1.6905 | 1.3749 | nan | nan | 2.4396 | 267825.0 | 210.91 | 816.9 |
| M1_Byte_Naive | 14260608 | 14162304 | 1.0 | 1.594 | 1.587 | 1.7152 | 1.656 | 1.3899 | 0.94 | 0.4366 | 2.363 | 70604.8 | 832.16 | 1701.2 |
| M2_Byte_Patch_Flat | 13677696 | 13579392 | 4.985 | 1.7012 | 1.6933 | 1.8227 | 1.7615 | 1.4959 | 1.0151 | 0.4935 | 2.4854 | 158949.1 | 439.6 | 1325.9 |
| M3A_FaByte_Det | 13831680 | 13579392 | 4.45 | 1.693 | 1.6843 | 1.8082 | 1.7623 | 1.4824 | 1.0315 | 0.4816 | 2.4981 | 148452.8 | 476.35 | 1602.0 |
| M0_BPE_Tri_TimeMatched | 13767552 | 10621824 | 3.542 | 1.4419 | 1.4167 | 1.5742 | 1.5043 | 1.1715 | nan | nan | 2.3653 | 286430.6 | 477.12 | 813.8 |
| M3B_FaByte_Learned | 14126594 | 13874306 | 4.312 | 1.7207 | 1.715 | 1.841 | 1.7757 | 1.5283 | 1.0323 | 0.5156 | 2.5234 | 141683.7 | 507.71 | 1723.4 |

## Echantillons de generation libre

- **M0_BPE_FR_Transfer** : `[FR] La recherche scientifique de l'ensemble, l'année, elle a été mis en place. La première femme s | [YO] Ìmọ̀ sáyẹ̀ lọ́wọ́ àw� | [FON] Nǔkplɔ́nmɛ towe sín azɔ̌ syɛnsyɛ`
- **M0_BPE_Trilingual** : `[FR] La recherche scientifique des ampas, les services de la société et leurs données en France. Ce nombre de produits | [YO] Ìmọ̀ sáyẹ́ǹsì àti àwọn ọmọ tíì ń kọ́kọ́ wọn. Ọlákẹ́n àti àwọn orílẹ | [FON] Nǔkplɔ́nmɛ ɖò Benɛɛto mɛ  Axɔsuɖuto ɔ tɔn lɛ  E ɖo sɛgbédo-wɛndo`
- **M1_Byte_Naive** : `[FR] La recherche scientifique de croissance de la circulation des sports de maintenir | [YO] Ìmọ̀ sáyẹ́ǹsì àti ìròyìn ọdún àti ìmọ̀ràn, lòdì sí ìtọ� | [FON] Nǔkplɔ́nmɛ ɖò Benɛɛto Mɛtaxo ɔ Kplɔ́n Sín Xó Tɔn Nanyi Ðò Só Jwifu `
- **M2_Byte_Patch_Flat** : `[FR] La recherche scientifique soutenue la destination présentante d’enseignement e | [YO] Ìmọ̀ sáyẹ́ǹsì àti àsìkò bàbá láti ṣe éwú èdè mi kò ní ìpí | [FON] Nǔkplɔ́nmɛ ɖò Benɛɛto mɛ ɔ, é yí gbè nú ɖi ɖò Hwenu Wɛnɖagbejijlaz`
- **M3A_FaByte_Det** : `[FR] La recherche scientifique sont liées des portes et dénombres d’enseignement e | [YO] Ìmọ̀ sáyẹ́ǹsì àti àsíì tó mú láti ṣe àwọn ohun tí wọ́n àw | [FON] Nǔkplɔ́nmɛ ɖò Benɛɛto mɛ ɔ mɛ. Enɛ, bo na ɖi zɔnlin ɖɔ gbɛtɔ́ lɛ `
- **M0_BPE_Tri_TimeMatched** : `[FR] La recherche scientifique est un ensemble de documents, mais également des systèmes de production en France. Ce sont des | [YO] Ìmọ̀ sáyẹ́ǹsì àti àwọn ọmọ rẹ̀ tí ń wá láti ọ̀rọ̀ ayé. Kò sí àwọn olórin | [FON] Nǔkplɔ́nmɛ ɖò Benɛɛto ɔ kɔn. Tamɛ linlin dó linlin e Mawu na mǐ é kpo nǔ e na jɛ ɖò xó`
- **M3B_FaByte_Learned** : `[FR] La recherche scientifique, la respective présentant de recensement a possibilit� | [YO] Ìmọ̀ sáyẹ́ǹsì àti ìròyìn ọdún àti ìmọ̀ àti lòwò ojú ìjád | [FON] Nǔkplɔ́nmɛ ɖò Benɛɛto Mɛ agban linu ɖó ye ɖɔ ɖɔ mɛ ɖevo ɖokpo wɛ �`