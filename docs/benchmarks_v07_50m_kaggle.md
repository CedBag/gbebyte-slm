# Rapport d'ablation GbeByte v0.7 (Trilingue Africain FR/YO/FON - pooling=gated, d=640, L=8)

- Date : 2026-12-27 22:46:37 | Device : Tesla T4 | Duree : 6329.59 s
- Corpus : african_trilingual_official_v07 (FR: wiki+fw2 | YO: masakhanews+fw2+wiki | FON: fw2+wiki+glot500+ffr_daily+shads229) (Train: 169872247 octets, Val: 8269945, Test: 8065132)
- Configuration : seq_len=1024, batch=4x4, iso_params=True, pooling=gated, unpool_k=4, window=32, boundary_dropout=0.15, grad_checkpoint=True
- Fertilite BPE : {}

| Modele | Params Total | Hors Emb. | Comp. | Val BPB | Macro BPB | FR BPB | YO BPB | FON BPB | Accent BPB | Cont. BPB | Bruit 5% BPB | Octets/s | Temps (s) | VRAM (Mo) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| M3A_FaByte_Det | 49482560 | 48898240 | 4.433 | 1.387 | 1.4361 | 1.4288 | 1.4358 | 1.4436 | 0.7954 | 0.3547 | 2.4126 | 58880.1 | 6299.92 | 1471.3 |

## Echantillons de generation libre

- **M3A_FaByte_Det** : `[FR] La recherche scientifique actuelle, introduit dans lequel les aéronefs sont cons | [YO] Ìmọ̀ sáyẹ́ǹsì àti ìránṣẹ́ wa yẹ̀ wí pé ìdáhùn túmọ̀ s� | [FON] Nǔkplɔ́nmɛ ɖò Benɛɛto mɛ. A nɔ kpé nukúnú ɔ mɛ à? Enyɔ́ wɛ a nyí `