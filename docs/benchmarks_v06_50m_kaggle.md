# Rapport d'ablation GbeByte v0.6 (Trilingue Africain FR/YO/FON - pooling=gated, d=640, L=8)

- Date : 2026-12-27 15:16:22 | Device : Tesla T4 | Duree : 7714.58 s
- Corpus : african_trilingual_official (FR: wiki+fw2 | YO: masakhanews+fw2+wiki | FON: fw2+wiki) (Train: 166095067 octets, Val: 8149044, Test: 7914595)
- Configuration : seq_len=1024, batch=4x4, iso_params=True, pooling=gated, unpool_k=4, window=32, boundary_dropout=0.15, grad_checkpoint=True
- Fertilite BPE : {}

| Modele | Params Total | Hors Emb. | Comp. | Val BPB | Macro BPB | FR BPB | YO BPB | FON BPB | Accent BPB | Cont. BPB | Bruit 5% BPB | Octets/s | Temps (s) | VRAM (Mo) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| M3A_FaByte_Det | 49482560 | 48898240 | 4.43 | 1.5816 | 1.6117 | 1.4641 | 1.4462 | 1.9247 | 0.9683 | 0.383 | 2.7443 | 60103.5 | 7687.93 | 1459.4 |

## Echantillons de generation libre

- **M3A_FaByte_Det** : `[FR] La recherche scientifique s'établit, se situe au niveau de la formation entre le | [YO] Ìmọ̀ sáyẹ́ǹsì àti àwọn nǹkan gba àwọn èèyàn láti lè máa pa w | [FON] Nǔkplɔ́nmɛ ɖò Benɛɛto mɛ ɖò xwè 2016 gɔɔ mɛ xá togán Benɛɛ tɔn é`