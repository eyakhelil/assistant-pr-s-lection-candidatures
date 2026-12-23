# Étude d'ablation — Base : `fusion_late` (sélectionnée sur validation)

| configuration | AUC moy ± é.-t. | écart vs complet | p-value Wilcoxon | p-value Holm |
|---|---|---|---|---|
| complet (fusion_late) | 0.983 ± 0.001 | 0.0000 | - | - |
| sans texte | 0.985 ± 0.001 | +0.0020 | 0.00977 | 0.05859 |
| sans structuré | 0.879 ± 0.003 | -0.1031 | 0.00195 | 0.01562 |
| fusion -> concat | 0.983 ± 0.001 | +0.0007 | 0.55664 | 1.00000 |
| fusion -> GMU | 0.982 ± 0.002 | -0.0006 | 0.43164 | 1.00000 |
| modality_dropout=0 | 0.984 ± 0.001 | +0.0013 | 0.01953 | 0.09766 |
| aux_loss_weight=0 | 0.983 ± 0.001 | +0.0001 | 0.68359 | 1.00000 |
| sans augmentation | 0.982 ± 0.001 | -0.0002 | 0.49219 | 1.00000 |
| sans skill_match | 0.930 ± 0.003 | -0.0527 | 0.00195 | 0.01562 |

> Note — encodeurs figés vs affinés : non applicable (TF-IDF+SVD).
