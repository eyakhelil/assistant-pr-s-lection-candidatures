| Modèle | Modalités | AUC (moy ± std) | F1 | Nb params | s/époque | AUC sans texte | AUC sans structuré |
|---|---|---|---|---|---|---|---|
| text_only | text | 0.882 ± 0.005 | 0.835 | 12737 | 1.19 | 0.500 | 0.882 |
| struct_only | structured | 0.985 ± 0.002 | 0.947 | 8961 | 1.18 | 0.985 | 0.500 |
| concat | text+structured | 0.980 ± 0.003 | 0.932 | 54465 | 1.71 | 0.982 | 0.793 |
| late | text+structured | 0.978 ± 0.002 | 0.930 | 21698 | 1.80 | 0.982 | 0.847 |
| gmu | text+structured | 0.978 ± 0.006 | 0.933 | 87747 | 2.35 | 0.982 | 0.860 |
| gmu_noaux | text+structured | 0.978 ± 0.001 | 0.927 | 87489 | 2.42 | 0.983 | 0.770 |
