| Modèle | Modalités | AUC (moy ± std) | F1 | Nb params | s/époque | AUC sans texte | AUC sans structuré |
|---|---|---|---|---|---|---|---|
| text_only | text | 0.898 ± 0.003 | 0.842 | 12737 | 0.17 | 0.500 | 0.898 |
| struct_only | structured | 0.986 ± 0.001 | 0.952 | 8961 | 0.17 | 0.986 | 0.500 |
| concat | text+structured | 0.984 ± 0.003 | 0.945 | 54465 | 0.22 | 0.985 | 0.801 |
| late | text+structured | 0.983 ± 0.002 | 0.940 | 21698 | 0.23 | 0.985 | 0.865 |
| gmu | text+structured | 0.983 ± 0.002 | 0.947 | 87747 | 0.30 | 0.985 | 0.878 |
| gmu_noaux | text+structured | 0.984 ± 0.003 | 0.946 | 87489 | 0.27 | 0.986 | 0.798 |
