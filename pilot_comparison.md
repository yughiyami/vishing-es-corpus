| metric                                              |         v1 |      v2_n1 |      v2_n3 |      v3_n1 |      v4_n1 |
|-----------------------------------------------------|------------|------------|------------|------------|------------|
| accepted dialogues                                  |         60 |         59 |         60 |         60 |         60 |
| validator errors                                    |          0 |          0 |          0 |          0 |          0 |
| words per dialogue, mean                            |      175.1 |      228.0 |      227.9 |      222.8 |      218.2 |
| words per dialogue, median                          |        163 |        203 |        214 |        198 |        208 |
| words, p10                                          |         85 |        102 |        102 |         99 |        104 |
| words, p90                                          |        274 |        356 |        370 |        386 |        367 |
| estimated speech, mean seconds (150 wpm)            |       70.1 |       91.2 |       91.2 |       89.1 |       87.3 |
| share inside requested length band                  |       0.93 |       1.00 |       1.00 |       1.00 |       1.00 |
| share of long-band dialogues inside the band        |       0.75 |       1.00 |       1.00 |       1.00 |       1.00 |
| fraud dialogues ending in a victim refusal          |       0.45 |       0.21 |       0.20 |       0.25 |       0.20 |
| compliant-victim fraud ending in a refusal          |       0.00 |       0.00 |       0.00 |       0.00 |       0.00 |
| fraud with victim reciting security advice          |       0.00 |       0.00 |       0.00 |       0.00 |       0.00 |
| legit_hard with volunteered disclaimer              |       0.60 |       0.05 |       0.05 |       0.00 |       0.00 |
| distinct first turns / dialogues                    |       0.50 |       0.58 |       0.58 |       0.27 |       0.45 |
| distinct 3-word openings / dialogues                |       0.42 |       0.56 |       0.55 |       0.22 |       0.42 |
| first turn contains 'alo'                           |       0.40 |       0.10 |       0.10 |       0.43 |       0.30 |
| distinct fillers in corpus (of 14)                  |         12 |         14 |         14 |         12 |         12 |
| distinct fillers per dialogue                       |       3.82 |       4.92 |       4.80 |       2.93 |       2.87 |
| fillers per 100 words                               |       2.44 |       2.69 |       2.70 |       1.67 |       1.66 |
| dialogues with a marked interruption                |       0.28 |       0.56 |       0.52 |       0.38 |       0.47 |
| dialogues with alternation violations               |       0.03 |       0.00 |       0.00 |       0.00 |       0.00 |
| signal turn: model = rule (exact)                   |       0.55 |       0.58 |       0.45 |       0.60 |       0.60 |
| signal turn: model within one caller turn of rule   |       0.95 |       0.89 |       0.80 |       0.80 |       1.00 |
| signal turn: rule found no cue                      |       0.05 |       0.05 |       0.15 |       0.10 |       0.00 |
| invented institution names per dialogue             |       1.47 |       1.17 |       1.13 |       0.83 |       0.85 |
| marker share: ahorita                               |       0.30 |       0.58 |       0.60 |       0.05 |       0.07 |
| marker share: pues                                  |       0.65 |       0.78 |       0.82 |       0.03 |       0.03 |
| marker share: pe                                    |       0.17 |       0.17 |       0.15 |       0.02 |       0.03 |
| marker share: nomas                                 |       0.20 |       0.47 |       0.52 |       0.05 |       0.03 |
| marker share: este (filler)                         |       0.85 |       0.73 |       0.70 |       0.00 |       0.00 |
| marker share: o sea                                 |       0.30 |       0.39 |       0.37 |       0.03 |       0.08 |
| marker share: ya pues                               |       0.32 |       0.51 |       0.50 |       0.00 |       0.00 |
| near-duplicate rate (2-gram Jaccard >= 0.5)         |      0.000 |      0.000 |      0.000 |      0.000 |      0.000 |
| critic mean, 6 criteria (same critic, standalone)   |       4.36 |       4.74 |       4.84 |        n/a |        n/a |
| generator calls not accepted (rejection rate)       |       0.06 |       0.34 |       0.31 |       0.17 |       0.09 |
| dialogues with invented -azo/-ote words             |       0.00 |       0.05 |       0.05 |       0.00 |       0.00 |
| dialogues with number-rule violations               |       0.13 |       0.19 |       0.13 |       0.00 |       0.00 |
| critic mean minus local penalties                   |       4.13 |       4.74 |       4.84 |        n/a |        n/a |
| critic: naturalness                                 |       4.23 |       4.46 |       4.65 |        n/a |        n/a |
| critic: label_fidelity                              |       4.42 |       4.90 |       4.95 |        n/a |        n/a |
| critic: ambiguity                                   |       3.93 |       4.39 |       4.53 |        n/a |        n/a |
| critic: no_giveaway                                 |       4.08 |       4.88 |       4.93 |        n/a |        n/a |
| critic: no_real_entities                            |       4.88 |       4.93 |       5.00 |        n/a |        n/a |
| critic: coherence                                   |       4.62 |       4.90 |       4.97 |        n/a |        n/a |
| generator tokens per accepted dialogue              |       1892 |       3245 |       8783 |       2663 |       2516 |
| critic tokens per accepted (during generation)      |        n/a |          0 |       2783 |          0 |          0 |
| all tokens per accepted dialogue                    |       1892 |       3245 |      11567 |       2663 |       2516 |
| wall seconds per accepted dialogue                  |       0.80 |       1.59 |       4.77 |       0.96 |       0.91 |
