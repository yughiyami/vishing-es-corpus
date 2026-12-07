# T1b Paired comparisons of ASR accuracy (same 27 sessions)

| # | Comparison (A vs B) | dWER pp (A-B) [95 % CI] | P(A better) | p boot | p boot Holm | Sessions A better / B better / tie (sign test p) | Wilcoxon p | d key-phrase hit rate pp [95 % CI] | Verdict (95 % CI of dWER excludes 0?) |
|---|---|---|---|---|---|---|---|---|---|
| 1 | Whisper small q5_1 vs base, same phone and settings | -13.8 [-19.1, -9.0] | 1.000 | 0.0001 | 0.002 | 24/2/1 (p < 0.0001) | < 0.0001 | +15.6 [+7.6, +23.8] * | significant (A lower WER) |
| 2 | Phone 1 base: beam 5 + full ctx vs beam 1 + ctx 768 | -5.4 [-8.8, -2.4] | 1.000 | 0.0004 | 0.004 | 16/5/6 (p 0.027) | 0.002 | +7.1 [+2.1, +12.5] * | significant (A lower WER) |
| 3 | F1 greedy vs phone base (beam 5, full ctx) | +7.9 [+3.6, +12.5] | 0.001 | 0.001 | 0.008 | 5/22/0 (p 0.002) | 0.002 | -4.3 [-11.4, +2.8] | significant (B lower WER) |
| 4 | F1 greedy vs phone base (beam 1, ctx 768) | +2.5 [-1.8, +6.7] | 0.120 | 0.249 | 0.748 | 7/16/4 (p 0.093) | 0.073 | +2.8 [-4.9, +10.8] | not significant |
| 5 | Phone small q5_1 vs F1 greedy | -16.4 [-20.0, -12.9] | 1.000 | 0.0001 | 0.002 | 26/0/1 (p < 0.0001) | < 0.0001 | +12.8 [+4.9, +21.0] * | significant (A lower WER) |
| 6 | PC small vs PC base | -11.1 [-17.6, -5.4] | 1.000 | 0.0001 | 0.002 | 23/4/0 (p 0.0003) | 0.0005 | +6.4 [-0.7, +13.6] | significant (A lower WER) |
| 7 | PC medium vs PC small | -0.3 [-4.5, +3.9] | 0.551 | 0.917 | 1.000 | 13/9/5 (p 0.523) | 0.820 | +12.8 [+5.6, +20.7] * | not significant |
| 8 | PC base vs phone base (beam 5): runtime/segmentation effect | -6.0 [-10.9, -0.7] | 0.987 | 0.028 | 0.142 | 19/6/2 (p 0.015) | 0.037 | +12.1 [+4.9, +19.6] * | significant (A lower WER) |
| 9 | PC small (fp, int8) vs phone small q5_1 | -8.7 [-14.7, -2.5] | 0.996 | 0.008 | 0.047 | 19/6/2 (p 0.015) | 0.005 | +9.9 [+2.9, +17.1] * | significant (A lower WER) |
| 10 | F1 greedy vs PC base | +13.9 [+9.0, +18.1] | 0.000 | 0.0001 | 0.002 | 3/22/2 (p 0.0002) | 0.0003 | -16.3 [-24.3, -8.0] * | significant (B lower WER) |
| 11 | F1 + lexicon vs F1 greedy, same int8 engine (decoder effect only) | -6.0 [-7.9, -4.2] | 1.000 | 0.0001 | 0.002 | 22/0/5 (p < 0.0001) | < 0.0001 | +0.0 [-5.8, +5.8] | significant (A lower WER) |
| 12 | F1 + lexicon (int8 engine) vs F1 greedy (float PyTorch) | -6.4 [-8.5, -4.4] | 1.000 | 0.0001 | 0.002 | 22/1/4 (p < 0.0001) | < 0.0001 | +1.4 [-5.0, +8.5] | significant (A lower WER) |
| 13 | F1 + lexicon vs phone base (beam 5, full ctx) | +1.5 [-3.4, +6.4] | 0.250 | 0.513 | 1.000 | 10/13/4 (p 0.678) | 0.378 | -2.8 [-12.0, +6.1] | not significant |
| 14 | F1 + lexicon vs phone base (beam 1, ctx 768) | -3.9 [-8.5, +0.7] | 0.952 | 0.101 | 0.406 | 16/10/1 (p 0.327) | 0.200 | +4.3 [-5.3, +13.8] | not significant |
| 15 | F1 + lexicon vs phone small q5_1 | +10.0 [+6.3, +13.8] | 0.000 | 0.0001 | 0.002 | 4/22/1 (p 0.0005) | 0.0002 | -11.3 [-20.4, -2.8] * | significant (B lower WER) |
| 16 | F1 + lexicon vs PC small | +18.7 [+13.4, +23.7] | 0.000 | 0.0001 | 0.002 | 2/25/0 (p < 0.0001) | < 0.0001 | -21.3 [-29.9, -12.8] * | significant (B lower WER) |
| 17 | F1 + lexicon vs PC base | +7.6 [+2.3, +11.7] | 0.003 | 0.006 | 0.043 | 6/21/0 (p 0.006) | 0.001 | -14.9 [-24.6, -5.6] * | significant (B lower WER) |

- n = 27 paired sessions. dWER = WER(A) - WER(B) in percentage points, negative = A better. CI: paired session bootstrap (same resamples for A and B, 10000 resamples, seed 20261127; Bisani & Ney 2004). P(A better) = share of resamples with WER(A) < WER(B) (ties count half). p boot = 2 * min(share dWER<=0, share dWER>=0), floored at 1/10000; Holm adjusts across the 17 comparisons listed here.
- Sign test: exact two-sided binomial on sessions where one system has the lower per-session WER (ties excluded). Wilcoxon: signed-rank on per-session WER differences (scipy, n/d if unavailable or all differences zero).
- 'Significant' is judged only by the 95 % CI of dWER excluding zero, without multiplicity correction; the Holm column shows how the bootstrap p-values change under correction. * in the key-phrase column = its CI excludes 0.
- Comparisons 8-9 mix factors (decoder/runtime/segmentation or quantisation) and must not be read as pure model-size effects. Phone 1 vs A71 `base ctx768` is not listed: transcripts are identical in 27/27 sessions (dWER = 0 by construction).
