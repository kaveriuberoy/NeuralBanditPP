# Diagnostics (1.5M rounds, NOT the reproduction): why NeuralBandit freezes

## Stationary

![](figures/stationary_cumulative_regret.png)

Values are mean ± 95% confidence interval over runs. Last column: paired t-test of final cumulative regret against LinUCB (negative = lower regret = better).

| Method | Runs | Cum. regret (vs 93%) | Cum. regret (vs oracle) | Cum. reward | Accuracy, last 100k | Inst. regret, last 10k | Rounds to 65% acc. | Δ regret vs LinUCB (p) |
|---|---|---|---|---|---|---|---|---|
| Banditron | 3 | 556,059 ± 3,754 | 661,059 ± 3,754 | 838,941 ± 3,754 | 57.6 ± 4.9% | 0.429 ± 0.024 | n/a | +239,921 (p=0.000) |
| LinUCB | 3 | 316,138 ± 596 | 421,138 ± 596 | 1,078,862 ± 596 | 72.0 ± 0.4% | 0.279 ± 0.003 | 10,000 ± 0 | — |
| CTS | 3 | 317,160 ± 1,549 | 422,160 ± 1,549 | 1,077,840 ± 1,549 | 71.9 ± 0.4% | 0.279 ± 0.004 | 10,000 ± 0 | +1,022 (p=0.133) |
| NeuralBandit1 | 3 | 727,390 ± 263,210 | 832,390 ± 263,210 | 667,610 ± 263,210 | 44.7 ± 17.5% | 0.554 ± 0.176 | n/a | +411,252 (p=0.021) |
| NeuralBandit1+clip10 | 3 | 283,765 ± 907 | 388,765 ± 907 | 1,111,235 ± 907 | 77.0 ± 0.1% | 0.226 ± 0.007 | 17,124 ± 15,096 | -32,373 (p=0.000) |
| NeuralBandit1+eq1 | 3 | 277,151 ± 2,919 | 382,151 ± 2,919 | 1,117,849 ± 2,919 | 77.2 ± 0.6% | 0.227 ± 0.004 | 13,632 ± 2,783 | -38,987 (p=0.000) |
| NeuralBandit2 | 3 | 423,892 ± 30,147 | 528,892 ± 30,147 | 971,108 ± 30,147 | 67.1 ± 2.6% | 0.327 ± 0.015 | 210,432 ± 49,137 | +107,753 (p=0.004) |
| NeuralBandit2+clip10 | 3 | 286,400 ± 8,383 | 391,400 ± 8,383 | 1,108,600 ± 8,383 | 76.7 ± 0.1% | 0.227 ± 0.009 | 15,878 ± 6,501 | -29,739 (p=0.004) |
| NeuralBandit2+clip5 | 2 | 262,228 ± 11,016 | 367,228 ± 11,016 | 1,132,772 ± 11,016 | 78.3 ± 3.3% | 0.214 ± 0.048 | 13,816 ± 22,471 | — |
| NeuralBandit2+clip50 | 2 | 326,288 ± 37,725 | 431,288 ± 37,725 | 1,068,712 ± 37,725 | 73.8 ± 7.6% | 0.261 ± 0.010 | 31,369 ± 86,110 | — |
| NeuralBandit2+eq1 | 3 | 320,375 ± 30,840 | 425,375 ± 30,840 | 1,074,625 ± 30,840 | 73.7 ± 4.1% | 0.259 ± 0.047 | 18,784 ± 6,911 | +4,237 (p=0.608) |
| NeuralBandit3 | 3 | 812,757 ± 272,273 | 917,757 ± 272,273 | 582,243 ± 272,273 | 38.5 ± 17.6% | 0.612 ± 0.177 | n/a | +496,619 (p=0.016) |
| NeuralBandit3+clip10 | 3 | 347,631 ± 35,361 | 452,631 ± 35,361 | 1,047,369 ± 35,361 | 73.9 ± 2.5% | 0.259 ± 0.032 | 119,042 ± 203,999 | +31,493 (p=0.064) |
| NeuralBandit3+clip10+acc | 3 | 455,440 ± 383,935 | 560,440 ± 383,935 | 939,560 ± 383,935 | 64.4 ± 29.0% | 0.354 ± 0.288 | 182,338 ± 98,035 | +139,302 (p=0.259) |

## Nonstationary

![](figures/nonstationary_cumulative_regret.png)

Values are mean ± 95% confidence interval over runs. Last column: paired t-test of final cumulative regret against LinUCB (negative = lower regret = better).

| Method | Runs | Cum. regret (vs 93%) | Cum. regret (vs oracle) | Cum. reward | Accuracy, last 100k | Inst. regret, last 10k | Rounds to 65% acc. | Recovery after drift 1 | Recovery after drift 2 | Δ regret vs LinUCB (p) |
|---|---|---|---|---|---|---|---|---|---|---|
| Banditron | 3 | 599,620 ± 24,386 | 704,620 ± 24,386 | 795,380 ± 24,386 | 56.3 ± 4.5% | 0.432 ± 0.048 | n/a | 104,134 ± 101,835 | 136,594 ± 108,144 | -80,348 (p=0.010) |
| LinUCB | 3 | 679,968 ± 58,339 | 784,968 ± 58,339 | 715,032 ± 58,339 | 59.8 ± 9.7% | 0.391 ± 0.094 | 10,000 ± 0 | never | 266,993 ± 345,758 | — |
| CTS | 3 | 698,811 ± 150,778 | 803,811 ± 150,778 | 696,189 ± 150,778 | 59.5 ± 27.3% | 0.383 ± 0.193 | 10,000 ± 0 | 413,895 | 394,485 ± 204,757 | +18,842 (p=0.607) |
| NeuralBandit1 | 3 | 1,028,288 ± 326,478 | 1,133,288 ± 326,478 | 366,712 ± 326,478 | 3.4 ± 0.9% | 0.964 ± 0.014 | n/a | never | 242,610 | +348,320 (p=0.051) |
| NeuralBandit1+clip10 | 3 | 522,021 ± 338,103 | 627,021 ± 338,103 | 872,979 ± 338,103 | 60.3 ± 26.9% | 0.394 ± 0.268 | 17,124 ± 15,096 | 333,974 | 52,058 ± 16,297 | -157,947 (p=0.159) |
| NeuralBandit2 | 3 | 503,375 ± 108,194 | 608,375 ± 108,194 | 891,625 ± 108,194 | 62.2 ± 9.5% | 0.372 ± 0.094 | 210,432 ± 49,137 | 198,005 ± 313,729 | 171,764 ± 114,042 | -176,593 (p=0.043) |
| NeuralBandit2+clip10 | 3 | 356,133 ± 22,014 | 461,133 ± 22,014 | 1,038,867 ± 22,014 | 72.0 ± 1.3% | 0.276 ± 0.002 | 15,878 ± 6,501 | 102,113 ± 109,628 | 76,498 ± 64,627 | -323,835 (p=0.001) |
| NeuralBandit3 | 3 | 1,102,585 ± 327,434 | 1,207,585 ± 327,434 | 292,415 ± 327,434 | 5.0 ± 4.4% | 0.950 ± 0.046 | n/a | never | 126,858 ± 1,484,828 | +422,617 (p=0.042) |
| NeuralBandit3+clip10 | 3 | 495,256 ± 319,113 | 600,256 ± 319,113 | 899,744 ± 319,113 | 48.3 ± 78.8% | 0.508 ± 0.807 | 119,042 ± 203,999 | 199,781 ± 138,779 | 56,062 ± 49,554 | -184,712 (p=0.148) |

## Reproduction check (paper's Figure 1 claims)

| ID | Claim | Result | Detail |
|---|---|---|---|
| S1 | NeuralBandit2 regret < LinUCB | **FAIL** | 423,892 vs 316,138 |
| S2 | NeuralBandit2 lowest regret | **FAIL** | lowest = LinUCB |
| S3 | Banditron highest regret | **FAIL** | highest = NeuralBandit3 |
| S4 | LinUCB ≈ CTS (±2 pts) | **PASS** | 72.0% vs 71.9% |
| S5 | Banditron accuracy ≈ paper 57% | **PASS** | ours 57.6% |
| S5 | LinUCB accuracy ≈ paper 72% | **PASS** | ours 72.0% |
| S5 | CTS accuracy ≈ paper 73% | **PASS** | ours 71.9% |
| S5 | NeuralBandit3 accuracy ≈ paper 73% | **FAIL** | ours 38.5% |
| S5 | NeuralBandit2 accuracy ≈ paper 76% | **FAIL** | ours 67.1% |
| S6 | Banditron regret ≈ Figure 1 | **SKIP** | needs 2,500,000-round runs |
| S6 | LinUCB regret ≈ Figure 1 | **SKIP** | needs 2,500,000-round runs |
| S6 | CTS regret ≈ Figure 1 | **SKIP** | needs 2,500,000-round runs |
| S6 | NeuralBandit2 regret ≈ Figure 1 | **SKIP** | needs 2,500,000-round runs |
| S6 | NeuralBandit3 regret ≈ Figure 1 | **SKIP** | needs 2,500,000-round runs |
| N1 | Banditron < LinUCB, CTS after drift 1 | **PASS** | Banditron 467,464, LinUCB 643,609, CTS 662,048 |
| N2 | NeuralBandit2 and NeuralBandit3 < Banditron | **FAIL** | NeuralBandit2 503,375, NeuralBandit3 1,102,585, Banditron 599,620 |
| N3 | NeuralBandit3 < NeuralBandit2 | **FAIL** | 1,102,585 vs 503,375 |
| N4 | Banditron regret ≈ Figure 1 | **SKIP** | needs 2,500,000-round runs |
| N4 | LinUCB regret ≈ Figure 1 | **SKIP** | needs 2,500,000-round runs |
| N4 | CTS regret ≈ Figure 1 | **SKIP** | needs 2,500,000-round runs |
| N4 | NeuralBandit2 regret ≈ Figure 1 | **SKIP** | needs 2,500,000-round runs |
| N4 | NeuralBandit3 regret ≈ Figure 1 | **SKIP** | needs 2,500,000-round runs |

### Same checks with the `+clip10` variant standing in for NeuralBandit2/3

| ID | Claim | Result | Detail |
|---|---|---|---|
| S1 | NeuralBandit2+clip10 regret < LinUCB | **PASS** | 286,400 vs 316,138 |
| S2 | NeuralBandit2+clip10 lowest regret | **PASS** | lowest = NeuralBandit2+clip10 |
| S3 | Banditron highest regret | **PASS** | highest = Banditron |
| S4 | LinUCB ≈ CTS (±2 pts) | **PASS** | 72.0% vs 71.9% |
| S5 | Banditron accuracy ≈ paper 57% | **PASS** | ours 57.6% |
| S5 | LinUCB accuracy ≈ paper 72% | **PASS** | ours 72.0% |
| S5 | CTS accuracy ≈ paper 73% | **PASS** | ours 71.9% |
| S5 | NeuralBandit3+clip10 accuracy ≈ paper 73% | **PASS** | ours 73.9% |
| S5 | NeuralBandit2+clip10 accuracy ≈ paper 76% | **PASS** | ours 76.7% |
| S6 | Banditron regret ≈ Figure 1 | **SKIP** | needs 2,500,000-round runs |
| S6 | LinUCB regret ≈ Figure 1 | **SKIP** | needs 2,500,000-round runs |
| S6 | CTS regret ≈ Figure 1 | **SKIP** | needs 2,500,000-round runs |
| S6 | NeuralBandit2+clip10 regret ≈ Figure 1 | **SKIP** | needs 2,500,000-round runs |
| S6 | NeuralBandit3+clip10 regret ≈ Figure 1 | **SKIP** | needs 2,500,000-round runs |
| N1 | Banditron < LinUCB, CTS after drift 1 | **PASS** | Banditron 467,464, LinUCB 643,609, CTS 662,048 |
| N2 | NeuralBandit2+clip10 and NeuralBandit3+clip10 < Banditron | **PASS** | NeuralBandit2+clip10 356,133, NeuralBandit3+clip10 495,256, Banditron 599,620 |
| N3 | NeuralBandit3+clip10 < NeuralBandit2+clip10 | **FAIL** | 495,256 vs 356,133 |
| N4 | Banditron regret ≈ Figure 1 | **SKIP** | needs 2,500,000-round runs |
| N4 | LinUCB regret ≈ Figure 1 | **SKIP** | needs 2,500,000-round runs |
| N4 | CTS regret ≈ Figure 1 | **SKIP** | needs 2,500,000-round runs |
| N4 | NeuralBandit2+clip10 regret ≈ Figure 1 | **SKIP** | needs 2,500,000-round runs |
| N4 | NeuralBandit3+clip10 regret ≈ Figure 1 | **SKIP** | needs 2,500,000-round runs |

### Same checks with the `+clip5` variant standing in for NeuralBandit2/3

| ID | Claim | Result | Detail |
|---|---|---|---|
| S1 | NeuralBandit2+clip5 regret < LinUCB | **PASS** | 262,228 vs 316,138 |
| S2 | NeuralBandit2+clip5 lowest regret | **PASS** | lowest = NeuralBandit2+clip5 |
| S3 | Banditron highest regret | **PASS** | highest = Banditron |
| S4 | LinUCB ≈ CTS (±2 pts) | **PASS** | 72.0% vs 71.9% |
| S5 | Banditron accuracy ≈ paper 57% | **PASS** | ours 57.6% |
| S5 | LinUCB accuracy ≈ paper 72% | **PASS** | ours 72.0% |
| S5 | CTS accuracy ≈ paper 73% | **PASS** | ours 71.9% |
| S5 | NeuralBandit2+clip5 accuracy ≈ paper 76% | **PASS** | ours 78.3% |
| S6 | Banditron regret ≈ Figure 1 | **SKIP** | needs 2,500,000-round runs |
| S6 | LinUCB regret ≈ Figure 1 | **SKIP** | needs 2,500,000-round runs |
| S6 | CTS regret ≈ Figure 1 | **SKIP** | needs 2,500,000-round runs |
| S6 | NeuralBandit2+clip5 regret ≈ Figure 1 | **SKIP** | needs 2,500,000-round runs |
| N1 | Banditron < LinUCB, CTS after drift 1 | **PASS** | Banditron 467,464, LinUCB 643,609, CTS 662,048 |
| N4 | Banditron regret ≈ Figure 1 | **SKIP** | needs 2,500,000-round runs |
| N4 | LinUCB regret ≈ Figure 1 | **SKIP** | needs 2,500,000-round runs |
| N4 | CTS regret ≈ Figure 1 | **SKIP** | needs 2,500,000-round runs |

### Same checks with the `+clip50` variant standing in for NeuralBandit2/3

| ID | Claim | Result | Detail |
|---|---|---|---|
| S1 | NeuralBandit2+clip50 regret < LinUCB | **FAIL** | 326,288 vs 316,138 |
| S2 | NeuralBandit2+clip50 lowest regret | **FAIL** | lowest = LinUCB |
| S3 | Banditron highest regret | **PASS** | highest = Banditron |
| S4 | LinUCB ≈ CTS (±2 pts) | **PASS** | 72.0% vs 71.9% |
| S5 | Banditron accuracy ≈ paper 57% | **PASS** | ours 57.6% |
| S5 | LinUCB accuracy ≈ paper 72% | **PASS** | ours 72.0% |
| S5 | CTS accuracy ≈ paper 73% | **PASS** | ours 71.9% |
| S5 | NeuralBandit2+clip50 accuracy ≈ paper 76% | **PASS** | ours 73.8% |
| S6 | Banditron regret ≈ Figure 1 | **SKIP** | needs 2,500,000-round runs |
| S6 | LinUCB regret ≈ Figure 1 | **SKIP** | needs 2,500,000-round runs |
| S6 | CTS regret ≈ Figure 1 | **SKIP** | needs 2,500,000-round runs |
| S6 | NeuralBandit2+clip50 regret ≈ Figure 1 | **SKIP** | needs 2,500,000-round runs |
| N1 | Banditron < LinUCB, CTS after drift 1 | **PASS** | Banditron 467,464, LinUCB 643,609, CTS 662,048 |
| N4 | Banditron regret ≈ Figure 1 | **SKIP** | needs 2,500,000-round runs |
| N4 | LinUCB regret ≈ Figure 1 | **SKIP** | needs 2,500,000-round runs |
| N4 | CTS regret ≈ Figure 1 | **SKIP** | needs 2,500,000-round runs |

### Same checks with the `+eq1` variant standing in for NeuralBandit2/3

| ID | Claim | Result | Detail |
|---|---|---|---|
| S1 | NeuralBandit2+eq1 regret < LinUCB | **FAIL** | 320,375 vs 316,138 |
| S2 | NeuralBandit2+eq1 lowest regret | **FAIL** | lowest = LinUCB |
| S3 | Banditron highest regret | **PASS** | highest = Banditron |
| S4 | LinUCB ≈ CTS (±2 pts) | **PASS** | 72.0% vs 71.9% |
| S5 | Banditron accuracy ≈ paper 57% | **PASS** | ours 57.6% |
| S5 | LinUCB accuracy ≈ paper 72% | **PASS** | ours 72.0% |
| S5 | CTS accuracy ≈ paper 73% | **PASS** | ours 71.9% |
| S5 | NeuralBandit2+eq1 accuracy ≈ paper 76% | **PASS** | ours 73.7% |
| S6 | Banditron regret ≈ Figure 1 | **SKIP** | needs 2,500,000-round runs |
| S6 | LinUCB regret ≈ Figure 1 | **SKIP** | needs 2,500,000-round runs |
| S6 | CTS regret ≈ Figure 1 | **SKIP** | needs 2,500,000-round runs |
| S6 | NeuralBandit2+eq1 regret ≈ Figure 1 | **SKIP** | needs 2,500,000-round runs |
| N1 | Banditron < LinUCB, CTS after drift 1 | **PASS** | Banditron 467,464, LinUCB 643,609, CTS 662,048 |
| N4 | Banditron regret ≈ Figure 1 | **SKIP** | needs 2,500,000-round runs |
| N4 | LinUCB regret ≈ Figure 1 | **SKIP** | needs 2,500,000-round runs |
| N4 | CTS regret ≈ Figure 1 | **SKIP** | needs 2,500,000-round runs |

## Cost: inference, training, latency, memory

| Method | Inference µs/round | Training µs/round | Latency p50 µs | Latency p95 µs | Rounds/s | Parameters | Model memory KB | Peak alloc. KB |
|---|---|---|---|---|---|---|---|---|
| Banditron | 31 | 6 | 33 | 58 | 23,516 | 658 | 5 | 2 |
| LinUCB | 32 | 49 | 74 | 111 | 11,621 | 63,168 | 494 | 199 |
| CTS | 39 | 52 | 80 | 129 | 10,421 | 63,168 | 494 | 199 |
| NeuralBandit1 | 70 | 81 | 142 | 190 | 6,394 | 16,807 | 132 | 22 |
| NeuralBandit2 | 401 | 167 | 548 | 799 | 1,735 | 365,001 | 7,888 | 1,152 |
| NeuralBandit3 | 606 | 159 | 751 | 1,072 | 1,292 | 365,001 | 7,889 | 1,153 |
| NeuralBandit1+clip10 | 62 | 71 | 119 | 193 | 7,226 | 16,807 | 132 | 22 |
| NeuralBandit2+clip10 | 367 | 151 | 506 | 658 | 1,904 | 365,001 | 7,888 | 1,152 |
| NeuralBandit3+clip10 | 596 | 159 | 735 | 1,020 | 1,310 | 365,001 | 7,889 | 1,153 |
