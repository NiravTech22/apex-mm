# Holdout results

All entries use independent sessions within each scenario. Amounts are ticks times units. Drawdown and peak inventory are session maxima averaged across seeds. Rejections include post-only and risk decisions.

## concentration

| Strategy | Mean net | SD | Max drawdown | Mean absolute inventory | Peak inventory | Breaker % | Rejections |
|---|---:|---:|---:|---:|---:|---:|---:|
| as | 21.04 | 31.78 | 44.77 | 2.23 | 6.75 | 68.8 | 2.06 |
| fixed | 14.06 | 32.25 | 50.89 | 2.43 | 7.56 | 75.0 | 3.88 |
| ppo | 30.74 | 39.53 | 53.85 | 2.39 | 7.56 | 93.8 | 8.31 |
| skew | 23.81 | 33.24 | 38.37 | 2.22 | 5.81 | 50.0 | 0.31 |

## crisis

| Strategy | Mean net | SD | Max drawdown | Mean absolute inventory | Peak inventory | Breaker % | Rejections |
|---|---:|---:|---:|---:|---:|---:|---:|
| as | 10.75 | 38.13 | 55.72 | 0.44 | 4.31 | 100.0 | 0.00 |
| fixed | -17.73 | 30.31 | 57.63 | 0.38 | 4.19 | 100.0 | 0.00 |
| ppo | -17.84 | 39.85 | 74.17 | 0.39 | 5.88 | 100.0 | 0.00 |
| skew | -13.74 | 30.83 | 59.25 | 0.39 | 4.19 | 100.0 | 0.00 |

## delay

| Strategy | Mean net | SD | Max drawdown | Mean absolute inventory | Peak inventory | Breaker % | Rejections |
|---|---:|---:|---:|---:|---:|---:|---:|
| as | 9.74 | 22.64 | 41.47 | 2.42 | 6.81 | 50.0 | 1.94 |
| fixed | 7.39 | 25.98 | 46.05 | 2.09 | 7.19 | 62.5 | 2.81 |
| ppo | 24.67 | 31.47 | 48.81 | 2.48 | 7.69 | 75.0 | 6.75 |
| skew | 16.77 | 16.59 | 33.65 | 2.08 | 5.25 | 25.0 | 1.44 |

## disappear

| Strategy | Mean net | SD | Max drawdown | Mean absolute inventory | Peak inventory | Breaker % | Rejections |
|---|---:|---:|---:|---:|---:|---:|---:|
| as | 5.53 | 36.68 | 60.20 | 1.21 | 5.56 | 93.8 | 0.25 |
| fixed | -16.69 | 37.44 | 74.11 | 1.20 | 5.75 | 93.8 | 0.31 |
| ppo | 1.71 | 41.02 | 79.86 | 1.38 | 7.06 | 100.0 | 2.31 |
| skew | -8.39 | 32.57 | 66.89 | 1.09 | 4.69 | 93.8 | 0.00 |

## fees_x2

| Strategy | Mean net | SD | Max drawdown | Mean absolute inventory | Peak inventory | Breaker % | Rejections |
|---|---:|---:|---:|---:|---:|---:|---:|
| as | 21.39 | 30.49 | 40.22 | 2.57 | 6.88 | 31.2 | 1.25 |
| fixed | 10.96 | 31.17 | 44.38 | 2.24 | 7.25 | 62.5 | 1.44 |
| ppo | 32.01 | 36.21 | 45.32 | 2.50 | 7.62 | 68.8 | 6.75 |
| skew | 31.52 | 19.90 | 27.04 | 2.12 | 5.00 | 12.5 | 0.00 |

## flash

| Strategy | Mean net | SD | Max drawdown | Mean absolute inventory | Peak inventory | Breaker % | Rejections |
|---|---:|---:|---:|---:|---:|---:|---:|
| as | -14.13 | 88.60 | 77.78 | 1.21 | 5.56 | 81.2 | 7.38 |
| fixed | -24.30 | 84.60 | 83.76 | 1.13 | 5.62 | 87.5 | 6.44 |
| ppo | -38.70 | 72.55 | 92.47 | 1.27 | 7.00 | 100.0 | 6.81 |
| skew | -18.67 | 76.22 | 73.83 | 1.08 | 4.44 | 75.0 | 8.12 |

## lag_0

| Strategy | Mean net | SD | Max drawdown | Mean absolute inventory | Peak inventory | Breaker % | Rejections |
|---|---:|---:|---:|---:|---:|---:|---:|
| as | 8.31 | 18.39 | 41.20 | 2.10 | 6.62 | 50.0 | 1.25 |
| fixed | 2.67 | 21.34 | 46.58 | 2.10 | 7.00 | 68.8 | 2.00 |
| ppo | 36.68 | 39.93 | 46.75 | 2.28 | 7.50 | 75.0 | 5.38 |
| skew | 26.17 | 17.91 | 29.87 | 2.08 | 4.75 | 12.5 | 0.00 |

## lag_1200

| Strategy | Mean net | SD | Max drawdown | Mean absolute inventory | Peak inventory | Breaker % | Rejections |
|---|---:|---:|---:|---:|---:|---:|---:|
| as | 6.28 | 31.17 | 40.75 | 2.18 | 6.62 | 56.2 | 1.00 |
| fixed | 3.69 | 28.81 | 44.21 | 2.38 | 7.25 | 56.2 | 3.62 |
| ppo | 14.14 | 41.26 | 47.45 | 2.45 | 7.25 | 81.2 | 7.31 |
| skew | 12.91 | 28.11 | 34.08 | 2.11 | 5.81 | 37.5 | 0.44 |

## spike

| Strategy | Mean net | SD | Max drawdown | Mean absolute inventory | Peak inventory | Breaker % | Rejections |
|---|---:|---:|---:|---:|---:|---:|---:|
| as | 42.74 | 47.36 | 39.92 | 1.56 | 5.94 | 50.0 | 0.25 |
| fixed | 14.12 | 41.53 | 49.22 | 1.55 | 6.19 | 68.8 | 0.44 |
| ppo | 66.66 | 75.10 | 50.56 | 2.00 | 7.31 | 81.2 | 3.50 |
| skew | 33.03 | 31.95 | 38.73 | 1.47 | 5.12 | 56.2 | 0.00 |

## stable

| Strategy | Mean net | SD | Max drawdown | Mean absolute inventory | Peak inventory | Breaker % | Rejections |
|---|---:|---:|---:|---:|---:|---:|---:|
| as | 23.48 | 30.50 | 39.92 | 2.57 | 6.88 | 31.2 | 1.25 |
| fixed | 12.95 | 31.19 | 44.00 | 2.24 | 7.25 | 62.5 | 1.44 |
| high_penalty | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.0 | 0.00 |
| masked | 41.42 | 49.08 | 44.92 | 2.46 | 7.56 | 56.2 | 6.50 |
| ppo | 34.38 | 36.75 | 45.19 | 2.50 | 7.62 | 68.8 | 6.75 |
| scaled | 34.68 | 41.21 | 49.54 | 2.33 | 7.69 | 81.2 | 6.06 |
| seed23 | 34.68 | 41.21 | 49.54 | 2.33 | 7.69 | 81.2 | 6.06 |
| seed31 | 0.34 | 31.44 | 56.83 | 2.32 | 7.50 | 93.8 | 12.00 |
| skew | 33.35 | 19.87 | 26.83 | 2.12 | 5.00 | 12.5 | 0.00 |
| zero_penalty | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.0 | 0.00 |

## switching

| Strategy | Mean net | SD | Max drawdown | Mean absolute inventory | Peak inventory | Breaker % | Rejections |
|---|---:|---:|---:|---:|---:|---:|---:|
| as | 11.07 | 48.16 | 55.33 | 1.23 | 5.06 | 75.0 | 0.00 |
| fixed | -7.52 | 45.20 | 59.33 | 1.13 | 5.56 | 87.5 | 0.00 |
| high_penalty | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.0 | 0.00 |
| masked | -1.01 | 39.93 | 68.92 | 1.17 | 6.94 | 93.8 | 1.88 |
| ppo | 24.48 | 63.65 | 63.79 | 1.21 | 6.94 | 93.8 | 1.31 |
| scaled | 30.54 | 59.43 | 65.91 | 1.21 | 7.00 | 93.8 | 1.50 |
| seed23 | 30.54 | 59.43 | 65.91 | 1.21 | 7.00 | 93.8 | 1.50 |
| seed31 | 20.84 | 83.88 | 61.84 | 1.39 | 7.25 | 93.8 | 4.06 |
| skew | -4.06 | 41.79 | 57.74 | 1.15 | 4.88 | 81.2 | 0.00 |
| zero_penalty | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.0 | 0.00 |

## toxic

| Strategy | Mean net | SD | Max drawdown | Mean absolute inventory | Peak inventory | Breaker % | Rejections |
|---|---:|---:|---:|---:|---:|---:|---:|
| as | -30.28 | 17.19 | 54.44 | 1.24 | 6.19 | 100.0 | 0.25 |
| fixed | -30.50 | 19.10 | 60.29 | 1.24 | 6.69 | 100.0 | 0.50 |
| ppo | -15.07 | 18.89 | 63.31 | 1.55 | 7.69 | 100.0 | 3.38 |
| skew | -32.27 | 12.46 | 53.75 | 1.09 | 5.25 | 100.0 | 0.00 |

## transition

| Strategy | Mean net | SD | Max drawdown | Mean absolute inventory | Peak inventory | Breaker % | Rejections |
|---|---:|---:|---:|---:|---:|---:|---:|
| as | 10.45 | 41.59 | 48.79 | 1.66 | 6.38 | 75.0 | 0.56 |
| fixed | -18.73 | 17.22 | 57.95 | 1.41 | 6.69 | 100.0 | 0.94 |
| ppo | 28.27 | 53.53 | 55.73 | 1.89 | 7.44 | 100.0 | 4.50 |
| skew | 25.51 | 46.71 | 44.66 | 1.67 | 5.56 | 62.5 | 0.00 |

## trend

| Strategy | Mean net | SD | Max drawdown | Mean absolute inventory | Peak inventory | Breaker % | Rejections |
|---|---:|---:|---:|---:|---:|---:|---:|
| as | -24.58 | 18.19 | 56.70 | 1.38 | 6.94 | 100.0 | 0.44 |
| fixed | -35.37 | 18.09 | 61.91 | 1.24 | 7.12 | 100.0 | 1.38 |
| ppo | -12.88 | 50.94 | 59.49 | 1.21 | 7.38 | 93.8 | 3.38 |
| skew | -19.44 | 22.10 | 53.38 | 1.33 | 6.50 | 93.8 | 0.12 |

## vol_x1.7

| Strategy | Mean net | SD | Max drawdown | Mean absolute inventory | Peak inventory | Breaker % | Rejections |
|---|---:|---:|---:|---:|---:|---:|---:|
| as | 119.94 | 59.02 | 32.15 | 0.95 | 3.94 | 31.2 | 2.50 |
| fixed | 36.67 | 53.83 | 54.83 | 0.87 | 3.88 | 68.8 | 3.62 |
| high_penalty | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.0 | 0.00 |
| masked | 53.95 | 65.52 | 67.35 | 0.96 | 6.19 | 100.0 | 0.56 |
| ppo | 120.42 | 88.80 | 66.21 | 1.23 | 6.25 | 93.8 | 2.81 |
| scaled | 145.87 | 114.15 | 68.28 | 1.17 | 6.81 | 93.8 | 1.06 |
| seed23 | 145.87 | 114.15 | 68.28 | 1.17 | 6.81 | 93.8 | 1.06 |
| seed31 | 25.45 | 73.54 | 65.77 | 0.71 | 6.19 | 100.0 | 0.69 |
| skew | 55.37 | 61.08 | 44.47 | 0.90 | 3.94 | 62.5 | 3.75 |
| zero_penalty | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.0 | 0.00 |

## volatile

| Strategy | Mean net | SD | Max drawdown | Mean absolute inventory | Peak inventory | Breaker % | Rejections |
|---|---:|---:|---:|---:|---:|---:|---:|
| as | 136.43 | 40.27 | 30.32 | 1.09 | 3.94 | 12.5 | 0.00 |
| fixed | 73.30 | 50.22 | 42.50 | 1.20 | 4.38 | 56.2 | 0.00 |
| ppo | 173.98 | 98.50 | 50.40 | 1.48 | 6.56 | 81.2 | 0.50 |
| skew | 89.99 | 54.21 | 35.11 | 1.23 | 4.31 | 37.5 | 0.00 |
