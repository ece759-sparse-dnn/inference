
## Speedup from each optimization, kernel time

| | X | 1024x120 | 1024x480 | 1024x1920 | 4096x120 | 4096x480 | 4096x1920 |
|---|---|---:|---:|---:|---:|---:|---:|
| baseline + X | A1 coarsening | 2.65x | 2.56x | 2.59x | 1.66x | 1.64x | 1.62x |
| baseline + X | A2 tiled kernel | 3.00x | 2.94x | 2.93x | 3.55x | 3.51x | 3.50x |
| baseline + X | B1 GPU setup | 0.99x | 0.99x | 0.98x | 1.00x | 1.00x | 1.00x |
| baseline + X | C1 repeated compaction | 1.05x | 1.09x | 1.13x | 1.18x | 1.42x | 1.57x |
| baseline + X | C2 GPU compaction | 1.02x | 1.00x | 0.99x | 1.01x | 1.00x | 1.00x |
| baseline + X | dedup | 26.83x | 103.31x | 363.10x | 31.25x | 124.67x | 482.74x |
| baseline + X | few-row kernel | 1.00x | 1.01x | 1.02x | 1.01x | 1.00x | 0.99x |
| best - X | A1 coarsening | 2.37x | 2.23x | 1.95x | 2.41x | 2.36x | 2.24x |
| best - X | B1 GPU setup | 1.00x | 1.00x | 1.01x | 0.99x | 1.00x | 0.99x |
| best - X | C2 GPU compaction | 1.67x | 1.61x | 1.47x | 1.10x | 1.10x | 1.09x |
| best - X | dedup | 30.21x | 114.11x | 347.46x | 47.60x | 188.35x | 682.45x |
| best - X | few-row kernel | 1.04x | 1.16x | 1.50x | 1.01x | 1.04x | 1.12x |
| best + X | A2 tiled kernel | 1.00x | 0.99x | 1.00x | 1.41x | 1.39x | 1.33x |

## Speedup from each optimization, end-to-end time

| | X | 1024x120 | 1024x480 | 1024x1920 | 4096x120 | 4096x480 | 4096x1920 |
|---|---|---:|---:|---:|---:|---:|---:|
| baseline + X | A1 coarsening | 2.41x | 2.47x | 2.53x | 1.62x | 1.62x | 1.61x |
| baseline + X | A2 tiled kernel | 2.66x | 2.80x | 2.85x | 3.21x | 3.36x | 3.37x |
| baseline + X | B1 GPU setup | 1.03x | 1.01x | 0.99x | 1.03x | 1.01x | 1.01x |
| baseline + X | C1 repeated compaction | 1.04x | 1.05x | 1.08x | 1.12x | 1.30x | 1.39x |
| baseline + X | C2 GPU compaction | 1.01x | 0.99x | 0.99x | 1.00x | 1.00x | 1.00x |
| baseline + X | dedup | 10.34x | 29.16x | 56.04x | 14.10x | 39.05x | 56.56x |
| baseline + X | few-row kernel | 1.00x | 1.01x | 1.00x | 1.01x | 1.00x | 1.01x |
| best - X | A1 coarsening | 1.49x | 1.31x | 1.17x | 1.65x | 1.49x | 1.27x |
| best - X | B1 GPU setup | 2.19x | 2.07x | 2.50x | 2.03x | 2.45x | 4.07x |
| best - X | C2 GPU compaction | 1.22x | 1.14x | 1.07x | 1.04x | 1.03x | 1.02x |
| best - X | dedup | 11.15x | 28.77x | 60.73x | 22.99x | 70.77x | 149.95x |
| best - X | few-row kernel | 1.01x | 1.04x | 1.09x | 1.00x | 1.01x | 1.02x |
| best + X | A2 tiled kernel | 1.00x | 0.99x | 1.00x | 1.17x | 1.13x | 1.05x |

## Every configuration, kernel / end-to-end ms

| configuration | 1024x120 | 1024x480 | 1024x1920 | 4096x120 | 4096x480 | 4096x1920 |
|---|---:|---:|---:|---:|---:|---:|
| `cuda` | 952.4 / 1,017.5 | 3,827.5 / 3,926.6 | 15,282.9 / 15,519.7 | 5,691.1 / 5,929.3 | 22,904.3 / 23,318.1 | 91,594.4 / 93,037.9 |
| `cuda+cuda.images_per_thread=8` | 359.5 / 422.5 | 1,492.3 / 1,590.1 | 5,910.3 / 6,145.9 | 3,418.4 / 3,656.5 | 13,947.2 / 14,362.5 | 56,372.6 / 57,858.8 |
| `cuda+cuda.kernel=tiled+cuda.images_per_thread=4` | 317.6 / 382.4 | 1,301.7 / 1,404.4 | 5,209.3 / 5,454.3 | 1,602.5 / 1,848.3 | 6,520.8 / 6,948.8 | 26,133.8 / 27,600.1 |
| `cuda+cuda.setup=gpu` | 964.5 / 989.1 | 3,860.0 / 3,902.7 | 15,545.2 / 15,632.5 | 5,670.6 / 5,750.6 | 22,859.5 / 22,983.4 | 91,765.7 / 92,063.5 |
| `cuda_best` | 11.8 / 34.3 | 13.0 / 53.1 | 17.3 / 100.7 | 71.8 / 152.2 | 74.1 / 199.0 | 82.4 / 377.0 |
| `cuda_best+cuda.compact_on=host` | 19.8 / 41.7 | 20.9 / 60.7 | 25.4 / 108.2 | 78.8 / 157.7 | 81.2 / 204.6 | 89.6 / 383.2 |
| `cuda_best+cuda.dedup_every=0` | 357.9 / 382.1 | 1,484.5 / 1,527.0 | 6,027.4 / 6,112.8 | 3,418.8 / 3,497.3 | 13,959.2 / 14,082.6 | 56,231.3 / 56,527.1 |
| `cuda_best+cuda.images_per_thread=1` | 28.0 / 51.0 | 28.9 / 69.5 | 33.8 / 117.8 | 172.9 / 251.5 | 175.0 / 297.2 | 184.3 / 477.8 |
| `cuda_best+cuda.kernel=tiled` | 10.4 / 32.8 | 11.5 / 51.8 | 16.0 / 100.1 | - | - | - |
| `cuda_best+cuda.kernel=tiled+cuda.images_per_thread=2` | 14.7 / 37.2 | 15.9 / 56.3 | 20.3 / 104.3 | 68.7 / 147.6 | 69.1 / 191.3 | 79.7 / 375.3 |
| `cuda_best+cuda.kernel=tiled+cuda.images_per_thread=4` | 11.8 / 34.2 | 13.1 / 53.5 | 17.4 / 100.8 | 51.0 / 130.4 | 53.2 / 175.9 | 61.8 / 357.9 |
| `cuda_best+cuda.setup=host` | 11.8 / 75.2 | 13.0 / 109.8 | 17.4 / 251.8 | 71.3 / 309.1 | 73.9 / 488.0 | 81.5 / 1,533.4 |
| `cuda_best+cuda.warp_rows=0` | 12.3 / 34.7 | 15.1 / 55.0 | 26.0 / 109.6 | 72.4 / 152.2 | 76.8 / 201.4 | 92.2 / 385.8 |
| `cuda_compact8` | 91.7 / 155.7 | 185.6 / 282.3 | 566.7 / 802.2 | 623.6 / 861.2 | 1,481.9 / 1,893.9 | 4,859.0 / 6,315.6 |
| `cuda_compact8+cuda.compact_every=8` | 87.4 / 150.4 | 170.9 / 267.7 | 502.7 / 739.7 | 527.2 / 765.6 | 1,045.9 / 1,460.6 | 3,097.4 / 4,539.0 |
| `cuda_compact8+cuda.compact_on=gpu` | 90.3 / 154.5 | 186.5 / 283.9 | 575.2 / 811.7 | 620.2 / 858.6 | 1,485.0 / 1,899.7 | 4,839.4 / 6,294.0 |
| `cuda_dedup_auto` | 35.5 / 98.4 | 37.0 / 134.7 | 42.1 / 276.9 | 182.1 / 420.4 | 183.7 / 597.2 | 189.7 / 1,645.0 |
| `cuda_dedup_auto+cuda.warp_rows=8` | 35.6 / 98.4 | 36.7 / 133.3 | 41.5 / 275.6 | 180.4 / 416.3 | 183.1 / 596.6 | 191.8 / 1,634.3 |
