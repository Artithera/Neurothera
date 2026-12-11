# Initial Windows Qwen3.5 9B IQ4_XS experiment

Operator supplied results from Neurothera 0.1, layer 0, synthetic seed 42, group 256, 48 groups. Encoded tensor payload 5.947 GiB; dense FFN payload 2.391 GiB. These are not RAM measurements.

| Requested retention | Groups | Logical reads saved | Relative L2 | Dense/sparse time |
|---|---:|---:|---:|---:|
| 1.00 | 48 | 0.00% | 0.000000 | 0.958 |
| 0.95 | 46 | 2.78% | 0.156185 | 0.955 |
| 0.90 | 44 | 5.56% | 0.220765 | 0.875 |
| 0.80 | 39 | 12.50% | 0.346725 | 0.807 |
| 0.70 | 34 | 19.44% | 0.456825 | 0.761 |
| 0.60 | 29 | 26.39% | 0.549643 | 0.763 |
| 0.50 | 24 | 33.33% | 0.639016 | 0.770 |
| 0.25 | 12 | 50.00% | 0.813647 | 1.025 |

Full retention matches the implementation's own reference, not independently validated GGML. Gate magnitude was inadequate for this synthetic input. No language quality conclusions can be drawn. The modest timing improvement at 25% is not robust without repeats.
