WROTE results/summary_h6s.json

| condition | H6 Q6-subcube (pos) (1s) | H6 snake33 (pos) (1s) | H6 snake33 (uniform) (3s) | H6 random 7-reg (3s) | H5-S ring (saved, 3s) |
|---|---|---|---|---|---|
| count_char in-dist len 4-20 | 100.00 | 100.00 | 100.00 ± 0.00 | 76.58 ± 0.60 | 100.00 ± 0.00 |
| count_char len 21-32 | 76.71 | 86.57 | 99.97 ± 0.03 | 60.95 ± 0.87 | 99.90 ± 0.17 |
| register K=4 exact all-8 | 100.00 | 100.00 | 100.00 ± 0.00 | 100.00 ± 0.00 | 100.00 ± 0.00 |
| register K=8 exact all-8 | 100.00 | 99.90 | 99.97 ± 0.06 | 99.87 ± 0.06 | 99.90 ± 0.10 |
| register K=16 exact all-8 | 100.00 | 99.80 | 99.90 ± 0.10 | 99.97 ± 0.06 | 99.77 ± 0.15 |
| IR K=8 top-of-stack | 92.19 | 93.95 | 91.96 ± 2.61 | 88.12 ± 0.89 | 91.37 ± 2.23 |
| IR K=8 all-4 stack | 56.64 | 59.96 | 60.03 ± 4.32 | 50.00 ± 2.04 | 62.34 ± 1.18 |
| IR K=16 top-of-stack | 80.47 | 82.91 | 81.80 ± 2.78 | 77.73 ± 0.83 | 82.23 ± 3.56 |
| IR K=16 all-4 stack | 43.65 | 46.29 | 46.94 ± 3.32 | 39.45 ± 1.31 | 48.54 ± 0.96 |

Per-length count_char (held-out lengths 21-32, never trained):
| group | 21 | 22 | 23 | 24 | 25 | 26 | 27 | 28 | 29 | 30 | 31 | 32 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| H6 Q6-subcube (pos) | 91.2 | 87.9 | 84.2 | 77.1 | 76.0 | 79.5 | 75.0 | 74.8 | 72.1 | 70.3 | 72.9 | 68.6 |
| H6 snake33 (pos) | 99.8 | 100.0 | 99.8 | 99.0 | 92.6 | 91.4 | 85.0 | 82.0 | 78.1 | 73.4 | 76.2 | 70.1 |
| H6 snake33 (uniform) | 99.9 | 100.0 | 100.0 | 100.0 | 99.9 | 100.0 | 100.0 | 100.0 | 100.0 | 99.9 | 100.0 | 100.0 |
| H6 random 7-reg | 71.8 | 69.3 | 67.8 | 60.5 | 58.9 | 61.1 | 58.5 | 60.0 | 58.7 | 57.9 | 57.4 | 52.9 |
| H5-S ring | 100.0 | 100.0 | 100.0 | 99.9 | 100.0 | 100.0 | 100.0 | 99.9 | 99.8 | 99.8 | 99.7 | 99.6 |

Primary (snake33, uniform cells) count_char ablations (%): {'full': 100.0, 'state_zero': 17.38, 'init_zero': 8.9, 'answer_zero': 17.38, 'input_zero': 17.38, 'no_neighbor': 17.85, 'tape_zero': 100.0}
Primary register ablations exact_all8 (%): {'K4': {'full': 100.0, 'state_zero': 0.0, 'init_zero': 0.0, 'answer_zero': 0.0, 'input_zero': 0.08, 'no_neighbor': 99.98, 'mask_off_route': 0.1, 'route_noise': 82.93}, 'K8': {'full': 99.97, 'state_zero': 0.0, 'init_zero': 0.0, 'answer_zero': 0.0, 'input_zero': 0.0, 'no_neighbor': 99.89, 'mask_off_route': 0.0, 'route_noise': 70.77}, 'K16': {'full': 99.85, 'state_zero': 0.0, 'init_zero': 0.02, 'answer_zero': 0.0, 'input_zero': 0.0, 'no_neighbor': 99.64, 'mask_off_route': 0.0, 'route_noise': 54.79}}
Primary IR ablations top (%): {'K8': {'full': 91.85, 'state_zero': 13.33, 'init_zero': 91.85, 'answer_zero': 13.33, 'input_zero': 5.96, 'no_neighbor': 82.68, 'route_noise': 91.68}, 'K16': {'full': 82.24, 'state_zero': 13.82, 'init_zero': 82.24, 'answer_zero': 13.82, 'input_zero': 6.22, 'no_neighbor': 72.43, 'route_noise': 82.03}}
Primary curated strawberry/r (per seed): [{'answer': 3, 'verified': True}, {'answer': 3, 'verified': True}, {'answer': 3, 'verified': True}]

H5-S ring saved ablations for reference:
  count_char: {'full': 100.0, 'state_zero': 17.38, 'init_zero': 9.49, 'answer_zero': 17.38, 'input_zero': 15.32, 'no_neighbor': 17.89, 'tape_zero': 100.0}
  register K8 exact_all8: {'full': 100.0, 'state_zero': 0.0, 'init_zero': 0.0, 'answer_zero': 0.0, 'input_zero': 0.0, 'no_neighbor': 99.98, 'mask_off_route': 0.0, 'route_noise': 72.4}
  IR K8 top: {'full': 91.37, 'state_zero': 17.24, 'init_zero': 91.37, 'answer_zero': 17.24, 'input_zero': 5.42, 'no_neighbor': 78.19, 'route_noise': 91.26}
