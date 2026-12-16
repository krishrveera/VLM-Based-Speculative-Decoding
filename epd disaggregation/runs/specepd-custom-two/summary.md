# Custom C/D run `specepd-custom-two`

C always drafts. D takes an ordinary target step at two or more outstanding images, counting queued and encoding images. Each request has its own draft KV and catch-up history.

| Cell | OK / failed | Output tokens | Seconds | Tokens/s | TTFT ms | TPOT ms | E2E ms | Draft / skip | Resumes | Accepted |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| C-burst | 16 / 0 | 2043 | 25.411 | 80.40 | 253.94 | 179.08 | 22863.85 | 1257 / 0 | 0 | 777 |
| D-burst | 16 / 0 | 2037 | 25.824 | 78.88 | 462.33 | 180.61 | 23430.97 | 1233 / 27 | 15 | 767 |
| C-light | 8 / 0 | 1019 | 12.849 | 79.31 | 100.67 | 11.82 | 1578.31 | 629 / 0 | 0 | 386 |
| D-light | 8 / 0 | 1019 | 12.848 | 79.31 | 99.60 | 11.86 | 1570.03 | 629 / 0 | 0 | 386 |
| C-busy | 32 / 0 | 4082 | 51.011 | 80.02 | 103.21 | 98.14 | 12618.00 | 2503 / 0 | 0 | 1562 |
| D-busy | 32 / 0 | 4087 | 50.172 | 81.46 | 102.03 | 96.35 | 12379.72 | 2497 / 13 | 4 | 1558 |

Medians over requests. Resumes count returns to drafting after skipped steps. The client measures arrival to first or last committed token, including queue waits. Each accepted proposal and bonus share a timestamp.

## Correctness

- C matched custom greedy on 0/2 warmups.
- D matched custom greedy on 0/2 warmups.
- Burst had 9/16 exact token matches between C and D.
- Light had 8/8 exact token matches between C and D.
- Busy had 29/32 exact token matches between C and D.

## Burst arrivals

| Mode | Scheduled ms | Images | Overlap with prior generation | Median TTFT ms | Max TTFT ms |
|---|---:|---:|---:|---:|---:|
| C-burst | 0.00 | 4 | 0 | 211.17 | 318.68 |
| C-burst | 1030.17 | 8 | 8 | 364.10 | 597.45 |
| C-burst | 2678.45 | 4 | 4 | 199.74 | 307.99 |
| D-burst | 0.00 | 4 | 0 | 302.13 | 429.63 |
| D-burst | 1030.17 | 8 | 8 | 745.49 | 1195.26 |
| D-burst | 2678.45 | 4 | 4 | 432.12 | 564.86 |
