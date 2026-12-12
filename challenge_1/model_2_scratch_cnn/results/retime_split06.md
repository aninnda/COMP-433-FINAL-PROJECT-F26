| split | method | classes | test images | accuracy | train s | inference s | ms / image |
|---|---|---|---:|---:|---:|---:|---:|
| split-06.json | best | bird vs deer | 2000 | 75.40 | 246.2 | 2.29 | 1.146 |

| method | splits | accuracy (mean ± std across splits) | train s / split | ms / image |
|---|---:|---:|---:|---:|
| best | 1 | 75.40 ± 0.00 | 246.2 | 1.146 |

Timings were measured on a MacBook Pro laptop CPU (Apple M2 Pro), GPU: none (CPU only), PyTorch 2.11.0, 6 threads, macOS-13.0-arm64-arm-64bit.
