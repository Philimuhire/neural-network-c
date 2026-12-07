# Benchmarks

Run with `make bench`. Each value is the median of 5 runs.

Machine: Intel Core i7-1255U, single thread. Compiler: gcc 15.2.0 with `-O2`.

Workload: 1024 random samples, batch size 32, ReLU hidden layers, softmax output with cross-entropy, SGD with momentum 0.9.

| network         |    params |      KiB | forward (us) |  GFLOP/s |  train/sample (us) | epoch (ms) |
|-----------------|-----------|----------|--------------|----------|--------------------|------------|
| 2-16-2          |        82 |      2.3 |         0.05 |     3.02 |               0.13 |        0.2 |
| 2-64-64-2       |      4482 |    108.1 |         1.24 |     7.24 |               4.89 |        6.1 |
| 64-256-256-10   |     85002 |   2004.5 |        32.90 |     5.17 |             107.12 |      135.3 |
| 784-128-10      |    101770 |   2388.5 |        43.51 |     4.68 |              88.66 |      136.3 |
| 784-512-512-10  |    669706 |  15720.5 |       286.20 |     4.68 |             837.00 |     1136.4 |

Columns:

- KiB: memory allocated for weights, biases, their gradients and momentum buffers, plus z, a and delta for each unit.
- forward: one call to `nn_forward` for one sample.
- GFLOP/s: 2 × params / forward time.
- train/sample: forward, backward and the optimizer update, with the update spread over the batch.
- epoch: one epoch of `train()`, including its evaluation pass.
