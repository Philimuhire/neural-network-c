# Validation against PyTorch

Run with `make validate`. It needs a virtualenv with PyTorch:

```bash
python3 -m venv .venv
.venv/bin/pip install -r scripts/requirements-validate.txt
```

For each configuration, the C program trains a model for 3 epochs and saves it. Then:

1. `dump_grads` prints the C outputs, loss and gradients for 200 samples. `scripts/validate_torch.py` loads the same model file into PyTorch and computes the same values with autograd.
2. Both run 50 full-batch training steps (learning rate 0.1, momentum 0.9, L2 0.001 on weights only), and the final weights are compared.

Everything is float64. The error is `|c - torch| / max(1, |c|, |torch|)`, the largest over all values.

## Results (torch 2.15.0+cpu)

```
configuration                    outputs      loss gradients  50 steps
moons, tanh, BCE                 2.2e-16   1.1e-16   4.2e-17   2.0e-16  ok
moons, relu x2, BCE              2.2e-16   1.1e-16   2.8e-17   3.3e-16  ok
circles, sigmoid, BCE            1.1e-16   1.1e-16   1.7e-17   1.1e-16  ok
regression, tanh, MSE            3.3e-16   1.4e-16   4.2e-17   1.8e-16  ok
regression, sigmoid x2, MSE      2.8e-16   2.2e-16   4.2e-17   4.4e-16  ok
spiral, relu x2, CCE             2.2e-16   1.1e-16   3.5e-17   3.3e-16  ok
spiral, tanh, CCE                2.2e-16   4.4e-16   5.6e-17   2.2e-16  ok
```

The remaining differences come from adding numbers in a different order.

As a check that the comparison can fail, the C result was also compared with two wrong PyTorch setups:

| Wrong setup | Max error |
|---|---|
| weight decay also applied to biases | 1.1e-2 |
| loss summed over samples instead of averaged | 1.6 |

## Implementation differences

- Cross-entropy with softmax: C uses `softmax` then `log`, clamped at log(1e-15). PyTorch here uses `log_softmax`.
- Binary cross-entropy: C clamps the log at log(1e-15), PyTorch at -100.
- These only differ when a prediction is within about 1e-15 of 0 or 1, which doesn't happen in these runs.
