# Backpropagation

The equations used by the engine, followed by one example worked by hand. The example is the same network as `test_backward_by_hand` in `tests/test_backprop.c`.

## Notation

For layer l = 1 … L, with a⁰ = x:

| Symbol | Shape | Meaning | In the code |
|---|---|---|---|
| Wˡ | outˡ × inˡ | weights | `layer->W` |
| bˡ | outˡ | biases | `layer->b` |
| zˡ = Wˡ aˡ⁻¹ + bˡ | outˡ | weighted input | `layer->z` |
| aˡ = f(zˡ) | outˡ | activation | `layer->a` |
| δˡ = ∂L/∂zˡ | outˡ | error | `layer->delta` |

⊙ is element-wise multiplication.

## Equations

### 1. Output layer

δᴸ = ∂L/∂aᴸ ⊙ f'(zᴸ)

For sigmoid with binary cross-entropy, ∂L/∂a = (a − y) / (a(1 − a)) and σ'(z) = a(1 − a), so δ = a − y.

For softmax with categorical cross-entropy, ∂aᵢ/∂zⱼ = aᵢ(1[i=j] − aⱼ). With L = −Σ yᵢ log aᵢ and Σ yᵢ = 1 this gives δⱼ = aⱼ − yⱼ.

For mean squared error, δ = (2/n)(a − y) ⊙ f'(z).

BCE and MSE are averaged over the n outputs, so their δ is also divided by n. Code: `loss_output_delta` in `src/loss.c`.

### 2. Hidden layers

δˡ⁻¹ = (Wˡ)ᵀ δˡ ⊙ f'(zˡ⁻¹)

Code: `matrix_matvec_transposed`, then multiply by `activation_derivative_from_output`.

### 3. Weights

∂L/∂Wˡ = δˡ (aˡ⁻¹)ᵀ

Code: `matrix_add_outer`.

### 4. Biases

∂L/∂bˡ = δˡ

Code: `db[i] += delta[i]`.

The gradients are added into `dW` and `db` for every sample in a batch. The optimizer divides by the batch size.

The derivatives are computed from a: σ' = a(1 − a), tanh' = 1 − a², ReLU' = 1 if a > 0, else 0.

## Example

The network has 2 inputs, 2 ReLU hidden units and 1 linear output, and uses squared error.

```
W¹ = | 0.1  0.2 |    b¹ = |  0.5 |    W² = | 1.0  -2.0 |    b² = 0.25
     | 0.3  0.4 |         | -0.5 |

x = (1, 2)    y = 0    L = (a² − y)²
```

### Forward

```
z¹ = W¹x + b¹ = (0.1 + 0.4 + 0.5, 0.3 + 0.8 − 0.5) = (1.0, 0.6)
a¹ = ReLU(z¹)  = (1.0, 0.6)
z² = W²a¹ + b² = 1.0 − 1.2 + 0.25                 = 0.05
a² = 0.05
L  = 0.0025
```

### Backward

```
δ²      = 2(a² − y)              = 0.1
∂L/∂W²  = δ² (a¹)ᵀ               = (0.1, 0.06)
∂L/∂b²  = 0.1

δ¹      = (W²)ᵀδ² ⊙ ReLU'(z¹)
        = (0.1, −0.2) ⊙ (1, 1)   = (0.1, −0.2)

∂L/∂W¹  = δ¹ xᵀ = |  0.1   0.2 |
                  | −0.2  −0.4 |
∂L/∂b¹  = (0.1, −0.2)
```

In floating point the code gets −0.3999999999999986 instead of −0.4, because 0.05 is computed as 1.0 − 1.2 + 0.25. The test uses a tolerance of 1e-14.

### Numerical check

Changing W¹[1][1] by ±h changes the output by ∓4h, so L(h) = (0.05 − 4h)² and (L(h) − L(−h)) / 2h = −0.4.

### One update

With learning rate 0.01:

```
W¹ = | 0.099  0.198 |   b¹ = (0.499, −0.498)   W² = (0.999, −2.0006)   b² = 0.249
     | 0.302  0.404 |

output = 0.0176, loss = 0.00031
```

With learning rate 0.1 the same step gives output −0.274 and loss 0.0749, higher than before the step.
