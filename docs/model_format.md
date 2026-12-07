# Model file format (version 1)

Written by `nn train --save FILE` and read by `nn predict --model FILE`. Code: `src/model_io.c`.

## Layout

Text, with tokens separated by whitespace.

```
NNC 1                     magic and version
loss bce                  mse | bce | cce
layers 2                  1 to 64
input 2                   1 to 65536
layer 2 tanh              size and activation, one line per layer
layer 1 sigmoid           linear | sigmoid | tanh | relu | softmax
weights 0                 layer index, from 0
0.90778957266747129 -1.352379748062037     out × in values, row by row
0.59208665817253414 0.39456762814627205
biases 0
-0.01456062399782446 0.017884800143674717
weights 1
0.88290473191190888 -0.070511570079849067
biases 1
0.020629056987253605
end
```

Numbers are written with `%.17g`, so they read back as exactly the same doubles.

Text was chosen over binary because it is readable and doesn't depend on the machine's byte order. It is larger and slower to load, which doesn't matter for models this size.

## Checks on load

The loader returns `NN_ERR_FORMAT` unless:

- the file starts with `NNC 1`
- the loss and activation names are known, and the loss matches the output activation
- there are 1 to 64 layers, 1 to 65536 units per layer, and at most 2²⁴ weights per layer, checked before allocating
- the network passes the same checks as `nn_create`
- the `weights` and `biases` sections are in order and have exactly the right number of values
- every value is a finite number
- the file ends with `end`
- no token is longer than 63 characters

On failure, everything allocated so far is freed.

## Tests

`tests/test_model_io.c` covers a save/load round trip, 24 malformed files, oversized layers, every truncation of a saved file, allocation failures and a missing file.
