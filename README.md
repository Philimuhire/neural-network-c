# Neural Network Training Engine in C

A fully connected neural network written from scratch in C11, using only the standard library.

## Project structure

```
include/, src/     the engine
  rng              random numbers (PCG32), shuffling
  matrix           flat row-major matrix and its operations
  activation       sigmoid, tanh, ReLU, softmax, linear
  loss             MSE, binary and categorical cross-entropy
  nn               network creation, forward and backward pass
  gradcheck        finite-difference gradient checking
  optimizer        SGD with momentum and L2
  dataset          in-memory datasets, CSV loading, train/validation split
  train            training loop and evaluation
  model_io         saving and loading models
  main.c           the `nn` command-line program
tools/             datagen (synthetic datasets), bench, dump_grads
tests/             one test program per module, plus cli_test.sh
scripts/           plotting and PyTorch validation (Python)
docs/              backpropagation, model format, validation, benchmarks
```

## How to run

Requires a C11 compiler and `make`.

```bash
make                # build
make test           # run all tests
make data           # generate the datasets into data/
```

Train a model, save it, and use it to predict:

```bash
./build/release/nn train --data data/moons.csv --loss bce --hidden 16,16 --epochs 500 --save moons.model
./build/release/nn predict --model moons.model --data data/moons.csv
```

Other checks:

```bash
make sanitize       # tests with AddressSanitizer and UndefinedBehaviorSanitizer
make valgrind       # tests under Valgrind
make bench          # benchmarks
make validate       # compare against PyTorch (needs .venv with scripts/requirements-validate.txt)
```
