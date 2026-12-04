# Parallel Programmierung — Praktikum v1

A small C++ library for building and training **Dense Neural Networks (DNN)**, together
with a client application (`DNN_app`) that uses the library to classify handwritten
digits from the MNIST dataset. This is coursework for *Parallele Programmierung*
(TU Darmstadt, WS 2026/2027).

## What it does

The project implements a neural network from scratch in C++, split into two parts:

- **The library** — models a network and its layers explicitly:
  - **Activation functions** (`ReLU`, `LeakyReLU`, `Sigmoid`, `ScaledSigmoid`) with their
    forward and backward (derivative) forms.
  - **`Layer`** — holds weights, biases and an activation function; does **forward
    propagation** (computing each neuron's output) and **backward propagation**
    (computing gradients and accumulating weight/bias updates), then commits the
    averaged updates over a batch.
  - **`Network`** — owns the layers and the loss function; runs full forward and backward
    passes across all layers, trains over batches, and reports cost and accuracy.
  - **Binary Cross-Entropy loss** — computes the training cost, the accuracy, and the
    gradient that drives backpropagation.
  - **`MathUtils`** — shared helpers (dot product, sum, vector normalization).
- **The client app** (`src/app/main.cpp`) — loads the MNIST data, builds a network,
  trains it, and evaluates how accurately it classifies the digits.

Training loop in short: run each input **forward** through the layers, measure the error
with the loss function, propagate the error **backward** to get gradients, and nudge the
weights and biases to reduce the error — repeated over many samples.

## Layout

| Path | Contents |
|---|---|
| `include/lib/` | Public headers: `Layer`, `Network`, `MathUtils`, activations, loss functions |
| `src/lib/` | Library implementation |
| `src/app/` | `DNN_app` client program |
| `tests/` | Compilation/interface check and 14 functional unit tests (googletest) |
| `CMakeLists.txt` | Build configuration |
| `authors.h`, `ai_statement.txt` | Required submission metadata |
| `job.sh` | SLURM batch script for the Lichtenberg cluster |

## Build

```sh
# On the Lichtenberg cluster, load the toolchain first:
module load gcc/13 cmake/4.2

mkdir build
cmake -B build
make -C build -j
build/DNN_app
```

The MNIST data is downloaded separately (not tracked in this repo):

```sh
wget https://data.pjreddie.com/files/mnist_test.csv
```

## Tests

```sh
tests/scripts/test_compilation.sh     # interface / signature check
tests/scripts/run_unit_tests.sh       # all 14 unit tests
```

See `tests/README.md` for the full test matrix and options.
