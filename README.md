# Dense Neural Network (DNN) — Parallele Programmierung, Praktikum 1

A small C++ library for building and training Dense Neural Networks, plus a client
application that uses it for an MNIST classification task. Coursework for *Parallele
Programmierung* (TU Darmstadt, WS 2026/2027).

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
