# Documentation

Installation and a first run: [README](../README.md).

## Environment setup

```bash
pixi run build                        # default environment: build/vecme, the tests and the paper's tools
pixi install -e paper                 # paper environment: the paper's scripts, plots and comparison programs
pixi run -e paper install_baselines   # MAPLE and DIPPER, into extern/
```

## Pages

| Page                             | Covers                              |
| -------------------------------- | ----------------------------------- |
| [development.md](development.md) | building and testing from source    |
| [models.md](models.md)           | substitution models                 |
| [outputs.md](outputs.md)         | output files                        |
| [usage.md](usage.md)             | command-line options, with examples |

## Elsewhere in the repository

| Page                                        | Covers                                   |
| ------------------------------------------- | ---------------------------------------- |
| [data/README.md](../data/README.md)         | the paper's datasets and results         |
| [examples/README.md](../examples/README.md) | example alignments with their true trees |
| [paper/README.md](../paper/README.md)       | reproducing the paper                    |
