# From Parameters to Behaviors: Unsupervised Compression of the Policy Space
This repository is the official implementation for the paper: "From Parameters to Behaviors: Unsupervised Compression of the Policy Space", accepted at ICLR 2026.

This codebase serves as a companion repository to reproduce the experimental results, providing the training scripts for all the steps in our pipeline.

Our implementation of PGPE is based on the pgpelib repository [[1](#references)].

## Prerequisites

Make sure you have [uv](https://github.com/astral-sh/uv) installed.
Also make sure you have `make` installed. You can install it via [Chocolatey](https://chocolatey.org/).

## Setup

To create or update the venv run:
```bash
uv sync
```
then activate the environment with:
```bash
.venv\Scripts\activate
```
or 
```bash
source .venv/bin/activate
```

Go in the `Makefile` and change the path to the src directory.

## Experiments

To run the experiments in bulk, please run the batch files found in [commands](batch_experiments_commands/), setting the appropriate parameters either in those files or in [parameters.yml](scripts/parameters.yml).

The architecture implementation can be found in [compression_autoencoder](compression_autoencoder/). The individual scripts used to run the experiments can be found in [scripts](scripts/). They can be called using command line args.

## License

Please see: [LICENSE](LICENSE).

The folder [pgpe](compression_autoencoder/pgpe/) contains code adapted from NNAISENSE's [pgpelib](https://github.com/nnaisense/pgpelib) repository. The license terms of this code can be found in [PGPELICENSE](compression_autoencoder/pgpe/LICENSE).

The file [optimizers.py](compression_autoencoder/pgpe/optimizers.py) contains code adapted from OpenAI's [evolution-strategies-starter](https://github.com/openai/evolution-strategies-starter) repository. The license terms of thos adapted code can be found in that file.

## References

`[1]` Toklu, N. E., Liskowski, P., & Srivastava, R. K. (2020, September). ClipUp: A Simple and Powerful Optimizer for Distribution-Based Policy Evolution. In International Conference on Parallel Problem Solving from Nature (pp. 515-527). Springer, Cham.

## Citation

You can cite the paper or the repository as:
```
@inproceedings{tenedini2026parameters,
  title={From Parameters to Behaviors: Unsupervised Compression of the Policy Space},
  author={Tenedini, Davide and Zamboni, Riccardo and Mutti, Mirco and Restelli, Marcello},
  booktitle={International Conference on Learning Representations},
  year={2026}
}
```