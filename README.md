# GHZ distillation on hypergraph networks and sparse positive semidefinite rank

Sources and exact verification programs for two companion papers by Jing Qian.

| Directory | Paper | Hexagon | Zenodo |
|---|---|---|---|
| `paperA_quantum_networks` | Heralded GHZ distillation on weighted hypergraphs: the exact rate–probability–fidelity surface, pure Bell separations with separated helpers, and conference key equivalence | [2612.11702](https://hexagonmath.org/2612.11702) | [10.5281/zenodo.25773417](https://doi.org/10.5281/zenodo.25773417) |
| `paperB_sparse_psd_rank` | Simultaneous subspace intersection ranks on affine Hermitian positive semidefinite slices, iterated Dilworth truncation, and exposed-face completion | [2612.11704](https://hexagonmath.org/2612.11704) | [10.5281/zenodo.25773428](https://doi.org/10.5281/zenodo.25773428) |

Paper A uses the real graph case of the rank theorem in Paper B and proves
that case separately in its appendix.

## Run the checks

The programs need Python 3.9 or newer and no other packages. They use exact
rational and Gaussian rational arithmetic. Keep assertions enabled (do not
pass `-O`).

```sh
(cd paperA_quantum_networks && python3 -B verify_paperA.py)
(cd paperB_sparse_psd_rank && python3 -B verify_paperB.py)
```

Each run takes a few seconds and ends with `PASS`. The `.log` files hold the
output of the same programs.

## What the programs check

They check selected finite instances, constants and algebraic identities
listed in the verification section of each paper. They do not prove the
general theorems. Those proofs are in the papers, and nothing here is
formalized in a proof assistant.

Released under the MIT License.
