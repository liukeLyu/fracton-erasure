# fracton-erasure

Companion to *Collective loss of quantum information under erasure in fracton phases*.

How many more physical qubits must disappear before a memory loses its next logical qubit? Near half-loss at $L=64$, the X-cube loses roughly one logical qubit every two erasures. A stack of independent toric codes needs about 177 erasures per loss. This repository connects those rates to the freezing of spin products in the dual classical models.

## Redraw the paper figures

From the repository root with Python 3.10 or later, run

```bash
python -m pip install -e ".[dev]"
python figures/plot.py
```

This writes `fig1.pdf`, `fig2.pdf`, `fig3.pdf` and `figS1.pdf` under `figures/`. The manuscript used Matplotlib 3.10.8. Other releases can change font metrics. The repository contains the numerical inputs for all four plots. The plots use precomputed data, including the rates in panel 1(b). The plotter recomputes Table S2 from individual samples.

## Run a fresh simulation

```python
import numpy as np
import fracton_erasure as fe

code = fe.xcube(8)
curve = fe.random_loss_curve(code, np.random.default_rng(0))
print(fe.loss_points(curve.k_lost, curve.k, [0.25, 0.5, 0.75]))  # [526, 552, 581]
print(fe.loss_rate([curve]))                                  # 0.409...
bits = fe.entropy_bits(code, curve)
first = np.searchsorted(curve.k_lost, 1)
print(bits[first - 1] / bits[0])  # fraction remaining just before the first Z loss
```

The curve counts independent Z logical operators supported on the erased qubits. Z cycles commute with every X check, and cycles differing by a stabilizer represent the same logical action. Two incremental binary rank calculations give the whole curve. The X count follows from the Z count on the complementary set.

```bash
python examples/quickstart.py
python scripts/reproduce.py
python scripts/reproduce.py rate first_loss --size 8 --samples 40 --workers 2
python -m pytest                       # fast tests
python -m pytest -o addopts=""         # include larger numerical checks
```

The default driver uses 16 samples per measurement at small sizes. Widths, entropy and cascade ordering have substantial finite-size effects. The paper's larger runs used separate optimized calculations. The included plot inputs cover the joined surface-code control as well, for which this package has no simulator.

| Measurement | Driver argument | Convention |
|---|---|---|
| Fig. 1 and Table S1 | `rate`, `cnot` | $r=(k/2)/\langle N_{3/4}-N_{1/4}\rangle$ at fixed size. CNOT circuits of depths 2 and 4 couple adjacent layers. |
| Half-loss point | `threshold` | Interpolate the crossing of the sample-averaged loss curve. |
| Fig. 2 and supplement | `rate_jump`, `cascade` | The jump estimator and panel (a) both align samples at half-loss. Panel (b) shows individual drops. Panel (c) compares logical retention and normalized entropy for the same X-cube sample. |
| Dual entropy | `entropy` | Number of X checks minus rank on the erased columns, in bits. |
| Fig. 3 | `boundary` | Measure the free and fixed probabilities on the same open box at the threshold. |
| Fig. S1 | `first_loss` | Take the earlier sector separately at first loss and half-loss. Report the gap in units of $k/n$. |

For existing scripts, `ramp(curve)` returns the single-sample inverse rate and window width in erased fraction. The driver accepts `ramp` and `single` as aliases for `rate` and `cascade`.

## Fluctuations and the boundary test

`conditional_rate_curve` gives the fluctuating fraction $A(E)$ among clean qubits. It equals the mean ground-state variance of their spin products. A fluctuating product costs one bit of entropy when its coupling is switched on. The logical loss increment also depends on the complementary rank change, through $1-a-b$.

To scan the same X-cube boxes at several probabilities as in Fig. 3(b), reuse each vector of uniform draws.

```python
box = fe.boundary_box("xcube", 16)
draws = [np.random.default_rng(950016000 + i).random(len(box.free)) for i in range(48)]
for p in (0.34, 0.3562, 0.37):
    F, W = np.mean([box.measure(p, u) for u in draws], axis=0)
    print(p, F, W, F - W)
```

Each test coupling must be absent. Divide each count by the expected number of absent couplings in the central cube, $(1-p)$ times the number of central sites. An individual estimate can exceed one. The gap measures how often fixing the surface freezes a product that could fluctuate with a free surface.

## Data guide

All files below are in `figures/`. Load archives with `numpy.load` using its default pickle-free mode.

- `fig1.npz` contains three event sequences per model at $L=64$. The lattice sketch is schematic. The inset illustrates two zero-loss layer orders and one single-loss order. The full `layers_all` array gives 156, 41 and 3 orders with zero, one and two losses in the next 40 erasures. The `*_widths` columns are size, mean inverse rate and its standard error (NaN when unavailable). For `joined` the first column is physical qubit count.
- `fig2.npz` contains centered profiles, two illustrated traces and 122 consecutive values of $A$ per cascade sample. The largest selected drop lies between indices 60 and 61. The X-cube trace uses 4,000 probes. The arrays `xcube_bits` and `xcube_lost` give exact entropy and cumulative Z loss for that same order (seed 711032000, qubits enumerated by z, y, x, direction). These older windows remain available for comparison.
- `table_s2.npz` contains the exact 122-point windows used for Table S2 (X-cube L=64, checkerboard L=24, Haah L=16). The plotter reports the four largest single-erasure drops in A in time order, taking the median across samples for each position.
- `fig3.npz` contains scan rows with side, probability, sample count, means of $F$, $W$ and their gap, then their standard errors. The per-model arrays give side, mean gap and standard error.
- `figS1.npz` gives size, mean first-to-half gap in erased fraction, standard error, rescaled gap and $n/k$.
- `entropy_L64.csv` gives the first Z loss and the entropy just before it for all 100 X-cube orders at $L=64$. The median remaining fraction is 1.18%.
- `entropy.csv` records the first Z loss and the entropy immediately before it for 32 X-cube orders at $L=24$. The median remaining fraction is 3.95%.

## References

* N. Delfosse and G. Zémor, *Upper bounds on the rate of low density stabilizer codes for the quantum erasure channel*, [arXiv:1205.7036](https://arxiv.org/abs/1205.7036); Quantum Inf. Comput. 13, 793 (2013)
* J. Haah and J. Preskill, *Logical-operator tradeoff for local quantum codes*, [arXiv:1011.3529](https://arxiv.org/abs/1011.3529); [Phys. Rev. A 86, 032308 (2012)](https://doi.org/10.1103/PhysRevA.86.032308)
* E. Dennis, A. Kitaev, A. Landahl and J. Preskill, *Topological quantum memory*, [arXiv:quant-ph/0110143](https://arxiv.org/abs/quant-ph/0110143); [J. Math. Phys. 43, 4452 (2002)](https://doi.org/10.1063/1.1499754)
* C. T. Chubb and S. T. Flammia, *Statistical mechanical models for quantum codes with correlated noise*, [arXiv:1809.10704](https://arxiv.org/abs/1809.10704); Ann. Inst. Henri Poincaré D 8, 269 (2021)
* M. Mézard, F. Ricci-Tersenghi and R. Zecchina, *Two solutions to diluted p-spin models and XORSAT problems*, [arXiv:cond-mat/0207140](https://arxiv.org/abs/cond-mat/0207140); [J. Stat. Phys. 111, 505 (2003)](https://doi.org/10.1023/A:1022886412117)
* S. Vijay, J. Haah and L. Fu, *Fracton topological order, generalized lattice gauge theory, and duality*, [arXiv:1603.04442](https://arxiv.org/abs/1603.04442); [Phys. Rev. B 94, 235157 (2016)](https://doi.org/10.1103/PhysRevB.94.235157)
* S. Vijay, J. Haah and L. Fu, *A new kind of topological quantum order: A dimensional hierarchy of quasiparticles built from stationary excitations*, [arXiv:1505.02576](https://arxiv.org/abs/1505.02576); [Phys. Rev. B 92, 235136 (2015)](https://doi.org/10.1103/PhysRevB.92.235136)
* W. Shirley, K. Slagle and X. Chen, *Foliated fracton order in the checkerboard model*, [arXiv:1806.08633](https://arxiv.org/abs/1806.08633); [Phys. Rev. B 99, 115123 (2019)](https://doi.org/10.1103/PhysRevB.99.115123)
* J. Haah, *Local stabilizer codes in three dimensions without string logical operators*, [arXiv:1101.1962](https://arxiv.org/abs/1101.1962); [Phys. Rev. A 83, 042330 (2011)](https://doi.org/10.1103/PhysRevA.83.042330)
* A. Yu. Kitaev, *Fault-tolerant quantum computation by anyons*, [arXiv:quant-ph/9707021](https://arxiv.org/abs/quant-ph/9707021); [Ann. Phys. 303, 2 (2003)](https://doi.org/10.1016/S0003-4916(02)00018-0)
* C. D. Lorenz and R. M. Ziff, *Precise determination of the bond percolation thresholds and finite-size scaling corrections for the sc, fcc, and bcc lattices*, [arXiv:cond-mat/9710044](https://arxiv.org/abs/cond-mat/9710044); [Phys. Rev. E 57, 230 (1998)](https://doi.org/10.1103/PhysRevE.57.230)

## Citing

If you use this code, please cite the accompanying paper, *Collective loss of quantum information under erasure in fracton phases* (in preparation).
