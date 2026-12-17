# fracton-erasure

*Why I built this.* [to be written by the author]

Exact optimal (maximum-likelihood) decoding of the quantum erasure channel for CSS codes on a 3D torus: erase qubits one by one in a random order and count, after every erasure, how many logical qubits are lost. The code covers the X-cube, checkerboard and Haah fracton codes, with the 3D toric code and stacks of 2D toric codes as controls. Each count is a GF(2) rank, and two incremental Gaussian eliminations give the whole curve in one pass. It is checked against the known numbers of logical qubits, dense ranks, brute-force ground-state counting, and exact identities (tests below).

## Quick start

```python
import numpy as np
from fracton_erasure import xcube, random_loss_curve, loss_points, ramp

code = xcube(8)                       # X-cube on an 8 x 8 x 8 torus: n = 1536 qubits, k = 45 logical qubits
curve = random_loss_curve(code, np.random.default_rng(0))
curve.k_lost                          # k_lost[N] = logical qubits lost after the first N erasures, N = 0..n
loss_points(curve.k_lost, curve.k, [0.25, 0.5, 0.75])   # [526, 552, 581]: N at which 1/4, 1/2, 3/4 of k are lost
ramp(curve)                           # (R, W) = (2.44, 0.036)
```

The X-cube loses half of its 45 logical qubits within 55 erasures, about 2.4 erasures per logical qubit, at an erased fraction of about 0.36. For contrast, a stack of 8 independent toric-code layers (`toric_layers(8)`, k = 16) needs 122 erasures to lose half of its logical qubits (R = 15.25), because each layer fails at its own random point. Its R grows with L, while the X-cube's stays near 2:

```bash
python examples/quickstart.py      # a few seconds: R at two sizes for both codes, and one curve of each
```

## What it computes

**Lost logical qubits.** For a CSS code with check matrices H_X and H_Z, the number of independent Z-type logical operators supported on an erased set E is (Delfosse and Zémor)

$$k_{\rm lost}(E) = |E| - \mathrm{rank}\, H_X|_E - \mathrm{rank}\, H_Z + \mathrm{rank}\, H_Z|_{E^c},$$

where H|_E keeps the columns of H in E and E^c is the set of clean qubits. Optimal decoding recovers all other logical information. For nested sets E_N (the first N qubits of an order), `prefix_ranks` reduces each new column against the basis built so far, so a forward pass gives rank H_X|_{E_N} for every N and a pass over the reversed order gives rank H_Z|_{E_N^c} for every N (`loss_curve`). The X-type count follows from k^X_lost(E) = k − k_lost(E^c) (Haah and Preskill; `x_type_loss`).

**Ramp and window.** With N_f the first N at which a fraction f of the k logical qubits is lost,

$$R = \frac{N_{3/4} - N_{1/4}}{k/2}, \qquad W = \frac{N_{3/4} - N_{1/4}}{n}.$$

R ≥ 1 is the number of erased qubits per lost logical qubit in the middle of the loss and W the loss window in erased fraction (`ramp`). If the logical qubits were lost independently, R would grow with L; a bounded R with k ∝ L and n ∝ L³ means W ∝ L⁻². `half_loss_threshold` gives the threshold p_c, the erased fraction at which the sample-averaged k_lost/k reaches 1/2.

**Rates.** Each erasure does exactly one of three things: it adds an independent constraint on the erased set (a = 1, rank H_X|_E rises), removes one on the clean set (b = 1, rank H_Z|_{E^c} falls), or loses a logical qubit. So k_lost rises by 1 − a − b ∈ {0, 1}, and R = 1/(1 − ⟨a + b⟩) with the average taken inside the loss window. `LossCurve.a` and `LossCurve.b` hold the rates along the order, and `rate_step` measures the drop of a where the window opens.

**Spin-model reading.** Put an Ising spin on each X-check. Erasing a qubit switches on the coupling among the spins of the checks that act on it (the standard map from codes to statistical models: Dennis, Kitaev, Landahl and Preskill; Chubb and Flammia). Then rank H_X|_E is the number of spins minus log₂ of the number of ground states, as for diluted p-spin (XORSAT) models at zero temperature (Mézard, Ricci-Tersenghi and Zecchina). For the X-cube the spins sit on the L³ cubes and the four cubes around an erased edge are coupled, the plaquette Ising model dual to the X-cube (Vijay, Haah and Fu):

$$\mathrm{rank}\, H_X|_E = L^3 - \log_2 \Omega(E),$$

with Ω(E) the number of ground states of H = −Σ_{e∈E} σ₁σ₂σ₃σ₄ (checked by brute force at L = 2 in the tests). The rate a is minus the slope of this zero-temperature entropy per added plaquette. For the 3D toric code, rank H_X|_E is the number of vertices minus the number of clusters of erased edges, i.e. bond percolation.

**Single erasures.** `conditional_rate_curve` gives the exact conditional rate A(E_N), the fraction of clean qubits whose erasure would raise rank H_X|_{E_N}, at every N of a window. It keeps a basis of the left kernel of H_X|_E (the spin flips that leave every erased coupling satisfied) and updates it with each erasure. `single_erasure_drops` then shows how much of the drop of A each single erasure carries.

**Codes** (`codes.py`, each with its source and known k in the docstring): `xcube` (n = 3L³, k = 6L − 3), `checkerboard` (n = L³, L even, k = 6L − 6), `haah` (Haah's cubic code, n = 2L³, k = 4L − 2 at L = 2^m, general L from Haah's table in `haah_k`), `toric3d` (k = 3) and `toric_layers` (L independent 2D toric codes, n = 2L³, k = 2L).

## Install

```bash
pip install -e ".[dev]"
pytest                 # about 2 seconds; `pytest -m slow` adds small-size checks of the paper's numbers (15 s)
```

`python scripts/reproduce.py` recomputes the paper's main numbers (R vs L, the X-cube threshold, the jump of a, single-erasure drops, first loss vs half loss) at small sizes and prints them next to the published values, in about 5 minutes on 2 cores (`--workers` to change; one result by name, e.g. `python scripts/reproduce.py threshold`). Conventions: `hx` holds the X-type checks, whose restriction to the erased set counts constraints, so `k_lost` counts Z-type logical operators (the X-type count is `x_type_loss`); check matrices have one row per check and one column per qubit; `code.qubit_pos` gives qubit coordinates, since qubits and checks are relabelled for fast elimination.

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

If you use this code, please cite the accompanying paper, *Fracton memories lose their logical qubits collectively under erasure* (in preparation).
