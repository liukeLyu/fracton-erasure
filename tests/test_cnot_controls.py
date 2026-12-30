"""Check interlayer CNOTs by their action on computational basis states."""

import numpy as np
import pytest

import fracton_erasure as fe


def circuit_action(code, depth, seed):
    """Evolve all single-bit basis inputs, one per row, without conjugating checks."""
    rng = np.random.default_rng(seed)
    size = code.L
    index = {tuple(pos): i for i, pos in enumerate(code.qubit_pos)}
    edges = sorted((x, y) for x, y, z in index if z == 0)
    states = np.eye(code.n, dtype=np.uint8)
    for t in range(depth):
        draws = iter(rng.integers(4, size=size**3))
        for layer in range(t % 2, size, 2):
            for x, y in edges:
                draw = next(draws)
                if draw >= 2:
                    continue
                a = index[x, y, layer]
                b = index[x, y, (layer + 1) % size]
                control, target = (a, b) if draw == 0 else (b, a)
                states[:, target] ^= states[:, control]
    return states


@pytest.mark.parametrize("size,depth,seed", [(2, 2, 11), (4, 1, 2), (4, 2, 8), (4, 4, 17), (6, 4, 29)])
def test_conjugation_and_logical_loops(size, depth, seed):
    bare = fe.toric_layers(size)
    coupled = fe.cnot_layers(size, depth, np.random.default_rng(seed))
    np.testing.assert_array_equal(coupled.qubit_pos, bare.qubit_pos)
    action = circuit_action(bare, depth, seed)
    # X flips basis bits. Z must give the same parity on the transformed inputs.
    np.testing.assert_array_equal(bare.hx @ action % 2, coupled.hx.toarray())
    np.testing.assert_array_equal(coupled.hz @ action.T % 2, bare.hz.toarray())

    # A dressed noncontractible dual loop is still an X logical. Erasing its
    # support must lose at least one X logical, even if it spans several layers.
    x, y, z = bare.qubit_pos.T
    for loop in ((x == 0.5) & (z == 0), (y == 0.5) & (z == size - 1)):
        dressed = (loop @ action % 2).astype(bool)
        assert not np.any(coupled.hz @ dressed % 2)
        assert coupled.k() - fe.k_lost_direct(coupled, ~dressed) >= 1


@pytest.mark.parametrize("size,depth", [(1, 2), (3, 2), (4, -1)])
def test_invalid_circuit(size, depth):
    with pytest.raises(ValueError):
        fe.cnot_layers(size, depth, np.random.default_rng(0))
