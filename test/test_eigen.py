import helpers
import numpy as np
import pytest

import disba


@pytest.mark.parametrize(
    "wave, water_layer, eref",
    [
        ("rayleigh", False, {"ur": 1.352, "uz": 4.702, "tz": -2.372, "tr": 2.038}),
        ("rayleigh", True, {"ur": 1.155, "uz": 4.965, "tz": -2.260, "tr": 1.638}),
        ("love", False, {"uu": 4.028, "tt": -0.924}),
        ("love", True, {"uu": 3.610, "tt": -0.559}),
    ],
)
def test_eigen(wave, water_layer, eref):
    velocity_model = helpers.velocity_model(5, water_layer=water_layer)

    eigf = disba.EigenFunction(*velocity_model, algorithm="dunkin")
    eig = eigf(10.0, 0, wave)

    for k, v in eref.items():
        assert np.allclose(v, getattr(eig, k).sum(), atol=1.0e-3)


def test_love_halfspace_decay():
    # One layer over a half-space, sampled again 80 km below the interface.
    period = 70.0
    model = np.array(
        [[40.0, 6.8, 3.9, 2.8], [80.0, 8.0, 4.6, 3.3], [0.0, 8.0, 4.6, 3.3]]
    )
    phase = disba.PhaseDispersion(*model.T)(np.array([period]), wave="love")
    omega = 2.0 * np.pi / period
    k = omega / phase.velocity[0]
    q = np.sqrt((omega / 3.9) ** 2 - k**2)
    decay = np.sqrt(k**2 - (omega / 4.6) ** 2)
    interface = np.cos(q * 40.0)
    expected = np.array([1.0, interface, interface * np.exp(-80.0 * decay)])
    eig = disba.EigenFunction(*model.T)(period, wave="love")

    np.testing.assert_allclose(eig.uu, expected, rtol=1.0e-5)
    np.testing.assert_allclose(eig.tt[1:], -3.3 * 4.6**2 * decay * eig.uu[1:])
    np.testing.assert_array_equal(eig.depth, [0.0, 40.0, 120.0])


def test_love_fluid_boundary():
    from disba._cps._swegn96 import shup

    model = np.array([[1.0, 5.0, 3.0, 2.7], [0.0, 1.5, 0.0, 1.0]])
    uu, tt, _ = shup(1.0, 0.25, *model.T)
    assert uu[-1] == 1.0
    assert tt[-1] == 0.0


@pytest.mark.parametrize("wave", ["love", "rayleigh"])
def test_eigenfunction_depths(wave):
    model = np.array([[40.0, 6.8, 3.9, 2.8], [0.0, 8.0, 4.6, 3.3]])
    eig = disba.EigenFunction(*model.T)(70.0, wave=wave)
    np.testing.assert_array_equal(eig.depth, [0.0, 40.0])
