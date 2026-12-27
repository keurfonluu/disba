import helpers
import numpy as np
import pytest

import disba


@pytest.mark.parametrize(
    "mode, wave, algorithm, cref",
    [
        (0, "rayleigh", "dunkin", 11.788),
        (0, "rayleigh", "fast-delta", 11.788),
        (1, "rayleigh", "dunkin", 8.032),
        # Fast delta also brackets a root just below the half-space Vs.
        (1, "rayleigh", "fast-delta", 8.842),
        (0, "love", "dunkin", 12.900),
        (1, "love", "dunkin", 7.295),
    ],
)
def test_phase(mode, wave, algorithm, cref):
    velocity_model = helpers.velocity_model(5)
    t = np.logspace(0.0, 1.0, 20)

    pd = disba.PhaseDispersion(*velocity_model, algorithm=algorithm)
    cp = pd(t, mode, wave)

    assert np.allclose(cref, cp.velocity.sum(), atol=0.001)


@pytest.mark.parametrize(
    "mode, wave, algorithm, cref",
    [
        (0, "rayleigh", "dunkin", 10.667),
        (0, "rayleigh", "fast-delta", 10.667),
        (1, "rayleigh", "dunkin", 6.931),
        (1, "rayleigh", "fast-delta", 6.931),
        (0, "love", "dunkin", 11.766),
        (1, "love", "dunkin", 6.255),
    ],
)
def test_group(mode, wave, algorithm, cref):
    velocity_model = helpers.velocity_model(5)
    t = np.logspace(0.0, 1.0, 20)

    gd = disba.GroupDispersion(*velocity_model, algorithm=algorithm)
    cg = gd(t, mode, wave)

    assert np.allclose(cref, cg.velocity.sum(), atol=0.001)


@pytest.mark.parametrize(
    "wave, algorithm, cref",
    [
        ("rayleigh", "dunkin", 11.596),
        ("rayleigh", "fast-delta", 11.596),
        ("love", "dunkin", 14.108),
    ],
)
def test_water_layer(wave, algorithm, cref):
    velocity_model = helpers.velocity_model(5, water_layer=True)
    t = np.logspace(0.0, 1.0, 20)

    pd = disba.PhaseDispersion(*velocity_model, algorithm=algorithm)
    cp = pd(t, wave=wave)

    assert np.allclose(cref, cp.velocity.sum(), atol=0.001)


@pytest.mark.parametrize("n", [1, 2, 4])
def test_fast_delta_homogeneous_halfspace(n):
    # The physical Rayleigh root for a Poisson solid (Vp/Vs = sqrt(3)).
    vs = 3.0
    expected = vs * np.sqrt(2.0 - 2.0 / np.sqrt(3.0))
    periods = np.array([0.5, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0])
    d = np.full(n, 5.0)
    d[-1] = 0.0
    model = d, np.full(n, np.sqrt(3.0) * vs), np.full(n, vs), np.full(n, 2.7)
    curve = disba.PhaseDispersion(*model, algorithm="fast-delta")(periods)

    np.testing.assert_array_equal(curve.period, periods)
    np.testing.assert_allclose(curve.velocity, expected, rtol=2.0e-6)
