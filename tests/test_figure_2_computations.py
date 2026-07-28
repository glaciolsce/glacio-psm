import pickle
import warnings
from pathlib import Path

import numpy as np
import pytest

from glacio_psm.glacio_psm import glacio_psm_1D


def _load_pickled_variables(name: str) -> dict | tuple:
    """Load pickled variables"""
    root = Path(__file__).parent.resolve()
    path = root / "test_data" / name
    with open(path.with_suffix(".pkl"), "rb") as f:
        return pickle.load(f)


def _assert_equal_result(result: tuple, expected: tuple) -> None:
    """Compare each result variable one-by-one for better error messaging"""
    depth, time, d18O, dD, rho = result
    depth_ref, time_ref, d18O_ref, dD_ref, rho_ref = expected
    assert np.allclose(depth, depth_ref)
    assert np.allclose(time, time_ref)
    assert np.allclose(d18O, d18O_ref)
    assert np.allclose(dD, dD_ref)
    assert np.allclose(rho, rho_ref)

    # Also, perform bit-by-bit comparison
    def warn_if_not_array_equal(array, reference) -> None:
        if not np.array_equal(array, reference):
            warnings.warn("Arrays are not bit-equal", UserWarning)

    warn_if_not_array_equal(depth, depth_ref)
    warn_if_not_array_equal(time, time_ref)
    warn_if_not_array_equal(d18O, d18O_ref)
    warn_if_not_array_equal(dD, dD_ref)
    warn_if_not_array_equal(rho, rho_ref)


@pytest.fixture
def t01_input() -> dict:
    return _load_pickled_variables("fig2_01_const_precip_input")


@pytest.fixture
def t01_output() -> tuple:
    return _load_pickled_variables("fig2_01_const_precip_output")


@pytest.fixture
def t02_input() -> dict:
    return _load_pickled_variables("fig2_02_precip_intermitency_input")


@pytest.fixture
def t02_output() -> tuple:
    return _load_pickled_variables("fig2_02_precip_intermitency_output")


@pytest.fixture
def t03_input() -> dict:
    return _load_pickled_variables("fig2_03_stratigraphic_noise_input")


@pytest.fixture
def t03_output() -> tuple:
    return _load_pickled_variables("fig2_03_stratigraphic_noise_output")


@pytest.fixture
def t04_input() -> dict:
    return _load_pickled_variables("fig2_04_densification_input")


@pytest.fixture
def t04_output() -> tuple:
    return _load_pickled_variables("fig2_04_densification_output")


@pytest.fixture
def t05_input() -> dict:
    return _load_pickled_variables("fig2_05_firn_diffusion_input")


@pytest.fixture
def t05_output() -> tuple:
    return _load_pickled_variables("fig2_05_firn_diffusion_output")


def test_t01_const_precip(t01_input, t01_output):
    depth, time, d18O, dD, rho = glacio_psm_1D(**t01_input)
    depth_ref, time_ref, d18O_ref, dD_ref, rho_ref = t01_output
    assert np.allclose(depth, depth_ref)
    assert np.allclose(time, time_ref)
    assert np.allclose(d18O, d18O_ref)
    assert np.allclose(dD, dD_ref)
    assert np.allclose(rho, rho_ref)


def test_t02_precip_intermitency(t02_input, t02_output):
    depth, time, d18O, dD, rho = glacio_psm_1D(**t02_input)
    depth_ref, time_ref, d18O_ref, dD_ref, rho_ref = t02_output
    assert np.allclose(depth, depth_ref)
    assert np.allclose(time, time_ref)
    assert np.allclose(d18O, d18O_ref)
    assert np.allclose(dD, dD_ref)
    assert np.allclose(rho, rho_ref)


def test_t03_stratigraphic_noise(t03_input, t03_output):
    depth, time, d18O, dD, rho = glacio_psm_1D(**t03_input)
    depth_ref, time_ref, d18O_ref, dD_ref, rho_ref = t03_output
    assert np.allclose(depth, depth_ref)
    assert np.allclose(time, time_ref)
    assert np.allclose(d18O, d18O_ref, atol=1e-3)
    assert np.allclose(dD, dD_ref, atol=1e-2)
    assert np.allclose(rho, rho_ref,atol=1e-3)


def test_t04_densification(t04_input, t04_output):
    depth, time, d18O, dD, rho = glacio_psm_1D(**t04_input)
    depth_ref, time_ref, d18O_ref, dD_ref, rho_ref = t04_output
    assert np.allclose(depth, depth_ref)
    assert np.allclose(time, time_ref)
    assert np.allclose(d18O, d18O_ref, atol=1e-2)
    assert np.allclose(dD, dD_ref, atol=1e-2)
    assert np.allclose(rho, rho_ref, atol=1e-3)


def test_t05_firn_diffusion_noise(t05_input, t05_output):
    depth, time, d18O, dD, rho = glacio_psm_1D(**t05_input)
    depth_ref, time_ref, d18O_ref, dD_ref, rho_ref = t05_output
    assert np.allclose(depth, depth_ref)
    assert np.allclose(time, time_ref)
    assert np.allclose(d18O, d18O_ref, atol=1e-3)
    assert np.allclose(dD, dD_ref, atol=1e-2)
    assert np.allclose(rho, rho_ref, atol=1e-3)
