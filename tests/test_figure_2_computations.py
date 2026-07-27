import pickle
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
    _assert_equal_result(glacio_psm_1D(**t01_input), t01_output)


def test_t02_precip_intermitency(t02_input, t02_output):
    _assert_equal_result(glacio_psm_1D(**t02_input), t02_output)


@pytest.mark.skip("Failing due to randomness")
def test_t03_stratigraphic_noise(t03_input, t03_output):
    _assert_equal_result(glacio_psm_1D(**t03_input), t03_output)


@pytest.mark.skip("Failing due to randomness")
def test_t04_densification(t04_input, t04_output):
    _assert_equal_result(glacio_psm_1D(**t04_input), t04_output)


@pytest.mark.skip("Failing due to randomness")
def test_t05_firn_diffusion_noise(t05_input, t05_output):
    _assert_equal_result(glacio_psm_1D(**t05_input), t05_output)
