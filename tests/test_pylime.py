from pathlib import Path

import pytest
import numpy as np

from torch_chroma_dataset import pylime


CFG = Path(__file__).parent / 'data' / 'su3_4x4x4x8.lime'
L, LT, ND, NC = 4, 8, 4, 3  # dimensions of test config


# Per-plane plaquettes that Chroma recorded for this config
# (`purgaug` test run, 4x4x4x8, anisotropic Wilson action, t = direction 3).
CHROMA_PLAQ = {
    (0, 1): 0.583026300388156,
    (0, 2): 0.579995926028156,
    (1, 2): 0.568557683943557,
    (0, 3): 0.824327333364636,
    (1, 3): 0.814449112163857,
    (2, 3): 0.816983505773048,
}


@pytest.fixture(scope='module')
def U():
    return pylime.load_config(CFG, L=L, LT=LT, Nd=ND, Nc=NC)


def plane_plaquette(U, mu, nu):
    P = (U[mu] @ np.roll(U[nu], -1, axis=mu)
         @ pylime.adjoint(np.roll(U[mu], -1, axis=nu)) @ pylime.adjoint(U[nu]))
    return pylime.trace(P).real.mean() / U.shape[-1]


def test_load_config_shape(U):
    assert U.shape == (ND, L, L, L, LT, NC, NC)


@pytest.mark.parametrize('mu, nu', list(CHROMA_PLAQ))
def test_load_config_matches_chroma_plaquettes(U, mu, nu):
    lime_plaq = plane_plaquette(U, mu, nu)
    chroma_plaq = CHROMA_PLAQ[(mu, nu)]
    np.testing.assert_allclose(lime_plaq, chroma_plaq, rtol=0, atol=1e-6)
