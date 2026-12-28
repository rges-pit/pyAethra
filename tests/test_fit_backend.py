import numpy as np
import pytest

from pyAethra import pspl


def test_unknown_backend():
    with pytest.raises(ValueError, match="Unknown fit_backend"):
        pspl.fit_pspl_candidate([0], [1], [1], fit_backend="typo")


@pytest.mark.parametrize("backend", ["singopt", "singlelensfitter"])
def test_singopt_candidate(backend):
    t = np.linspace(-2, 2, 401)
    flux = 1.5 * pspl.fspl_magnification(t, 0.1, 0.05, 0.8, 0.3) + 0.2
    result = pspl.fit_pspl_candidate(t, flux, np.full_like(t, 0.01),
                                     fit_backend=backend)
    assert result["is_ffp_candidate"] and result["finite_source"]
    assert result["t0_fit_fspl_raw"] == pytest.approx(0.1, abs=1e-3)
    assert result["rho_fit_fspl"] == pytest.approx(0.3, abs=0.01)
    assert result["chi2_red_fspl"] == pytest.approx(result["chi2_fspl"] / (len(t) - 4))
