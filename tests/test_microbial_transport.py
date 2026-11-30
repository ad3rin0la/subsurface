import numpy as np
import pytest

from n2bio.transport.microbial import simulate_microbial_transport_3d


def _simulate(**overrides):
    settings = {
        "nx": 4,
        "ny": 3,
        "nz": 2,
        "length_x_m": 4.0,
        "length_y_m": 3.0,
        "length_z_m": 2.0,
        "porosity": 0.2,
        "water_saturation": 0.8,
        "inoculum_concentration_g_L": 0.01,
        "injection_duration_h": 8.0,
        "duration_h": 8.0,
        "dt_h": 0.5,
        "darcy_velocity_x_m_per_h": 0.1,
        "attachment_rate_h": 0.05,
        "detachment_rate_h": 0.0,
        "growth_rate_h": 0.0,
        "decay_rate_h": 0.0,
        "dispersion_m2_per_h": 0.0,
        "biomass_threshold_g_L": 1.0e-8,
        "n_snapshots": 3,
    }
    settings.update(overrides)
    return simulate_microbial_transport_3d(**settings)


def test_inoculum_transports_and_attaches_through_3d_grid():
    result = _simulate()
    final = result["snapshots"][-1]
    mobile = np.asarray(final["mobile_biomass_g_L"])
    attached = np.asarray(final["attached_biomass_g_L"])

    assert mobile.shape == (2, 3, 4)
    assert attached.shape == (2, 3, 4)
    assert mobile[:, :, -1].max() > 0
    assert attached.sum() > 0
    assert result["grid"]["shape_zyx"] == [2, 3, 4]
    assert 0 < result["metrics"]["biological_sweep_efficiency"] <= 1


def test_no_inoculum_produces_no_colonized_pore_volume():
    result = _simulate(inoculum_concentration_g_L=0.0)

    assert result["metrics"]["colonized_pore_volume_m3"] == 0.0
    assert result["metrics"]["biological_sweep_efficiency"] == 0.0


def test_inoculum_moves_across_y_and_z_axes():
    result = _simulate(
        darcy_velocity_y_m_per_h=0.05,
        darcy_velocity_z_m_per_h=0.05,
    )
    mobile = np.asarray(result["snapshots"][-1]["mobile_biomass_g_L"])

    assert mobile[-1, -1, -1] > 0
    assert mobile[:, :, -1].max() > 0


def test_wag_and_foam_proxy_are_reported_and_change_transport():
    continuous = _simulate()
    wag_foam = _simulate(
        injection_mode="wag",
        wag_cycle_h=4.0,
        wag_water_fraction=0.5,
        foam_mobility_reduction_factor=10.0,
    )

    assert wag_foam["metrics"]["injection_mode"] == "wag"
    assert wag_foam["metrics"]["foam_mobility_reduction_factor"] == 10.0
    assert (
        wag_foam["snapshots"][-1]["mobile_biomass_g_L"]
        != continuous["snapshots"][-1]["mobile_biomass_g_L"]
    )


@pytest.mark.parametrize(
    "overrides",
    [
        {"nx": 1},
        {"porosity": 0.0},
        {"water_saturation": 1.1},
        {"darcy_velocity_x_m_per_h": -1.0},
        {"injection_mode": "gas"},
        {"foam_mobility_reduction_factor": 0.5},
    ],
)
def test_invalid_transport_inputs_are_rejected(overrides):
    with pytest.raises(ValueError):
        _simulate(**overrides)
