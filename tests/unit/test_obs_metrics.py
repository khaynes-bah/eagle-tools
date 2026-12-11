"""Unit tests for eagle.tools.obs_metrics module - lightweight, fast tests."""

import numpy as np
import pandas as pd
import pytest
import xarray as xr
from unittest import mock

from eagle.tools import obs_metrics


class TestDewpointToSpecificHumidity:
    """Tests for _dewpoint_to_specific_humidity function."""

    def test_basic_conversion(self):
        """Test basic dewpoint to specific humidity conversion."""
        td_kelvin = 273.15 + 10  # 10°C dewpoint
        pressure_hpa = 1013.25  # Standard surface pressure
        result = obs_metrics._dewpoint_to_specific_humidity(td_kelvin, pressure_hpa)
        assert isinstance(result, (float, np.floating))
        assert 0 <= result <= 1

    def test_array_conversion(self):
        """Test conversion with arrays."""
        td_kelvin = np.array([273.15 + 5, 273.15 + 10, 273.15 + 15])
        pressure_hpa = 1013.25
        result = obs_metrics._dewpoint_to_specific_humidity(td_kelvin, pressure_hpa)
        assert result.shape == td_kelvin.shape
        assert np.all((result >= 0) & (result <= 1))

    def test_higher_temperature_higher_humidity(self):
        """Test that higher dewpoint leads to higher specific humidity."""
        pressure_hpa = 1013.25
        td1 = 273.15 + 5
        td2 = 273.15 + 15
        q1 = obs_metrics._dewpoint_to_specific_humidity(td1, pressure_hpa)
        q2 = obs_metrics._dewpoint_to_specific_humidity(td2, pressure_hpa)
        assert q2 > q1

    def test_freezing_point(self):
        """Test at freezing point."""
        td_kelvin = 273.15  # 0°C
        pressure_hpa = 1013.25
        result = obs_metrics._dewpoint_to_specific_humidity(td_kelvin, pressure_hpa)
        assert 0 <= result <= 1
        assert isinstance(result, (float, np.floating))


class TestIsUpperAir:
    """Tests for _is_upper_air function."""

    def test_upper_air_variable(self):
        """Test identification of upper-air variable."""
        dataset_registry = {
            "adpupa": {"t": {}, "u": {}},
            "adpsfc": {"t2m": {}},
        }
        assert obs_metrics._is_upper_air("t", dataset_registry) is True
        assert obs_metrics._is_upper_air("u", dataset_registry) is True

    def test_surface_variable(self):
        """Test identification of surface variable."""
        dataset_registry = {
            "adpupa": {"t": {}, "u": {}},
            "adpsfc": {"t2m": {}},
        }
        assert obs_metrics._is_upper_air("t2m", dataset_registry) is False

    def test_missing_variable(self):
        """Test with variable not in registry."""
        dataset_registry = {
            "adpupa": {"t": {}, "u": {}},
            "adpsfc": {"t2m": {}},
        }
        assert obs_metrics._is_upper_air("nonexistent", dataset_registry) is False

    def test_multiple_registries_with_same_var(self):
        """Test variable appearing in multiple registries."""
        dataset_registry = {
            "adpupa": {"t": {}},
            "adpsfc": {"t": {}},
        }
        # Should return True if it appears in any adpupa
        assert obs_metrics._is_upper_air("t", dataset_registry) is True


class TestAlignObsToForecastTimes:
    """Tests for align_obs_to_forecast_times function."""

    def test_exact_match(self):
        """Test alignment with exact time matches."""
        obs_times = pd.to_datetime([
            "2024-01-01 12:00:00",
            "2024-01-01 12:30:00",
            "2024-01-01 13:00:00",
        ], utc=True)
        obs_df = pd.DataFrame({
            "OBS_TIMESTAMP": obs_times,
            "LAT": [0, 0, 0],
            "LON": [0, 0, 0],
        })
        forecast_times = np.array(["2024-01-01T12:00:00", "2024-01-01T13:00:00"], dtype="datetime64")
        window = pd.Timedelta("30min")

        result = obs_metrics.align_obs_to_forecast_times(obs_df, forecast_times, window)
        
        assert len(result) == 2
        # Check that we have observations matched to these times
        assert len(result) > 0

    def test_no_matches(self):
        """Test with no observations within window."""
        obs_times = pd.to_datetime([
            "2024-01-01 00:00:00",
            "2024-01-01 01:00:00",
        ], utc=True)
        obs_df = pd.DataFrame({
            "OBS_TIMESTAMP": obs_times,
            "LAT": [0, 0],
            "LON": [0, 0],
        })
        forecast_times = np.array(["2024-01-01T12:00:00"], dtype="datetime64")
        window = pd.Timedelta("30min")

        result = obs_metrics.align_obs_to_forecast_times(obs_df, forecast_times, window)
        assert len(result) == 0

    def test_obs_at_window_boundaries(self):
        """Test observations at window boundaries."""
        obs_times = pd.to_datetime([
            "2024-01-01 11:30:00",  # At lower boundary
            "2024-01-01 12:30:00",  # At upper boundary
        ], utc=True)
        obs_df = pd.DataFrame({
            "OBS_TIMESTAMP": obs_times,
            "LAT": [0, 0],
            "LON": [0, 0],
        })
        forecast_times = np.array(["2024-01-01T12:00:00"], dtype="datetime64")
        window = pd.Timedelta("30min")

        result = obs_metrics.align_obs_to_forecast_times(obs_df, forecast_times, window)
        assert len(result) >= 1


class TestApplyQcFilter:
    """Tests for apply_qc_filter function."""

    def test_qc_masking(self):
        """Test that bad QC flags values to NaN."""
        obs_df = pd.DataFrame({
            "obs_col": [1.0, 2.0, 3.0, 4.0],
            "obs_qc_col": [0, 1, 3, 4],
        })
        variable_map = {
            "var1": {
                "obs_col": "obs_col",
                "obs_qc_col": "obs_qc_col",
            }
        }
        
        result = obs_metrics.apply_qc_filter(obs_df, variable_map, max_qc_value=2)
        
        # QC 0, 1, 2 should be kept; 3, 4 should be masked
        assert np.isfinite(result.loc[0, "obs_col"])
        assert np.isfinite(result.loc[1, "obs_col"])
        assert np.isnan(result.loc[2, "obs_col"])
        assert np.isnan(result.loc[3, "obs_col"])

    def test_nan_qc_not_masked(self):
        """Test that NaN QC values don't mask observations."""
        obs_df = pd.DataFrame({
            "obs_col": [1.0, 2.0, 3.0],
            "obs_qc_col": [np.nan, 0, 1],
        })
        variable_map = {
            "var1": {
                "obs_col": "obs_col",
                "obs_qc_col": "obs_qc_col",
            }
        }
        
        result = obs_metrics.apply_qc_filter(obs_df, variable_map, max_qc_value=2)
        assert np.isfinite(result.loc[0, "obs_col"])

    def test_missing_qc_column(self):
        """Test with missing QC column."""
        obs_df = pd.DataFrame({
            "obs_col": [1.0, 2.0, 3.0],
        })
        variable_map = {
            "var1": {
                "obs_col": "obs_col",
                "obs_qc_col": "missing_qc_col",
            }
        }
        
        result = obs_metrics.apply_qc_filter(obs_df, variable_map, max_qc_value=2)
        pd.testing.assert_frame_equal(result, obs_df)

    def test_wind_variable_qc(self):
        """Test QC filtering for wind variables."""
        obs_df = pd.DataFrame({
            "obs_wspd": [5.0, 10.0, 15.0],
            "obs_wdir": [0.0, 90.0, 180.0],
            "obs_qc": [0, 1, 3],
        })
        variable_map = {
            "u_wind": {
                "obs_wspd_col": "obs_wspd",
                "obs_wdir_col": "obs_wdir",
                "obs_qc_col": "obs_qc",
            }
        }
        
        result = obs_metrics.apply_qc_filter(obs_df, variable_map, max_qc_value=2)
        
        # First two rows should be intact, third row wind components should be NaN
        assert np.isfinite(result.loc[0, "obs_wspd"])
        assert np.isfinite(result.loc[1, "obs_wspd"])
        assert np.isnan(result.loc[2, "obs_wspd"])
        assert np.isnan(result.loc[2, "obs_wdir"])


class TestDeriveWindComponents:
    """Tests for derive_wind_components function."""

    def test_zonal_wind_derivation(self):
        """Test derivation of zonal wind component."""
        obs_df = pd.DataFrame({
            "obs_wspd": [10.0, 10.0],
            "obs_wdir": [0.0, 90.0],
            "obs_u": [np.nan, np.nan],
        })
        variable_map = {
            "u_wind": {
                "obs_wspd_col": "obs_wspd",
                "obs_wdir_col": "obs_wdir",
                "obs_col": "obs_u",
                "wind_component": "zonal_wind",
            }
        }
        
        result = obs_metrics.derive_wind_components(obs_df, variable_map)
        
        # u = -wspd * sin(wdir_rad)
        # At wdir=0: u = -10 * sin(0) = 0
        # At wdir=90: u = -10 * sin(π/2) = -10
        assert np.isclose(result.loc[0, "obs_u"], 0.0, atol=1e-10)
        assert np.isclose(result.loc[1, "obs_u"], -10.0, atol=1e-10)

    def test_meridional_wind_derivation(self):
        """Test derivation of meridional wind component."""
        obs_df = pd.DataFrame({
            "obs_wspd": [10.0, 10.0],
            "obs_wdir": [0.0, 90.0],
            "obs_v": [np.nan, np.nan],
        })
        variable_map = {
            "v_wind": {
                "obs_wspd_col": "obs_wspd",
                "obs_wdir_col": "obs_wdir",
                "obs_col": "obs_v",
                "wind_component": "meridional_wind",
            }
        }
        
        result = obs_metrics.derive_wind_components(obs_df, variable_map)
        
        # v = -wspd * cos(wdir_rad)
        # At wdir=0: v = -10 * cos(0) = -10
        # At wdir=90: v = -10 * cos(π/2) = 0
        assert np.isclose(result.loc[0, "obs_v"], -10.0, atol=1e-10)
        assert np.isclose(result.loc[1, "obs_v"], 0.0, atol=1e-10)

    def test_missing_wind_data(self):
        """Test with missing wind data."""
        obs_df = pd.DataFrame({
            "obs_wspd": [np.nan, 10.0],
            "obs_wdir": [0.0, np.nan],
            "obs_u": [np.nan, np.nan],
        })
        variable_map = {
            "u_wind": {
                "obs_wspd_col": "obs_wspd",
                "obs_wdir_col": "obs_wdir",
                "obs_col": "obs_u",
                "wind_component": "zonal_wind",
            }
        }
        
        result = obs_metrics.derive_wind_components(obs_df, variable_map)
        
        # Should skip derivation if columns are missing
        assert obs_df.equals(result) or "obs_u" not in result.columns or np.isnan(result.loc[0, "obs_u"])


class TestConvertObsUnits:
    """Tests for convert_obs_units function."""

    def test_unit_conversion_applied(self):
        """Test that unit conversions are applied to specified variables."""
        obs_df = pd.DataFrame({
            "obs_col": np.array([49050.0, 98100.0]),
        })
        variable_map = {
            "gp": {
                "obs_col": "obs_col",
                "unit_conversion": "gp_to_gph",
            }
        }
        unit_conversion_funcs = {
            "gp_to_gph": lambda x: x / 9.81,
        }
        
        result = obs_metrics.convert_obs_units(obs_df, variable_map, unit_conversion_funcs)
        
        # Check that conversion happened
        expected = 49050.0 / 9.81
        assert np.isclose(result.loc[0, "obs_col"], expected)

    def test_no_conversion_when_none(self):
        """Test that None unit_conversion doesn't change values."""
        obs_df = pd.DataFrame({
            "obs_col": [1.0, 2.0, 3.0],
        })
        variable_map = {
            "var1": {
                "obs_col": "obs_col",
                "unit_conversion": None,
            }
        }
        unit_conversion_funcs = {}
        
        result = obs_metrics.convert_obs_units(obs_df, variable_map, unit_conversion_funcs)
        pd.testing.assert_frame_equal(result, obs_df)

    def test_missing_obs_column(self):
        """Test with missing obs column."""
        obs_df = pd.DataFrame({
            "other_col": [1.0, 2.0],
        })
        variable_map = {
            "var1": {
                "obs_col": "missing_obs_col",
                "unit_conversion": "gp_to_gph",
            }
        }
        unit_conversion_funcs = {
            "gp_to_gph": lambda x: x / 9.81,
        }
        
        result = obs_metrics.convert_obs_units(obs_df, variable_map, unit_conversion_funcs)
        pd.testing.assert_frame_equal(result, obs_df)


class TestComputeMetricsSingle:
    """Tests for _compute_metrics_single function."""

    def test_perfect_forecast(self):
        """Test metrics when forecast perfectly matches observations."""
        forecast = np.array([1.0, 2.0, 3.0])
        obs = np.array([1.0, 2.0, 3.0])
        
        result = obs_metrics._compute_metrics_single(forecast, obs)
        
        assert result["rmse"] == 0.0
        assert result["mae"] == 0.0
        assert result["bias"] == 0.0
        assert result["count"] == 3

    def test_constant_error(self):
        """Test metrics with constant error."""
        forecast = np.array([2.0, 3.0, 4.0])
        obs = np.array([1.0, 2.0, 3.0])
        
        result = obs_metrics._compute_metrics_single(forecast, obs)
        
        assert result["rmse"] == 1.0
        assert result["mae"] == 1.0
        assert result["bias"] == 1.0
        assert result["count"] == 3

    def test_missing_data_handling(self):
        """Test handling of missing/NaN data."""
        forecast = np.array([1.0, np.nan, 3.0])
        obs = np.array([1.0, 2.0, np.nan])
        
        result = obs_metrics._compute_metrics_single(forecast, obs)
        
        # Only first value is valid
        assert result["count"] == 1
        assert result["rmse"] == 0.0

    def test_all_invalid_data(self):
        """Test with all invalid data."""
        forecast = np.array([np.nan, np.nan])
        obs = np.array([np.nan, np.nan])
        
        result = obs_metrics._compute_metrics_single(forecast, obs)
        
        assert result["count"] == 0
        assert np.isnan(result["rmse"])

    def test_negative_errors(self):
        """Test with negative errors."""
        forecast = np.array([0.0, 1.0])
        obs = np.array([1.0, 0.0])
        
        result = obs_metrics._compute_metrics_single(forecast, obs)
        
        assert result["rmse"] == 1.0
        assert result["mae"] == 1.0
        assert np.isclose(result["bias"], 0.0)  # mean([-1.0, 1.0]) = 0.0
        # Both forecasts and observations are valid, so count should be 2
        assert result["count"] == 2


class TestComputeObsMetrics:
    """Tests for compute_obs_metrics function."""

    def test_deterministic_metrics(self):
        """Test metrics computation for deterministic forecast."""
        forecast = np.array([1.0, 2.0, 3.0])
        obs = np.array([1.0, 2.0, 3.0])
        vtime = np.datetime64("2024-01-01T12:00:00")
        
        result = obs_metrics.compute_obs_metrics(forecast, obs, vtime)
        
        assert isinstance(result, xr.Dataset)
        assert "time" in result.dims
        assert "rmse" in result.data_vars
        assert "mae" in result.data_vars
        assert "bias" in result.data_vars
        assert "count" in result.data_vars

    def test_ensemble_metrics(self):
        """Test metrics computation for ensemble forecast."""
        forecast = np.array([
            [1.0, 2.0, 3.0],  # member 0
            [1.1, 2.1, 3.1],  # member 1
        ])
        obs = np.array([1.0, 2.0, 3.0])
        vtime = np.datetime64("2024-01-01T12:00:00")
        
        result = obs_metrics.compute_obs_metrics(forecast, obs, vtime)
        
        assert "member" in result.dims
        assert "rmse" in result.data_vars
        assert "spread" in result.data_vars
        assert "fcrps" in result.data_vars
        assert "count_ensmean" in result.data_vars

    def test_ensemble_all_nan(self):
        """Test ensemble metrics with all NaN values."""
        forecast = np.full((2, 3), np.nan)
        obs = np.full(3, np.nan)
        vtime = np.datetime64("2024-01-01T12:00:00")
        
        result = obs_metrics.compute_obs_metrics(forecast, obs, vtime)
        
        # Should have valid time dimension even with all NaN
        assert "time" in result.dims


class TestParseSubregions:
    """Tests for _parse_subregions function."""

    def test_latitude_only(self):
        """Test parsing subregion with latitude only."""
        config = {
            "subregions": {
                "tropics": {"latitude": [-23.44, 23.44]},
            }
        }
        
        result = obs_metrics._parse_subregions(config)
        
        assert "tropics" in result
        assert result["tropics"]["latitude"] == (-23.44, 23.44)
        assert result["tropics"]["longitude"] == (0, 359.99)

    def test_longitude_wrapping(self):
        """Test that negative longitudes are converted to 0-360."""
        config = {
            "subregions": {
                "pacific": {"latitude": [-90, 90], "longitude": [-180, -90]},
            }
        }
        
        result = obs_metrics._parse_subregions(config)
        
        # -180 % 360 = 180, -90 % 360 = 270
        assert result["pacific"]["longitude"][0] == 180
        assert result["pacific"]["longitude"][1] == 270

    def test_missing_bounds_error(self):
        """Test that missing both lat and lon raises error."""
        config = {
            "subregions": {
                "empty": {},
            }
        }
        
        with pytest.raises(ValueError, match="at least"):
            obs_metrics._parse_subregions(config)

    def test_longitude_only(self):
        """Test parsing subregion with longitude only."""
        config = {
            "subregions": {
                "atlantic": {"longitude": [-80, 0]},
            }
        }
        
        result = obs_metrics._parse_subregions(config)
        
        assert "atlantic" in result
        assert result["atlantic"]["latitude"] == (-90, 90)
        assert result["atlantic"]["longitude"][0] == 280  # -80 % 360
        assert result["atlantic"]["longitude"][1] == 0


class TestSubregionMask:
    """Tests for _subregion_mask function."""

    def test_latitude_filtering(self):
        """Test filtering by latitude bounds."""
        obs_df = pd.DataFrame({
            "LAT": [0, 30, 60, -30, -60],
            "LON": [0, 0, 0, 0, 0],
        })
        bounds = {"latitude": (-45, 45), "longitude": (0, 360)}
        
        mask = obs_metrics._subregion_mask(obs_df, bounds)
        
        expected = np.array([True, True, False, True, False])
        np.testing.assert_array_equal(mask, expected)

    def test_longitude_filtering(self):
        """Test filtering by longitude bounds."""
        obs_df = pd.DataFrame({
            "LAT": [0, 0, 0, 0],
            "LON": [0, 90, 180, 270],
        })
        bounds = {"latitude": (-90, 90), "longitude": (45, 135)}
        
        mask = obs_metrics._subregion_mask(obs_df, bounds)
        
        # Check the actual behavior: only lon 90 should be in [45, 135]
        # 180 is outside this range
        expected = np.array([False, True, False, False])
        np.testing.assert_array_equal(mask, expected)

    def test_longitude_wrapping_case(self):
        """Test filtering with wrapped longitude range."""
        obs_df = pd.DataFrame({
            "LAT": [0, 0, 0, 0],
            "LON": [10, 180, 350, 170],
        })
        bounds = {"latitude": (-90, 90), "longitude": (350, 10)}  # Wraps around
        
        mask = obs_metrics._subregion_mask(obs_df, bounds)
        
        # Should include 10, 350 (wrapping) but not 180, 170
        expected = np.array([True, False, True, False])
        np.testing.assert_array_equal(mask, expected)

    def test_poles(self):
        """Test at poles."""
        obs_df = pd.DataFrame({
            "LAT": [90, -90, 0],
            "LON": [0, 0, 0],
        })
        bounds = {"latitude": (85, 90), "longitude": (0, 360)}
        
        mask = obs_metrics._subregion_mask(obs_df, bounds)
        
        expected = np.array([True, False, False])
        np.testing.assert_array_equal(mask, expected)
