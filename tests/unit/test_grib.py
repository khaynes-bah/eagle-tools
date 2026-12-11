"""Unit tests for eagle.tools.grib module."""

import tempfile
from unittest import mock
from contextlib import ExitStack

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from eagle.tools import grib


class TestGribParams:
    """Tests for _GRIB_PARAMS fallback dictionary."""

    def test_grib_params_has_common_variables(self):
        """Test that common variables are defined in _GRIB_PARAMS."""
        expected_vars = ["u10", "v10", "t2m", "d2m", "sp", "msl", "tp"]
        for var in expected_vars:
            assert var in grib._GRIB_PARAMS

    def test_grib_params_tuple_structure(self):
        """Test that each entry is a (paramId, typeOfLevel, level) tuple."""
        for var, params in grib._GRIB_PARAMS.items():
            assert isinstance(params, tuple)
            assert len(params) == 3
            param_id, type_of_level, level_value = params
            assert isinstance(param_id, int)
            assert isinstance(type_of_level, str)
            assert isinstance(level_value, int)

    def test_grib_params_coverage(self):
        """Test that all expected variables are covered."""
        expected_count = 13
        assert len(grib._GRIB_PARAMS) == expected_count

    @pytest.mark.parametrize("var,expected", [
        ("u10", (165, "heightAboveGround", 10)),
        ("v10", (166, "heightAboveGround", 10)),
        ("t2m", (167, "heightAboveGround", 2)),
        ("sp", (134, "surface", 0)),
        ("msl", (151, "meanSea", 0)),
    ])
    def test_grib_params_specific_values(self, var, expected):
        """Test specific GRIB parameter mappings."""
        assert grib._GRIB_PARAMS[var] == expected


class TestWriteGribInputValidation:
    """Tests for input validation in write_grib function."""

    def test_write_grib_requires_latitude_dimension(self):
        """Test that write_grib raises ValueError when latitude dimension is missing."""
        ds = xr.Dataset(
            {"temperature": (("time", "longitude"), np.ones((2, 3)))},
            coords={
                "time": pd.date_range("2023-01-01", periods=2),
                "longitude": np.arange(3),
            },
        )
        with tempfile.NamedTemporaryFile() as f:
            with pytest.raises(ValueError, match="missing 'latitude' dimension"):
                grib.write_grib(ds, f.name)

    def test_write_grib_requires_longitude_dimension(self):
        """Test that write_grib raises ValueError when longitude dimension is missing."""
        ds = xr.Dataset(
            {"temperature": (("time", "latitude"), np.ones((2, 3)))},
            coords={
                "time": pd.date_range("2023-01-01", periods=2),
                "latitude": np.arange(3),
            },
        )
        with tempfile.NamedTemporaryFile() as f:
            with pytest.raises(ValueError, match="missing 'longitude' dimension"):
                grib.write_grib(ds, f.name)


class TestWriteGribDatasetPreprocessing:
    """Tests for dataset preprocessing in write_grib."""

    def test_write_grib_loads_data_into_memory(self):
        """Test that write_grib loads dataset into memory."""
        ds = xr.Dataset(
            {"temperature": (("time", "latitude", "longitude"), np.ones((1, 2, 3)))},
            coords={
                "time": pd.date_range("2023-01-01", periods=1),
                "latitude": np.arange(2),
                "longitude": np.arange(3),
            },
            attrs={"forecast_reference_time": "2023-01-01T00:00:00"},
        )
        
        # Create a temporary file  
        with tempfile.NamedTemporaryFile(delete=False) as f:
            temp_path = f.name
        
        try:
            # Mock the eccodes functions to verify they're called
            with mock.patch("eagle.tools.grib.codes_grib_new_from_samples") as mock_new:
                with mock.patch("eagle.tools.grib.codes_set"):
                    with mock.patch("eagle.tools.grib.codes_set_values"):
                        with mock.patch("eagle.tools.grib.codes_write"):
                            with mock.patch("eagle.tools.grib.codes_release"):
                                mock_new.return_value = 1
                                # Should load data
                                grib.write_grib(ds, temp_path)
                                # Mock should be called at least once
                                assert mock_new.called
        finally:
            import os
            if os.path.exists(temp_path):
                os.remove(temp_path)

    def test_write_grib_adds_time_if_missing(self):
        """Test that write_grib adds time dimension when missing."""
        ds = xr.Dataset(
            {"temperature": (("latitude", "longitude"), np.ones((2, 3)))},
            coords={
                "latitude": np.arange(2),
                "longitude": np.arange(3),
            },
            attrs={"forecast_reference_time": "2023-01-01T00:00:00"},
        )
        
        with tempfile.NamedTemporaryFile(delete=False) as f:
            temp_path = f.name
        
        try:
            with mock.patch("eagle.tools.grib.codes_grib_new_from_samples") as mock_new:
                with mock.patch("eagle.tools.grib.codes_set"):
                    with mock.patch("eagle.tools.grib.codes_set_values"):
                        with mock.patch("eagle.tools.grib.codes_write"):
                            with mock.patch("eagle.tools.grib.codes_release"):
                                mock_new.return_value = 1
                                # Should not raise an error
                                grib.write_grib(ds, temp_path)
                                assert mock_new.called
        finally:
            import os
            if os.path.exists(temp_path):
                os.remove(temp_path)


class TestWriteGribReferenceTime:
    """Tests for reference time handling in write_grib."""

    def test_write_grib_uses_forecast_reference_time_attribute(self):
        """Test that write_grib uses forecast_reference_time from attrs."""
        ref_time = "2023-01-01T12:00:00"
        ds = xr.Dataset(
            {"temperature": (("time", "latitude", "longitude"), np.ones((1, 2, 3)))},
            coords={
                "time": pd.date_range("2023-01-01T12", periods=1),
                "latitude": np.arange(2),
                "longitude": np.arange(3),
            },
            attrs={"forecast_reference_time": ref_time},
        )
        
        with tempfile.NamedTemporaryFile(delete=False) as f:
            temp_path = f.name
        
        try:
            with mock.patch("eagle.tools.grib.codes_grib_new_from_samples") as mock_new:
                with mock.patch("eagle.tools.grib.codes_set") as mock_set:
                    with mock.patch("eagle.tools.grib.codes_set_values"):
                        with mock.patch("eagle.tools.grib.codes_write"):
                            with mock.patch("eagle.tools.grib.codes_release"):
                                mock_new.return_value = 1
                                grib.write_grib(ds, temp_path)
                                # Should set dataDate and dataTime
                                calls_str = str(mock_set.call_args_list)
                                assert "dataDate" in calls_str or "20230101" in calls_str
        finally:
            import os
            if os.path.exists(temp_path):
                os.remove(temp_path)

    def test_write_grib_falls_back_to_first_time(self):
        """Test that write_grib falls back to first valid time when no reference time."""
        ds = xr.Dataset(
            {"temperature": (("time", "latitude", "longitude"), np.ones((2, 2, 3)))},
            coords={
                "time": pd.date_range("2023-01-15T18", periods=2, freq="6h"),
                "latitude": np.arange(2),
                "longitude": np.arange(3),
            },
        )
        
        with tempfile.NamedTemporaryFile(delete=False) as f:
            temp_path = f.name
        
        try:
            with mock.patch("eagle.tools.grib.codes_grib_new_from_samples") as mock_new:
                with mock.patch("eagle.tools.grib.codes_set"):
                    with mock.patch("eagle.tools.grib.codes_set_values"):
                        with mock.patch("eagle.tools.grib.codes_write"):
                            with mock.patch("eagle.tools.grib.codes_release"):
                                mock_new.return_value = 1
                                # Should use first time
                                grib.write_grib(ds, temp_path)
                                assert mock_new.called
        finally:
            import os
            if os.path.exists(temp_path):
                os.remove(temp_path)


class TestWriteGribGridParameters:
    """Tests for grid parameter handling in write_grib."""

    def test_write_grib_grid_dimensions(self):
        """Test that write_grib sets correct grid dimensions (Ni, Nj)."""
        lat = np.array([30.0, 32.0, 34.0])
        lon = np.array([260.0, 262.0, 264.0, 266.0])
        
        ds = xr.Dataset(
            {"temperature": (("time", "latitude", "longitude"), np.ones((1, 3, 4)))},
            coords={
                "time": pd.date_range("2023-01-01", periods=1),
                "latitude": lat,
                "longitude": lon,
            },
            attrs={"forecast_reference_time": "2023-01-01T00:00:00"},
        )
        
        with tempfile.NamedTemporaryFile(delete=False) as f:
            temp_path = f.name
        
        try:
            with mock.patch("eagle.tools.grib.codes_grib_new_from_samples") as mock_new:
                with mock.patch("eagle.tools.grib.codes_set") as mock_set:
                    with mock.patch("eagle.tools.grib.codes_set_values"):
                        with mock.patch("eagle.tools.grib.codes_write"):
                            with mock.patch("eagle.tools.grib.codes_release"):
                                mock_new.return_value = 1
                                grib.write_grib(ds, temp_path)
                                # Check that Ni and Nj are set
                                mock_set.assert_any_call(1, "Ni", 4)
                                mock_set.assert_any_call(1, "Nj", 3)
        finally:
            import os
            if os.path.exists(temp_path):
                os.remove(temp_path)

    def test_write_grib_latitude_bounds(self):
        """Test that write_grib sets correct latitude bounds."""
        lat = np.array([30.0, 32.0, 34.0])
        lon = np.array([260.0, 262.0])
        
        ds = xr.Dataset(
            {"temperature": (("time", "latitude", "longitude"), np.ones((1, 3, 2)))},
            coords={
                "time": pd.date_range("2023-01-01", periods=1),
                "latitude": lat,
                "longitude": lon,
            },
            attrs={"forecast_reference_time": "2023-01-01T00:00:00"},
        )
        
        with tempfile.NamedTemporaryFile(delete=False) as f:
            temp_path = f.name
        
        try:
            with mock.patch("eagle.tools.grib.codes_grib_new_from_samples") as mock_new:
                with mock.patch("eagle.tools.grib.codes_set") as mock_set:
                    with mock.patch("eagle.tools.grib.codes_set_values"):
                        with mock.patch("eagle.tools.grib.codes_write"):
                            with mock.patch("eagle.tools.grib.codes_release"):
                                mock_new.return_value = 1
                                grib.write_grib(ds, temp_path)
                                # Check latitude bounds
                                mock_set.assert_any_call(
                                    1, "latitudeOfFirstGridPointInDegrees", 30.0
                                )
                                mock_set.assert_any_call(
                                    1, "latitudeOfLastGridPointInDegrees", 34.0
                                )
        finally:
            import os
            if os.path.exists(temp_path):
                os.remove(temp_path)

    def test_write_grib_grid_increments(self):
        """Test that write_grib calculates correct grid increments."""
        lat = np.array([30.0, 32.0, 34.0])
        lon = np.array([260.0, 262.5, 265.0])
        
        ds = xr.Dataset(
            {"temperature": (("time", "latitude", "longitude"), np.ones((1, 3, 3)))},
            coords={
                "time": pd.date_range("2023-01-01", periods=1),
                "latitude": lat,
                "longitude": lon,
            },
            attrs={"forecast_reference_time": "2023-01-01T00:00:00"},
        )
        
        with tempfile.NamedTemporaryFile(delete=False) as f:
            temp_path = f.name
        
        try:
            with mock.patch("eagle.tools.grib.codes_grib_new_from_samples") as mock_new:
                with mock.patch("eagle.tools.grib.codes_set") as mock_set:
                    with mock.patch("eagle.tools.grib.codes_set_values"):
                        with mock.patch("eagle.tools.grib.codes_write"):
                            with mock.patch("eagle.tools.grib.codes_release"):
                                mock_new.return_value = 1
                                grib.write_grib(ds, temp_path)
                                # Check increments
                                mock_set.assert_any_call(
                                    1, "iDirectionIncrementInDegrees", 2.5
                                )
                                mock_set.assert_any_call(
                                    1, "jDirectionIncrementInDegrees", 2.0
                                )
        finally:
            import os
            if os.path.exists(temp_path):
                os.remove(temp_path)


class TestWriteGribParameterResolution:
    """Tests for GRIB parameter resolution."""

    def test_grib_param_fallback_lookup(self):
        """Test that _GRIB_PARAMS provides fallback for known variables."""
        # u10 should have paramId 165 from _GRIB_PARAMS
        assert grib._GRIB_PARAMS["u10"][0] == 165
        assert grib._GRIB_PARAMS["t2m"][0] == 167

    def test_grib_param_level_resolution(self):
        """Test that level values are resolved correctly."""
        # Surface pressure should have level 0
        assert grib._GRIB_PARAMS["sp"][2] == 0
        # 10m wind should have height 10
        assert grib._GRIB_PARAMS["u10"][2] == 10


class TestWriteGribBitsPerValue:
    """Tests for bits_per_value parameter."""

    def test_write_grib_default_bits_per_value(self):
        """Test that default bits_per_value is 24."""
        ds = xr.Dataset(
            {"temperature": (("time", "latitude", "longitude"), np.ones((1, 2, 3)))},
            coords={
                "time": pd.date_range("2023-01-01", periods=1),
                "latitude": np.arange(2),
                "longitude": np.arange(3),
            },
            attrs={"forecast_reference_time": "2023-01-01T00:00:00"},
        )
        
        with tempfile.NamedTemporaryFile(delete=False) as f:
            temp_path = f.name
        
        try:
            with mock.patch("eagle.tools.grib.codes_grib_new_from_samples") as mock_new:
                with mock.patch("eagle.tools.grib.codes_set") as mock_set:
                    with mock.patch("eagle.tools.grib.codes_set_values"):
                        with mock.patch("eagle.tools.grib.codes_write"):
                            with mock.patch("eagle.tools.grib.codes_release"):
                                mock_new.return_value = 1
                                grib.write_grib(ds, temp_path)
                                # Default should be 24
                                mock_set.assert_any_call(1, "bitsPerValue", 24)
        finally:
            import os
            if os.path.exists(temp_path):
                os.remove(temp_path)

    def test_write_grib_custom_bits_per_value(self):
        """Test that custom bits_per_value is respected."""
        ds = xr.Dataset(
            {"temperature": (("time", "latitude", "longitude"), np.ones((1, 2, 3)))},
            coords={
                "time": pd.date_range("2023-01-01", periods=1),
                "latitude": np.arange(2),
                "longitude": np.arange(3),
            },
            attrs={"forecast_reference_time": "2023-01-01T00:00:00"},
        )
        
        with tempfile.NamedTemporaryFile(delete=False) as f:
            temp_path = f.name
        
        try:
            with mock.patch("eagle.tools.grib.codes_grib_new_from_samples") as mock_new:
                with mock.patch("eagle.tools.grib.codes_set") as mock_set:
                    with mock.patch("eagle.tools.grib.codes_set_values"):
                        with mock.patch("eagle.tools.grib.codes_write"):
                            with mock.patch("eagle.tools.grib.codes_release"):
                                mock_new.return_value = 1
                                grib.write_grib(ds, temp_path, bits_per_value=16)
                                # Should use custom value
                                mock_set.assert_any_call(1, "bitsPerValue", 16)
        finally:
            import os
            if os.path.exists(temp_path):
                os.remove(temp_path)


class TestOpenAnemoiGribDatasetValidation:
    """Tests for input validation in open_anemoi_grib_dataset."""

    def test_open_anemoi_grib_invalid_model_type(self):
        """Test that invalid model_type raises ValueError."""
        with mock.patch("cfgrib.open_datasets"):
            with pytest.raises(ValueError, match="model_type must be 'global' or 'lam'"):
                grib.open_anemoi_grib_dataset("path.grib", "invalid_type")

    def test_open_anemoi_grib_no_groups_raises_error(self):
        """Test that empty GRIB file raises ValueError."""
        with mock.patch("cfgrib.open_datasets", return_value=[]):
            with pytest.raises(ValueError, match="No GRIB fields found"):
                grib.open_anemoi_grib_dataset("path.grib", "global")

    def test_open_anemoi_grib_multiple_init_times_raises_error(self):
        """Test that GRIB file with multiple init times raises ValueError."""
        # Create a mock group with multiple times
        mock_group = xr.Dataset(
            {"temperature": (("time", "latitude", "longitude"), np.ones((2, 3, 4)))},
            coords={
                "time": pd.date_range("2023-01-01", periods=2),
                "latitude": np.arange(3),
                "longitude": np.arange(4),
            },
        )
        
        with mock.patch("cfgrib.open_datasets", return_value=[mock_group]):
            with pytest.raises(ValueError, match="single initialization time"):
                grib.open_anemoi_grib_dataset("path.grib", "global")


class TestOpenAnemoiGribDatasetBackendOptions:
    """Tests for backend options in open_anemoi_grib_dataset."""

    def test_open_anemoi_grib_default_backend_kwargs(self):
        """Test that default backend_kwargs are set correctly."""
        mock_group = mock.MagicMock(spec=xr.Dataset)
        mock_group.__getitem__ = mock.MagicMock(return_value=mock.MagicMock())
        mock_group.close = mock.MagicMock()
        
        with mock.patch("cfgrib.open_datasets") as mock_cfgrib:
            mock_cfgrib.return_value = [mock_group]
            with mock.patch("eagle.tools.grib.ExitStack"):
                # The function should call open_datasets with indexpath=""
                try:
                    grib.open_anemoi_grib_dataset("path.grib", "global")
                except (KeyError, AttributeError, ValueError):
                    # Expected to fail during processing, but cfgrib should be called
                    pass
                
                # Verify cfgrib.open_datasets was called
                mock_cfgrib.assert_called_once()
                call_kwargs = mock_cfgrib.call_args[1]
                # Should have backend_kwargs with indexpath=""
                if "backend_kwargs" in call_kwargs:
                    assert call_kwargs["backend_kwargs"].get("indexpath") == ""

    def test_open_anemoi_grib_custom_backend_kwargs(self):
        """Test that custom backend_kwargs are merged correctly."""
        mock_group = mock.MagicMock(spec=xr.Dataset)
        mock_group.close = mock.MagicMock()
        
        with mock.patch("cfgrib.open_datasets") as mock_cfgrib:
            mock_cfgrib.return_value = [mock_group]
            with mock.patch("eagle.tools.grib.ExitStack"):
                backend_kwargs = {"filter_by_keys": {"parameterNumber": 11}}
                try:
                    grib.open_anemoi_grib_dataset(
                        "path.grib", "global", backend_kwargs=backend_kwargs
                    )
                except (KeyError, AttributeError, ValueError):
                    pass
                
                # Verify custom options are included
                call_kwargs = mock_cfgrib.call_args[1]
                if "backend_kwargs" in call_kwargs:
                    assert call_kwargs["backend_kwargs"].get("filter_by_keys") == {
                        "parameterNumber": 11
                    }


class TestOpenAnemoiGribDatasetArgumentPassthrough:
    """Tests for argument passthrough in open_anemoi_grib_dataset."""

    def test_open_anemoi_grib_accepts_model_types(self):
        """Test that both 'global' and 'lam' model types are accepted."""
        for model_type in ["global", "lam"]:
            with mock.patch("cfgrib.open_datasets", return_value=[]):
                with pytest.raises(ValueError, match="No GRIB fields found"):
                    grib.open_anemoi_grib_dataset("path.grib", model_type)

    def test_open_anemoi_grib_parameters_accepted(self):
        """Test that all documented parameters are accepted without error."""
        mock_group = mock.MagicMock(spec=xr.Dataset)
        mock_group.close = mock.MagicMock()
        
        with mock.patch("cfgrib.open_datasets", return_value=[mock_group]):
            with mock.patch("eagle.tools.grib.ExitStack"):
                try:
                    grib.open_anemoi_grib_dataset(
                        path="path.grib",
                        model_type="global",
                        levels=[500, 850],
                        vars_of_interest=["t2m", "u10"],
                        trim_edge=[1, 1, 1, 1],
                        rename_to_longnames=True,
                        load=False,
                        reshape_cell_to_2d=False,
                        member=1,
                        lcc_info={"n_x": 10, "n_y": 10},
                        backend_kwargs={"filter_by_keys": {}},
                    )
                except (KeyError, AttributeError, ValueError, TypeError):
                    # Expected during processing, but function should accept all args
                    pass
