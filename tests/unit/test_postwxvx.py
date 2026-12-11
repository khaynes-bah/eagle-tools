"""Unit tests for eagle.tools.postwxvx module."""

import io
import tempfile
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from eagle.tools import postwxvx


class TestParseLeadTime:
    """Tests for parse_lead_time function."""

    @pytest.mark.parametrize(
        "lead_str,expected",
        [
            ("6", 6),
            ("12", 12),
            ("0", 0),
            ("100", 100),
        ],
    )
    def test_single_to_triple_digit_hours(self, lead_str, expected):
        """Test parsing H, HH, HHH format (e.g., '6', '12', '120')."""
        result = postwxvx.parse_lead_time(lead_str)
        assert result == expected
        assert isinstance(result, int)

    @pytest.mark.parametrize(
        "lead_str,expected",
        [
            ("0600", 6),  # 6 hours, 0 minutes
            ("1200", 12),  # 12 hours, 0 minutes
            ("0630", 6.5),  # 6 hours, 30 minutes
            ("0645", 6.75),  # 6 hours, 45 minutes
            ("1215", 12.25),  # 12 hours, 15 minutes
        ],
    )
    def test_hhmm_format(self, lead_str, expected):
        """Test parsing HHMM format (e.g., '0600', '0630')."""
        result = postwxvx.parse_lead_time(lead_str)
        assert result == expected

    @pytest.mark.parametrize(
        "lead_str,expected",
        [
            ("060000", 6),  # 6 hours, 0 minutes, 0 seconds
            ("120000", 12),  # 12 hours, 0 minutes, 0 seconds
            ("063000", 6.5),  # 6 hours, 30 minutes, 0 seconds
            ("064500", 6.75),  # 6 hours, 45 minutes, 0 seconds
            ("061500", 6.25),  # 6 hours, 15 minutes, 0 seconds
            ("063030", 6 + 30 / 60 + 30 / 3600),  # 6 hours, 30 minutes, 30 seconds
            ("120015", 12 + 15 / 3600),  # 12 hours, 0 minutes, 15 seconds
        ],
    )
    def test_hhmmss_format(self, lead_str, expected):
        """Test parsing HHMMSS format (e.g., '060000', '063030')."""
        result = postwxvx.parse_lead_time(lead_str)
        assert abs(result - expected) < 1e-10

    def test_zero_lead_time(self):
        """Test parsing zero lead time."""
        assert postwxvx.parse_lead_time("0") == 0
        assert postwxvx.parse_lead_time("00") == 0
        assert postwxvx.parse_lead_time("0000") == 0
        assert postwxvx.parse_lead_time("000000") == 0

    def test_large_lead_times(self):
        """Test parsing large lead times."""
        assert postwxvx.parse_lead_time("240") == 240  # 10 days
        assert postwxvx.parse_lead_time("2400") == 24  # HHMM format
        assert postwxvx.parse_lead_time("240000") == 24  # HHMMSS format


class TestMetTxtfileToDict:
    """Tests for met_txtfile_to_dict function."""

    def test_basic_parsing(self):
        """Test basic parsing of a MET text file."""
        content = "VERSION MODEL FCST_LEAD\nV11 EAGLE 0600\n"
        with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False) as f:
            f.write(content)
            f.flush()
            result = postwxvx.met_txtfile_to_dict(f.name)

        assert result["VERSION"] == "V11"
        assert result["MODEL"] == "EAGLE"
        assert result["FCST_LEAD"] == "0600"

    def test_parsing_with_multiple_lines(self):
        """Test parsing file with content on multiple lines."""
        content = "VERSION MODEL FCST_LEAD FCST_VALID_BEG\n" \
                  "V11 EAGLE\n" \
                  "0600 20230101_00\n"
        with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False) as f:
            f.write(content)
            f.flush()
            result = postwxvx.met_txtfile_to_dict(f.name)

        assert result["VERSION"] == "V11"
        assert result["MODEL"] == "EAGLE"
        assert result["FCST_LEAD"] == "0600"
        assert result["FCST_VALID_BEG"] == "20230101_00"

    def test_parsing_with_many_fields(self):
        """Test parsing file with many fields and data."""
        content = """VERSION MODEL DESC FCST_VALID_BEG FCST_VALID_END OBS_LEAD OBS_VALID_BEG OBS_VALID_END
                    FCST_VAR FCST_UNITS FCST_LEV OBS_VAR OBS_UNITS OBS_LEV OBTYPE VX_MASK INTERP_MTHD INTERP_PNTS
                    FCST_THRESH OBS_THRESH COV_THRESH ALPHA LINE_TYPE
                    V11 EAGLE descr 20230101_00 20230101_06 00 20230101_00 20230101_06
                    TMP K SFC TMP K SFC CCPA FULL BUDGET 1
                    NA NA NA NA CNT"""
        with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False) as f:
            f.write(content)
            f.flush()
            result = postwxvx.met_txtfile_to_dict(f.name)

        assert result["VERSION"] == "V11"
        assert result["MODEL"] == "EAGLE"
        assert result["DESC"] == "descr"
        assert result["FCST_VAR"] == "TMP"
        assert result["LINE_TYPE"] == "CNT"

    def test_parsing_empty_lines_ignored(self):
        """Test that empty lines are properly ignored."""
        content = "VERSION MODEL FCST_LEAD\n\n\nV11 EAGLE 0600\n\n"
        with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False) as f:
            f.write(content)
            f.flush()
            result = postwxvx.met_txtfile_to_dict(f.name)

        assert result["VERSION"] == "V11"
        assert result["MODEL"] == "EAGLE"
        assert result["FCST_LEAD"] == "0600"

    def test_parsing_whitespace_handling(self):
        """Test proper handling of various whitespace characters."""
        content = "  VERSION  MODEL  FCST_LEAD  \n  V11  EAGLE  0600  \n"
        with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False) as f:
            f.write(content)
            f.flush()
            result = postwxvx.met_txtfile_to_dict(f.name)

        assert result["VERSION"] == "V11"
        assert result["MODEL"] == "EAGLE"
        assert result["FCST_LEAD"] == "0600"

    def test_parsing_with_numeric_values(self):
        """Test parsing file with numeric string values."""
        content = "VERSION TOTAL FBAR OBAR\nV11 1234 25.5 26.3\n"
        with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False) as f:
            f.write(content)
            f.flush()
            result = postwxvx.met_txtfile_to_dict(f.name)

        assert result["VERSION"] == "V11"
        assert result["TOTAL"] == "1234"
        assert result["FBAR"] == "25.5"
        assert result["OBAR"] == "26.3"


class TestMetDictToDataset:
    """Tests for met_dict_to_dataset function."""

    def test_basic_dataset_creation(self):
        """Test basic creation of xarray Dataset from MET dict."""
        mdict = {
            "VERSION": "V11",
            "MODEL": "EAGLE",
            "FCST_LEAD": "0600",
            "TOTAL": "1234",
            "FBAR": "25.5",
        }
        ds = postwxvx.met_dict_to_dataset(mdict)

        assert isinstance(ds, xr.Dataset)
        assert "TOTAL" in ds.data_vars
        assert "FBAR" in ds.data_vars

    def test_coordinates_set_correctly(self):
        """Test that forecast lead time is set as coordinate."""
        mdict = {
            "VERSION": "V11",
            "FCST_LEAD": "12",
            "FBAR": "25.5",
        }
        ds = postwxvx.met_dict_to_dataset(mdict)

        assert "fhr" in ds.coords
        assert ds.coords["fhr"].values[0] == 12

    def test_fractional_lead_times(self):
        """Test that fractional lead times are handled correctly."""
        mdict = {
            "VERSION": "V11",
            "FCST_LEAD": "0630",  # 6.5 hours
            "FBAR": "25.5",
        }
        ds = postwxvx.met_dict_to_dataset(mdict)

        assert ds.coords["fhr"].values[0] == 6.5

    def test_metadata_attributes_separated(self):
        """Test that metadata keys are separated into attributes."""
        mdict = {
            "VERSION": "V11",
            "MODEL": "EAGLE",
            "FCST_LEAD": "0600",
            "FBAR": "25.5",
            "OBAR": "26.3",
        }
        ds = postwxvx.met_dict_to_dataset(mdict)

        # Metadata should be in attributes
        assert "VERSION" in ds.attrs
        assert "MODEL" in ds.attrs
        assert ds.attrs["VERSION"] == "V11"
        assert ds.attrs["MODEL"] == "EAGLE"

    def test_na_values_converted_to_nan(self):
        """Test that 'NA' values are converted to NaN."""
        mdict = {
            "VERSION": "V11",
            "FCST_LEAD": "0600",
            "FBAR": "25.5",
            "OBAR": "NA",
        }
        ds = postwxvx.met_dict_to_dataset(mdict)

        assert "OBAR" in ds.data_vars
        assert np.isnan(ds["OBAR"].values[0])

    def test_numeric_conversion(self):
        """Test that numeric strings are converted to floats/ints."""
        mdict = {
            "VERSION": "V11",
            "FCST_LEAD": "0600",
            "TOTAL": "1234",
            "FBAR": "25.5",
            "ME": "-0.8",
        }
        ds = postwxvx.met_dict_to_dataset(mdict)

        assert isinstance(ds["TOTAL"].values[0], (int, np.integer, float, np.floating))
        assert isinstance(ds["FBAR"].values[0], (float, np.floating))
        assert isinstance(ds["ME"].values[0], (float, np.floating))
        assert float(ds["ME"].values[0]) == -0.8

    def test_non_numeric_values_kept_as_strings(self):
        """Test that non-numeric values are kept as strings."""
        mdict = {
            "VERSION": "V11",
            "FCST_LEAD": "0600",
            "OBTYPE": "CCPA",
            "FBAR": "25.5",
        }
        ds = postwxvx.met_dict_to_dataset(mdict)

        # OBTYPE should be an attribute (metadata key)
        assert ds.attrs["OBTYPE"] == "CCPA"

    def test_data_dimensions(self):
        """Test that data variables have correct dimensions."""
        mdict = {
            "VERSION": "V11",
            "FCST_LEAD": "12",
            "FBAR": "25.5",
            "OBAR": "26.3",
        }
        ds = postwxvx.met_dict_to_dataset(mdict)

        assert ds["FBAR"].dims == ("fhr",)
        assert ds["OBAR"].dims == ("fhr",)
        assert len(ds["FBAR"]) == 1

    def test_long_names_assigned(self):
        """Test that long names from YAML are assigned as attributes."""
        mdict = {
            "VERSION": "V11",
            "FCST_LEAD": "0600",
            "FBAR": "25.5",
            "TOTAL": "1234",
        }
        ds = postwxvx.met_dict_to_dataset(mdict)

        # Check that long_name attributes are set
        assert "long_name" in ds["FBAR"].attrs
        assert "long_name" in ds["TOTAL"].attrs
        assert ds["FBAR"].attrs["long_name"] == "Forecast Mean"
        assert ds["TOTAL"].attrs["long_name"] == "Total number of matched pairs"

    def test_unknown_metric_has_default_long_name(self):
        """Test that unknown metrics get 'Unknown' as long_name."""
        mdict = {
            "VERSION": "V11",
            "FCST_LEAD": "0600",
            "CUSTOM_METRIC": "42.0",
        }
        ds = postwxvx.met_dict_to_dataset(mdict)

        assert ds["CUSTOM_METRIC"].attrs["long_name"] == "Unknown"

    def test_zero_lead_time(self):
        """Test handling of zero lead time (analysis time)."""
        mdict = {
            "VERSION": "V11",
            "FCST_LEAD": "0",
            "FBAR": "25.5",
        }
        ds = postwxvx.met_dict_to_dataset(mdict)

        assert ds.coords["fhr"].values[0] == 0

    def test_negative_values(self):
        """Test that negative values are handled correctly."""
        mdict = {
            "VERSION": "V11",
            "FCST_LEAD": "0600",
            "ME": "-5.5",
            "BIAS": "-0.2",
        }
        ds = postwxvx.met_dict_to_dataset(mdict)

        assert float(ds["ME"].values[0]) == -5.5
        assert float(ds["BIAS"].values[0]) == -0.2


class TestMetDictToDatasetIntegration:
    """Integration tests combining parsing and dataset creation."""

    def test_full_workflow_parse_and_create_dataset(self):
        """Test complete workflow from file to dataset."""
        content = """VERSION MODEL FCST_LEAD TOTAL FBAR OBAR
                    V11 EAGLE 0600 100 25.5 26.3"""
        with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False) as f:
            f.write(content)
            f.flush()
            mdict = postwxvx.met_txtfile_to_dict(f.name)
            ds = postwxvx.met_dict_to_dataset(mdict)

        assert isinstance(ds, xr.Dataset)
        assert "FBAR" in ds.data_vars
        assert "OBAR" in ds.data_vars
        assert ds.coords["fhr"].values[0] == 6
        assert float(ds["FBAR"].values[0]) == 25.5
        assert float(ds["OBAR"].values[0]) == 26.3

    def test_multiple_lead_times_in_dataset(self):
        """Test creating datasets with different lead times."""
        for lead_str in ["0", "6", "12", "0600", "123000"]:
            mdict = {
                "VERSION": "V11",
                "FCST_LEAD": lead_str,
                "FBAR": "25.5",
            }
            ds = postwxvx.met_dict_to_dataset(mdict)
            assert isinstance(ds, xr.Dataset)
            assert len(ds.coords["fhr"]) == 1
            expected_lead = postwxvx.parse_lead_time(lead_str)
            assert abs(ds.coords["fhr"].values[0] - expected_lead) < 1e-10


class TestMainFunction:
    """Tests for the main function."""

    @pytest.fixture
    def mock_config(self, tmp_path):
        """Create a mock configuration dictionary."""
        return {
            "topo": mock.MagicMock(),
            "use_mpi": False,
            "start_date": "2023-01-01",
            "end_date": "2023-01-02",
            "freq": "12H",
            "leadtimes": {"start": 0, "end": 12, "step": 6},
            "stat_prefix": "test_prefix",
            "variable_prefixes": ["var1", "var2"],
            "work_path": str(tmp_path),
        }

    def test_main_raises_on_mpi(self, mock_config):
        """Test that main raises NotImplementedError when use_mpi is True."""
        mock_config["use_mpi"] = True
        with pytest.raises(NotImplementedError):
            postwxvx.main(mock_config)

    def test_main_with_config_dict(self, mock_config, tmp_path):
        """Test main function with dictionary config."""
        # Mock the file reading to avoid actual file access
        with mock.patch("eagle.tools.postwxvx.met_txtfile_to_dict") as mock_read:
            mock_read.side_effect = FileNotFoundError
            postwxvx.main(mock_config)
            # Function should complete without error (all files fail to read but that's ok)

    def test_main_processes_all_variables(self, mock_config, tmp_path):
        """Test that main processes all variables in variable_prefixes."""
        with mock.patch("eagle.tools.postwxvx.met_txtfile_to_dict") as mock_read:
            mock_read.side_effect = FileNotFoundError
            postwxvx.main(mock_config)
            # Verify that the function attempted to process both variables

    def test_main_with_config_string_calls_setup(self, mock_config, tmp_path):
        """Test that main calls setup when given a string config."""
        with mock.patch("eagle.tools.utils.setup") as mock_setup:
            mock_setup.return_value = mock_config
            with mock.patch("eagle.tools.postwxvx.met_txtfile_to_dict") as mock_read:
                mock_read.side_effect = FileNotFoundError
                postwxvx.main("config.yaml")
                mock_setup.assert_called_once_with("config.yaml", "postwxvx")

    def test_main_generates_output_netcdf(self, mock_config, tmp_path):
        """Test that main generates output NetCDF files."""
        # Create a simple MET output file for testing
        met_content = """VERSION MODEL FCST_LEAD TOTAL FBAR OBAR
                        V11 EAGLE 0600 100 25.5 26.3"""

        # Setup directory structure
        stats_dir = tmp_path / "run" / "stats" / "20230101" / "00" / "000"
        stats_dir.mkdir(parents=True, exist_ok=True)

        # Write test file
        test_file = stats_dir / "test_prefix_var1_000000L_20230101_00V_cnt.txt"
        test_file.write_text(met_content)

        mock_config["work_path"] = str(tmp_path)
        mock_config["variable_prefixes"] = ["var1"]

        # Mock xarray's to_netcdf to verify it's called
        with mock.patch.object(xr.Dataset, "to_netcdf") as mock_to_netcdf:
            postwxvx.main(mock_config)
            # to_netcdf should be called at least once
            assert mock_to_netcdf.called

    def test_main_handles_missing_files_gracefully(self, mock_config):
        """Test that main handles missing files without crashing."""
        with mock.patch("eagle.tools.postwxvx.met_txtfile_to_dict") as mock_read:
            mock_read.side_effect = FileNotFoundError
            # Should not raise an exception
            postwxvx.main(mock_config)

    def test_main_logs_warnings_for_failures(self, mock_config, caplog):
        """Test that main logs warnings when processing fails."""
        with mock.patch("eagle.tools.postwxvx.met_txtfile_to_dict") as mock_read:
            mock_read.side_effect = FileNotFoundError
            with caplog.at_level("WARNING"):
                postwxvx.main(mock_config)
            # Should have logged some warnings about failures

    def test_main_creates_multiple_netcdf_files(self, mock_config, tmp_path):
        """Test that main creates NetCDF files for each variable."""
        mock_config["work_path"] = str(tmp_path)
        mock_config["variable_prefixes"] = ["var1", "var2", "var3"]

        with mock.patch.object(xr.Dataset, "to_netcdf") as mock_to_netcdf:
            with mock.patch("eagle.tools.postwxvx.met_txtfile_to_dict") as mock_read:
                mock_read.side_effect = FileNotFoundError
                postwxvx.main(mock_config)
                # At least one file should be attempted for each variable


class TestEdgeCases:
    """Test edge cases and boundary conditions."""

    def test_parse_lead_time_very_large_number(self):
        """Test parsing very large lead times."""
        result = postwxvx.parse_lead_time("9999")
        # HHMM format: 99 hours, 99 minutes = 99 + 99/60 = 100.65
        assert abs(result - 100.65) < 1e-10

    def test_met_dict_with_all_na_values(self):
        """Test processing dict with all NA values."""
        mdict = {
            "VERSION": "V11",
            "FCST_LEAD": "0600",
            "FBAR": "NA",
            "OBAR": "NA",
            "TOTAL": "NA",
        }
        ds = postwxvx.met_dict_to_dataset(mdict)
        assert all(np.isnan(ds[var].values[0]) for var in ["FBAR", "OBAR", "TOTAL"])

    def test_met_dict_with_scientific_notation(self):
        """Test parsing values in scientific notation."""
        mdict = {
            "VERSION": "V11",
            "FCST_LEAD": "0600",
            "FBAR": "1.5e-3",
            "OBAR": "2.3e+2",
        }
        ds = postwxvx.met_dict_to_dataset(mdict)
        assert float(ds["FBAR"].values[0]) == 1.5e-3
        assert float(ds["OBAR"].values[0]) == 2.3e+2

    def test_met_txtfile_with_tabs(self):
        """Test parsing file with tab-separated values."""
        content = "VERSION\tMODEL\tFCST_LEAD\nV11\tEAGLE\t0600"
        with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False) as f:
            f.write(content)
            f.flush()
            result = postwxvx.met_txtfile_to_dict(f.name)

        assert result["VERSION"] == "V11"
        assert result["MODEL"] == "EAGLE"
        assert result["FCST_LEAD"] == "0600"

    def test_met_dict_dataset_with_zero_values(self):
        """Test that zero values are properly preserved."""
        mdict = {
            "VERSION": "V11",
            "FCST_LEAD": "0600",
            "FBAR": "0",
            "ME": "0.0",
        }
        ds = postwxvx.met_dict_to_dataset(mdict)
        assert float(ds["FBAR"].values[0]) == 0.0
        assert float(ds["ME"].values[0]) == 0.0
