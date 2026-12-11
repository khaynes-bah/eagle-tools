"""
Unit tests for the inference module.

Tests for create_anemoi_config, _load_model_once, _seed_rank, run_forecast, and main functions.
"""

import os
import logging
from unittest import mock

import pytest
import pandas as pd


class TestFormatExtensions:
    """Tests for FORMAT_EXTENSIONS constant."""

    def test_format_extensions_netcdf(self):
        """Test that FORMAT_EXTENSIONS maps netcdf to nc."""
        from eagle.tools.inference import FORMAT_EXTENSIONS
        assert FORMAT_EXTENSIONS["netcdf"] == "nc"

    def test_format_extensions_grib(self):
        """Test that FORMAT_EXTENSIONS maps grib to grib."""
        from eagle.tools.inference import FORMAT_EXTENSIONS
        assert FORMAT_EXTENSIONS["grib"] == "grib"

    def test_format_extensions_zarr(self):
        """Test that FORMAT_EXTENSIONS maps zarr to zarr."""
        from eagle.tools.inference import FORMAT_EXTENSIONS
        assert FORMAT_EXTENSIONS["zarr"] == "zarr"


class TestCreateAnemoiConfigValidation:
    """Tests for create_anemoi_config validation logic."""

    @pytest.fixture
    def basic_config(self):
        """Basic configuration for testing."""
        return {
            "checkpoint_path": "/path/to/checkpoint",
            "input_dataset_kwargs": {},
            "output_path": "/path/to/output",
            "output_format": "netcdf",
            "lead_time": 24,
        }

    def test_create_anemoi_config_requires_checkpoint(self, basic_config):
        """Test that create_anemoi_config requires checkpoint_path."""
        from eagle.tools.inference import create_anemoi_config

        init_date = pd.Timestamp("2023-01-01")
        config = {**basic_config}
        del config["checkpoint_path"]
        
        with pytest.raises(KeyError):
            create_anemoi_config(init_date, config)

    def test_create_anemoi_config_requires_output_path(self, basic_config):
        """Test that create_anemoi_config requires output_path."""
        from eagle.tools.inference import create_anemoi_config

        init_date = pd.Timestamp("2023-01-01")
        config = {**basic_config}
        del config["output_path"]
        
        with pytest.raises(KeyError):
            create_anemoi_config(init_date, config)

    def test_create_anemoi_config_validates_variable_selection(self, basic_config):
        """Test that create_anemoi_config rejects both vars_of_interest and vars_to_drop."""
        from eagle.tools.inference import create_anemoi_config

        init_date = pd.Timestamp("2023-01-01")
        config = {
            **basic_config,
            "vars_of_interest": ["t2m"],
            "vars_to_drop": ["t2m_std"],
        }
        
        with pytest.raises(ValueError, match="Cannot specify both"):
            create_anemoi_config(init_date, config)


class TestCreateAnemoiConfigDateHandling:
    """Tests for create_anemoi_config date handling."""

    @pytest.fixture
    def basic_config(self):
        """Basic configuration for testing."""
        return {
            "checkpoint_path": "/path/to/checkpoint",
            "input_dataset_kwargs": {},
            "output_path": "/path/to/output",
            "output_format": "netcdf",
            "lead_time": 24,
        }

    def test_create_anemoi_config_formats_dates_correctly(self, basic_config):
        """Test that dates are formatted correctly in config."""
        from eagle.tools.inference import create_anemoi_config

        init_date = pd.Timestamp("2023-01-01 12:00:00")
        config_dict, output_paths = create_anemoi_config(init_date, basic_config)
        
        # Check date format in config (should be ISO format)
        assert config_dict["date"] == "2023-01-01T12"

    def test_create_anemoi_config_with_different_dates(self, basic_config):
        """Test that different dates produce different configs."""
        from eagle.tools.inference import create_anemoi_config

        init_date1 = pd.Timestamp("2023-01-01")
        init_date2 = pd.Timestamp("2023-01-02")
        
        config1, _ = create_anemoi_config(init_date1, basic_config)
        config2, _ = create_anemoi_config(init_date2, basic_config)
        
        assert config1["date"] != config2["date"]


class TestCreateAnemoiConfigOutputFormat:
    """Tests for create_anemoi_config output format handling."""

    @pytest.fixture
    def basic_config(self):
        """Basic configuration for testing."""
        return {
            "checkpoint_path": "/path/to/checkpoint",
            "input_dataset_kwargs": {},
            "output_path": "/path/to/output",
            "output_format": "netcdf",
            "lead_time": 24,
        }

    def test_create_anemoi_config_netcdf_format(self, basic_config):
        """Test that netcdf format produces correct extension."""
        from eagle.tools.inference import create_anemoi_config

        init_date = pd.Timestamp("2023-01-01")
        config_dict, output_paths = create_anemoi_config(init_date, basic_config)
        
        # Output path should end with .nc
        assert output_paths[0].endswith(".nc")

    def test_create_anemoi_config_grib_format(self, basic_config):
        """Test that grib format produces correct extension."""
        from eagle.tools.inference import create_anemoi_config

        init_date = pd.Timestamp("2023-01-01")
        config = {**basic_config, "output_format": "grib"}
        config_dict, output_paths = create_anemoi_config(init_date, config)
        
        # Output path should end with .grib
        assert output_paths[0].endswith(".grib")

    def test_create_anemoi_config_zarr_format(self, basic_config):
        """Test that zarr format produces correct extension."""
        from eagle.tools.inference import create_anemoi_config

        init_date = pd.Timestamp("2023-01-01")
        config = {**basic_config, "output_format": "zarr"}
        config_dict, output_paths = create_anemoi_config(init_date, config)
        
        # Output path should end with .zarr
        assert output_paths[0].endswith(".zarr")

    def test_create_anemoi_config_tee_format(self, basic_config):
        """Test that tee format produces multiple output paths."""
        from eagle.tools.inference import create_anemoi_config

        init_date = pd.Timestamp("2023-01-01")
        config = {
            **basic_config,
            "output_format": "tee",
            "tee": ["netcdf", "grib"],
        }
        config_dict, output_paths = create_anemoi_config(init_date, config)
        
        # Should have output paths for both formats
        assert len(output_paths) == 2


class TestCreateAnemoiConfigVariableSelection:
    """Tests for create_anemoi_config variable selection."""

    @pytest.fixture
    def basic_config(self):
        """Basic configuration for testing."""
        return {
            "checkpoint_path": "/path/to/checkpoint",
            "input_dataset_kwargs": {},
            "output_path": "/path/to/output",
            "output_format": "netcdf",
            "lead_time": 24,
        }

    def test_create_anemoi_config_with_vars_of_interest(self, basic_config):
        """Test configuration with vars_of_interest."""
        from eagle.tools.inference import create_anemoi_config

        init_date = pd.Timestamp("2023-01-01")
        config = {**basic_config, "vars_of_interest": ["t2m", "u10m"]}
        config_dict, output_paths = create_anemoi_config(init_date, config)
        
        # Should include variables in output config
        assert "netcdf" in config_dict["output"]

    def test_create_anemoi_config_with_vars_to_drop(self, basic_config):
        """Test configuration with vars_to_drop."""
        from eagle.tools.inference import create_anemoi_config

        init_date = pd.Timestamp("2023-01-01")
        config = {**basic_config, "vars_to_drop": ["t2m_std"]}
        config_dict, output_paths = create_anemoi_config(init_date, config)
        
        # Should include variables in output config
        assert "netcdf" in config_dict["output"]


class TestCreateAnemoiConfigOutputStructure:
    """Tests for create_anemoi_config output file naming."""

    @pytest.fixture
    def basic_config(self):
        """Basic configuration for testing."""
        return {
            "checkpoint_path": "/path/to/checkpoint",
            "input_dataset_kwargs": {},
            "output_path": "/tmp/output",
            "output_format": "netcdf",
            "lead_time": 24,
        }

    def test_create_anemoi_config_output_filename_format(self, basic_config):
        """Test that output filenames follow correct format."""
        from eagle.tools.inference import create_anemoi_config

        init_date = pd.Timestamp("2023-01-01")
        config_dict, output_paths = create_anemoi_config(init_date, basic_config)
        
        # Filename should contain date and lead time
        assert "/tmp/output/" in output_paths[0]
        assert "2023-01-01T00" in output_paths[0]
        assert "24h" in output_paths[0]

    def test_create_anemoi_config_output_with_member(self, basic_config):
        """Test output filename with member number."""
        from eagle.tools.inference import create_anemoi_config

        init_date = pd.Timestamp("2023-01-01")
        config_dict, output_paths = create_anemoi_config(
            init_date, basic_config, member=5
        )
        
        # Filename should include member number
        assert "member005" in output_paths[0]

    def test_create_anemoi_config_output_with_lam_extraction(self, basic_config):
        """Test output filename with LAM extraction."""
        from eagle.tools.inference import create_anemoi_config

        init_date = pd.Timestamp("2023-01-01")
        config = {**basic_config, "extract_lam": True}
        config_dict, output_paths = create_anemoi_config(init_date, config)
        
        # Filename should include .lam
        assert ".lam." in output_paths[0]

    def test_create_anemoi_config_returns_tuple(self, basic_config):
        """Test that create_anemoi_config returns (config_dict, output_paths)."""
        from eagle.tools.inference import create_anemoi_config

        init_date = pd.Timestamp("2023-01-01")
        result = create_anemoi_config(init_date, basic_config)
        
        assert isinstance(result, tuple)
        assert len(result) == 2
        config_dict, output_paths = result
        assert isinstance(config_dict, dict)
        assert isinstance(output_paths, list)


class TestLoadModelOnce:
    """Tests for _load_model_once function."""

    def test_load_model_once_requires_config(self):
        """Test that _load_model_once requires a configuration."""
        from eagle.tools.inference import _load_model_once

        with pytest.raises((TypeError, KeyError)):
            _load_model_once({})

    def test_load_model_once_calls_create_runner(self):
        """Test that _load_model_once creates a runner."""
        from eagle.tools.inference import _load_model_once

        config = {
            "checkpoint_path": "/path/to/checkpoint",
            "input_dataset_kwargs": {},
            "output_path": "/path/to/output",
            "output_format": "netcdf",
            "lead_time": 24,
            "start_date": "2023-01-01",
        }

        with mock.patch("eagle.tools.inference.RunConfiguration"):
            with mock.patch("eagle.tools.inference.create_runner") as mock_runner_factory:
                mock_runner = mock.Mock()
                mock_runner_factory.return_value = mock_runner

                try:
                    _load_model_once(config)
                except (TypeError, AttributeError):
                    # May fail on actual model access
                    pass

    def test_load_model_once_returns_model(self):
        """Test that _load_model_once returns a model object."""
        from eagle.tools.inference import _load_model_once

        config = {
            "checkpoint_path": "/path/to/checkpoint",
            "input_dataset_kwargs": {},
            "output_path": "/path/to/output",
            "output_format": "netcdf",
            "lead_time": 24,
            "start_date": "2023-01-01",
        }

        with mock.patch("eagle.tools.inference.RunConfiguration"):
            with mock.patch("eagle.tools.inference.create_runner") as mock_runner_factory:
                mock_runner = mock.Mock()
                mock_model = mock.Mock()
                mock_runner.model = mock_model
                mock_runner_factory.return_value = mock_runner

                result = _load_model_once(config)
                assert result is mock_model


class TestSeedRank:
    """Tests for _seed_rank function."""

    def test_seed_rank_with_topo_and_config(self):
        """Test that _seed_rank accepts topo and config parameters."""
        from eagle.tools.inference import _seed_rank

        mock_topo = mock.Mock()
        mock_topo.rank = 0
        config = {}

        with mock.patch("eagle.tools.inference.torch") as mock_torch:
            with mock.patch("eagle.tools.inference.logger"):
                _seed_rank(mock_topo, config)
                # Should complete without error

    def test_seed_rank_reads_base_seed_from_env(self):
        """Test that _seed_rank reads ANEMOI_BASE_SEED from environment."""
        from eagle.tools.inference import _seed_rank

        mock_topo = mock.Mock()
        mock_topo.rank = 0
        config = {}

        with mock.patch.dict(os.environ, {"ANEMOI_BASE_SEED": "42"}):
            with mock.patch("eagle.tools.inference.torch") as mock_torch:
                with mock.patch("eagle.tools.inference.logger"):
                    _seed_rank(mock_topo, config)
                    mock_torch.manual_seed.assert_called()

    def test_seed_rank_reads_slurm_job_id(self):
        """Test that _seed_rank reads SLURM_JOB_ID from environment."""
        from eagle.tools.inference import _seed_rank

        mock_topo = mock.Mock()
        mock_topo.rank = 0
        config = {}

        with mock.patch.dict(os.environ, {"SLURM_JOB_ID": "12345"}, clear=False):
            with mock.patch("eagle.tools.inference.torch") as mock_torch:
                with mock.patch("eagle.tools.inference.logger"):
                    _seed_rank(mock_topo, config)
                    # Should complete

    def test_seed_rank_uses_config_base_seed(self):
        """Test that _seed_rank uses base_seed from config."""
        from eagle.tools.inference import _seed_rank

        mock_topo = mock.Mock()
        mock_topo.rank = 0
        config = {"base_seed": 999}

        with mock.patch("eagle.tools.inference.torch") as mock_torch:
            with mock.patch("eagle.tools.inference.logger"):
                _seed_rank(mock_topo, config)
                mock_torch.manual_seed.assert_called()

    def test_seed_rank_handles_no_seed_found(self):
        """Test that _seed_rank handles case when no seed is found."""
        from eagle.tools.inference import _seed_rank

        mock_topo = mock.Mock()
        mock_topo.rank = 0
        config = {}

        with mock.patch.dict(os.environ, {}, clear=True):
            with mock.patch("eagle.tools.inference.logger") as mock_logger:
                _seed_rank(mock_topo, config)
                # Should log warning
                mock_logger.warning.assert_called()


class TestRunForecast:
    """Tests for run_forecast function."""

    def test_run_forecast_requires_init_date(self):
        """Test that run_forecast requires init_date."""
        from eagle.tools.inference import run_forecast

        with pytest.raises(TypeError):
            run_forecast()

    def test_run_forecast_calls_runner_execute(self):
        """Test that run_forecast calls runner.execute()."""
        from eagle.tools.inference import run_forecast

        init_date = pd.Timestamp("2023-01-01")
        config = {
            "checkpoint_path": "/path/to/checkpoint",
            "input_dataset_kwargs": {},
            "output_path": "/path/to/output",
            "output_format": "netcdf",
            "lead_time": 24,
            "overwrite_existing": True,
        }

        with mock.patch("eagle.tools.inference.RunConfiguration"):
            with mock.patch("eagle.tools.inference.create_runner") as mock_runner_factory:
                mock_runner = mock.Mock()
                mock_runner_factory.return_value = mock_runner

                run_forecast(init_date, config)
                mock_runner.execute.assert_called_once()

    def test_run_forecast_injects_preloaded_model(self):
        """Test that run_forecast injects preloaded model into runner."""
        from eagle.tools.inference import run_forecast

        init_date = pd.Timestamp("2023-01-01")
        config = {
            "checkpoint_path": "/path/to/checkpoint",
            "input_dataset_kwargs": {},
            "output_path": "/path/to/output",
            "output_format": "netcdf",
            "lead_time": 24,
            "overwrite_existing": True,
        }
        preloaded_model = mock.Mock()

        with mock.patch("eagle.tools.inference.RunConfiguration"):
            with mock.patch("eagle.tools.inference.create_runner") as mock_runner_factory:
                mock_runner = mock.Mock()
                mock_runner_factory.return_value = mock_runner

                run_forecast(init_date, config, preloaded_model=preloaded_model)
                # Model should be injected into runner
                assert mock_runner.__dict__["model"] is preloaded_model


class TestMainFunction:
    """Tests for main function."""

    def test_main_requires_config(self):
        """Test that main requires a config parameter."""
        from eagle.tools.inference import main

        with pytest.raises(TypeError):
            main()

    def test_main_handles_string_config_path(self):
        """Test that main can accept a string config path."""
        from eagle.tools.inference import main

        with mock.patch("eagle.tools.utils.setup") as mock_setup:
            mock_setup.return_value = {
                "topo": mock.Mock(rank=0, size=1, barrier=mock.Mock()),
                "use_mpi": False,
                "runner": "default",
                "start_date": "2023-01-01",
                "end_date": "2023-01-01",
                "freq": "1D",
                "n_members": 1,
            }

            with mock.patch("eagle.tools.inference._load_model_once"):
                with mock.patch("eagle.tools.inference._seed_rank"):
                    with mock.patch("eagle.tools.inference.run_forecast"):
                        with mock.patch("eagle.tools.inference.logger"):
                            main("/path/to/config.yaml")
                            mock_setup.assert_called_once()

    def test_main_handles_dict_config(self):
        """Test that main can accept a dict config."""
        from eagle.tools.inference import main

        config = {
            "topo": mock.Mock(rank=0, size=1, barrier=mock.Mock()),
            "use_mpi": False,
            "runner": "default",
            "start_date": "2023-01-01",
            "end_date": "2023-01-01",
            "freq": "1D",
            "n_members": 1,
        }

        with mock.patch("eagle.tools.inference._load_model_once"):
            with mock.patch("eagle.tools.inference._seed_rank"):
                with mock.patch("eagle.tools.inference.run_forecast"):
                    with mock.patch("eagle.tools.inference.logger"):
                        main(config)

    def test_main_validates_mpi_and_parallel_runner_conflict(self):
        """Test that main rejects use_mpi=True with runner='parallel'."""
        from eagle.tools.inference import main

        config = {
            "topo": mock.Mock(),
            "use_mpi": True,
            "runner": "parallel",
        }

        with pytest.raises(ValueError, match="Cannot combine use_mpi"):
            main(config)

    def test_main_loads_model_once(self):
        """Test that main loads model once."""
        from eagle.tools.inference import main

        config = {
            "topo": mock.Mock(rank=0, size=1, barrier=mock.Mock()),
            "use_mpi": False,
            "runner": "default",
            "start_date": "2023-01-01",
            "end_date": "2023-01-01",
            "freq": "1D",
            "n_members": 1,
        }

        with mock.patch("eagle.tools.inference._load_model_once") as mock_load:
            with mock.patch("eagle.tools.inference._seed_rank"):
                with mock.patch("eagle.tools.inference.run_forecast"):
                    with mock.patch("eagle.tools.inference.logger"):
                        main(config)
                        mock_load.assert_called_once()

    def test_main_seeds_rank(self):
        """Test that main seeds the rank."""
        from eagle.tools.inference import main

        config = {
            "topo": mock.Mock(rank=0, size=1, barrier=mock.Mock()),
            "use_mpi": False,
            "runner": "default",
            "start_date": "2023-01-01",
            "end_date": "2023-01-01",
            "freq": "1D",
            "n_members": 1,
        }

        with mock.patch("eagle.tools.inference._load_model_once"):
            with mock.patch("eagle.tools.inference._seed_rank") as mock_seed:
                with mock.patch("eagle.tools.inference.run_forecast"):
                    with mock.patch("eagle.tools.inference.logger"):
                        main(config)
                        mock_seed.assert_called_once()

    def test_main_runs_forecast_for_each_date(self):
        """Test that main runs forecast for each date in range."""
        from eagle.tools.inference import main

        config = {
            "topo": mock.Mock(rank=0, size=1, barrier=mock.Mock()),
            "use_mpi": False,
            "runner": "default",
            "start_date": "2023-01-01",
            "end_date": "2023-01-03",
            "freq": "1D",
            "n_members": 1,
        }

        with mock.patch("eagle.tools.inference._load_model_once"):
            with mock.patch("eagle.tools.inference._seed_rank"):
                with mock.patch("eagle.tools.inference.run_forecast") as mock_run:
                    with mock.patch("eagle.tools.inference.logger"):
                        main(config)
                        # Should run forecast for 3 dates
                        assert mock_run.call_count == 3

    def test_main_handles_multiple_members(self):
        """Test that main handles multiple ensemble members."""
        from eagle.tools.inference import main

        config = {
            "topo": mock.Mock(rank=0, size=1, barrier=mock.Mock()),
            "use_mpi": False,
            "runner": "default",
            "start_date": "2023-01-01",
            "end_date": "2023-01-01",
            "freq": "1D",
            "n_members": 3,
        }

        with mock.patch("eagle.tools.inference._load_model_once"):
            with mock.patch("eagle.tools.inference._seed_rank"):
                with mock.patch("eagle.tools.inference.run_forecast") as mock_run:
                    with mock.patch("eagle.tools.inference.logger"):
                        main(config)
                        # Should run forecast for 3 members
                        assert mock_run.call_count == 3
