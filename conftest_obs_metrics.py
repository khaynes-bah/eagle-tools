"""Pytest configuration and fixtures for obs_metrics tests."""

import sys
from unittest import mock

# Mock missing dependencies before any imports
sys.modules['esmpy'] = mock.MagicMock()
sys.modules['ESMF'] = mock.MagicMock()

# Create a mock for xesmf that's more sophisticated
xesmf_mock = mock.MagicMock()
xesmf_util_mock = mock.MagicMock()

# Add specific functions that might be called
xesmf_util_mock.grid_global = mock.MagicMock(return_value=mock.MagicMock())

xesmf_mock.util = xesmf_util_mock
xesmf_mock.Regridder = mock.MagicMock()

sys.modules['xesmf'] = xesmf_mock
sys.modules['xesmf.util'] = xesmf_util_mock
