"""Pytest configuration - mocks for dependencies before test collection."""

import sys
from unittest import mock

# Mock missing ESMF/xesmf dependencies before test collection
sys.modules['esmpy'] = mock.MagicMock()
sys.modules['ESMF'] = mock.MagicMock()

xesmf_mock = mock.MagicMock()
xesmf_util_mock = mock.MagicMock()
xesmf_util_mock.grid_global = mock.MagicMock(return_value=mock.MagicMock())
xesmf_mock.util = xesmf_util_mock
xesmf_mock.Regridder = mock.MagicMock()

sys.modules['xesmf'] = xesmf_mock
sys.modules['xesmf.util'] = xesmf_util_mock
