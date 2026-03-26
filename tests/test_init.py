"""测试包初始化"""

import pytest


class TestPackageInit:
    """测试包初始化"""

    def test_version_exists(self):
        import dama
        assert hasattr(dama, '__version__')

    def test_version_format(self):
        import dama
        version = dama.__version__
        assert isinstance(version, str)
        assert len(version.split('.')) >= 2
