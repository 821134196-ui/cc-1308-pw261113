"""Public API stability helpers: make sure __all__ resolves and errors are typed."""

from __future__ import annotations

import unittest

import columnar
from columnar.errors import ColumnarError


class PublicApiTestCase(unittest.TestCase):
    def test_all_names_resolve(self):
        for name in columnar.__all__:
            self.assertTrue(hasattr(columnar, name), f"missing {name}")

    def test_exceptions_share_base(self):
        for name in (
            "StalePositionError",
            "SnapshotClosedError",
            "InvalidPositionError",
            "QueryCancelled",
            "QueryStateError",
            "ColumnarConfigError",
        ):
            self.assertTrue(issubclass(getattr(columnar, name), ColumnarError))

    def test_no_third_party_imports(self):
        import sys

        stdlib = set(sys.stdlib_module_names)
        for module_name, module in list(sys.modules.items()):
            root = module_name.split(".")[0]
            if root in ("columnar", "tests"):
                continue
            if module_name.startswith(("columnar.", "tests.")):
                continue
            if module is None or not getattr(module, "__file__", None):
                continue
            if root not in stdlib and "site-packages" in (module.__file__ or ""):
                self.fail(f"test suite imported third-party module {module_name}")


if __name__ == "__main__":
    unittest.main()
