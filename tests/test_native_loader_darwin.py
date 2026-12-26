"""Simulated-Darwin native library loader test."""
from __future__ import annotations

import platform
from pathlib import Path
import apsidal._native as nat


def test_find_library_discovers_dylib_on_simulated_darwin(tmp_path: Path, monkeypatch) -> None:
    """_find_library locates .dylib artifacts when running on Darwin (simulated via monkeypatch)."""
    monkeypatch.setattr(platform, "system", lambda: "Darwin")
    fake_pkg = tmp_path / "apsidal"
    fake_pkg.mkdir()
    fake_mod = fake_pkg / "_native.py"
    fake_mod.write_text("# stub\n")
    dylib = fake_pkg / "libapsidal_core.dylib"
    dylib.write_bytes(b"")
    monkeypatch.setattr(nat, "__file__", str(fake_mod))
    found = nat._find_library()
    assert found == str(dylib)

    core_dylib = fake_pkg / "_core.cpython-311-darwin.dylib"
    core_dylib.write_bytes(b"")
    found_core = nat._find_library()
    assert found_core == str(core_dylib)
