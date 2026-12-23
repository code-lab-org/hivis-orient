"""Recover the view orientation of USGS HIVIS cameras from metadata and imagery."""
import os
import sys

# On Windows, conda environments used without activation lack <prefix>/Library/bin on
# the DLL search path; MKL's threading layer (pulled in by numpy linked against MKL)
# then fails to load its OpenMP runtime with a fatal 0xc06d007f. Register it explicitly.
if sys.platform == "win32":
    _libbin = os.path.join(sys.prefix, "Library", "bin")
    if os.path.isdir(_libbin):
        try:
            os.add_dll_directory(_libbin)
        except OSError:
            pass
        os.environ["PATH"] = _libbin + os.pathsep + os.environ.get("PATH", "")

__version__ = "0.1.0"
