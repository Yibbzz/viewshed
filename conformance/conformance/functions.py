"""python/tests/functions.py: one call per question on viewshed.Terrain, or viewshed.rviewshed."""
import importlib.util
from pathlib import Path

_path = Path(__file__).resolve().parents[2] / "python" / "tests" / "functions.py"
_spec = importlib.util.spec_from_file_location("viewshed_test_functions", _path)
_module = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_module)
globals().update({k: v for k, v in vars(_module).items() if not k.startswith("_")})
