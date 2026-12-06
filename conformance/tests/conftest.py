"""The conformance suite sets VIEWSHED_* test hooks (mode, sector count, invariant checks), which the
library reads only when built with the `test-knobs` feature. Without it those tests would silently
run the default path, so refuse to run at all."""
import viewshed._viewshed as _vs


def pytest_sessionstart(session):
    if not getattr(_vs, "_TEST_KNOBS", False):
        raise SystemExit("viewshed was built without the test-knobs feature: rebuild with "
                         "`maturin develop --release -F test-knobs` before running the conformance suite")
