"""Coverage contexts per test case: each line knows which node ids ran it."""

import coverage
import pytest


@pytest.hookimpl(wrapper=True)
def pytest_runtest_protocol(item, nextitem):
    cov = coverage.Coverage.current()
    if cov is not None:
        cov.switch_context(item.nodeid)
    try:
        return (yield)
    finally:
        if cov is not None:
            cov.switch_context("")


_DURATIONS = {}


def pytest_runtest_logreport(report):
    _DURATIONS[report.nodeid] = _DURATIONS.get(report.nodeid, 0.0) + report.duration
    if report.failed:
        _DURATIONS.setdefault("__failed__", []).append(report.nodeid)


def pytest_sessionfinish(session):
    import json
    import os

    path = os.environ.get("GATE_DURATIONS")
    if path:
        with open(path, "w") as f:
            json.dump(_DURATIONS, f)
