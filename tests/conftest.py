"""Shared Ascend fixture and opt-in enforcement of device test execution."""

from importlib.util import find_spec

import pytest


@pytest.fixture(scope="module")
def device():
    if find_spec("torch_npu") is None:
        pytest.skip("torch_npu not installed, NPU operators were not executed")
    from c2ascend_bench import configure_npu

    return configure_npu(0)


def pytest_addoption(parser):
    parser.addoption(
        "--require-npu",
        action="store_true",
        help="Require at least one selected NPU test and a pass for every selected NPU test.",
    )


def pytest_configure(config):
    if config.getoption("--require-npu"):
        config.pluginmanager.register(RequiredNPU())


class RequiredNPU:
    def __init__(self):
        self.selected = set()
        self.passed = set()

    def pytest_collection_finish(self, session):
        self.selected = {
            item.nodeid for item in session.items if item.get_closest_marker("npu") is not None
        }

    def pytest_runtest_logreport(self, report):
        if report.nodeid not in self.selected:
            return
        if not report.passed:
            self.passed.discard(report.nodeid)
        elif report.when == "call":
            self.passed.add(report.nodeid)

    def pytest_sessionfinish(self, session, exitstatus):
        if exitstatus == pytest.ExitCode.OK and (not self.selected or self.passed != self.selected):
            session.exitstatus = pytest.ExitCode.TESTS_FAILED

    def pytest_terminal_summary(self, terminalreporter):
        terminalreporter.write_line(
            f"--require-npu: {len(self.passed)}/{len(self.selected)} selected NPU tests passed"
        )
