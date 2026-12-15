# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A PulseError that leaves a public call shows the caller's own lines:
cudaq-pulse's are left out, and so is the error that caused it when its
message says the same, unless CUDAQ_PULSE_TRACEBACK=full. Any other error
keeps every line."""

import os
import pickle
import subprocess
import sys
import textwrap

import cudaq_pulse as pulse
import pytest

# A kernel that reads a calibration its qudit does not publish: the error is
# raised deep in the calibration lookup, and the tracer raises it again as a
# CompilationError naming the kernel line.
_MISSING_CALIBRATION = textwrap.dedent(
    """
    import cudaq_pulse as pulse

    system = pulse.quantum_system("cat_chain:1")


    @pulse.kernel
    def my_first_kernel(q):
        d0 = get_drive_line(q)
        drive(d0, d0.get_calibration(pulse.gates.X))


    print(my_first_kernel(system.qudits[0]))
    """
)


def _stderr(tmp_path, code, **env):
    # From a file, so that the traceback shows the script's lines.
    script = tmp_path / "my_first_program.py"
    script.write_text(code)
    environment = {k: v for k, v in os.environ.items() if k != "CUDAQ_PULSE_TRACEBACK"}
    environment.update(env)
    out = subprocess.run(
        [sys.executable, str(script)], capture_output=True, text=True, env=environment
    )
    assert out.returncode == 1, out.stderr
    return out.stderr


def _our_lines(stderr):
    package = os.path.dirname(pulse.__file__)
    return [line for line in stderr.splitlines() if package in line]


def test_an_error_of_the_caller_s_code_shows_the_caller_s_lines(tmp_path):
    stderr = _stderr(tmp_path, _MISSING_CALIBRATION)
    assert _our_lines(stderr) == []
    assert "direct cause" not in stderr
    assert "During handling" not in stderr
    assert stderr.count("Traceback (most recent call last):") == 1
    assert "print(my_first_kernel(system.qudits[0]))" in stderr
    assert (
        "cudaq_pulse.CompilationError: qudit 0 (C0) publishes no pulse.gates.X calibration"
        in stderr
    )
    # The kernel line, and how to see everything.
    assert "while tracing the kernel:" in stderr
    assert "drive(d0, d0.get_calibration(pulse.gates.X))" in stderr
    assert "CUDAQ_PULSE_TRACEBACK=full" in stderr


def test_full_keeps_every_line_and_the_cause(tmp_path):
    stderr = _stderr(tmp_path, _MISSING_CALIBRATION, CUDAQ_PULSE_TRACEBACK="full")
    lines = _our_lines(stderr)
    assert any("_kernel.py" in line for line in lines)
    assert any("_line_calibration.py" in line for line in lines)
    assert "direct cause" in stderr
    assert "cudaq_pulse.NotFoundError" in stderr


def test_a_bug_keeps_its_lines(tmp_path):
    # A TypeError from cudaq-pulse's own code, the kind a bug raises: it is
    # not a PulseError, and its traceback stays whole.
    code = textwrap.dedent(
        """
        import cudaq_pulse as pulse
        from cudaq_pulse.kernel import _kernel

        exec("def _execute(*args):\\n    raise TypeError('a bug')\\n", vars(_kernel))


        @pulse.kernel
        def k(q):
            wait(get_drive_line(q), 8)


        k(pulse.quantum_system("cat_chain:1").qudits[0])
        """
    )
    stderr = _stderr(tmp_path, code)
    assert any("_kernel.py" in line for line in _our_lines(stderr))
    assert "TypeError: a bug" in stderr
    assert "CUDAQ_PULSE_TRACEBACK" not in stderr


def test_a_shortened_error_pickles_by_its_public_name():
    @pulse.kernel
    def k(q):
        d0 = get_drive_line(q)
        drive(d0, d0.get_calibration(pulse.gates.X))

    with pytest.raises(pulse.CompilationError) as caught:
        k(pulse.quantum_system("cat_chain:1").qudits[0])
    error = caught.value
    assert error.__cause__ is None and error.__suppress_context__
    assert type(error).__module__ == "cudaq_pulse"
    data = pickle.dumps(error)
    assert b"cudaq_pulse._errors" not in data
    back = pickle.loads(data)
    assert type(back) is pulse.CompilationError
    assert str(back) == str(error)
    assert back.__notes__ == error.__notes__
    assert back.code == error.code
