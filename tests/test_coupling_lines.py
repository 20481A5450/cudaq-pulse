# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Coupling lines of a controller: the qudits a ``CouplingLine`` acts on,
its conversion, limit and delay, its checks against the quantum system, and
that a controller without them is what it was."""

from __future__ import annotations

import dataclasses
import json
import pickle
import subprocess
import sys

import cudaq_pulse as pulse
import numpy as np
import pytest
from cudaq_pulse.controller import CouplingLine
from cudaq_pulse.quantum_systems import Coupling, PhysicalQudit
from cudaq_pulse.quantum_systems.tuning import ExchangeControl, FluxTuning

_TUNING = FluxTuning(ec_hz=1.65e8, ej_max_hz=2.6e10, asymmetry=0.47, idle_flux=0.0)
_EXCHANGE = ExchangeControl(
    unit="flux_quantum", amplitudes=(-0.2, 0.0, 0.2), exchange_hz=(9.0e6, 4.0e6, 9.0e6)
)


def _system(controllers, tuned=(0, 3, 4, 5)):
    """Six qudits: *tuned* have a tuning; 1-2 has its own control, 0-3 is
    coupled through charge, made through its qudits, 4-5 is always on."""
    return pulse.quantum_system(
        name="coupled",
        qudits={
            i: PhysicalQudit(
                i,
                5.0e9 + 1.0e8 * i,
                50.0,
                30.0,
                anharmonicity_hz=-2.0e8,
                tuning=_TUNING if i in tuned else None,
            )
            for i in range(6)
        },
        couplings=[
            Coupling((1, 2), 4.0e6, control=_EXCHANGE),
            Coupling((0, 3), 5.0e6, charge_coupling_hz=3e6),
            Coupling((4, 5), 1.0e6),
        ],
        control_system=pulse.ControlSystem(controllers=controllers),
    )


def test_a_line_is_named_by_the_set_of_its_qudits():
    own = CouplingLine(0, amplitude_per_volt=0.52, max_volts=1.0)
    assert own.qudits == (0,)
    assert own.amplitude_per_volt == 0.52 and own.max_volts == 1.0 and own.delay_ns == 0.0
    assert repr(own) == "CouplingLine(0, amplitude_per_volt=0.52, max_volts=1.0)"
    pair = CouplingLine((2, 1), delay_ns=2 * pulse.ns)
    assert pair.qudits == (1, 2) and pair.amplitude_per_volt is None and pair.max_volts is None
    assert repr(pair) == "CouplingLine((1, 2), delay_ns=2.0)"
    # A tuple, a list, a set and a range mean the same, in any order.
    assert pair == CouplingLine([1, 2], delay_ns=2.0) == CouplingLine({2, 1}, delay_ns=2.0)
    assert hash(pair) == hash(CouplingLine([2, 1], delay_ns=2.0))
    group = CouplingLine([5, 3, 4])
    assert group.qudits == (3, 4, 5) and group == CouplingLine(range(3, 6))
    assert repr(group) == "CouplingLine((3, 4, 5))"
    assert CouplingLine([3]) == CouplingLine(3) == CouplingLine((3,))
    assert CouplingLine(0) != 0
    assert CouplingLine(0) != CouplingLine(0, amplitude_per_volt=0.5, max_volts=1.0)
    for line in (own, pair, group):
        assert pickle.loads(pickle.dumps(line)) == line
        assert eval(repr(line), {"CouplingLine": CouplingLine}) == line


def test_a_line_states_limits_of_its_own():
    """A line states the limits its output has in place of its
    controller's (decision 343) and its slew in volts per ns (1822); they
    are kept, shown, compared, pickled and written to a system file."""
    line = CouplingLine(
        (1, 0),
        amplitude_per_volt=0.52,
        max_volts=0.5,
        max_volts_per_ns=0.1,
        sample_rate_ghz=1.0,
        cycles_per_timestep=4,
        min_idle_cycles=0,
        min_pulse_cycles=8,
        max_pulse_cycles=400,
        waveform_memory_samples=2048.0,
    )
    assert (line.max_volts_per_ns, line.sample_rate_ghz, line.cycles_per_timestep) == (
        0.1,
        1.0,
        4,
    )
    assert (line.min_idle_cycles, line.min_pulse_cycles, line.max_pulse_cycles) == (0, 8, 400)
    assert line.waveform_memory_samples == 2048 and type(line.waveform_memory_samples) is int
    assert repr(line) == (
        "CouplingLine((0, 1), amplitude_per_volt=0.52, max_volts=0.5, max_volts_per_ns=0.1, "
        "sample_rate_ghz=1.0, cycles_per_timestep=4, min_idle_cycles=0, min_pulse_cycles=8, "
        "max_pulse_cycles=400, waveform_memory_samples=2048)"
    )
    assert eval(repr(line), {"CouplingLine": CouplingLine}) == line
    assert pickle.loads(pickle.dumps(line)) == line
    assert line != CouplingLine((0, 1), amplitude_per_volt=0.52, max_volts=0.5)
    plain = CouplingLine(0)
    assert plain.max_volts_per_ns is None and plain.cycles_per_timestep is None
    assert plain.min_idle_cycles is None and plain.waveform_memory_samples is None
    # A pickle of a line made before it had limits of its own still loads.
    from cudaq_pulse._coupling_lines import _rebuilt

    assert _rebuilt((0,), 0.52, 1.0, 2.0) == CouplingLine(
        0, amplitude_per_volt=0.52, max_volts=1.0, delay_ns=2.0
    )
    # A system file holds them.
    box = pulse.Controller().with_coupling_lines([line])
    assert box.as_dict()["coupling_lines"] == [
        {
            "qudits": [0, 1],
            "amplitude_per_volt": 0.52,
            "max_volts": 0.5,
            "max_volts_per_ns": 0.1,
            "sample_rate_ghz": 1.0,
            "cycles_per_timestep": 4,
            "min_idle_cycles": 0,
            "min_pulse_cycles": 8,
            "max_pulse_cycles": 400,
            "waveform_memory_samples": 2048,
        }
    ]
    own = CouplingLine((1, 2), amplitude_per_volt=0.5, max_volts_per_ns=0.2, min_pulse_cycles=4)
    qs = _system([pulse.Controller().with_coupling_lines([own])])
    assert pulse.QuantumSystem.from_dict(qs.as_dict()) == qs
    read = pulse.QuantumSystem.from_dict(qs.as_dict()).control_system.controllers[0]
    assert read.coupling_lines == (own,)


def test_a_line_is_read_only():
    line = CouplingLine(0)
    with pytest.raises(AttributeError, match="read-only"):
        line.delay_ns = 1.0
    with pytest.raises(AttributeError, match="read-only"):
        del line.qudits


@pytest.mark.parametrize(
    ("make", "error", "match"),
    [
        (lambda: CouplingLine("01"), pulse.InvalidTypeError, "acts on a qudit or on several"),
        (lambda: CouplingLine(1.5), pulse.InvalidTypeError, "acts on a qudit or on several"),
        (lambda: CouplingLine(True), pulse.InvalidTypeError, "acts on a qudit or on several"),
        (lambda: CouplingLine([(1, 2)]), pulse.InvalidTypeError, r"got \(1, 2\) in"),
        (lambda: CouplingLine(-1), pulse.InvalidValueError, "negative carrier index -1"),
        (lambda: CouplingLine(()), pulse.InvalidValueError, "acts on no qudit"),
        (lambda: CouplingLine((1, 1)), pulse.InvalidValueError, "lists a qudit twice"),
        (
            lambda: CouplingLine(0, amplitude_per_volt=0),
            pulse.InvalidValueError,
            "a finite number other than 0, or None; got 0",
        ),
        (
            lambda: CouplingLine(0, amplitude_per_volt=10**400),
            pulse.InvalidValueError,
            "amplitude_per_volt",
        ),
        (
            lambda: CouplingLine(0, amplitude_per_volt=0.5, max_volts=-1.0),
            pulse.InvalidValueError,
            r"CouplingLine\(0\).max_volts is the most volts the output plays",
        ),
        (
            lambda: CouplingLine(0, max_volts=1.0),
            pulse.InvalidValueError,
            r"CouplingLine\(0\) declares max_volts but no amplitude_per_volt",
        ),
        (
            lambda: CouplingLine(0, max_volts_per_ns=1.0),
            pulse.InvalidValueError,
            r"CouplingLine\(0\) declares max_volts_per_ns but no amplitude_per_volt",
        ),
        (
            lambda: CouplingLine(0, amplitude_per_volt=0.5, max_volts_per_ns=0),
            pulse.InvalidValueError,
            r"CouplingLine\(0\).max_volts_per_ns is the most the output changes in one ns",
        ),
        (
            lambda: CouplingLine(0, cycles_per_timestep=0),
            pulse.InvalidValueError,
            r"CouplingLine\(0\).cycles_per_timestep must be an int of at least 1, or None; got 0",
        ),
        (
            lambda: CouplingLine(0, min_idle_cycles=-1),
            pulse.InvalidValueError,
            r"CouplingLine\(0\).min_idle_cycles must be an int of at least 0",
        ),
        (
            lambda: CouplingLine(0, min_pulse_cycles=1.5),
            pulse.InvalidValueError,
            r"CouplingLine\(0\).min_pulse_cycles must be an int of at least 0",
        ),
        (
            lambda: CouplingLine(0, min_pulse_cycles=8, max_pulse_cycles=4),
            pulse.InvalidValueError,
            r"CouplingLine\(0\).max_pulse_cycles must be at least its min_pulse_cycles \(8\)",
        ),
        (
            lambda: CouplingLine(0, waveform_memory_samples=0),
            pulse.InvalidValueError,
            r"CouplingLine\(0\).waveform_memory_samples must be an int of at least 1",
        ),
        (
            lambda: CouplingLine(0, sample_rate_ghz=-1.0),
            pulse.InvalidValueError,
            r"CouplingLine\(0\).sample_rate_ghz is the rate its output plays samples at",
        ),
        (
            lambda: CouplingLine(0, delay_ns=-1.0),
            pulse.InvalidValueError,
            r"CouplingLine\(0\).delay_ns is -1.0 ns; delays cannot be negative",
        ),
    ],
)
def test_a_line_names_what_is_wrong(make, error, match):
    with pytest.raises(error, match=match):
        make()


def test_a_controller_keeps_its_coupling_lines():
    lines = [CouplingLine(0, amplitude_per_volt=0.52), CouplingLine((1, 2))]
    controller = pulse.Controller().with_coupling_lines(lines)
    assert controller.coupling_lines == tuple(lines)
    assert hash(controller) == hash(pulse.Controller().with_coupling_lines(tuple(lines)))
    assert controller == pickle.loads(pickle.dumps(controller))
    assert controller != pulse.Controller()
    assert dataclasses.replace(controller, clock_ghz=1.0).coupling_lines == tuple(lines)
    # It is a Controller, of a class made from Controller that holds the lines.
    assert isinstance(controller, pulse.Controller) and type(controller) is not pulse.Controller
    assert type(controller).__name__ == "Controller"
    assert type(pulse.Controller().with_coupling_lines([])) is pulse.Controller
    assert type(controller.with_coupling_lines([])) is pulse.Controller
    assert controller.with_coupling_lines([CouplingLine(3)]).coupling_lines == (CouplingLine(3),)
    assert repr(controller) == f"{pulse.Controller()!r}.with_coupling_lines({lines!r})"
    # Its data is the controller's, and its lines; a system file lists them.
    listed = [{"qudits": [0], "amplitude_per_volt": 0.52}, {"qudits": [1, 2]}]
    assert controller.as_dict() == {**pulse.Controller().as_dict(), "coupling_lines": listed}
    system = pulse.ControlSystem(controllers=[controller])
    assert system.as_dict()["controllers"][0]["coupling_lines"] == listed


def test_a_controller_without_coupling_lines_is_what_it_was():
    plain = pulse.Controller(drive_lines=[0, 1], readout_lines=[0, 1])
    assert "coupling_lines" not in plain.as_dict()
    assert plain.coupling_lines == ()
    # It prints as before coupling lines existed, and so does one with them.
    assert "coupling_lines" not in repr(plain)
    system = pulse.ControlSystem(controllers=[plain])
    assert "coupling_lines" not in json.dumps(system.as_dict())
    # It pickles as it did before coupling lines existed.
    assert b"coupling_lines" not in pickle.dumps(plain)
    assert pickle.loads(pickle.dumps(plain)) == plain


def test_a_controller_takes_its_coupling_lines_as_a_keyword():
    # Controller(..., coupling_lines=lines) is the controller made without
    # them, with_coupling_lines(lines): equal, of the same class, empty
    # lines a plain controller, the lines checked as with_coupling_lines
    # checks them.
    lines = [CouplingLine((1, 2), amplitude_per_volt=0.31), CouplingLine(0)]
    given = pulse.Controller(clock_ghz=1.0, drive_lines=[0, 1], coupling_lines=lines)
    made = pulse.Controller(clock_ghz=1.0, drive_lines=[0, 1]).with_coupling_lines(lines)
    assert given == made and type(given) is type(made) and hash(given) == hash(made)
    assert given.coupling_lines == (CouplingLine(0), CouplingLine((1, 2), amplitude_per_volt=0.31))
    assert pulse.Controller(coupling_lines=()) == pulse.Controller()
    assert type(pulse.Controller(coupling_lines=[])) is pulse.Controller
    assert pulse.Controller(coupling_lines=iter(lines)) == pulse.Controller().with_coupling_lines(
        lines
    )
    with pytest.raises(pulse.InvalidValueError):
        pulse.Controller(coupling_lines=[CouplingLine(0), CouplingLine([0])])
    with pytest.raises(pulse.InvalidTypeError):
        pulse.Controller(coupling_lines=CouplingLine(0))
    with pytest.raises(TypeError, match="clock"):
        pulse.Controller(clock=1.0, coupling_lines=lines)
    # A made controller takes them as its field: replace, a pickle, and the
    # keyword given to its class.
    assert dataclasses.replace(given, clock_ghz=2.0).coupling_lines == given.coupling_lines
    assert pickle.loads(pickle.dumps(given)) == given
    assert type(given)(clock_ghz=1.0, drive_lines=[0, 1], coupling_lines=lines) == given
    assert dataclasses.replace(pulse.Controller(), coupling_lines=lines) == pulse.Controller(
        coupling_lines=lines
    )
    # A subclass of Controller takes the keyword too.

    @dataclasses.dataclass(frozen=True)
    class Boxed(pulse.Controller):
        serial: str = ""

    boxed = Boxed(serial="a", coupling_lines=lines)
    assert (
        isinstance(boxed, Boxed)
        and boxed.serial == "a"
        and boxed.coupling_lines == made.coupling_lines
    )
    assert boxed == Boxed(serial="a").with_coupling_lines(lines)


def test_a_controller_subclass_may_mix_in_an_abc_or_a_protocol():
    # Controller takes the keyword in its __new__, not by a metaclass, so a
    # subclass may have another metaclass, as on main.
    import abc
    import inspect
    from typing import Protocol, runtime_checkable

    class Named(abc.ABC):
        @abc.abstractmethod
        def label(self) -> str: ...

    @runtime_checkable
    class Labelled(Protocol):
        def label(self) -> str: ...

    @dataclasses.dataclass(frozen=True)
    class Box(pulse.Controller, Named):
        serial: str = ""

        def label(self) -> str:
            return self.serial

    @dataclasses.dataclass(frozen=True)
    class Rack(pulse.Controller, Labelled):
        serial: str = ""

        def label(self) -> str:
            return self.serial

    for cls in (Box, Rack):
        made = cls(serial="a", coupling_lines=[CouplingLine(0)])
        assert isinstance(made, cls) and made.label() == "a"
        assert made.coupling_lines == (CouplingLine(0),)
        assert type(cls(serial="b")) is cls
    assert isinstance(Box(), Named) and isinstance(Rack(), Labelled)
    # help() and editors see the keyword.
    parameter = inspect.signature(pulse.Controller).parameters["coupling_lines"]
    assert parameter.kind is inspect.Parameter.KEYWORD_ONLY and parameter.default == ()


def test_controller_new_refuses_what_is_no_controller_class():
    # Controller.__new__ is native: given something that is not a subclass
    # of Controller it raises, as object.__new__ does, and never crashes.
    code = (
        "import cudaq_pulse as pulse\n"
        "for given in (1, dict, list, None):\n"
        "    try:\n"
        "        pulse.Controller.__new__(given)\n"
        "    except TypeError as error:\n"
        "        print('TypeError', 'not a subtype of Controller' in str(error))\n"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert out.returncode == 0, out.stderr[-2000:]
    assert out.stdout.split() == ["TypeError", "True"] * 4


def test_lines_that_come_out_empty_or_are_no_collection_are_as_with_coupling_lines():
    plain = pulse.Controller(clock_ghz=1.0)
    for empty in ((), [], iter(()), (line for line in ())):
        made = pulse.Controller(clock_ghz=1.0, coupling_lines=empty)
        assert made == plain and type(made) is pulse.Controller
        assert "coupling_lines" not in vars(made)
    for wrong in (None, 0, "", CouplingLine(0)):
        with pytest.raises(pulse.InvalidTypeError) as given:
            pulse.Controller(coupling_lines=wrong)
        with pytest.raises(pulse.InvalidTypeError) as method:
            pulse.Controller().with_coupling_lines(wrong)
        assert str(given.value) == str(method.value)


def test_the_keyword_leaves_the_callers_keywords_and_overrides_as_they_are():
    import ctypes

    lines = [CouplingLine(0)]
    # A caller's own dict (as C code passes one) keeps its keys.
    call = ctypes.pythonapi.PyObject_Call
    call.restype = ctypes.py_object
    call.argtypes = [ctypes.py_object, ctypes.py_object, ctypes.py_object]
    keywords = {"clock_ghz": 1.0, "coupling_lines": ()}
    assert call(pulse.Controller, (), keywords) == pulse.Controller(clock_ghz=1.0)
    assert keywords == {"clock_ghz": 1.0, "coupling_lines": ()}

    class Passes(pulse.Controller):
        def __new__(cls, *args, **kwargs):
            return super().__new__(cls, *args, **kwargs)

    class Drops(pulse.Controller):
        def __new__(cls, *args, **kwargs):
            return super().__new__(cls)

    class Tagged(pulse.Controller):
        def __init__(self, *args, tag=0, **kwargs):
            super().__init__(*args, **kwargs)
            object.__setattr__(self, "tag", tag)

    for cls in (Passes, Drops, Tagged):
        assert type(cls()) is cls
        assert type(cls(coupling_lines=())) is cls
        made = cls(clock_ghz=1.0, coupling_lines=lines)
        assert isinstance(made, cls) and made.coupling_lines == (CouplingLine(0),)
        assert made == cls(clock_ghz=1.0).with_coupling_lines(lines)
    tagged = Tagged(tag=5, coupling_lines=lines)
    assert tagged.tag == 5 and tagged.coupling_lines == (CouplingLine(0),)
    assert Tagged(tag=6).tag == 6


def test_controllers_init_and_new_name_their_class_and_module():
    # Sphinx (napoleon) reads __qualname__ and __module__ of every member.
    pulse.Controller()
    init = pulse.Controller.__dict__["__init__"]
    assert init.__qualname__ == "Controller.__init__"
    assert isinstance(init.__module__, str)
    new = pulse.Controller.__dict__["__new__"]
    assert isinstance(new.__qualname__, str)
    assert isinstance(new.__module__, str)


def test_a_dataclass_subclass_signature_names_the_keyword():
    import inspect

    @dataclasses.dataclass(frozen=True)
    class Racked(pulse.Controller):
        serial: str = ""

    parameters = inspect.signature(Racked).parameters
    assert list(parameters)[-2:] == ["serial", "coupling_lines"]
    assert parameters["coupling_lines"].kind is inspect.Parameter.KEYWORD_ONLY
    assert "clock_ghz" in inspect.signature(pulse.Controller).parameters
    assert Racked(serial="a", coupling_lines=[CouplingLine(0)]).coupling_lines == (CouplingLine(0),)


def test_a_controller_mixed_with_a_builtin_is_made_as_that_builtin_makes_it():
    # A subclass that mixes in dict or an exception has their layout: it is
    # made by their __new__, as without Controller's, plain and with lines.
    code = (
        "import cudaq_pulse as pulse\n"
        "from cudaq_pulse.controller import CouplingLine\n"
        "class D(pulse.Controller, dict): pass\n"
        "class E(pulse.Controller, Exception): pass\n"
        "L = [CouplingLine(0)]\n"
        "for d in (D(), D(coupling_lines=L)):\n"
        "    d['a'] = 1\n"
        "    print(d['a'], len(d), isinstance(d, D))\n"
        "for e in (E(), E(coupling_lines=L)):\n"
        "    print(repr(str(e)), e.args, isinstance(e, E))\n"
        "    try:\n"
        "        raise e\n"
        "    except E as caught:\n"
        "        print(caught is e)\n"
        "print(D(coupling_lines=L).coupling_lines == (CouplingLine(0),))\n"
        "print(E(coupling_lines=L).coupling_lines == (CouplingLine(0),))\n"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert out.returncode == 0, out.stderr[-2000:]
    assert out.stdout.split("\n")[:-1] == [
        "1 1 True",
        "1 1 True",
        "'' () True",
        "True",
        "'' () True",
        "True",
        "True",
        "True",
    ]


def test_a_controller_mixed_with_an_extension_type_is_made_by_its_new():
    # deque, array, BytesIO and Decimal (a heap type on 3.13 and later) are
    # made by their own __new__, as without Controller's.
    code = (
        "import array, collections, decimal, io\n"
        "import cudaq_pulse as pulse\n"
        "from cudaq_pulse.controller import CouplingLine\n"
        "class Q(pulse.Controller, collections.deque): pass\n"
        "class A(pulse.Controller, array.array): pass\n"
        "class B(pulse.Controller, io.BytesIO): pass\n"
        "class De(pulse.Controller, decimal.Decimal): pass\n"
        "for given in ({}, {'coupling_lines': [CouplingLine(0)]}):\n"
        "    q = Q(**given); q.append(1); print(list(q))\n"
        "    try:\n"
        "        A(**given)\n"
        "    except TypeError as error:\n"
        "        print('TypeError', 'argument' in str(error))\n"
        "    b = B(**given); b.write(b'ab'); print(b.getvalue())\n"
        "    print(str(De(**given)), len(De(**given).coupling_lines))\n"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert out.returncode == 0, out.stderr[-2000:]
    assert out.stdout.split("\n")[:-1] == [
        "[1]",
        "TypeError True",
        "b'ab'",
        "0 0",
        "[1]",
        "TypeError True",
        "b'ab'",
        "0 1",
    ]


def test_a_mixins_own_new_after_controller_runs():
    import fractions

    class NewMix:
        def __new__(cls, *args: object, **kwargs: object) -> NewMix:
            made = super().__new__(cls)
            made.made_by = 1  # type: ignore[attr-defined]
            return made

    class Seeded(dict):  # type: ignore[type-arg]
        def __new__(cls, *args: object, **kwargs: object) -> Seeded:
            made = super().__new__(cls)
            made["seed"] = 1
            return made

    class Once:
        made: object = None

        def __new__(cls, *args: object, **kwargs: object) -> Once:
            if cls.made is None:
                cls.made = super().__new__(cls)
            return cls.made  # type: ignore[return-value]

    class F(pulse.Controller, fractions.Fraction):
        pass

    class A1(pulse.Controller, NewMix):
        pass

    class A3(pulse.Controller, Seeded):
        pass

    class A4(pulse.Controller, Once):
        pass

    for given in ({}, {"coupling_lines": [CouplingLine(0)]}):
        assert F(3, 4, **given).numerator == 3  # type: ignore[call-arg]
        assert A1(**given).made_by == 1  # type: ignore[attr-defined]
        assert dict(A3(**given)) == {"seed": 1}
    assert A4() is A4()


# At module level, so that pickle finds it.
class ControllerOSError(pulse.Controller, OSError):
    pass


def test_an_oserror_mixin_takes_its_fields_as_keywords():
    import copy

    made = ControllerOSError(clock_ghz=1.0)
    assert made.clock_ghz == 1.0
    assert pickle.loads(pickle.dumps(made)).clock_ghz == 1.0
    assert copy.copy(made).clock_ghz == 1.0
    lines = ControllerOSError(clock_ghz=1.0, coupling_lines=[CouplingLine(0)])
    assert (lines.clock_ghz, lines.coupling_lines) == (1.0, (CouplingLine(0),))


def test_a_builtin_mixin_is_given_its_own_keywords():
    # A built-in's __new__ gets the keywords that are not the class's fields
    # (str's encoding, int's base, complex's real and imag, datetime's
    # tzinfo), as without Controller's __new__; the fields go to __init__.
    import datetime

    def mixin(base: type) -> type:
        class Own(pulse.Controller, base):  # type: ignore[misc, valid-type]
            def __init__(
                self,
                *args: object,
                clock_ghz: float | None = None,
                coupling_lines: object = (),
                **rest: object,
            ) -> None:
                pulse.Controller.__init__(self, clock_ghz=clock_ghz, coupling_lines=coupling_lines)

        return Own

    lines = {"coupling_lines": [CouplingLine(0)]}
    for given in ({}, lines):
        text = mixin(str)(b"x", encoding="ascii", clock_ghz=1.0, **given)
        assert (str.__str__(text), text.clock_ghz) == ("x", 1.0)
        assert complex(mixin(complex)(real=1, imag=2, **given)) == 1 + 2j
        assert int(mixin(int)("ff", base=16, **given)) == 255
        utc = datetime.UTC
        assert mixin(datetime.datetime)(2020, 1, 2, tzinfo=utc, **given).tzinfo is utc
        assert len(mixin(str)(b"x", encoding="ascii", **given).coupling_lines) == len(
            given.get("coupling_lines", ())
        )


def test_the_first_signature_read_names_every_field():
    code = (
        "import inspect, cudaq_pulse as pulse\n"
        "first = inspect.signature(pulse.Controller)\n"
        "print(list(first.parameters) == list(inspect.signature(pulse.Controller).parameters))\n"
        "print('clock_ghz' in first.parameters, list(first.parameters)[-1])\n"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert out.returncode == 0, out.stderr[-2000:]
    assert out.stdout.split() == ["True", "True", "coupling_lines"]


def test_controller_new_without_a_class_raises_as_object_new_does():
    with pytest.raises(TypeError, match="not enough arguments"):
        pulse.Controller.__new__()


def test_a_dataclass_subclass_keeps_the_init_its_class_body_wrote():
    import inspect

    @dataclasses.dataclass(frozen=True)
    class OwnInit(pulse.Controller):
        x: int = 0

        def __init__(self, x: int = 0, tag: int = 1, **rest: object) -> None:
            object.__setattr__(self, "tag", tag)
            super().__init__(**rest)
            object.__setattr__(self, "x", x)

    lines = [CouplingLine(0)]
    made = OwnInit(x=2, tag=5, coupling_lines=lines)
    assert (made.x, made.tag, made.coupling_lines) == (2, 5, (CouplingLine(0),))
    assert isinstance(made, OwnInit)
    plain = OwnInit(tag=6)
    assert (plain.tag, plain.coupling_lines) == (6, ())
    # Its signature is its __init__'s, which takes the keyword in **rest.
    assert list(inspect.signature(OwnInit).parameters) == ["x", "tag", "rest"]

    @dataclasses.dataclass(frozen=True)
    class Closed(pulse.Controller):
        def __init__(self, tag: int = 1) -> None:
            super().__init__()
            object.__setattr__(self, "tag", tag)

    assert Closed(tag=3).tag == 3
    assert list(inspect.signature(Closed).parameters) == ["tag"]
    with pytest.raises(TypeError, match="coupling_lines"):
        Closed(coupling_lines=lines)


def test_a_made_class_takes_its_lines_as_a_keyword_only_tuple():
    import inspect

    @dataclasses.dataclass(frozen=True)
    class Racked(pulse.Controller):
        serial: str = ""

    lines = [CouplingLine(0)]
    for made in (pulse.Controller(coupling_lines=lines), Racked(coupling_lines=lines)):
        keyword = inspect.signature(type(made)).parameters["coupling_lines"]
        assert keyword.kind is inspect.Parameter.KEYWORD_ONLY
        assert keyword.annotation == "tuple[CouplingLine, ...]"
        assert keyword.default == ()
        assert keyword == inspect.signature(pulse.Controller).parameters["coupling_lines"]


def test_the_module_loads_only_when_coupling_lines_are_used():
    code = (
        "import sys, cudaq_pulse as pulse\n"
        "c = pulse.Controller(drive_lines=[0], readout_lines=[0])\n"
        "pulse.ControlSystem(controllers=[c]).as_dict()\n"
        "s = pulse.ControlSystem(controllers=[c])\n"
        "qs = pulse.quantum_system('transmon_lattice:2', control_system=s)\n"
        "print('cudaq_pulse._coupling_lines' in sys.modules)\n"
        "pulse.controller.CouplingLine(0)\n"
        "print('cudaq_pulse._coupling_lines' in sys.modules)\n"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.split() == ["False", "True"]


def test_a_quantum_system_takes_the_lines_it_has_controls_for():
    lines = [
        CouplingLine(0, amplitude_per_volt=0.52, max_volts=1.0),
        CouplingLine((1, 2), amplitude_per_volt=0.31),
        CouplingLine(3, delay_ns=2.0),
    ]
    qs = _system([pulse.Controller().with_coupling_lines(lines)])
    assert qs.control_system.controllers[0].coupling_lines == tuple(lines)
    assert pickle.loads(pickle.dumps(qs)).control_system == qs.control_system
    data = json.loads(json.dumps(qs.as_dict()))
    assert data["control_system"]["controllers"][0]["coupling_lines"] == [
        {"qudits": [0], "amplitude_per_volt": 0.52, "max_volts": 1.0},
        {"qudits": [1, 2], "amplitude_per_volt": 0.31},
        {"qudits": [3], "delay_ns": 2.0},
    ]
    loaded = pulse.QuantumSystem.from_dict(data)
    assert loaded.control_system.controllers[0].coupling_lines == tuple(lines)
    assert loaded == qs


def test_an_export_is_byte_for_byte_what_it_is_without_the_controllers_coupling_lines():
    """The ``limits`` of an export hold no coupling line: a controller's
    coupling lines are in its ``as_dict()`` and in a system file, and every
    export of a program for it is the export for the controller without
    them, byte for byte, in both controller formats and for the emulator."""

    @pulse.kernel
    def one(q):
        drive(get_drive_line(q), square(20, 0.1))

    @pulse.kernel
    def rounds(q, n: int):
        line = get_drive_line(q)
        for _ in range(n):
            drive(line, square(20, 0.1))
            wait(line, 40)

    @pulse.kernel
    def read(q, amplitude: float):
        drive(get_drive_line(q), square(20, amplitude))
        return readout(get_readout_line(q), square(200, 0.05))

    plain = pulse.Controller()
    wired = plain.with_coupling_lines(
        [CouplingLine(3, amplitude_per_volt=0.5, max_volts=1.0), CouplingLine(4)]
    )
    assert wired.as_dict()["coupling_lines"] == [
        {"qudits": [3], "amplitude_per_volt": 0.5, "max_volts": 1.0},
        {"qudits": [4]},
    ]
    assert wired._as_limits() == plain._as_limits()
    texts = []
    for controller in (plain, wired):
        qs = pulse.quantum_system(
            "transmon_surface17", control_system=pulse.ControlSystem(controllers=[controller])
        )
        q = qs.qudits[3]
        made = []
        for lowered in (one.lower(q), rounds.lower(q, 50), read.lower(q, 0.1)):
            made.append(lowered.export_to_controller())
            made.append(lowered.export_to_controller(version=2))
            made.append(lowered.export_to_emulator())
        texts.append([json.dumps(export, sort_keys=True) for export in made])
    assert len(texts[0]) == 9 and texts[0] == texts[1]
    assert all("coupling_lines" not in text for text in texts[1])
    # The system file of the same system carries them.
    qs = pulse.quantum_system(
        "transmon_surface17", control_system=pulse.ControlSystem(controllers=[wired])
    )
    listed = qs.as_dict()["control_system"]["controllers"][0]["coupling_lines"]
    assert listed == [
        {"qudits": [3], "amplitude_per_volt": 0.5, "max_volts": 1.0},
        {"qudits": [4]},
    ]
    assert pulse.QuantumSystem.from_dict(qs.as_dict()) == qs


def test_a_system_file_with_links_keeps_the_lines_of_the_controllers_they_name():
    wired = pulse.Controller(drive_lines=[0, 1, 2]).with_coupling_lines([CouplingLine(0)])
    other = pulse.Controller(drive_lines=[3, 4, 5], clock_ghz=1.0)
    control = pulse.ControlSystem(
        controllers=[wired, other],
        links={"feedback": pulse.Link(controllers=[wired, other])},
    )
    qs = pulse.quantum_system(
        name="six",
        qudits={
            i: PhysicalQudit(i, 5.0e9 + 1.0e8 * i, 50.0, 30.0, tuning=_TUNING if i == 0 else None)
            for i in range(6)
        },
        couplings=[Coupling((1, 2), 4.0e6)],
        control_system=control,
    )
    data = json.loads(json.dumps(qs.as_dict()))
    loaded = pulse.QuantumSystem.from_dict(data)
    assert loaded == qs and loaded.control_system == control
    assert loaded.control_system.links["feedback"].controllers[0].coupling_lines == (
        CouplingLine(0),
    )
    # Coupling lines anywhere but on a controller are not a key there.
    data["control_system"]["controllers"][1]["processors"] = [{"coupling_lines": []}]
    with pytest.raises(pulse.QuantumSystemDefinitionError):
        pulse.QuantumSystem.from_dict(data)


def test_the_shipped_system_takes_lines_to_the_tunings_its_calibration_gives():
    lines = [CouplingLine(3, amplitude_per_volt=0.5), CouplingLine(10)]
    qs = pulse.quantum_system(
        "transmon_surface17",
        control_system=pulse.ControlSystem(
            controllers=[pulse.Controller().with_coupling_lines(lines)]
        ),
    )
    assert qs.control_system.controllers[0].coupling_lines == tuple(lines)
    # X2-D4 (10, 3) interacts through its qudits' tunings: no line of its own.
    with pytest.raises(pulse.QuantumSystemDefinitionError) as raised:
        pulse.quantum_system(
            "transmon_surface17",
            control_system=pulse.ControlSystem(
                controllers=[
                    pulse.Controller().with_coupling_lines([*lines, CouplingLine((10, 3))])
                ]
            ),
        )
    (problem,) = raised.value.problems
    assert problem.message == (
        "the coupling of qudits 3 and 10 has no control of its own: its exchange is made "
        "through its qudits' tunings (charge_coupling_hz)"
    )
    assert problem.fix == (
        "the lines that reach its qudits are CouplingLine(3, amplitude_per_volt=0.5), "
        "CouplingLine(10)"
    )


@pytest.mark.parametrize(
    ("line", "message", "fix"),
    [
        (CouplingLine(7), "qudit 7 is not in the quantum system", "it has qudits 0..5"),
        (
            CouplingLine(1),
            "qudit 1 has no tuning, so no coupling line reaches it",
            "give it one: PhysicalQudit(1, ..., tuning=...)",
        ),
        (
            CouplingLine((1, 3)),
            "qudits 1 and 3 are not coupled, so no coupling line reaches their control",
            "list the pair in the quantum system's couplings",
        ),
        (
            CouplingLine((4, 5)),
            "the coupling of qudits 4 and 5 has no control: it is always on",
            "give it what turns it on: Coupling((4, 5), ..., control=...)",
        ),
        (
            CouplingLine((0, 3)),
            "the coupling of qudits 0 and 3 has no control of its own: its exchange is made "
            "through its qudits' tunings (charge_coupling_hz)",
            "the lines that reach its qudits are CouplingLine(0)",
        ),
        (
            CouplingLine([3, 4, 5]),
            "acts on qudits 3, 4 and 5; a quantum system declares the control of one qudit "
            "(its tuning) or of the coupling of two in this release, so nothing says what a "
            "line of three or more does",
            "CouplingLine((0, 1))",
        ),
    ],
)
def test_a_line_that_reaches_no_control_is_refused_at_its_path(line, message, fix):
    with pytest.raises(pulse.QuantumSystemDefinitionError) as raised:
        _system([pulse.Controller().with_coupling_lines([CouplingLine(0), line])])
    (problem,) = raised.value.problems
    assert problem.path == "control_system.controllers[0].coupling_lines[1]"
    assert problem.message == message and fix in problem.fix


@pytest.mark.parametrize(
    ("given", "error", "match"),
    [
        ([0], pulse.InvalidTypeError, "holds CouplingLines, as CouplingLine"),
        (CouplingLine(0), pulse.InvalidTypeError, "is a collection of CouplingLine"),
        (5, pulse.InvalidTypeError, "is a collection of CouplingLine"),
        (None, pulse.InvalidTypeError, "is a collection of CouplingLine"),
        (np.array([1.0]), pulse.InvalidTypeError, "holds CouplingLines, as CouplingLine"),
        ({CouplingLine(0): 1}, pulse.InvalidTypeError, "is a collection of CouplingLine"),
        (
            [CouplingLine(0), CouplingLine(0, delay_ns=2.0)],
            pulse.InvalidValueError,
            "reached by two coupling lines",
        ),
        (
            [CouplingLine(3), CouplingLine([3])],
            pulse.InvalidValueError,
            r"qudit 3's tuning is reached by two coupling lines, CouplingLine\(3\) and "
            r"CouplingLine\(3\)",
        ),
    ],
)
def test_a_controllers_lines_are_checked_where_it_is_built(given, error, match):
    with pytest.raises(error, match=match):
        pulse.Controller().with_coupling_lines(given)
    line = CouplingLine(0)
    with pytest.raises(pulse.InvalidValueError, match="reached by two coupling lines"):
        pulse.Controller().with_coupling_lines([line, line])
    # A changed copy of a controller that has lines is checked as it is built, too.
    wired = pulse.Controller().with_coupling_lines([CouplingLine(5)])
    with pytest.raises(error, match=match):
        dataclasses.replace(wired, coupling_lines=given)
    assert dataclasses.replace(wired, coupling_lines=[line]).coupling_lines == (line,)
    assert dataclasses.replace(wired, clock_ghz=1.0).coupling_lines == wired.coupling_lines


def test_controllers_compare_by_their_lines_however_they_are_given():
    lines = [CouplingLine(0), CouplingLine((1, 2))]
    as_list, as_tuple = (
        pulse.Controller().with_coupling_lines(lines),
        pulse.Controller().with_coupling_lines(tuple(lines)),
    )
    assert as_list == as_tuple and hash(as_list) == hash(as_tuple)
    assert as_list.coupling_lines == tuple(lines)
    assert pulse.Controller().with_coupling_lines(iter(lines)) == as_tuple
    # The lines are a set: any order, and a set of them, give one controller.
    backwards = pulse.Controller().with_coupling_lines(lines[::-1])
    assert backwards == as_tuple and hash(backwards) == hash(as_tuple)
    assert backwards.coupling_lines == tuple(lines)
    assert pickle.dumps(backwards) == pickle.dumps(as_tuple)
    assert pickle.loads(pickle.dumps(backwards)) == as_tuple
    assert pulse.Controller().with_coupling_lines(set(lines)) == as_tuple
    assert pulse.Controller().with_coupling_lines(np.array([])) == pulse.Controller()
    assert pulse.Controller().with_coupling_lines([]) == pulse.Controller()
    assert hash(pulse.Controller().with_coupling_lines([])) == hash(pulse.Controller())


def test_a_control_is_reached_from_one_controller():
    first = pulse.Controller(drive_lines=[0]).with_coupling_lines(
        [CouplingLine(0), CouplingLine((1, 2))]
    )
    second = pulse.Controller(drive_lines=[1]).with_coupling_lines([CouplingLine([2, 1])])
    with pytest.raises(pulse.QuantumSystemDefinitionError) as raised:
        _system([first, second])
    (problem,) = raised.value.problems
    assert problem.path == "control_system.controllers[1].coupling_lines[0]"
    assert problem.message == (
        "the control of qudits 1 and 2 is also reached by controllers[0].coupling_lines[1]"
    )
    assert problem.fix == "a control is reached by one coupling line"


def test_a_system_file_names_a_coupling_line_that_is_not_one():
    qs = _system([pulse.Controller().with_coupling_lines([CouplingLine(0)])])
    data = json.loads(json.dumps(qs.as_dict()))
    lines = data["control_system"]["controllers"][0]["coupling_lines"]
    for entry, match in (
        ({"amplitude_per_volt": 0.5}, "is missing"),
        ({"qudits": 0}, "must be the list of the qudits the line acts on"),
        ({"qudits": [0], "target": [0]}, "target"),
        ({"qudits": [0], "amplitude_per_volt": 0}, "a finite number other than 0"),
    ):
        lines[0] = entry
        with pytest.raises(pulse.QuantumSystemDefinitionError, match=match) as raised:
            pulse.QuantumSystem.from_dict(data)
        assert any(
            p.path.startswith("control_system.controllers[0].coupling_lines[0]")
            for p in raised.value.problems
        ), str(raised.value)


@pytest.mark.parametrize(
    ("lines", "path", "match"),
    [
        (5, "control_system.controllers[0].coupling_lines", "must be a list of coupling lines"),
        (None, "control_system.controllers[0].coupling_lines", "must be a list of coupling lines"),
        ({}, "control_system.controllers[0].coupling_lines", "must be a list of coupling lines"),
        (
            [{"qudits": [3]}, {"qudits": [0]}, {"qudits": [3]}],
            "control_system.controllers[0].coupling_lines[2]",
            "qudit 3's tuning is reached by two coupling lines, this one and "
            "control_system.controllers[0].coupling_lines[0]",
        ),
    ],
)
def test_a_system_files_coupling_lines_are_reported_at_their_own_path(lines, path, match):
    qs = _system([pulse.Controller().with_coupling_lines([CouplingLine(0)])])
    data = json.loads(json.dumps(qs.as_dict()))
    data["control_system"]["controllers"][0]["coupling_lines"] = lines
    with pytest.raises(pulse.QuantumSystemDefinitionError) as raised:
        pulse.QuantumSystem.from_dict(data)
    found = {p.path: p.message for p in raised.value.problems}
    assert path in found and match in found[path], found


def test_a_problem_names_the_line_where_it_was_given():
    # Kept in the order of their qudits; a problem's path is where the line
    # was given.
    always_on = CouplingLine((4, 5))
    with pytest.raises(pulse.QuantumSystemDefinitionError) as raised:
        _system([pulse.Controller().with_coupling_lines([always_on, CouplingLine(0)])])
    (problem,) = raised.value.problems
    assert problem.path == "control_system.controllers[0].coupling_lines[0]"
    assert problem.value == always_on
    qs = _system([pulse.Controller().with_coupling_lines([CouplingLine((1, 2)), CouplingLine(0)])])
    data = json.loads(json.dumps(qs.as_dict()))
    data["control_system"]["controllers"][0]["coupling_lines"] = [
        {"qudits": [4, 5]},
        {"qudits": [0]},
    ]
    with pytest.raises(pulse.QuantumSystemDefinitionError) as raised:
        pulse.QuantumSystem.from_dict(data)
    assert [p.path for p in raised.value.problems] == [
        "control_system.controllers[0].coupling_lines[0]"
    ]


def test_the_native_librarys_read_only_sections_are_named_as_valgrind_reads_them():
    # The perf gate's Valgrind (3.22) reads no symbol of the library when a
    # section whose name does not start with ".rodata" follows .rodata, so
    # the coupling lines' own section of text is named ".rodata_...".
    import struct
    from pathlib import Path

    from cudaq_pulse._native import _cudaq_pulse_native as native

    data = Path(native.__file__).read_bytes()
    if data[:4] != b"\x7fELF" or data[4] != 2 or data[5] != 1:
        pytest.skip("reads a 64-bit little-endian ELF library")
    (shoff,) = struct.unpack_from("<Q", data, 0x28)
    shentsize, shnum, shstrndx = struct.unpack_from("<HHH", data, 0x3A)
    headers = [struct.unpack_from("<IIQQQQ", data, shoff + i * shentsize) for i in range(shnum)]
    names_at = headers[shstrndx][4]

    def name(header: tuple[int, ...]) -> str:
        start = names_at + header[0]
        return data[start : data.index(b"\0", start)].decode()

    names = [name(h) for h in headers]
    assert ".rodata_cudaq_pulse_lines" in names, names
    assert "cudaq_pulse_lines" not in names, names
