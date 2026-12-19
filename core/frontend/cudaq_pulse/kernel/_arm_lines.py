# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Lines first fetched in an arm of an if.

A line a kernel first fetches in an arm of an if is that arm's own: the
tracer drops it when the if ends (``_branch_journal``), and the program is
the one with the fetch in the arm, the if yielding nothing of it. Where the
kernel fetches the same line again after that if, the two fetches would
hold the qudit's line twice, which no schedule takes: the program becomes
the one of a kernel that fetches the line before the if. The arm's fetch
is given the place before the outermost if that closed around it, every if
from there down to the fetch yields the line, and the fetch after the if
takes the outermost if's results (``_materialized``). Nothing is traced
again: the kernel's own Python in the arm runs once, as in any if. The
records stay where the trace wrote them, so that every place the trace
keeps in the builder's records still holds; the builder gives them with
the fetch moved, the second fetch left out and the ifs' end records with
the line's yields (``_hook``, ``_state``). A rollback to a place before the
second fetch takes all of that back with it. A kernel that never fetches
the line again after the if runs none of it.

The other arm of the same if may fetch the line too, as its own; its fetch
names the values of the first (``_renamed``), so that, moved before the if,
the first fetch is the one fetch of both arms and the second is left out.
The fetch after the if, left out, is kept as any first fetch: made in an
arm of a later if and fetched again after that one, it takes the later
if's results in turn, and a fetch moved before an inner if moves before
the outer one.

A qudit made inside the if (after the value it tests; a kernel makes its
qudits as its trace begins, so none is) has no line before it: a later
first fetch of its line outside that if is refused, saying to fetch the
line before the if; so is one this module cannot move (an arm's fetch
inside a loop or a block in the if, a fetch again inside a loop opened
since the if, or a line of another kind). A kept loop fetches its body's
lines once, before it (``_emitter._roll``), so a fetch inside the loop the
arm's fetch was made in is left to the loop.

The tracer calls this only on a first fetch from the first if of the trace
on, when the builder makes ``_arm_lines`` a dict: a kernel without ifs runs
nothing of it. What is kept is the builder's ``_arm_lines``: line key to
the regions open at the arm's fetch (each one's mark, and whether it was in
its else arm), the fetch's entry in the tracer's log of acquisitions
(``_lines.log``) with its place there, where the records of the line's
fetches in arms begin, and what was kept before (a fetch traced and undone
leaves it); under None, the channels of such lines that
the ifs dropped, with where the trace was. A mark is the object the
builder puts in each if's and loop's region record as it opens it
(``packed_ir_builder``), so a checkpoint's copy of a region carries the
same mark, and a region rolled back and traced again keeps it. A loop body
traced and undone takes its acquisitions out of the log
(``_emitter._roll``): a fetch it recorded is gone with them. A builder
without regions (``ir_builder.PythonIRBuilder``) has no ``_arm_lines`` and
refuses nothing here."""

from __future__ import annotations

import weakref
from array import array
from typing import Any

from .._errors import CompilationError

_KINDS = {
    "get_drive_line": "drive line",
    "get_readout_line": "readout line",
    "get_coupling_line": "coupling line",
    "get_move_line": "move line",
}

# The records of a line's fetch, by opcode (``packed_ir_builder``,
# ``_coupling``, ``_moves``): how many of its values the record names,
# from its third word on.
_FETCHES = {0: 2, 1: 2, 44: 1, 52: 1}
_IF_BEGIN, _ELSE, _IF_END = 31, 32, 33
_FOR_BEGIN, _FOR_END, _BLOCK_BEGIN, _BLOCK_END = 29, 30, 34, 35


def _open(regions: list[dict[str, Any]], mark: object) -> bool:
    return any(region.get("mark") is mark for region in regions)


def first_fetch(
    emitter: Any, key: tuple[Any, str], fetch: str, qudits: list[Any] | None = None
) -> None:
    """Records the first fetch *fetch* of the line *key* (not held) in an
    arm, or has it take the line an earlier arm fetched (or refuses it), as
    the module docstring says. *qudits*: a coupling line's, which the log
    of acquisitions does not list; any other fetch is the log's last
    entry."""
    b = emitter.b
    regions: list[dict[str, Any]] = getattr(b, "_regions", None) or []
    log: list[Any] | None = None if fetch == "get_coupling_line" else emitter._lines.log
    kept: Any = getattr(b, "_arm_lines", None)
    starts: tuple[int, ...] = ()
    shared = 0
    seen: Any = None
    if kept:
        seen = kept.get(key)
        while seen is not None:
            path, place, logged, earlier = seen[:4]
            undone = logged is not None and (
                log is None or place >= len(log) or log[place] is not logged
            )
            if undone:
                # A fetch traced and undone (a loop's body traced as it is)
                # leaves what was kept before it.
                seen = seen[4] if len(seen) > 4 else None
            else:
                arm = next((m for m, _ in reversed(path) if m.__class__ is list), None)
                loop = next((m for m, _ in reversed(path) if m.__class__ is not list), None)
                if arm is not None and _open(regions, arm):
                    # The other arm of the if the line was fetched in, whose
                    # record begins two words before its mark.
                    starts = earlier
                    shared = arm[0] - 2
                elif loop is None or not _open(regions, loop):
                    _again(emitter, key, fetch, qudits, seen, regions, log)
                    return
                break
    for region in reversed(regions):
        if "if" in region:
            break
    else:
        return
    assert kept is not None
    if starts:
        _after(emitter, key, ("renamed", starts[-1], shared))
    path = tuple([(region["mark"], "else" in region) for region in regions])
    start = b._cur
    # What was kept before, for a trace that undoes this fetch.
    if log:
        kept[key] = (path, len(log) - 1, log[-1], (*starts, start), seen)
    else:
        kept[key] = (path, 0, None, (*starts, start), seen)


def _refused(b: Any, fetch: str) -> CompilationError:
    kind = _KINDS[fetch]
    # A call's fetch names the call and its qudits
    # (_definition_calls.traced_call).
    caller = getattr(b, "call_fetching", None)
    if caller is not None:
        name, places = caller
        which = "qudits" if len(places) > 1 else "qudit"
        said = f"{name} takes the {kind} of its {which} {' and '.join(places)}"
    elif fetch == "get_move_line":
        said = f"{fetch}() fetches the {kind} again"
    else:
        said = f"{fetch}() fetches the {kind} of this qudit again"
    return CompilationError(
        f"{said}: the line was first fetched in an arm of an if, which holds it for "
        f"that arm only; fetch it before the if, with {fetch}(), so that every use "
        f"takes the same line",
        code="unsupported_construct",
    )


def _again(
    emitter: Any,
    key: tuple[Any, str],
    fetch: str,
    qudits: list[Any] | None,
    seen: tuple[Any, ...],
    regions: list[dict[str, Any]],
    log: list[Any] | None,
) -> None:
    """The line *key*, fetched in an arm of an if that has closed (*seen*,
    what is kept of it), is fetched again: the fetch about to be written
    takes the results of that if, once the line is fetched before it
    (``_materialized``); refused where it cannot be."""
    b = emitter.b
    path = seen[0]
    depth = 0
    for (mark, other), region in zip(path, regions, strict=False):
        if region.get("mark") is not mark or ("else" in region) != other:
            break
        depth += 1
    if depth == len(path) or path[depth][0].__class__ is not list or _open(regions, path[depth][0]):
        raise _refused(b, fetch)
    # A loop opened since would take the if's results in each of its rounds.
    if any("if" not in region for region in regions[depth:]):
        raise _refused(b, fetch)
    outermost = path[depth][0]
    # A kernel's qudits are made as its trace begins, before any value an if
    # tests (bytecode_bridge._trace): one made after it is made in the if.
    if qudits is None:
        qudits = [emitter._lines.log[-1][1]]
    # The if's record is its header and the value it tests.
    tested = b._buf[outermost[0] - 1]
    if not all(q.vid < tested for q in qudits):
        raise _refused(b, fetch)
    current = tuple([(region["mark"], "else" in region) for region in regions])
    if log:
        kept = (current, len(log) - 1, log[-1])
    else:
        kept = (current, 0, None)
    _after(emitter, key, ("again", outermost[0] - 2, seen, fetch, kept))


# The fetch being written, by id of the tracer's channels: the channels,
# the line's key, the builder (weakly), where the fetch's records begin and
# what is done once its channel is added.
_MOVING: dict[int, tuple[Any, ...]] = {}
# Per class of the tracer's channels, the one that acts on the fetch being
# written as its channel is added; and back.
_ADDING: dict[type, type] = {}
_BASE: dict[type, type] = {}


def _after(emitter: Any, key: tuple[Any, str], action: tuple[Any, ...]) -> None:
    """Has *action* done once the channel of the fetch about to be written
    is added (``_added``)."""
    lines = emitter._lines
    b = emitter.b
    # What a fetch refused after this was asked for it left, of a trace
    # that ended (``_added``).
    for gone in [i for i, moving in _MOVING.items() if moving[2]() is None]:
        del _MOVING[gone]
    _MOVING[id(lines)] = (lines, key, weakref.ref(b), b._cur, action)
    cls: Any = lines.__class__
    if cls.add is _added:
        # A fetch refused after this was asked for it left its class here.
        return
    adding = _ADDING.get(cls)
    if adding is None:
        adding = _ADDING[cls] = type(cls.__name__, (cls,), {"__slots__": (), "add": _added})
        _BASE[adding] = cls
    lines.__class__ = adding


def _added(lines: Any, key: tuple[Any, ...], values: tuple[Any, ...]) -> None:
    """The channel of the fetch just written is added; what ``_after`` asked
    for is done. What a fetch refused after it was asked (an error between,
    that a caller caught) does nothing: another line's, or one whose
    records are not where the trace is."""
    base: Any = _BASE[lines.__class__]
    lines.__class__ = base
    base.add(lines, key, values)
    moving = _MOVING.pop(id(lines), None)
    if moving is None or moving[1] != key:
        return
    _, _, builder, start, action = moving
    b = builder()
    if b is None or not start < b._cur:
        return
    if action[0] == "renamed":
        _renamed(b, start, action[1], action[2], lines.held[key])
    else:
        _, to, seen, fetch, kept = action
        _materialized(b, key, start, to, seen, fetch, lines.held[key])
        # The line, from here on, is the fetch just written, left out: its
        # values are the if's results. Fetched in an arm, it is that arm's,
        # as any other.
        b._arm_lines[key] = (*kept, (*seen[3], start), seen)


def _length(buf: Any, at: int) -> int:
    n = (buf[at] >> 8) & 0xFF
    return 2 + int(buf[at + 1]) if n == 0xFF else 1 + n


def _named(b: Any, start: int) -> list[int] | None:
    """The value ids the fetch whose record begins at *start* makes; None
    where that is no record of a line's fetch."""
    buf = b._buf
    count = _FETCHES.get(buf[start] & 0xFF)
    if count is None or start + 2 + count > b._cur:
        return None
    return [int(word) for word in buf[start + 2 : start + 2 + count]]


def _renamed(b: Any, start: int, first: int, shared: int, channel: Any) -> None:
    """The fetch whose record begins at *start* makes the values of the
    one at *first*, a fetch of the same line in the other arm of the if
    whose record begins at *shared*: moved before the if, that one is the
    fetch of both. Where *first* is a fetch left out, whose values are the
    results of an if before *shared*, this one is left out too; of an if
    inside the other arm, this one makes the values the line had before
    that if."""
    state = _state(b)
    left = state.get(first)
    while left is not None and left[0] == "delete" and left[2][1] > shared:
        first = left[2][0]
        left = state.get(first)
    if left is not None and left[0] != "delete":
        left = None
    names = _named(b, first)
    own = _named(b, start)
    if names is None or own is None or len(names) != len(own):
        return
    buf = b._buf
    line_qudit = b._line_qudit
    for place, (old, new) in enumerate(zip(own, names, strict=True)):
        buf[start + 2 + place] = new
        if old in line_qudit:
            line_qudit[new] = line_qudit[old]
    for cell in channel.cells:
        value = cell.value
        if value.vid in own:
            value.vid = names[own.index(value.vid)]
    if left is not None and left[0] == "delete":
        # That one is a fetch left out, whose values are an if's results
        # (``_materialized``): so is this one.
        b._op_count -= 1
        _spliced(b, start, [(start, "delete", b._cur, left[2])])


class _If:
    """An if's records, from the trace: where it begins, where its else
    record and its end record are, where it ends, and the ifs, loops and
    blocks in each arm."""

    __slots__ = ("begin", "other", "end", "stop", "kids", "opaque")

    def __init__(self, begin: int) -> None:
        self.begin = begin
        self.other = -1
        self.end = -1
        self.stop = -1
        self.kids: list[tuple[int, _If]] = []
        self.opaque: list[tuple[int, int]] = []


def _scan(buf: Any, begin: int, limit: int) -> _If | None:
    """The if whose record begins at *begin*; None where its records do not
    end before *limit*."""
    node = _If(begin)
    at = begin + _length(buf, begin)
    arm = 0
    while at < limit:
        op = buf[at] & 0xFF
        if op == _IF_BEGIN:
            kid = _scan(buf, at, limit)
            if kid is None:
                return None
            node.kids.append((arm, kid))
            at = kid.stop
            continue
        if op in (_FOR_BEGIN, _BLOCK_BEGIN):
            # Opaque: nothing in it is moved.
            first = at
            depth = 0
            while at < limit:
                op = buf[at] & 0xFF
                if op in (_FOR_BEGIN, _BLOCK_BEGIN):
                    depth += 1
                elif op in (_FOR_END, _BLOCK_END):
                    depth -= 1
                at += _length(buf, at)
                if depth == 0:
                    break
            node.opaque.append((first, at))
            continue
        if op == _ELSE:
            node.other = at
            arm = 1
        elif op == _IF_END:
            node.end = at
            node.stop = at + _length(buf, at)
            return node
        at += _length(buf, at)
    return None


def _materialized(
    b: Any,
    key: tuple[Any, ...],
    start: int,
    to: int,
    seen: tuple[Any, ...],
    fetch: str,
    channel: Any,
) -> None:
    """The fetch just written at *start* of the line *key* takes the
    results of the if whose record begins at *to*: the arm's fetch is given
    the place before it (where it is not itself a fetch left out, whose
    values an earlier if's results are), each if down to that fetch yields
    the line, and the fetch at *start* is left out (the module
    docstring)."""
    buf = b._buf
    tree = _scan(buf, to, start)
    if tree is None or tree.stop > start:
        raise _refused(b, fetch)
    state = _state(b)
    starts = sorted(s for s in seen[3] if tree.begin < s < tree.stop)
    if not starts:
        raise _refused(b, fetch)
    first = starts[0]
    # A fetch left out leads to the fetch the line's values come from (the
    # root): moved before an if inside this one, the root is moved before
    # this one, and the arms that do not fetch the line yield its values;
    # else they yield the values of the first fetch here.
    root = first
    left = state.get(root)
    while left is not None and left[0] == "delete":
        root = left[2][0]
        left = state.get(root)
    placed = state.get(root)
    if placed is not None and placed[0] == "move":
        place = placed[2]
    else:
        place = root
    moved = tree.begin <= place < tree.stop
    source = root if moved else first
    values = _named(b, source)
    ours = [cell.value.vid for cell in channel.cells]
    if values is None or len(values) != len(ours):
        raise _refused(b, fetch)
    for s in starts:
        if any(a <= s < z for a, z in _opaque(tree)):
            raise _refused(b, fetch)
    drops = [entry for entry in (b._arm_lines.get(None) or ()) if entry[1] == key]
    edits: list[tuple[int, str, int, Any]] = []

    def dropped(lo: int, hi: int, then: bool) -> list[int] | None:
        # The channel an if dropped as its then arm ended (*then*), or as it
        # ended, where the trace was in [lo, hi]: an if that ends its
        # enclosing if's then arm drops its own where that arm ends.
        found = None
        for at, _, held, when in drops:
            if when is then and lo <= at <= hi:
                found = held
        return None if found is None else [cell.value.vid for cell in found.cells]

    def after(node: _If) -> int:
        # Past the records that follow an if's end before anything else.
        at = node.stop
        while at < start and buf[at] & 0xFF not in _STRUCTURE:
            at += _length(buf, at)
        return at

    def yielded(node: _If, results: list[int], before: list[int]) -> None:
        # *before*: the line's values as *node* begins, which an arm that
        # does not fetch it yields.
        arms: list[list[int]] = []
        for arm in (0, 1):
            if arm == 0:
                end = dropped(node.other, node.other, True)
            else:
                end = dropped(node.stop, after(node), False)
            if end is None:
                kid = next(
                    (
                        k
                        for a, k in reversed(node.kids)
                        if a == arm and any(k.begin < s < k.stop for s in starts)
                    ),
                    None,
                )
                if kid is not None:
                    end = list(range(b._next_id, b._next_id + len(values)))
                    b._next_id += len(values)
                    # A fetch left out, first in the kid, has the line's
                    # values where it is: those as the kid begins.
                    inner = min(s for s in starts if kid.begin < s < kid.stop)
                    left = state.get(inner)
                    if left is not None and left[0] == "delete":
                        yielded(kid, end, _named(b, inner) or before)
                    else:
                        yielded(kid, end, before)
            arms.append(before if end is None else end)
        words = state.get(node.end)
        record = buf[node.end : node.stop] if words is None else words[2]
        payload = list(record[2:] if record[0] >> 8 & 0xFF == 0xFF else record[1:])
        n = payload[0]
        new = [
            n + len(values),
            *payload[1 : 1 + n],
            *arms[0],
            *payload[1 + n : 1 + 2 * n],
            *arms[1],
            *payload[1 + 2 * n : 1 + 3 * n],
            *results,
        ]
        header = _IF_END | (min(len(new), 0xFF) << 8)
        rewritten = [header, len(new), *new] if len(new) >= 0xFF else [header, *new]
        edits.append((node.end, "replace", node.stop, array("q", rewritten)))

    yielded(tree, ours, values)
    if moved:
        edits.append((root, "move", root + _length(buf, root), to))
    for s in starts[1:]:
        if state.get(s, ("",))[0] != "delete":
            b._op_count -= 1
        edits.append((s, "delete", s + _length(buf, s), (source, to)))
    # The fetch written here is the if's results.
    edits.append((start, "delete", b._cur, (source, to)))
    b._op_count -= 1
    _spliced(b, start, edits)
    for vid, value in zip(ours, values, strict=True):
        if value in b._line_qudit:
            b._line_qudit[vid] = b._line_qudit[value]


def _spliced(b: Any, start: int, edits: list[tuple[int, str, int, Any]]) -> None:
    """Has *b* give its records with *edits*, which a rollback to *start*
    or before takes back."""
    splices: list[tuple[int, int, str, int, Any]] | None = b.__dict__.get("_splices")
    if splices is None:
        splices = b._splices = []
    _hook(b)
    for at, kind, stop, extra in edits:
        splices.append((start, at, kind, stop, extra))


_STRUCTURE = frozenset(
    {_IF_BEGIN, _ELSE, _IF_END, _FOR_BEGIN, _FOR_END, _BLOCK_BEGIN, _BLOCK_END, *_FETCHES}
)


def _opaque(node: _If) -> list[tuple[int, int]]:
    spans = list(node.opaque)
    for _, kid in node.kids:
        spans += _opaque(kid)
    return spans


def dropped(lines: Any, builder: Any, keys: list[Any], then: bool) -> None:
    """Keep the channels of lines first fetched in arms that an if drops
    (*keys*), as its then arm ends (*then*) or as it ends, with where the
    trace is, for a fetch after the if (``_materialized``)."""
    kept = builder._arm_lines
    drops = kept.get(None)
    if drops is None:
        drops = kept[None] = []
    held = lines.held
    at = builder._cur
    for key in keys:
        drops.append((at, key, held[key], then))


def _state(b: Any) -> dict[int, tuple[str, int, Any]]:
    """By where its records begin, what is done to a record of the trace:
    ("move", its end, where it goes), ("delete", its end, (where the fetch
    whose values the line has before the if whose results it takes begins,
    where that if begins)) or ("replace", its end, the words that stand
    for it)."""
    state: dict[int, tuple[str, int, Any]] = {}
    for _, at, kind, stop, extra in b.__dict__.get("_splices") or ():
        state[at] = (kind, stop, extra)
    return state


def _hook(b: Any) -> None:
    """Puts *b*'s rollback and buffer through the edits. A rollback put over
    another names it (``wraps``): where none of those *b*'s rollback goes
    through is one of these, as after a tracer put its own rollback back
    (``_loop_bits._as_it_is``), one is put over them all."""
    own = b.__dict__
    held = weakref.ref(b)
    top = own.get("rollback")
    while top is not None and not hasattr(top, "drops_moved"):
        top = getattr(top, "wraps", None)
    if top is None:
        before = own.get("rollback")

        def rolled_back(checkpoint: tuple[Any, ...]) -> None:
            builder = held()
            assert builder is not None
            if before is None:
                type(builder).rollback(builder, checkpoint)
            else:
                before(checkpoint)
            # What a fetch written at or after the cursor did is undone.
            splices = builder._splices
            cursor = checkpoint[0]
            while splices and splices[-1][0] >= cursor:
                splices.pop()

        rolled_back.drops_moved = True  # type: ignore[attr-defined]
        rolled_back.wraps = before  # type: ignore[attr-defined]
        b.rollback = rolled_back
    if "_splice_buffer" not in own:
        written = own.get("get_buffer")

        def get_buffer() -> array[int]:
            builder = held()
            assert builder is not None
            buf: array[int] = type(builder).get_buffer(builder) if written is None else written()
            if not builder._splices:
                return buf
            out = array("q")
            for at, n, words in _runs(builder, len(buf)):
                out += buf[at : at + n] if words is None else words
            return out

        b.get_buffer = b._splice_buffer = get_buffer


def _runs(b: Any, end: int) -> list[tuple[int, int, Any]]:
    """The words of a buffer of *end* words as the builder gives them, as
    (where the trace wrote them, how many, the words that stand for them or
    None) in order."""
    state = _state(b)
    inserts: dict[int, list[tuple[int, int, Any]]] = {}
    skips: dict[int, int] = {}
    for at, (kind, stop, extra) in state.items():
        skips[at] = stop
        if kind == "move":
            inserts.setdefault(extra, []).append((at, stop - at, None))
        elif kind == "replace":
            inserts.setdefault(at, []).append((at, len(extra), extra))
    for placed in inserts.values():
        placed.sort(key=lambda run: (run[2] is not None, run[0]))
    cuts = sorted({0, end, *inserts, *skips, *skips.values()})
    runs: list[tuple[int, int, Any]] = []
    skip_to = 0
    for lo, hi in zip(cuts, cuts[1:], strict=False):
        runs += inserts.get(lo, ())
        skip = skips.get(lo)
        if skip is not None:
            skip_to = max(skip_to, skip)
        if lo >= skip_to and hi > lo:
            runs.append((lo, hi - lo, None))
    runs += inserts.get(end, ())
    return runs


def traced_word(builder: Any, word: int) -> int:
    """Where the trace wrote the word *word* of *builder*'s buffer, as the
    builder gives it: a trace of the same kernel again writes it there."""
    if not builder.__dict__.get("_splices"):
        return word
    given = 0
    for at, n, words in _runs(builder, builder._cur):
        if word < given + n:
            return at + (word - given if words is None else 0)
        given += n
    return word
