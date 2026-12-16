"""Mutation gate of the all-pairs cut (temporary; not part of the change).

counts  before.txt after.txt main.txt OUT   case counts, removed and kept ids
plan    OUT SHARDS                          mutants on lines removed cases run
shard   OUT K                               run shard K's mutants
merge   OUT                                 killed before/after per module
"""

from __future__ import annotations

import collections
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

# parso (mutmut 2) reads no type statement, type parameter or starred
# subscript: they are renamed for it and back, line for line.
_TP = re.compile(r"def (\w+)\[([^\]]*)\]\(")


def pre(source):
    params = []

    def tp(m):
        params.append(m.group(2))
        return f"def {m.group(1)}__GATE_TP{len(params) - 1}("

    source = re.sub(r"^(\s*)type (\w+) =", r"\1\2__GATE_TYPE =", source, flags=re.M)
    source = _TP.sub(tp, source)
    source = re.sub(r"\[\*(\w+)\]", r"[__GATE_STAR\1]", source)
    source = re.sub(r", \*(\w+)\]", r", __GATE_STAR\1]", source)
    return source, params


def post(source, params):
    source = re.sub(r"\[__GATE_STAR(\w+)\]", r"[*\1]", source)
    source = re.sub(r", __GATE_STAR(\w+)\]", r", *\1]", source)
    source = re.sub(
        r"def (\w+)__GATE_TP(\d+)\(",
        lambda m: f"def {m.group(1)}[{params[int(m.group(2))]}](",
        source,
    )
    return re.sub(r"^(\s*)(\w+)__GATE_TYPE =", r"\1type \2 =", source, flags=re.M)


def _ids(path: str) -> list[str]:
    return [line.strip() for line in open(path) if "::" in line and not line.startswith(" ")]


def _base(node: str) -> str:
    return node.split("[", 1)[0]


def _file(node: str) -> str:
    return node.split("::", 1)[0]


def counts(before: str, after: str, main: str, out: str) -> None:
    b, a, m = _ids(before), _ids(after), _ids(main)
    o = Path(out)
    o.mkdir(parents=True, exist_ok=True)
    sb, sa, sm = set(b), set(a), set(m)
    removed = [n for n in b if n not in sa]
    only = os.environ.get("GATE_TESTS")
    if only:
        wanted = {line.strip() for line in open(only) if line.strip()}
        removed = [n for n in removed if _base(n) in wanted]
    converted = sorted({_base(n) for n in removed})
    kept = [n for n in a if _base(n) in set(converted)]
    (o / "removed.txt").write_text("\n".join(removed) + "\n")
    (o / "kept.txt").write_text("\n".join(kept) + "\n")
    (o / "converted.txt").write_text("\n".join(converted) + "\n")
    per_file = collections.defaultdict(lambda: [0, 0, 0])
    for n in m:
        per_file[_file(n)][0] += 1
    for n in b:
        per_file[_file(n)][1] += 1
    for n in a:
        per_file[_file(n)][2] += 1
    lines = [
        f"main {len(m)}, branch --full-products {len(b)}, branch {len(a)}; "
        f"removed {len(removed)} in {len(converted)} tests",
        f"full products equal main's ids: {sb == sm} "
        f"(only on main {len(sm - sb)}, only on branch {len(sb - sm)})",
        "",
        "| file | main | branch |",
        "|---|---:|---:|",
    ]
    for f, (cm, _cb, ca) in sorted(per_file.items(), key=lambda kv: kv[1][2] - kv[1][0]):
        if cm != ca:
            lines.append(f"| {f} | {cm} | {ca} |")
    lines.append(f"| total | {len(m)} | {len(a)} |")
    for n in sorted(sm ^ sb)[:50]:
        lines.append(f"differs: {n}")
    (o / "counts.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def plan(out: str, shards: int) -> None:
    import coverage
    from mutmut import ALL, Context, list_mutations

    o = Path(out)
    removed = set(_ids(o / "removed.txt"))
    kept = set(_ids(o / "kept.txt"))
    durations = json.loads((o / "durations.json").read_text())
    failed = set(durations.get("__failed__", []))
    removed -= failed
    kept -= failed
    data = coverage.CoverageData(basename=str(o / ".coverage"))
    data.read()
    mutants = []
    focus_file = os.environ.get("GATE_FOCUS")
    focus = set(json.loads(Path(focus_file).read_text())) if focus_file else None
    per_module = collections.Counter()
    skipped = []
    for filename in sorted(data.measured_files()):
        real = os.path.realpath(filename)
        if "/cudaq_pulse/" not in real:
            continue
        by_line = data.contexts_by_lineno(filename)
        lines = {}
        for line, contexts in by_line.items():
            for test in sorted({_base(c) for c in contexts if c in removed}):
                r = sorted(c for c in contexts if c in removed and _base(c) == test)
                k = sorted(c for c in contexts if c in kept and _base(c) == test)
                lines.setdefault(line, []).append((test, k, r))
        if not lines:
            continue
        source, _ = pre(Path(real).read_text())
        try:
            ids = list_mutations(Context(source=source, filename=real, mutation_id=ALL))
        except Exception as error:  # parso cannot read it
            skipped.append(f"{real}: {error!r}")
            continue
        rel = real.split("/cudaq_pulse/", 1)[1]
        for mid in ids:
            if mid.line_number + 1 not in lines:
                continue
            if focus is not None and f"{rel}:{mid.line_number}:{mid.index}" not in focus:
                continue
            # One mutant, judged by the cases of every cut test that run
            # its line: killed before (kept and removed) against after (kept).
            here = lines[mid.line_number + 1]
            kept_ids = sorted({c for _, k, _ in here for c in k}, key=lambda c: durations.get(c, 1.0))
            mutants.append(
                {
                    "tests": sorted({t for t, _, _ in here}),
                    "file": real,
                    "module": rel,
                    "line": mid.line,
                    "index": mid.index,
                    "line_number": mid.line_number,
                    "kept": kept_ids,
                    "removed": sorted({c for _, _, r in here for c in r}),
                }
            )
            per_module[rel] += 1
    for n, m in enumerate(mutants):
        m["id"] = n
    cost = sum(6 + min(120.0, sum(durations.get(t, 0.0) for t in m["kept"])) for m in mutants)
    (o / "mutants.json").write_text(json.dumps(mutants))
    count = max(1, min(shards, len(mutants)))
    (o / "shards.json").write_text(json.dumps(list(range(count))))
    print(f"{len(mutants)} mutants in {len(per_module)} modules, ~{cost / 3600:.1f} h of kept runs")
    for module, n in per_module.most_common():
        print(f"{n:6d} {module}")
    for s in skipped:
        print("skipped", s)


def _limit() -> None:
    import resource

    # A mutant that grows without bound fails its run, not the runner.
    resource.setrlimit(resource.RLIMIT_AS, (16 << 30, 16 << 30))


def _run(ids: list[str], timeout: float, argfile: Path, attribute: bool = False):
    """The verdict of the cases *ids* on the mutant, and with *attribute*
    the cases that failed (every case runs)."""
    argfile.write_text("\n".join(ids) + "\n")
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    command = [sys.executable, "-m", "pytest", "-p", "no:cacheprovider", "--full-products"]
    command += ["-m", "not gpu", "--no-header", "-o", "addopts=", f"@{argfile}"]
    command += ["-v"] if attribute else ["-q", "-x"]
    failed: list[str] = []
    try:
        done = subprocess.run(
            command, env=env, timeout=timeout, capture_output=True, text=True, preexec_fn=_limit
        )
        out, code = done.stdout, done.returncode
    except subprocess.TimeoutExpired as error:
        out, code = (error.stdout or b""), None
        if isinstance(out, bytes):
            out = out.decode(errors="replace")
    for line in out.splitlines():
        for word in (" FAILED", " ERROR"):
            if word in line and line.rstrip().endswith("%]"):
                failed.append(line.rsplit(word, 1)[0].strip())
    if code is None:
        verdict = "timeout"
    elif code == 0:
        verdict = "survived"
    elif code == 5:
        verdict = "error"
    else:
        verdict = "killed"
    return (verdict, failed) if attribute else verdict


def shard(out: str, k: int, total: int, budget_s: float) -> None:
    from mutmut import Context, RelativeMutationID, mutate

    start = time.monotonic()
    o = Path(out)
    durations = json.loads((o / "durations.json").read_text())
    mutants = [m for m in json.loads((o / "mutants.json").read_text()) if m["id"] % total == k]
    results = o / f"results-{k}.jsonl"
    argfile = o / f"args-{k}.txt"
    # The unmutated source passes the cases the first mutants run, under
    # the same limits: otherwise every verdict below would be "killed".
    for m in mutants[:3]:
        for ids in (m["kept"], m["removed"]):
            if ids and _run(ids[:20], 900, argfile) != "survived":
                raise SystemExit(f"the unmutated source fails {ids[:20]}")
    with results.open("w") as sink:
        for m in mutants:
            if time.monotonic() - start > budget_s:
                m["after"] = m["before"] = "not run"
                sink.write(json.dumps(m) + "\n")
                continue
            path = Path(m["file"])
            original = path.read_text()
            mid = RelativeMutationID(m["line"], m["index"], m["line_number"], filename=m["file"])
            readable, params = pre(original)
            mutated, _ = mutate(Context(source=readable, mutation_id=mid, filename=m["file"]))
            mutated = post(mutated, params)
            try:
                path.write_text(mutated)
                after = "survived"
                if m["kept"]:
                    t = sum(durations.get(i, 1.0) for i in m["kept"])
                    after = _run(m["kept"], 60 + 4 * t, argfile)
                before = "killed" if after in ("killed", "timeout") else after
                if after == "survived":
                    t = sum(durations.get(i, 1.0) for i in m["removed"])
                    if os.environ.get("GATE_ATTRIBUTE"):
                        before, m["killers"] = _run(m["removed"], 120 + 6 * t, argfile, True)
                    else:
                        before = _run(m["removed"], 60 + 4 * t, argfile)
            finally:
                path.write_text(original)
            m["after"], m["before"] = after, before
            m["diff"] = [
                (a, b)
                for a, b in zip(original.split("\n"), mutated.split("\n"), strict=False)
                if a != b
            ][:2]
            m.pop("kept"), m.pop("removed")
            sink.write(json.dumps(m) + "\n")
            sink.flush()


def merge(out: str) -> int:
    o = Path(out)
    rows = [json.loads(line) for p in sorted(o.rglob("results-*.jsonl")) for line in open(p)]
    per = collections.defaultdict(collections.Counter)
    lost, not_run = [], 0
    for r in rows:
        c = per[r["module"]]
        c["mutants"] += 1
        killed_before = r["before"] in ("killed", "timeout")
        killed_after = r["after"] in ("killed", "timeout")
        c["killed before"] += killed_before
        c["killed after"] += killed_after
        if r["after"] == "not run":
            not_run += 1
            c["not run"] += 1
        if killed_before and not killed_after:
            lost.append(r)
    lines = [
        "| module | mutants | killed before | killed after | lost | not run |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    total = collections.Counter()
    for module, c in sorted(per.items()):
        lost_here = sum(1 for r in lost if r["module"] == module)
        total.update(c)
        total["lost"] += lost_here
        lines.append(
            f"| {module} | {c['mutants']} | {c['killed before']} | {c['killed after']} "
            f"| {lost_here} | {c['not run']} |"
        )
    lines.append(
        f"| total | {total['mutants']} | {total['killed before']} | {total['killed after']} "
        f"| {total['lost']} | {total['not run']} |"
    )
    lines += ["", f"lost mutants: {len(lost)}"]
    for r in lost:
        lines.append(
            f"- {r['module']}:{r['line_number'] + 1} {r.get('diff')} "
            f"killed only by {r.get('killers', [])[:6]}"
        )
    (o / "gate.md").write_text("\n".join(lines) + "\n")
    (o / "lost.json").write_text(json.dumps(lost, indent=1))
    print("\n".join(lines))
    return 1 if lost or not_run else 0


if __name__ == "__main__":
    command, *args = sys.argv[1:]
    if command == "counts":
        counts(*args)
    elif command == "plan":
        plan(args[0], int(args[1]))
    elif command == "shard":
        shard(args[0], int(args[1]), int(args[2]), float(args[3]))
    elif command == "merge":
        sys.exit(merge(args[0]))
