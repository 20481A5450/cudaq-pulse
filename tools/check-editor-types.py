# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Check that kernels type-check clean in editors with no configuration.

Usage: python tools/check-editor-types.py --python PYTHON [--pyright PYRIGHT]

PYTHON is an environment with cudaq-pulse installed from a wheel or with
``cmake --install BUILD --component CudaqPulse``, as a user has it. From an
empty project directory, pyright runs in "off" mode (the default of Pylance,
in VS Code and VS Code-based editors) and in "standard" mode over every file of examples/ and the
Python code blocks of each docs page, joined in order into one module (one per
target for a page with a tab for each target), and must report nothing. A
page may import an example it links with ``:example:``, which sits beside
the pages under its own name, as a reader saves it. A probe with a typo and
a misused operation must still report exactly those. Exits 1 listing every unexpected diagnostic.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import tempfile
import textwrap
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
# Examples that call CUDA-Q QEC, which installs on Linux only and has no
# types for its native functions (cudaq_qec.qec), so no editor sees them.
_UNTYPED_DEPENDENCIES = {"27_realtime_decoding.py"}
_EXAMPLE_LINK = re.compile(r":example:`(?P<path>[^`<>]+\.py)`")

_PROBE = """\
import cudaq_pulse as pulse


@pulse.kernel
def probe(qubit):
    line = get_drive_line(qubit)
    drive(line.tone, gaussian(40, 0.1, 10.0), tone=line)
    drve(line)
"""
# (line, rule) of what the probe must report, by mode.
_PROBE_EXPECTED = {
    "off": [(8, "reportUndefinedVariable")],
    "standard": [
        (7, "reportArgumentType"),
        (7, "reportArgumentType"),
        (8, "reportUndefinedVariable"),
    ],
}


def docs_modules(docs: Path) -> dict[str, str]:
    """Each docs page's Python code blocks, in order, as one module.

    A block with the option ``:class: fragment`` continues an example whose
    other parts the page shows in prose, so it is left out, as is one with
    ``:class: cudaq-qec``, which calls CUDA-Q QEC (see _UNTYPED_DEPENDENCIES).
    A block with ``:class: continues`` shows the start of code the next block
    finishes, such as a function's signature before its body: the two are
    one block, as tests/test_tutorials.py runs them, left out if either is.
    A Python ``literalinclude`` is a block of the lines it shows, cut by
    ``start-after`` and ``end-before``; one cut otherwise is left out. A page
    with a tab for each target (a ``tab-set`` with ``:sync-group: target``)
    is one module per target: the blocks outside the tabs and those of that
    target's tabs, as a reader of that tab has them.
    """
    modules = {}
    for page in sorted(docs.rglob("*.rst")):
        lines = page.read_text().splitlines()
        blocks, i = [], 0
        pending, pending_left_out = "", False
        # The target tab-items around the line: (indent of the directive, its id).
        open_tabs: list[tuple[int, str | None]] = []
        group = None
        while i < len(lines):
            depth = len(lines[i]) - len(lines[i].lstrip())
            if lines[i].strip():
                while open_tabs and depth <= open_tabs[-1][0]:
                    open_tabs.pop()
            tab_directive = re.match(r"\s*\.\. tab-(set|item)::", lines[i])
            if tab_directive:
                options = {}
                for option in lines[i + 1 :]:
                    m = re.match(r"\s*:([\w-]+):\s*(.*)$", option)
                    if not m:
                        break
                    options[m[1]] = m[2].strip()
                if tab_directive[1] == "set":
                    group = options.get("sync-group")
                else:
                    open_tabs.append((depth, options.get("sync") if group == "target" else None))
            tab = next((sync for _, sync in reversed(open_tabs) if sync), None)
            code = re.match(r"\s*\.\. code-block:: python\s*$", lines[i])
            include = re.match(r"\s*\.\. literalinclude:: (\S+)\s*$", lines[i])
            if code or include:
                i += 1
                block, classes, options = [], set(), {}
                # A block in a tab ends where its tab-item goes on.
                while i < len(lines) and (
                    not lines[i].strip() or len(lines[i]) - len(lines[i].lstrip()) > depth
                ):
                    if lines[i].lstrip().startswith(":"):
                        key, _, value = lines[i].strip()[1:].partition(":")
                        if key == "class":
                            classes |= set(value.split())
                        options[key] = value.strip()
                    else:
                        block.append(lines[i])
                    i += 1
                left_out = pending_left_out or bool({"fragment", "cudaq-qec"} & classes)
                if include:
                    if options.get("language") != "python":
                        continue
                    left_out |= bool({"pyobject", "lines", "start-at", "end-at"} & options.keys())
                    block = (page.parent / include[1]).read_text().splitlines()
                    if "start-after" in options:
                        at = next(k for k, ln in enumerate(block) if options["start-after"] in ln)
                        block = block[at + 1 :]
                    if "end-before" in options:
                        at = next(k for k, ln in enumerate(block) if options["end-before"] in ln)
                        block = block[:at]
                if "continues" in classes:
                    pending += "\n".join(block) + "\n"
                    pending_left_out = left_out
                    continue
                if not left_out:
                    blocks.append((tab, textwrap.dedent(pending + "\n".join(block)).strip()))
                pending, pending_left_out = "", False
            else:
                i += 1
        name = page.relative_to(docs).with_suffix("").as_posix().replace("/", "__")
        for target in dict.fromkeys(tab for tab, _ in blocks if tab) or [None]:
            shown = [code for tab, code in blocks if tab in (None, target)]
            if shown:
                module = f"docs__{name}__{target.replace('-', '_')}" if target else f"docs__{name}"
                modules[f"{module}.py"] = "\n\n\n".join(shown) + "\n"
    return modules


def run_pyright(pyright: list[str], python: str, project: Path, mode: str) -> list[dict]:
    (project / "pyrightconfig.json").write_text(json.dumps({"typeCheckingMode": mode}))
    result = subprocess.run(
        [*pyright, "--pythonpath", python, "--outputjson"],
        cwd=project,
        capture_output=True,
        text=True,
    )
    try:
        report = json.loads(result.stdout)
    except json.JSONDecodeError:
        sys.exit(f"pyright did not run:\n{result.stdout}{result.stderr}")
    return [d for d in report["generalDiagnostics"] if d["severity"] in ("error", "warning")]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--python", required=True, help="interpreter with cudaq-pulse installed")
    parser.add_argument("--pyright", default="pyright", help="pyright command")
    args = parser.parse_args()

    paths = subprocess.run(
        [args.python, "-c", "import json, sys; print(json.dumps(sys.path))"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    if not any((Path(p) / "__builtins__.pyi").is_file() for p in json.loads(paths) if p):
        print("FAIL: no __builtins__.pyi on the sys.path of the installation")
        return 1

    problems = []
    with tempfile.TemporaryDirectory() as tmp:
        project = Path(tmp)
        examples = _ROOT / "examples"
        sources = {
            f"examples__{p.relative_to(examples).as_posix().replace('/', '__')}": p.read_text()
            for p in sorted(examples.rglob("*.py"))
            if p.name not in _UNTYPED_DEPENDENCIES
        }
        sources.update(docs_modules(_ROOT / "docs"))
        for page in sorted((_ROOT / "docs").rglob("*.rst")):
            for linked in _EXAMPLE_LINK.findall(page.read_text()):
                example = examples / linked
                if example.name not in _UNTYPED_DEPENDENCIES:
                    sources.setdefault(example.name, example.read_text())
        sources["probe.py"] = _PROBE
        for name, text in sources.items():
            (project / name).write_text(text)
        for mode, expected in _PROBE_EXPECTED.items():
            diagnostics = run_pyright(args.pyright.split(), args.python, project, mode)
            probe = []
            for d in diagnostics:
                file = Path(d["file"]).name
                line = d["range"]["start"]["line"] + 1
                if file == "probe.py":
                    probe.append((line, d.get("rule", "")))
                else:
                    message = d["message"].splitlines()[0]
                    problems.append(f"{mode}: {file}:{line}: {d.get('rule', '')}: {message}")
            if sorted(probe) != expected:
                problems.append(f"{mode}: the probe reported {sorted(probe)}, expected {expected}")
            print(f"pyright {mode}: {len(sources) - 1} files, {len(diagnostics)} diagnostics")
    for problem in problems:
        print(f"FAIL {problem}")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
