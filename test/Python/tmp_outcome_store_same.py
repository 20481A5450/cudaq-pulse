# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# RUN: %python %s %S/.. | FileCheck %s
# CHECK: same {{[1-9][0-9]+}} differ 0{{$}}

# TEMPORARY: every lit test's command run with the outcome store
# (CUDAQ_PULSE_SCHEDULE_OUTCOME_STORE) and without it gives the same output.

import os
import re
import shlex
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

VAR = "CUDAQ_PULSE_SCHEDULE_OUTCOME_STORE"
root = Path(sys.argv[1])
same = differ = 0


def run(cmd: str, store: bool) -> tuple[int, str, str]:
    env = dict(os.environ)
    env.pop(VAR, None)
    if store:
        env[VAR] = "1"
    r = subprocess.run(cmd, shell=True, env=env, capture_output=True, text=True, timeout=600)
    return r.returncode, r.stdout, r.stderr


commands = []
for path in sorted(root.rglob("*")):
    if path.suffix not in (".mlir", ".py") or path.name == Path(__file__).name:
        continue
    try:
        text = path.read_text()
    except (OSError, UnicodeDecodeError):
        continue
    for line in text.splitlines():
        m = re.match(r"\s*(?://|#)\s*" + "R" + r"UN:\s*(.*)", line)
        if not m:
            continue
        cmd = m.group(1).split("|")[0].strip()
        if cmd.startswith("not "):
            cmd = cmd[4:]
        if cmd.startswith("%python"):
            cmd = shlex.quote(sys.executable) + cmd[len("%python") :]
        cmd = cmd.replace("%s", shlex.quote(str(path))).replace("%S", shlex.quote(str(path.parent)))
        if "%" in cmd or ("cudaq-pulse-opt" not in cmd and sys.executable not in cmd):
            continue
        commands.append((path, cmd.replace(" 2>&1", "")))


def both(item: tuple[Path, str]) -> tuple[Path, str, bool]:
    path, cmd = item
    return path, cmd, run(cmd, False) == run(cmd, True)


with ThreadPoolExecutor(max_workers=8) as pool:
    for path, cmd, equal in pool.map(both, commands):
        if equal:
            same += 1
        else:
            differ += 1
            print(f"DIFF {path.relative_to(root)}: {cmd}")
print(f"same {same} differ {differ}")
