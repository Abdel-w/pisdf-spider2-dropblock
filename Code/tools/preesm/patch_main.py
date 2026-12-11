#!/usr/bin/env python3
"""Hand edits of PREESM's generated/spider2-main.cpp, replayed after every
regeneration (idempotent):

  * config.exportTrace_ = true and spider::api::enableTraceDump() -- the run
    writes trace-dump.csv (read by profile_trace.py)
  * --iterations N: Spider2 LOOP iterations = images per run (PREESM writes 10000)

usage: patch_main.py <generated dir or spider2-main.cpp> [--iterations N]
"""
import argparse
import os
import re
import sys


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("target")
    ap.add_argument("--iterations", type=int)
    a = ap.parse_args()
    path = os.path.join(a.target, "spider2-main.cpp") if os.path.isdir(a.target) else a.target
    s = open(path).read()

    s = s.replace("config.exportTrace_ = false;", "config.exportTrace_ = true;")
    if "enableTraceDump()" not in s:
        anchor = "        /* == Creates the runtime context == */"
        if anchor not in s:
            sys.exit(f"{path}: runtime-context anchor not found")
        s = s.replace(anchor, "        spider::api::enableTraceDump();\n" + anchor, 1)
    if a.iterations:
        s, n = re.subn(r"(spider::FifoAllocatorType::DEFAULT,\s*\n\s*)\d+U", rf"\g<1>{a.iterations}U", s)
        if n != 1:
            sys.exit(f"{path}: LOOP iteration count not found")
    open(path, "w").write(s)
    print(f"{path}: trace dump on" + (f", {a.iterations} iterations" if a.iterations else ""))


if __name__ == "__main__":
    main()
