#!/usr/bin/env python3
"""Generate the Spider2 code of one configuration with PREESM's headless CLI, then
apply the two edits every run of the evaluation needs:

  tools/preesm/extern_weights.py   weights are read from a read-only mmap instead of being
                                   reloaded for every image
  tools/preesm/patch_main.py       trace dump on (trace-dump.csv), number of iterations

The project itself is left untouched: PREESM runs on a temporary copy in which
TargetParallelism (the granularity G) is set.

usage:
  codegen.py --network R32_C10 --mode dynamic --G 1 --C 1 --out Code/generated
             [--iterations N] [--preesm /path/to/preesm/eclipse] [--work DIR]

--network     R32_C10 | R32_C100 | R110_C10 | R110_C100 | R101_ImgNet
--mode        static | dynamic
--G           TargetParallelism: number of firings every convolution / pooling actor is split into
--C           number of cores of the scenario (Archi/<C>CoresX86.slam)
--iterations  images per run (default: 10000 for CIFAR, 50000 for ImageNet)
--preesm      the `eclipse` launcher of a PREESM >= 3.21 install (default: $PREESM_ECLIPSE)
"""
import argparse
import os
import re
import shutil
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TOOLS = os.path.join(ROOT, "Code", "tools", "preesm")

GAMMA = {"R32_C10": "G5", "R32_C100": "G5", "R110_C10": "G10", "R110_C100": "G5", "R101_ImgNet": "G5"}


def project_name():
    with open(os.path.join(ROOT, ".project")) as f:
        return re.search(r"<name>([^<]+)</name>", f.read()).group(1)


def graphs(network, mode):
    """(top graph, backbone graph or None), relative to the project."""
    g = GAMMA[network]
    if mode == "static":
        return f"Algo/{network}_FUSED_STATIC.pi", None
    return f"Algo/{network}_{g}_FUSED_P.pi", f"Algo/dy_{network}_{g}_FUSED_B.pi"


def set_target_parallelism(path, value):
    text = open(path).read()
    text, n = re.subn(r'(<node\b[^>]*\bid="TargetParallelism"[^>]*\bexpr=")[^"]*(")', rf"\g<1>{value}\g<2>", text)
    if not n:
        text, n = re.subn(r'(<node\b[^>]*\bexpr=")[^"]*("[^>]*\bid="TargetParallelism")', rf"\g<1>{value}\g<2>", text)
    if n != 1:
        sys.exit(f"{path}: parameter TargetParallelism not found")
    open(path, "w").write(text)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--network", required=True, choices=sorted(GAMMA))
    ap.add_argument("--mode", required=True, choices=("static", "dynamic"))
    ap.add_argument("--G", type=int, default=1)
    ap.add_argument("--C", type=int, default=1)
    ap.add_argument("--out", required=True)
    ap.add_argument("--iterations", type=int)
    ap.add_argument("--preesm", default=os.environ.get("PREESM_ECLIPSE"))
    ap.add_argument("--work", help="working directory (default: a temporary one, removed at the end)")
    a = ap.parse_args()

    if not a.preesm or not os.path.exists(a.preesm):
        sys.exit("PREESM not found: pass --preesm <path to the eclipse launcher> or set PREESM_ECLIPSE")
    iterations = a.iterations or (50000 if a.network == "R101_ImgNet" else 10000)
    name = project_name()
    top, backbone = graphs(a.network, a.mode)
    scenario = os.path.basename(top)[:-3] + f"_{a.C}CoresX86.scenario"
    if not os.path.exists(os.path.join(ROOT, "Scenarios", scenario)):
        sys.exit(f"Scenarios/{scenario} does not exist (create it with Code/tools/preesm/gen_scenarios.py)")

    work = os.path.abspath(a.work) if a.work else tempfile.mkdtemp(prefix="dropblock_preesm_")
    proj, ws = os.path.join(work, name), os.path.join(work, "workspace")
    try:
        if os.listdir(work) if os.path.isdir(work) else False:
            sys.exit(f"--work {work} must be empty or not exist")
        os.makedirs(proj)
        for item in (".project", "Algo", "Archi", "Scenarios", "Workflows"):
            src = os.path.join(ROOT, item)
            (shutil.copytree if os.path.isdir(src) else shutil.copy2)(src, os.path.join(proj, item))
        shutil.copytree(os.path.join(ROOT, "Code", "include"), os.path.join(proj, "Code", "include"))
        gen = os.path.join(proj, "Code", "generated")
        os.makedirs(gen)

        for graph in filter(None, (top, backbone)):
            set_target_parallelism(os.path.join(proj, graph), a.G)

        eclipse = [a.preesm, "-nosplash", "-consoleLog", "-data", ws, "-application"]
        log = os.path.join(work, "preesm.log")
        with open(log, "w") as lf:
            rc = subprocess.call(eclipse + ["org.eclipse.cdt.managedbuilder.core.headlessbuild", "-import", proj],
                                 stdout=lf, stderr=subprocess.STDOUT)
            if rc == 0:
                rc = subprocess.call(eclipse + ["org.preesm.cli.workflowCli", name,
                                                "-w", "Spider2Codegen.workflow", "-s", scenario],
                                     stdout=lf, stderr=subprocess.STDOUT)
        if rc or not os.path.exists(os.path.join(gen, "spider2-application_graph.cpp")):
            sys.stdout.write(open(log).read()[-4000:])
            sys.exit(f"PREESM failed (exit code {rc}); full log: {log}")

        out = os.path.abspath(a.out)
        if os.path.isdir(out):
            shutil.rmtree(out)
        shutil.copytree(gen, out)
        for cmd in ([os.path.join(TOOLS, "extern_weights.py"), out],
                    [os.path.join(TOOLS, "patch_main.py"), out, "--iterations", str(iterations)]):
            subprocess.check_call([sys.executable] + cmd)
        print(f"{a.network} {a.mode} G={a.G} C={a.C}: code in {out}")
    finally:
        if not a.work:
            shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    main()
