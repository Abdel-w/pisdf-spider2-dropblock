#!/usr/bin/env python3
"""Write PREESM scenarios (<graph>_<N>CoresX86.scenario) for a graph, e.g. for a core count
other than 1, 2, 4, 8 (the matching Archi/<N>CoresX86.slam must exist). Each scenario has:
  * every task (actor/broadcast/fork/join/roundbuffer, recursively through
    hierarchical actors whose graph_desc is a .pi) allowed on every core;
  * an x86 EXECUTION_TIME timing of 100 per task;
  * simuParams: mainCore Core0, shared_mem, all cores as special-vertex
    operators, one dataType per FIFO type found.
usage: gen_scenarios.py <project_dir> <project_name> <graph.pi>... [--cores 1,2,4,8]
"""
import argparse, os, re
import xml.etree.ElementTree as ET

NS = "{http://graphml.graphdrawing.org/xmlns}"
TASK_KINDS = {"actor", "broadcast", "fork", "join", "roundbuffer"}
TYPE_BITS = {"float": 32, "double": 64, "int": 32, "int64_t": 64, "int32_t": 32,
             "char": 8, "uint8_t": 8, "int8_t": 8, "long": 64, "void": 8}


def tasks_of(project, rel_pi, prefix, types, top=True):
    """(constraint_tasks, timing_vertices) of a graph, recursing into
    hierarchical actors. PREESM's scenarios list only actors as mappable
    tasks (broadcast/fork/join are special vertices, mapped through
    specialVertexOperators), while timings also cover the special vertices
    and every subgraph's data interfaces (<actor>/input_0, ...)."""
    g = ET.parse(os.path.join(project, rel_pi)).getroot().find(f"{NS}graph")
    cons, tim = [], []
    for e in g.findall(f"{NS}edge"):
        if e.get("kind") == "fifo" and e.get("type"):
            types.add(e.get("type"))
    for n in g.findall(f"{NS}node"):
        kind = n.get("kind")
        name = f"{prefix}/{n.get('id')}"
        if kind in ("src", "snk") and not top:
            tim.append(name)
            continue
        if kind not in TASK_KINDS:
            continue
        tim.append(name)
        if kind == "actor":
            cons.append(name)
        gd = n.find(f"{NS}data[@key='graph_desc']")
        if gd is not None and gd.text and gd.text.strip().endswith(".pi"):
            c2, t2 = tasks_of(project, gd.text.strip().lstrip("/"), name, types, top=False)
            cons += c2
            tim += t2
    return cons, tim


def scenario(project_name, rel_pi, graph_name, tasks, timed, ncores, types):
    cores = [f"Core{i}" for i in range(ncores)]
    L = ['<?xml version="1.0" encoding="UTF-8"?>', "<scenario>",
         "    <flags>", "        <sizesAreInBit/>", "    </flags>", "    <files>",
         f'        <algorithm url="/{project_name}/{rel_pi}"/>',
         f'        <architecture url="/{project_name}/Archi/{ncores}CoresX86.slam"/>',
         f'        <codegenDirectory url="/{project_name}/Code/generated/"/>',
         "    </files>", '    <constraints excelUrl="">']
    for c in cores:
        L += ["        <constraintGroup>", f'            <operator name="{c}"/>']
        L += [f'            <task name="{t}"/>' for t in tasks]
        L += ["        </constraintGroup>"]
    L += ["    </constraints>", '    <timings excelUrl="">']
    L += [f'        <timing opname="x86" time="100" timingtype="EXECUTION_TIME" vertexname="{t}"/>'
          for t in timed]
    L += ["    </timings>", "    <simuParams>", "        <mainCore>Core0</mainCore>",
          "        <mainComNode>shared_mem</mainComNode>",
          "        <averageDataSize>1000</averageDataSize>", "        <dataTypes>"]
    L += [f'            <dataType name="{t}" size="{TYPE_BITS.get(t, 32)}"/>' for t in sorted(types)]
    L += ["        </dataTypes>", "        <specialVertexOperators>"]
    L += [f'            <specialVertexOperator path="{c}"/>' for c in cores]
    L += ["        </specialVertexOperators>", "    </simuParams>", "    <parameterValues/>",
          '    <papifyConfigs xmlUrl=""/>', '    <energyConfigs xmlUrl="">',
          '        <performanceObjective objectiveEPS="0.0"/>', "        <peActorsEnergy/>",
          "    </energyConfigs>", "</scenario>", ""]
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("project"); ap.add_argument("project_name"); ap.add_argument("graphs", nargs="+")
    ap.add_argument("--cores", default="1,2,4,8"); ap.add_argument("--out", default=None)
    a = ap.parse_args()
    out = a.out or os.path.join(a.project, "Scenarios")
    os.makedirs(out, exist_ok=True)
    for rel in a.graphs:
        root = ET.parse(os.path.join(a.project, rel)).getroot().find(f"{NS}graph")
        name_el = root.find(f"{NS}data[@key='name']")
        gname = name_el.text if name_el is not None else os.path.basename(rel)[:-3]
        types = set()
        tasks, timed = tasks_of(a.project, rel, gname, types)
        for n in (int(c) for c in a.cores.split(",")):
            stem = os.path.basename(rel)[:-3]
            path = os.path.join(out, f"{stem}_{n}CoresX86.scenario")
            if os.path.exists(path):
                print("exists, kept:", path); continue
            open(path, "w").write(scenario(a.project_name, rel, gname, tasks, timed, n, types))
            print(f"{os.path.basename(path)}: {len(tasks)} tasks, {len(timed)} timings, types {sorted(types)}")


if __name__ == "__main__":
    main()
