#!/usr/bin/env python3
"""B-rep geometric equivalence check: official Text2CAD solid vs deterministic CadQuery.

Three stages (official pythonocc and CadQuery OCP typically live in separate environments):

  1. official (text2cad env):
       python validate_brep.py official --text2cad-root /path/to/Text2CAD \
           --cad-seq-zip /path/to/cad_seq.zip --uids uids.txt --out official_props.jsonl
  2. cadquery (cadquery env):
       python validate_brep.py cadquery --uids uids.txt --cq-root ./CQ_det --out cq_props.jsonl
  3. compare (any Python 3.10+ env):
       python validate_brep.py compare --official official_props.jsonl \
           --cadquery cq_props.jsonl --out validation_summary.json

Verification gates:
  - Both B-reps valid
  - Bounding-box max-axis relative error <= 2%
  - Bounding-box center offset <= 1% of official diagonal
  - Volume relative error <= 5%
  - Solid count equal
"""

from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import os
import sys
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent


def _count_topology(shape) -> dict[str, int]:
    from OCC.Core.TopAbs import TopAbs_EDGE, TopAbs_FACE, TopAbs_SHELL, TopAbs_SOLID
    from OCC.Core.TopExp import TopExp_Explorer

    result = {}
    for name, kind in (
        ("solid_count", TopAbs_SOLID),
        ("shell_count", TopAbs_SHELL),
        ("face_count", TopAbs_FACE),
        ("edge_count", TopAbs_EDGE),
    ):
        explorer = TopExp_Explorer(shape, kind)
        count = 0
        while explorer.More():
            count += 1
            explorer.Next()
        result[name] = count
    return result


def _shape_metadata(shape) -> dict:
    import numpy as np
    from OCC.Core.Bnd import Bnd_Box
    from OCC.Core.BRepBndLib import brepbndlib
    from OCC.Core.BRepCheck import BRepCheck_Analyzer
    from OCC.Core.BRepGProp import brepgprop
    from OCC.Core.GProp import GProp_GProps
    from OCC.Core.TopAbs import TopAbs_SOLID
    from OCC.Core.TopExp import TopExp_Explorer
    from OCC.Core.TopoDS import topods

    if shape.IsNull():
        raise ValueError("official decoder returned a null shape")
    valid = bool(BRepCheck_Analyzer(shape).IsValid())
    explorer = TopExp_Explorer(shape, TopAbs_SOLID)
    solid_volumes = []
    solid_centers = []
    while explorer.More():
        solid = topods.Solid(explorer.Current())
        solid_props = GProp_GProps()
        brepgprop.VolumeProperties(solid, solid_props)
        mass = float(abs(solid_props.Mass()))
        center = solid_props.CentreOfMass()
        if math.isfinite(mass) and mass > 0:
            solid_volumes.append(mass)
            solid_centers.append(np.asarray([center.X(), center.Y(), center.Z()], dtype=float))
        explorer.Next()
    if not solid_volumes:
        raise ValueError("official BRep contains no positive-volume solid")
    volume = float(sum(solid_volumes))
    center_of_mass = np.average(np.vstack(solid_centers), axis=0, weights=np.asarray(solid_volumes))

    bbox = Bnd_Box()
    brepbndlib.Add(shape, bbox)
    xmin, ymin, zmin, xmax, ymax, zmax = map(float, bbox.Get())
    bounds = [[xmin, ymin, zmin], [xmax, ymax, zmax]]
    extents = [xmax - xmin, ymax - ymin, zmax - zmin]
    center = [(xmin + xmax) / 2, (ymin + ymax) / 2, (zmin + zmax) / 2]
    values = [volume, *center, *extents, *bounds[0], *bounds[1]]
    if not all(math.isfinite(v) for v in values) or volume <= 1e-18:
        raise ValueError("official BRep has non-finite or non-positive geometry")
    if any(v <= 1e-12 for v in extents):
        raise ValueError(f"official BRep has degenerate extents: {extents}")
    return {
        "brep_valid": valid,
        "brep_volume": volume,
        "brep_bounds": bounds,
        "brep_extents": extents,
        "brep_bbox_center": center,
        "brep_center_of_mass": center_of_mass.tolist(),
        "per_solid_volumes": solid_volumes,
        **_count_topology(shape),
    }


# ---------------------------------------------------------------- official
def _official_init(text2cad_root: str, archive_path: str):
    sys.path.insert(0, str(HERE))
    import convert_cadvec_to_cq as conv

    conv._init_worker(text2cad_root, archive_path)


def _official(uid: str) -> dict:
    started = time.perf_counter()
    try:
        import convert_cadvec_to_cq as conv

        cad = conv.load_cad(uid)
        cad.create_cad_model()
        md = _shape_metadata(cad.cad_model)
        rec = {"uid": uid, "status": "ok", **md}
    except Exception as error:
        rec = {"uid": uid, "status": "failed", "error": f"{type(error).__name__}: {error}"}
    rec["elapsed_seconds"] = time.perf_counter() - started
    return rec


# ---------------------------------------------------------------- cadquery
def _cq_init():
    os.environ.setdefault("OMP_NUM_THREADS", "1")


def _cadquery(args) -> dict:
    uid, cq_root = args
    started = time.perf_counter()
    try:
        import cadquery as cq

        captured = []
        source = (Path(cq_root) / f"{uid}.py").read_text(encoding="utf-8")
        source = source.replace("cq.exporters.export(result,", "_capture(result,")
        scope = {"cq": cq, "_capture": lambda value, *_: captured.append(value)}
        exec(compile(source, uid, "exec"), scope, scope)
        shape = captured[0].val() if isinstance(captured[0], cq.Workplane) else captured[0]
        solids = shape.Solids()
        if not solids:
            raise ValueError("no solid")
        vols = [abs(s.Volume()) for s in solids]
        bb = shape.BoundingBox()
        rec = {
            "uid": uid,
            "status": "ok",
            "brep_valid": bool(shape.isValid()),
            "brep_volume": float(sum(vols)),
            "brep_extents": [bb.xlen, bb.ylen, bb.zlen],
            "brep_bbox_center": [(bb.xmin + bb.xmax) / 2, (bb.ymin + bb.ymax) / 2, (bb.zmin + bb.zmax) / 2],
            "solid_count": len(solids),
        }
    except Exception as error:
        rec = {
            "uid": uid,
            "status": "failed",
            "error": f"{type(error).__name__}: {error}",
            "traceback_tail": traceback.format_exc()[-800:],
        }
    rec["elapsed_seconds"] = time.perf_counter() - started
    return rec


def _cq_loop(conn, cq_root: str):
    _cq_init()
    while True:
        uid = conn.recv()
        if uid is None:
            return
        conn.send(_cadquery((uid, cq_root)))


def _run_cq_with_timeout(uids: list[str], cq_root: str, out: Path, jobs: int, timeout: float):
    """Pool with a per-sample wall-clock limit so a hung OCC call kills only its worker."""
    from multiprocessing.connection import wait

    done = set()
    if out.exists():
        done = {json.loads(line)["uid"] for line in out.read_text(encoding="utf-8").splitlines() if line.strip()}
    queue = [u for u in uids if u not in done]
    print(f"{len(done)} done, {len(queue)} to run (timeout {timeout}s)", flush=True)
    ctx = mp.get_context("spawn")

    def spawn():
        parent, child = ctx.Pipe()
        proc = ctx.Process(target=_cq_loop, args=(child, cq_root), daemon=True)
        proc.start()
        return {"proc": proc, "conn": parent, "uid": None, "t0": 0.0, "count": 0}

    out.parent.mkdir(parents=True, exist_ok=True)
    workers = [spawn() for _ in range(jobs)]
    written = 0
    with out.open("a", encoding="utf-8") as fh:
        while queue or any(w["uid"] for w in workers):
            for w in workers:
                if w["uid"] is None and queue:
                    w["uid"], w["t0"] = queue.pop(), time.monotonic()
                    w["conn"].send(w["uid"])
            ready = wait([w["conn"] for w in workers if w["uid"]], timeout=1.0)
            for i, w in enumerate(workers):
                if w["uid"] is None:
                    continue
                rec = None
                if w["conn"] in ready:
                    try:
                        rec = w["conn"].recv()
                    except EOFError:
                        rec = {"uid": w["uid"], "status": "failed", "error": "worker crashed"}
                elif time.monotonic() - w["t0"] > timeout:
                    rec = {"uid": w["uid"], "status": "timeout", "error": f"exceeded {timeout}s"}
                if rec is None:
                    continue
                fh.write(json.dumps(rec) + "\n")
                fh.flush()
                written += 1
                if written % 5000 == 0:
                    print(written, flush=True)
                w["count"] += 1
                if rec["status"] == "timeout" or rec.get("error") == "worker crashed" or w["count"] >= 500:
                    w["proc"].kill()
                    w["proc"].join()
                    workers[i] = spawn()
                else:
                    w["uid"] = None
        for w in workers:
            w["conn"].send(None)
            w["proc"].join(timeout=5)
            if w["proc"].is_alive():
                w["proc"].kill()


def _run_official(uids: list[str], text2cad_root: str, archive_path: str, out: Path, jobs: int):
    done = set()
    if out.exists():
        done = {json.loads(line)["uid"] for line in out.read_text(encoding="utf-8").splitlines() if line.strip()}
    tasks = [u for u in uids if u not in done]
    print(f"{len(done)} done, {len(tasks)} to run", flush=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    with mp.get_context("spawn").Pool(
        jobs,
        initializer=_official_init,
        initargs=(text2cad_root, archive_path),
        maxtasksperchild=500,
    ) as pool, out.open("a", encoding="utf-8") as fh:
        for k, rec in enumerate(pool.imap_unordered(_official, tasks, chunksize=8)):
            fh.write(json.dumps(rec) + "\n")
            if k % 5000 == 0:
                fh.flush()
                print(k, flush=True)


# ---------------------------------------------------------------- compare
def compare(official: Path, cadquery: Path, splits: Path | None, out: Path):
    off = {r["uid"]: r for r in map(json.loads, official.read_text(encoding="utf-8").splitlines()) if r}
    cqr = {r["uid"]: r for r in map(json.loads, cadquery.read_text(encoding="utf-8").splitlines()) if r}
    split_of = {}
    if splits:
        for line in splits.read_text(encoding="utf-8").splitlines():
            if line.strip():
                uid, split = line.split("\t")
                split_of[uid] = split
    uids = sorted(set(off) | set(cqr))
    rows = []
    for uid in uids:
        o, c = off.get(uid, {}), cqr.get(uid, {})
        row = {
            "uid": uid,
            "split": split_of.get(uid, "?"),
            "official_ok": o.get("status") == "ok" and bool(o.get("brep_valid")),
            "cq_ok": c.get("status") == "ok" and bool(c.get("brep_valid")),
        }
        if row["official_ok"] and row["cq_ok"]:
            eo, ec = o["brep_extents"], c["brep_extents"]
            diag = math.sqrt(sum(v * v for v in eo))
            row["bbox_err"] = max(abs(a - b) / max(a, 1e-12) for a, b in zip(eo, ec))
            row["center_err"] = math.dist(o["brep_bbox_center"], c["brep_bbox_center"]) / diag
            row["volume_err"] = abs(c["brep_volume"] - o["brep_volume"]) / o["brep_volume"]
            row["solid_match"] = o["solid_count"] == c["solid_count"]
            row["geom_pass"] = row["bbox_err"] <= 0.02 and row["center_err"] <= 0.01 and row["volume_err"] <= 0.05
            row["pass"] = row["geom_pass"] and row["solid_match"]
        else:
            row["geom_pass"] = False
            row["pass"] = False
        rows.append(row)

    def summarize(sub):
        n = len(sub)
        both = [r for r in sub if r["official_ok"] and r["cq_ok"]]
        off_n = max(1, sum(r["official_ok"] for r in sub))
        return {
            "n": n,
            "official_valid": sum(r["official_ok"] for r in sub) / n,
            "cq_valid": sum(r["cq_ok"] for r in sub) / n,
            "cq_valid_given_official_valid": sum(r["cq_ok"] for r in sub if r["official_ok"]) / off_n,
            "bbox_pass": sum(r["bbox_err"] <= 0.02 for r in both) / n,
            "center_pass": sum(r["center_err"] <= 0.01 for r in both) / n,
            "volume_pass": sum(r["volume_err"] <= 0.05 for r in both) / n,
            "geom_gates_pass": sum(r["geom_pass"] for r in sub) / n,
            "geom_gates_pass_given_official_valid": sum(r["geom_pass"] for r in sub if r["official_ok"]) / off_n,
            "solid_count_match": sum(r["solid_match"] for r in both) / n,
            "all_gates_pass": sum(r["pass"] for r in sub) / n,
            "all_gates_pass_given_official_valid": sum(r["pass"] for r in sub if r["official_ok"]) / off_n,
        }

    summary = {"overall": summarize(rows)}
    for split in sorted({r["split"] for r in rows}):
        summary[split] = summarize([r for r in rows if r["split"] == split])
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    out.with_suffix(".rows.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("stage", choices=["official", "cadquery", "compare"])
    p.add_argument("--text2cad-root", type=Path, help="official stage: path to Text2CAD repo root")
    p.add_argument("--cad-seq-zip", type=Path, help="official stage: path to cad_seq.zip")
    p.add_argument("--uids", type=Path, help="official/cadquery stage: UID list file")
    p.add_argument("--cq-root", type=Path, help="cadquery stage: directory containing converted .py scripts")
    p.add_argument("--official", type=Path, help="compare stage: official_props.jsonl")
    p.add_argument("--cadquery", type=Path, help="compare stage: cq_props.jsonl")
    p.add_argument("--splits", type=Path, help="compare stage (optional): TSV file mapping uid<TAB>split")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--jobs", type=int, default=12)
    p.add_argument("--timeout", type=float, default=60.0, help="cadquery stage: seconds per sample")
    a = p.parse_args(argv)

    if a.stage == "compare":
        compare(a.official, a.cadquery, a.splits, a.out)
        return 0
    uids = [u.strip() for u in a.uids.read_text(encoding="utf-8").splitlines() if u.strip()]
    if a.stage == "official":
        if not a.text2cad_root or not a.cad_seq_zip:
            p.error("official stage requires --text2cad-root and --cad-seq-zip")
        _run_official(uids, str(a.text2cad_root.resolve()), str(a.cad_seq_zip.resolve()), a.out, a.jobs)
    else:
        if not a.cq_root:
            p.error("cadquery stage requires --cq-root")
        _run_cq_with_timeout(uids, str(a.cq_root), a.out, a.jobs, a.timeout)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
