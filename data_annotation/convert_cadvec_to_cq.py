#!/usr/bin/env python3
"""Deterministically translate official Text2CAD ``cad_vec`` tensors into CadQuery.

The translation walks the object produced by ``CADSequence.from_vec(..., post_processing=True)``
(the exact geometry constructed by the official Text2CAD decoder) and emits, per sketch face,
a wire chain on the local XY workplane + extrude, placed with extrinsic XYZ rotations and
translation. It mirrors the decoder's ``create_cad_model`` control flow (zero-volume extrusions
are skipped; a failing non-first extrusion truncates the model) so the emitted CadQuery program
and the official solid are equivalent by construction. No LLM is involved.

Run with an environment containing ``pythonocc-core``, ``torch``, ``numpy``, ``scipy``, and
``loguru`` alongside a local checkout of Text2CAD (for ``CadSeqProc``):

    python convert_cadvec_to_cq.py \
        --text2cad-root /path/to/Text2CAD \
        --cad-seq-zip /path/to/cad_seq.zip \
        --uids uids.txt \
        --out-root ./CQ_det \
        --log ./convert.jsonl \
        --jobs 12
"""

from __future__ import annotations

import argparse
import io
import json
import multiprocessing as mp
import os
import sys
import time
import traceback
import zipfile
from pathlib import Path

OPS = {0: "new", 1: "join", 2: "cut", 3: "intersect"}

_zip = None


def _init_worker(text2cad_root: str, archive_path: str):
    global _zip
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    from loguru import logger

    original_add = logger.add

    def inprocess_add(*args, **kwargs):
        kwargs["enqueue"] = False
        return original_add(*args, **kwargs)

    logger.add = inprocess_add
    logger.remove()
    sys.path.insert(0, str(Path(text2cad_root) / "CadSeqProc"))
    _zip = zipfile.ZipFile(archive_path)


def fmt(value: float, decimals: int) -> str:
    text = f"{float(value):.{decimals}f}".rstrip("0").rstrip(".")
    return "0" if text in ("-0", "") else text


def pt(p, d: int) -> str:
    return f"({fmt(p[0], d)}, {fmt(p[1], d)})"


def vec3(v, d: int = 6) -> str:
    return f"({fmt(v[0], d)}, {fmt(v[1], d)}, {fmt(v[2], d)})"


def load_cad(uid: str):
    import numpy as np
    import torch
    from cad_sequence import CADSequence

    shard, cid = uid.split("/")
    raw = _zip.read(f"cad_seq/{shard}/{cid}/seq/{cid}.pth")
    payload = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
    tensor = payload["vec"]["cad_vec"]
    cad_vec = tensor.detach().cpu().numpy() if hasattr(tensor, "detach") else np.asarray(tensor)
    return CADSequence.from_vec(cad_vec, post_processing=True)


def used_extrusions(cad) -> list[int]:
    """Replay the decoder's create_cad_model control flow; return extrusions it applies."""
    from OCC.Core.BRepGProp import brepgprop
    from OCC.Core.GProp import GProp_GProps

    used = []
    for i, skt in enumerate(cad.sketch_seq):
        ext = cad.extrude_seq[i]
        params = {"extrude_values": [ext.metadata["extent_one"], ext.metadata["extent_two"]]}
        try:
            solid = skt.build_body(extrude_params=params)
        except Exception:
            if i == 0:
                raise ValueError("first extrusion cannot be built by the official decoder")
            break
        props = GProp_GProps()
        brepgprop.VolumeProperties(solid, props)
        if props.Mass() == 0:
            continue
        used.append(i)
    if not used:
        raise ValueError("official decoder applies no extrusion")
    return used


def circle_radius(cv) -> float:
    import numpy as np

    md = cv.metadata
    if "radius" in md:
        return float(np.asarray(md["radius"]).reshape(-1)[0])
    return float(np.sum(np.abs(np.asarray(md["center"]) - np.asarray(md["pt1"]))))


def loop_extent(loop) -> float:
    import numpy as np

    pts = []
    for cv in loop.curvedata:
        md = cv.metadata
        if cv.curve_type.lower() == "circle":
            r = circle_radius(cv)
            c = np.asarray(md["center"], dtype=float)
            pts += [c - r, c + r]
        else:
            pts += [md["start_point"], md["end_point"]]
            if "mid_point" in md:
                pts.append(md["mid_point"])
    pts = np.asarray(pts, dtype=float)
    return float(np.prod(pts.max(0) - pts.min(0)))


def min_spacing(cad, used: list[int]) -> float:
    import numpy as np

    vals = []
    for i in used:
        for fc in cad.sketch_seq[i].facedata:
            for lp in fc.loopdata:
                for cv in lp.curvedata:
                    for key in ("start_point", "end_point", "mid_point", "center"):
                        if key in cv.metadata:
                            vals.extend(np.asarray(cv.metadata[key], dtype=float).ravel())
    vals = np.unique(np.round(vals, 9))
    return float(np.min(np.diff(vals))) if len(vals) > 1 else 1.0


def emit_loop(loop, d: int) -> list[str]:
    import numpy as np

    curves = loop.curvedata
    if len(curves) == 1 and curves[0].curve_type.lower() == "circle":
        cv = curves[0]
        return [f".moveTo{pt(cv.metadata['center'], d)}", f".circle({fmt(circle_radius(cv), d)})"]
    if any(cv.curve_type.lower() == "circle" for cv in curves):
        raise ValueError("circle mixed with other curves in one loop")
    start = np.asarray(curves[0].metadata["start_point"], dtype=float)
    out = [f".moveTo{pt(start, d)}"]
    for k, cv in enumerate(curves):
        md = cv.metadata
        end = np.asarray(md["end_point"], dtype=float)
        last = k == len(curves) - 1
        closes = last and np.allclose(np.round(end, d), np.round(start, d))
        kind = cv.curve_type.lower()
        if kind == "line":
            if not closes:
                out.append(f".lineTo{pt(end, d)}")
        elif kind == "arc":
            out.append(f".threePointArc({pt(md['mid_point'], d)}, {pt(end, d)})")
        else:
            raise ValueError(f"unsupported curve type {kind}")
    out.append(".close()")
    return out


def extrude_interval(e1: float, e2: float) -> tuple[float, float]:
    """Signed [lo, hi] offsets along the normal covered by the decoder's prism(s)."""
    if e1 == 0:
        return (min(0.0, -e2), max(0.0, -e2))
    lo, hi = min(0.0, e1), max(0.0, e1)
    if e2 > 0:
        lo = min(lo, -e2)
    return lo, hi


def placement_calls(cs: dict, origin) -> list[str]:
    import numpy as np
    from scipy.spatial.transform import Rotation

    frame = np.column_stack([cs["x_axis"], cs["y_axis"], cs["z_axis"]]).astype(float)
    angles = Rotation.from_matrix(frame).as_euler("xyz", degrees=True)  # extrinsic X, Y, Z
    calls = []
    for axis, angle in zip(("(1, 0, 0)", "(0, 1, 0)", "(0, 0, 1)"), angles):
        angle = round(float(angle), 4)
        if abs(angle) > 1e-6:
            calls.append(f".rotate((0, 0, 0), {axis}, {fmt(angle, 4)})")
    if np.any(np.abs(np.round(origin, 6)) > 0):
        calls.append(f".translate({vec3(origin)})")
    return calls


def convert(uid: str) -> tuple[str, dict]:
    import numpy as np

    cad = load_cad(uid)
    used = used_extrusions(cad)
    d = 4 if min_spacing(cad, used) >= 5e-4 else 6
    lines = ["import cadquery as cq", ""]
    parts = []
    for n, i in enumerate(used, start=1):
        skt, ext = cad.sketch_seq[i], cad.extrude_seq[i]
        cs = ext.coordsystem.metadata
        normal = np.asarray(cs["z_axis"], dtype=float)
        lo, hi = extrude_interval(float(ext.metadata["extent_one"]), float(ext.metadata["extent_two"]))
        origin = np.asarray(cs["origin"], dtype=float) + lo * normal
        op = OPS[int(ext.metadata["boolean"])]
        lines.append(f"# Part {n}: {op}")
        # Sketch + extrude in the local XY frame, then place it:
        # p = [x_axis y_axis z_axis] @ p_local + origin
        for j, fc in enumerate(skt.facedata):
            loops = sorted(fc.loopdata, key=loop_extent, reverse=True)  # outer wire first
            chain = ['cq.Workplane("XY")']
            for lp in loops:
                chain += emit_loop(lp, d)
            chain.append(f".extrude({fmt(hi - lo, d)})")
            body = "\n    ".join(chain)
            if j == 0:
                lines.append(f"part_{n} = (\n    {body}\n)")
            else:
                lines.append(f"part_{n} = part_{n}.union(\n    {body}\n)")
        placement = placement_calls(cs, origin)
        if placement:
            lines.append(f"part_{n} = part_{n}{''.join(placement)}")
        parts.append((n, op))
        lines.append("")
    lines.append(f"result = part_{parts[0][0]}")
    for n, op in parts[1:]:
        if op == "intersect":  # A & B == A - (A - B); keeps to the union/cut API subset
            lines.append(f"result = result.cut(result.cut(part_{n}))")
        else:
            lines.append(f"result = result.{'cut' if op == 'cut' else 'union'}(part_{n})")
    lines += ["", f'cq.exporters.export(result, "./stlcq/{uid}.stl")', ""]
    meta = {"extrusions_total": len(cad.extrude_seq), "extrusions_used": len(used), "decimals": d}
    return "\n".join(lines), meta


def work(args):
    uid, out_root = args
    started = time.perf_counter()
    rec = {"uid": uid}
    try:
        code, meta = convert(uid)
        path = Path(out_root) / f"{uid}.py"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(code, encoding="utf-8")
        rec.update(status="ok", **meta)
    except Exception as error:
        rec.update(
            status="failed",
            error=f"{type(error).__name__}: {error}",
            traceback_tail=traceback.format_exc()[-1500:],
        )
    rec["elapsed_seconds"] = time.perf_counter() - started
    return rec


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--text2cad-root", type=Path, required=True, help="Path to Text2CAD repository root (containing CadSeqProc/)")
    parser.add_argument("--cad-seq-zip", type=Path, required=True, help="Path to official Text2CAD cad_seq.zip archive")
    parser.add_argument("--uids", type=Path, required=True, help="Text file with one shard/id (e.g. 0000/00000007) per line")
    parser.add_argument("--out-root", type=Path, required=True, help="Output directory for generated .py scripts")
    parser.add_argument("--log", type=Path, required=True, help="Resumable JSONL conversion log path")
    parser.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    args = parser.parse_args(argv)

    uids = [u.strip() for u in args.uids.read_text(encoding="utf-8").splitlines() if u.strip()]
    done = set()
    if args.log.exists():
        done = {json.loads(line)["uid"] for line in args.log.read_text(encoding="utf-8").splitlines() if line.strip()}
    todo = [u for u in uids if u not in done]
    print(f"{len(uids)} uids, {len(done)} already logged, {len(todo)} to convert", flush=True)

    args.log.parent.mkdir(parents=True, exist_ok=True)
    with mp.get_context("spawn").Pool(
        args.jobs,
        initializer=_init_worker,
        initargs=(str(args.text2cad_root.resolve()), str(args.cad_seq_zip.resolve())),
        maxtasksperchild=500,
    ) as pool, args.log.open("a", encoding="utf-8") as log:
        for k, rec in enumerate(pool.imap_unordered(work, [(u, str(args.out_root)) for u in todo], chunksize=8)):
            log.write(json.dumps(rec) + "\n")
            if k % 2000 == 0:
                log.flush()
                print(k, rec["status"], flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
