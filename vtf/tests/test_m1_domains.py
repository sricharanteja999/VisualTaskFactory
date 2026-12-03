from __future__ import annotations

import io
import math
import random
from collections import deque
from typing import Any

import numpy as np
from PIL import Image, ImageDraw
import pytest

from vtf.core.difficulty import DIFFICULTY_PRESETS, resolve_difficulty
from vtf.core.schema import DifficultyVector, DomainName
from vtf.domains.charts import CHART_QTYPES
from vtf.domains.flowchart import FLOWCHART_QTYPES
from vtf.domains.grid import GRID_QTYPES
from vtf.domains.registry import generate_task
from vtf.domains.shapes import SHAPE_QTYPES
from vtf.domains.tables import TABLE_QTYPES

DOMAINS: tuple[DomainName, ...] = ("charts", "tables", "shapes", "grid", "flowchart")
QTYPES_BY_DOMAIN: dict[DomainName, tuple[str, ...]] = {
    "charts": CHART_QTYPES,
    "tables": TABLE_QTYPES,
    "shapes": SHAPE_QTYPES,
    "grid": GRID_QTYPES,
    "flowchart": FLOWCHART_QTYPES,
}


# ---------------------------------------------------------------------------
# Independent brute-force reference solvers (never calling domains/*.py)
# ---------------------------------------------------------------------------

def _ref_solve_charts(sd: dict[str, Any], qtype: str) -> Any:
    cats = sd["categories"]
    params = sd.get("params", {})
    if qtype == "tallest_bar":
        vals = sd["values"]
        best_val = max(vals)
        for c, v in zip(cats, vals):
            if v == best_val:
                return c
    if qtype == "value_difference":
        vals = sd["values"]
        return abs(vals[params["i"]] - vals[params["j"]])
    if qtype == "rank_order":
        pairs = list(zip(cats, sd["values"]))
        pairs.sort(key=lambda item: (-item[1], item[0]))
        return [c for c, _ in pairs]
    if qtype == "trend_direction":
        vals = sd["values"]
        inc = True
        dec = True
        for k in range(len(vals) - 1):
            if not (vals[k] < vals[k + 1]):
                inc = False
            if not (vals[k] > vals[k + 1]):
                dec = False
        if inc:
            return "increasing"
        if dec:
            return "decreasing"
        return "mixed"
    if qtype == "stacked_segment_value":
        idx = params["idx"]
        return sd["segment_a"][idx] if params["segment"] == "Compute" else sd["segment_b"][idx]
    if qtype == "dual_axis_lookup":
        return sd["secondary_values"][params["idx"]]
    if qtype == "log_scale_reading":
        return sd["values"][params["idx"]]
    raise AssertionError(f"Unknown chart qtype {qtype}")


def _ref_solve_tables(sd: dict[str, Any], qtype: str) -> Any:
    rows = sd["rows"]
    params = sd.get("params", {})
    if qtype == "cell_lookup":
        for r in rows:
            if r["module"] == params["module"]:
                return r[params["col"]]
    if qtype == "row_col_sum":
        return sum(int(r[params["col"]]) for r in rows)
    if qtype == "filter_then_count":
        return sum(1 for r in rows if int(r["latency"]) < int(params["latency_lt"]) and r["status"] == params["status"])
    if qtype == "max_in_column":
        col = params["col"]
        best_r = rows[0]
        for r in rows[1:]:
            if int(r[col]) > int(best_r[col]):
                best_r = r
        return best_r["module"]
    raise AssertionError(f"Unknown table qtype {qtype}")


def _ref_poly_pts(cx: float, cy: float, r: float, sides: int, rot_deg: float) -> list[tuple[float, float]]:
    return [
        (
            cx + r * math.cos(math.radians(rot_deg - 90.0 + (360.0 / sides) * k)),
            cy + r * math.sin(math.radians(rot_deg - 90.0 + (360.0 / sides) * k)),
        )
        for k in range(sides)
    ]


def _ref_overlap_pair(a: dict[str, Any], b: dict[str, Any]) -> bool:
    if math.hypot(a["cx"] - b["cx"], a["cy"] - b["cy"]) >= a["r"] + b["r"] + 2.0:
        return False
    x0 = int(min(a["cx"] - a["r"], b["cx"] - b["r"])) - 3
    y0 = int(min(a["cy"] - a["r"], b["cy"] - b["r"])) - 3
    x1 = int(max(a["cx"] + a["r"], b["cx"] + b["r"])) + 3
    y1 = int(max(a["cy"] + a["r"], b["cy"] + b["r"])) + 3
    bw, bh = max(1, x1 - x0 + 1), max(1, y1 - y0 + 1)
    masks = []
    for obj in (a, b):
        im = Image.new("L", (bw, bh), 0)
        dr = ImageDraw.Draw(im)
        cx, cy, r = obj["cx"] - x0, obj["cy"] - y0, obj["r"]
        if obj["shape"] == "circle":
            dr.ellipse([cx - r, cy - r, cx + r, cy + r], fill=1, outline=1, width=2)
        else:
            sides = {"triangle": 3, "square": 4, "pentagon": 5, "hexagon": 6}[obj["shape"]]
            dr.polygon(_ref_poly_pts(cx, cy, r, sides, obj["rotation_deg"]), fill=1, outline=1, width=2)
        masks.append(np.asarray(im))
    return bool(np.any(masks[0] & masks[1]))


def _ref_solve_shapes(sd: dict[str, Any], qtype: str) -> Any:
    objs = sd["objects"]
    params = sd.get("params", {})
    if qtype == "count_by_color":
        return sum(1 for o in objs if o["color"] == params["color"])
    if qtype == "count_by_type":
        return sum(1 for o in objs if o["shape"] == params["shape"])
    if qtype == "largest_area":
        best = max(objs, key=lambda o: o["area"])
        return f"{best['color']} {best['shape']}"
    if qtype == "overlap_count":
        cnt = 0
        for i in range(len(objs)):
            for j in range(i + 1, len(objs)):
                if _ref_overlap_pair(objs[i], objs[j]):
                    cnt += 1
        return cnt
    raise AssertionError(f"Unknown shapes qtype {qtype}")


def _ref_grid_bfs(n: int, a: tuple[int, int], b: tuple[int, int], obs: set[tuple[int, int]]) -> int | None:
    dist = {a: 0}
    q = deque([a])
    while q:
        c, r = q.popleft()
        if (c, r) == b:
            return dist[(c, r)]
        for dc, dr in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nxt = (c + dc, r + dr)
            if 0 <= nxt[0] < n and 0 <= nxt[1] < n and nxt not in obs and nxt not in dist:
                dist[nxt] = dist[(c, r)] + 1
                q.append(nxt)
    return None


def _ref_solve_grid(sd: dict[str, Any], qtype: str) -> Any:
    n = sd["grid_size"]
    mk = {m["label"]: (m["col"], m["row"]) for m in sd["markers"]}
    obs = {(o["col"], o["row"]) for o in sd["obstacles"]}
    a, b = mk["A"], mk["B"]
    if qtype == "manhattan_distance":
        return abs(a[0] - b[0]) + abs(a[1] - b[1])
    if qtype == "bfs_shortest_path":
        return _ref_grid_bfs(n, a, b, obs)
    if qtype == "reachability":
        return _ref_grid_bfs(n, a, b, obs) is not None
    if qtype == "obstacles_on_path":
        c0, c1 = min(a[0], b[0]), max(a[0], b[0])
        r0, r1 = min(a[1], b[1]), max(a[1], b[1])
        return sum(1 for c, r in obs if c0 <= c <= c1 and r0 <= r <= r1)
    raise AssertionError(f"Unknown grid qtype {qtype}")


def _ref_solve_flowchart(sd: dict[str, Any], qtype: str) -> Any:
    nodes = [n["id"] for n in sd["nodes"]]
    edges = sd["edges"]
    params = sd.get("params", {})
    adj: dict[str, list[str]] = {u: [] for u in nodes}
    for e in edges:
        adj[e["from"]].append(e["to"])

    def bfs(s: str, t: str) -> int | None:
        dist = {s: 0}
        q = deque([s])
        while q:
            u = q.popleft()
            if u == t:
                return dist[u]
            for v in adj[u]:
                if v not in dist:
                    dist[v] = dist[u] + 1
                    q.append(v)
        return None

    if qtype == "path_length":
        return bfs(params["src"], params["dst"])
    if qtype == "reachability":
        return bfs(params["src"], params["dst"]) is not None
    if qtype == "cycle_detection":
        # Brute-force reachability from every node to itself via >=1 edge
        for start in nodes:
            seen = set()
            stack = list(adj[start])
            while stack:
                cur = stack.pop()
                if cur == start:
                    return True
                if cur not in seen:
                    seen.add(cur)
                    stack.extend(adj[cur])
        return False
    if qtype == "node_in_degree":
        return sum(1 for e in edges if e["to"] == params["node"])
    raise AssertionError(f"Unknown flowchart qtype {qtype}")


REF_SOLVERS = {
    "charts": _ref_solve_charts,
    "tables": _ref_solve_tables,
    "shapes": _ref_solve_shapes,
    "grid": _ref_solve_grid,
    "flowchart": _ref_solve_flowchart,
}


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("domain", DOMAINS)
@pytest.mark.parametrize("preset", ["easy", "medium", "hard", "expert"])
def test_byte_identical_determinism(domain: DomainName, preset: str) -> None:
    vec = resolve_difficulty(preset)  # type: ignore[arg-type]
    seed = 4242
    qtypes = QTYPES_BY_DOMAIN[domain] if preset == "medium" else (QTYPES_BY_DOMAIN[domain][0],)
    for qtype in qtypes:
        spec1, png1 = generate_task(domain, seed=seed, difficulty=vec, preset=preset, qtype=qtype)  # type: ignore[arg-type]
        spec2, png2 = generate_task(domain, seed=seed, difficulty=vec, preset=preset, qtype=qtype)  # type: ignore[arg-type]
        assert png1[:8] == b"\x89PNG\r\n\x1a\n"
        assert png1 == png2
        assert spec1.png_sha256 == spec2.png_sha256
        assert spec1.spec_sha256 == spec2.spec_sha256
        with Image.open(io.BytesIO(png1)) as im:
            assert im.size == (spec1.width, spec1.height)


def test_1000_random_specs_against_bruteforce_solvers() -> None:
    rng = random.Random(2050)
    total_checked = 0
    for domain in DOMAINS:
        qtypes = QTYPES_BY_DOMAIN[domain]
        ref_fn = REF_SOLVERS[domain]
        for i in range(200):
            qtype = qtypes[i % len(qtypes)]
            apply_noise = (i % 5 == 0)
            vec = DifficultyVector(
                n_elements=rng.randint(3, 12),
                value_gap_pct=round(rng.uniform(2.0, 35.0), 2),
                clutter=round(rng.uniform(0.0, 0.8), 2),
                label_overlap=round(rng.uniform(0.0, 0.6), 2),
                distractor_count=rng.randint(0, 6),
                resolution_scale=round(rng.uniform(0.55, 1.0), 2),
                blur_sigma=round(rng.choice([0.0, 0.0, 0.4, 0.8]), 2),
                noise_sigma=round(rng.choice([2.0, 6.0]), 2) if apply_noise else 0.0,
                jpeg_quality=rng.choice([92, 78]) if apply_noise else 100,
                contrast_ratio=round(rng.uniform(0.7, 1.15), 2),
                rotation_deg=round(rng.choice([0.0, 5.0, -8.0]), 2),
            )
            seed = 10_000 + total_checked
            spec, png = generate_task(domain, seed=seed, difficulty=vec, qtype=qtype)
            assert len(png) > 1000
            expected = ref_fn(spec.structured_data, spec.qtype)
            assert spec.question.answer == expected, (
                f"Mismatch on {domain}/{qtype} seed={seed}: {spec.question.answer} != {expected}"
            )
            total_checked += 1
    assert total_checked == 1000


def test_continuous_difficulty_vector_effects() -> None:
    base = DIFFICULTY_PRESETS["medium"]
    spec_base, png_base = generate_task("charts", seed=77, difficulty=base, qtype="tallest_bar")

    # 1. Resolution scale changes pixel dimensions
    scaled_vec = base.model_copy(update={"resolution_scale": 0.6})
    spec_scaled, png_scaled = generate_task("charts", seed=77, difficulty=scaled_vec, qtype="tallest_bar")
    assert spec_scaled.width < spec_base.width and spec_scaled.height < spec_base.height
    assert spec_scaled.png_sha256 != spec_base.png_sha256

    # 2. Clutter / blur / noise / jpeg / contrast alter rendered PNG while keeping identical answer
    for field, val in [
        ("clutter", 0.9),
        ("blur_sigma", 1.2),
        ("noise_sigma", 14.0),
        ("jpeg_quality", 60),
        ("contrast_ratio", 0.65),
    ]:
        mod_vec = base.model_copy(update={field: val})
        spec_mod, png_mod = generate_task("charts", seed=77, difficulty=mod_vec, qtype="tallest_bar")
        assert png_mod != png_base, f"Expected {field}={val} to modify PNG output"
        assert spec_mod.question.answer == spec_base.question.answer

    # 3. Rotation alters shapes PNG output
    _, png_sh0 = generate_task("shapes", seed=88, difficulty=base.model_copy(update={"rotation_deg": 0.0}), qtype="count_by_type")
    _, png_sh1 = generate_task("shapes", seed=88, difficulty=base.model_copy(update={"rotation_deg": 18.0}), qtype="count_by_type")
    assert png_sh0 != png_sh1

    # 4. Presets strictly increase difficulty axes
    p_easy, p_exp = DIFFICULTY_PRESETS["easy"], DIFFICULTY_PRESETS["expert"]
    assert p_exp.n_elements > p_easy.n_elements
    assert p_exp.value_gap_pct < p_easy.value_gap_pct
    assert p_exp.clutter > p_easy.clutter
    assert p_exp.noise_sigma > p_easy.noise_sigma
    assert p_exp.jpeg_quality < p_easy.jpeg_quality


def test_grid_bfs_differs_from_manhattan_at_least_40_pct() -> None:
    vec = resolve_difficulty("medium")
    divergent = 0
    total = 200
    for s in range(1, total + 1):
        spec, _ = generate_task("grid", seed=s, difficulty=vec, qtype="bfs_shortest_path")
        sd = spec.structured_data
        mk = {m["label"]: (m["col"], m["row"]) for m in sd["markers"]}
        manhattan = abs(mk["A"][0] - mk["B"][0]) + abs(mk["A"][1] - mk["B"][1])
        bfs_len = int(spec.question.answer)
        assert bfs_len >= manhattan
        if bfs_len > manhattan:
            divergent += 1
    rate = divergent / total
    assert rate >= 0.40, f"BFS vs Manhattan divergence rate too low: {rate:.2%}"
