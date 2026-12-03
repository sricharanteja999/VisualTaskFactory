from __future__ import annotations

import math
from collections import deque
from typing import Any
from vtf.core.hashing import canonical_json, sha256_hex
from vtf.core.rng import make_rng
from vtf.core.schema import DifficultyVector, PresetName, QuestionSpec, TaskSpec, ToleranceRule
from vtf.render.renderer import (
    PALETTE,
    apply_post_effects,
    create_canvas,
    draw_clutter_layer,
    encode_deterministic_png,
    load_font,
)

FLOWCHART_QTYPES = (
    "path_length",
    "reachability",
    "cycle_detection",
    "node_in_degree",
)


def _bfs_hops(adj: dict[str, list[str]], src: str, dst: str) -> int | None:
    if src == dst:
        return 0
    q: deque[tuple[str, int]] = deque([(src, 0)])
    seen = {src}
    while q:
        u, d = q.popleft()
        for v in adj.get(u, []):
            if v == dst:
                return d + 1
            if v not in seen:
                seen.add(v)
                q.append((v, d + 1))
    return None


def _has_cycle(nodes: list[str], edges: list[dict[str, str]]) -> bool:
    adj: dict[str, list[str]] = {n: [] for n in nodes}
    for e in edges:
        adj[e["from"]].append(e["to"])
    state: dict[str, int] = {n: 0 for n in nodes}  # 0=unvisited, 1=visiting, 2=done

    def dfs(u: str) -> bool:
        state[u] = 1
        for v in adj[u]:
            if state[v] == 1:
                return True
            if state[v] == 0 and dfs(v):
                return True
        state[u] = 2
        return False

    return any(state[n] == 0 and dfs(n) for n in nodes)


def solve_flowchart(structured_data: dict[str, Any], qtype: str, params: dict[str, Any]) -> tuple[Any, list[str]]:
    nodes = [n["id"] for n in structured_data["nodes"]]
    edges: list[dict[str, str]] = structured_data["edges"]
    adj: dict[str, list[str]] = {n: [] for n in nodes}
    for e in edges:
        adj[e["from"]].append(e["to"])

    if qtype == "path_length":
        src, dst = params["src"], params["dst"]
        hops = _bfs_hops(adj, src, dst)
        if hops is None:
            raise ValueError(f"No path from {src} to {dst}")
        return hops, [f"Shortest directed path from {src} to {dst} has {hops} edges."]
    if qtype == "reachability":
        src, dst = params["src"], params["dst"]
        ok = _bfs_hops(adj, src, dst) is not None
        return ok, [f"Directed path from {src} to {dst} exists: {ok}."]
    if qtype == "cycle_detection":
        cyc = _has_cycle(nodes, edges)
        return cyc, [f"Graph contains directed cycle: {cyc}."]
    if qtype == "node_in_degree":
        target = params["node"]
        deg = sum(1 for e in edges if e["to"] == target)
        return deg, [f"Incoming edges to {target}: {deg}."]
    raise ValueError(f"Unsupported flowchart qtype: {qtype}")


def generate(
    seed: int,
    difficulty: DifficultyVector,
    qtype: str | None = None,
    preset: PresetName | None = None,
) -> tuple[TaskSpec, bytes]:
    rng = make_rng(seed, "flowchart")
    chosen_qtype = qtype if qtype in FLOWCHART_QTYPES else rng.choice(FLOWCHART_QTYPES)
    n = max(4, min(8, difficulty.n_elements))

    # Arrange nodes cleanly in a layered/circular non-overlapping layout
    node_ids = [f"N{i}" for i in range(n)]
    nodes: list[dict[str, Any]] = []
    for i, nid in enumerate(node_ids):
        col = i // 2
        row = i % 2
        n_cols = math.ceil(n / 2)
        nx = 0.14 + (col / max(1, n_cols - 1)) * 0.72
        ny = 0.34 if row == 0 else 0.72
        if n_cols == 1:
            nx = 0.5
        nodes.append({"id": nid, "nx": round(nx, 4), "ny": round(ny, 4)})

    edges: list[dict[str, str]] = []
    # Forward spine ensuring reachability from N0
    for i in range(n - 1):
        if chosen_qtype == "reachability" and seed % 2 == 0 and i == n - 2:
            # Deliberately disconnect last node on ~50% of reachability tasks
            continue
        src_idx = max(0, i - rng.randint(0, 1)) if i > 0 else 0
        edges.append({"from": node_ids[src_idx], "to": node_ids[i + 1]})

    # Add forward shortcut edges
    extra_edges = min(4, 1 + difficulty.distractor_count // 2)
    existing_pairs = {(e["from"], e["to"]) for e in edges}
    for _ in range(extra_edges * 3):
        if len(edges) >= (n - 1) + extra_edges:
            break
        u = rng.randrange(0, n - 1)
        v = rng.randrange(u + 1, n)
        if chosen_qtype == "reachability" and seed % 2 == 0 and v == n - 1:
            continue
        pair = (node_ids[u], node_ids[v])
        if pair not in existing_pairs:
            existing_pairs.add(pair)
            edges.append({"from": pair[0], "to": pair[1]})

    # Cycle injection on ~50% of cycle_detection tasks
    if chosen_qtype == "cycle_detection" and seed % 2 == 1 and n >= 4:
        edges.append({"from": node_ids[n - 2], "to": node_ids[1]})

    params: dict[str, Any] = {}
    if chosen_qtype == "path_length":
        src = node_ids[0]
        # Pick reachable destination >= 2 hops away if possible
        adj = {nid: [] for nid in node_ids}
        for e in edges:
            adj[e["from"]].append(e["to"])
        reachable = [nid for nid in node_ids[1:] if _bfs_hops(adj, src, nid) is not None]
        dst = reachable[-1] if reachable else node_ids[-1]
        params = {"src": src, "dst": dst}
        prompt = f"What is the shortest directed path length (number of edges) from node {src} to node {dst}?"
        ans_type = "int"
    elif chosen_qtype == "reachability":
        src = node_ids[0]
        dst = node_ids[-1]
        params = {"src": src, "dst": dst}
        prompt = f"Following directed arrows, is node {dst} reachable from node {src}? Answer true or false."
        ans_type = "bool"
    elif chosen_qtype == "cycle_detection":
        prompt = "Does this directed flowchart contain at least one directed cycle? Answer true or false."
        ans_type = "bool"
    else:
        target = rng.choice(node_ids[1:])
        params = {"node": target}
        prompt = f"How many incoming directed arrows terminate at node {target}?"
        ans_type = "int"

    structured_data = {"nodes": nodes, "edges": edges, "params": params}
    answer, steps = solve_flowchart(structured_data, chosen_qtype, params)

    img, draw, w, h = create_canvas(difficulty)
    scale = difficulty.resolution_scale

    draw.rounded_rectangle(
        [int(20 * scale), int(18 * scale), w - int(20 * scale), h - int(18 * scale)],
        radius=max(4, int(8 * scale)),
        fill=PALETTE["panel"],
        outline=PALETTE["grid"],
        width=1,
    )
    draw_clutter_layer(draw, w, h, seed, difficulty)
    draw.text((int(38 * scale), int(30 * scale)), "Synthetic Directed State Flowchart", fill=PALETTE["text"], font=load_font(int(19 * scale), bold=True))
    draw.text((int(38 * scale), int(56 * scale)), f"Seed {seed} | nodes={n} | edges={len(edges)}", fill=PALETTE["muted"], font=load_font(int(12 * scale)))

    box_w = int(round(96 * scale))
    box_h = int(round(48 * scale))
    pos: dict[str, tuple[int, int]] = {}
    for nd in nodes:
        px = int(round(nd["nx"] * (w - int(100 * scale)) + int(50 * scale)))
        py = int(round(nd["ny"] * (h - int(140 * scale)) + int(100 * scale)))
        pos[nd["id"]] = (px, py)

    # Draw edges with crisp arrowheads
    for e in edges:
        x1, y1 = pos[e["from"]]
        x2, y2 = pos[e["to"]]
        dx, dy = x2 - x1, y2 - y1
        dist = max(1.0, math.hypot(dx, dy))
        ux, uy = dx / dist, dy / dist
        sx = x1 + ux * (box_w * 0.52)
        sy = y1 + uy * (box_h * 0.52)
        ex = x2 - ux * (box_w * 0.55)
        ey = y2 - uy * (box_h * 0.55)
        color = PALETTE["amber"] if int(e["from"][1:]) > int(e["to"][1:]) else PALETTE["cyan"]
        draw.line([(sx, sy), (ex, ey)], fill=color, width=max(2, int(2.5 * scale)))
        ah = max(7, int(10 * scale))
        ang = math.atan2(ey - sy, ex - sx)
        p1 = (ex - ah * math.cos(ang - math.pi / 6), ey - ah * math.sin(ang - math.pi / 6))
        p2 = (ex - ah * math.cos(ang + math.pi / 6), ey - ah * math.sin(ang + math.pi / 6))
        draw.polygon([(ex, ey), p1, p2], fill=color)

    f_node = load_font(int(round(16 * scale)), bold=True)
    for nd in nodes:
        px, py = pos[nd["id"]]
        draw.rounded_rectangle(
            [px - box_w // 2, py - box_h // 2, px + box_w // 2, py + box_h // 2],
            radius=max(4, int(8 * scale)),
            fill="#1B2234",
            outline=PALETTE["violet"],
            width=2,
        )
        draw.text((px, py), nd["id"], fill=PALETTE["text"], font=f_node, anchor="mm")

    final_img = apply_post_effects(img, seed, difficulty)
    png_bytes = encode_deterministic_png(final_img)
    png_sha = sha256_hex(png_bytes)

    equivs = [str(answer)]
    if isinstance(answer, bool):
        equivs = ["true", "yes"] if answer else ["false", "no"]

    spec = TaskSpec(
        domain="flowchart",
        qtype=chosen_qtype,
        seed=seed,
        preset=preset,
        difficulty=difficulty,
        width=w,
        height=h,
        structured_data=structured_data,
        question=QuestionSpec(
            qtype=chosen_qtype,
            prompt=prompt,
            answer=answer,
            answer_type=ans_type,
            accepted_equivalents=equivs,
            tolerance=ToleranceRule(),
            reasoning_steps=steps,
        ),
        png_sha256=png_sha,
    )
    spec.spec_sha256 = sha256_hex(canonical_json(spec.model_dump(exclude={"spec_sha256", "id", "display_id"})))
    return spec, png_bytes
