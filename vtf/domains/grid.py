from __future__ import annotations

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

GRID_QTYPES = (
    "manhattan_distance",
    "bfs_shortest_path",
    "reachability",
    "obstacles_on_path",
)


def bfs_shortest_path(
    grid_size: int,
    start: tuple[int, int],
    goal: tuple[int, int],
    obstacles: set[tuple[int, int]],
) -> int | None:
    if start == goal:
        return 0
    if start in obstacles or goal in obstacles:
        return None
    q: deque[tuple[int, int, int]] = deque([(start[0], start[1], 0)])
    seen: set[tuple[int, int]] = {start}
    while q:
        c, r, d = q.popleft()
        for dc, dr in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nc, nr = c + dc, r + dr
            if 0 <= nc < grid_size and 0 <= nr < grid_size and (nc, nr) not in obstacles and (nc, nr) not in seen:
                if (nc, nr) == goal:
                    return d + 1
                seen.add((nc, nr))
                q.append((nc, nr, d + 1))
    return None


def solve_grid(structured_data: dict[str, Any], qtype: str) -> tuple[Any, list[str]]:
    grid_size = int(structured_data["grid_size"])
    markers = {m["label"]: (int(m["col"]), int(m["row"])) for m in structured_data["markers"]}
    obstacles = {(int(o["col"]), int(o["row"])) for o in structured_data["obstacles"]}
    a = markers["A"]
    b = markers["B"]

    if qtype == "manhattan_distance":
        d = abs(a[0] - b[0]) + abs(a[1] - b[1])
        return d, [f"Manhattan |{a[0]}-{b[0]}| + |{a[1]}-{b[1]}| = {d}."]
    if qtype == "bfs_shortest_path":
        d = bfs_shortest_path(grid_size, a, b, obstacles)
        if d is None:
            raise ValueError("Unreachable A->B on bfs_shortest_path task")
        return d, [f"BFS shortest path from A to B avoiding obstacles = {d} steps."]
    if qtype == "reachability":
        d = bfs_shortest_path(grid_size, a, b, obstacles)
        ok = d is not None
        return ok, [f"Target B reachable from A: {ok}."]
    if qtype == "obstacles_on_path":
        c0, c1 = min(a[0], b[0]), max(a[0], b[0])
        r0, r1 = min(a[1], b[1]), max(a[1], b[1])
        cnt = sum(1 for oc, orow in obstacles if c0 <= oc <= c1 and r0 <= orow <= r1)
        return cnt, [f"Obstacles inside bounding corridor [{c0+1}..{c1+1}, {r0+1}..{r1+1}] = {cnt}."]
    raise ValueError(f"Unsupported grid qtype: {qtype}")


def generate(
    seed: int,
    difficulty: DifficultyVector,
    qtype: str | None = None,
    preset: PresetName | None = None,
) -> tuple[TaskSpec, bytes]:
    rng = make_rng(seed, "grid")
    chosen_qtype = qtype if qtype in GRID_QTYPES else rng.choice(GRID_QTYPES)
    grid_size = max(4, min(9, 4 + difficulty.n_elements // 3))

    # Place A and B with Manhattan >= 3 so barrier detours naturally differentiate BFS from Manhattan
    all_cells = [(c, r) for c in range(grid_size) for r in range(grid_size)]
    a = rng.choice(all_cells)
    far_cells = [p for p in all_cells if abs(p[0] - a[0]) + abs(p[1] - a[1]) >= 3]
    b = rng.choice(far_cells)

    obstacles: set[tuple[int, int]] = set()
    want_unreachable = chosen_qtype == "reachability" and (seed % 2 == 0 or rng.random() < 0.45)

    if want_unreachable:
        # Surround B's 4 orthogonal neighbors with obstacles (sealed target)
        for dc, dr in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nc, nr = b[0] + dc, b[1] + dr
            if 0 <= nc < grid_size and 0 <= nr < grid_size and (nc, nr) != a:
                obstacles.add((nc, nr))
    else:
        # Intentionally place a barrier across the direct corridor so BFS != Manhattan >= 40%
        c0, c1 = min(a[0], b[0]), max(a[0], b[0])
        r0, r1 = min(a[1], b[1]), max(a[1], b[1])
        if abs(a[0] - b[0]) >= 2:
            wall_col = (a[0] + b[0]) // 2
            ext_r0 = max(0, r0 - 1) if r0 > 0 else 0
            ext_r1 = min(grid_size - 1, r1 + 1) if r1 < grid_size - 1 else grid_size - 1
            for rr in range(ext_r0, ext_r1 + 1):
                if (wall_col, rr) not in (a, b):
                    obstacles.add((wall_col, rr))
        elif abs(a[1] - b[1]) >= 2:
            wall_row = (a[1] + b[1]) // 2
            ext_c0 = max(0, c0 - 1) if c0 > 0 else 0
            ext_c1 = min(grid_size - 1, c1 + 1) if c1 < grid_size - 1 else grid_size - 1
            for cc in range(ext_c0, ext_c1 + 1):
                if (cc, wall_row) not in (a, b):
                    obstacles.add((cc, wall_row))

        # Ensure reachable even after initial wall (deterministic removal)
        while bfs_shortest_path(grid_size, a, b, obstacles) is None and obstacles:
            rem = rng.choice(sorted(obstacles))
            obstacles.remove(rem)

        # Add extra obstacles from difficulty while strictly preserving reachability
        extra_target = min(grid_size * 2, max(2, difficulty.n_elements // 2 + difficulty.distractor_count))
        candidates = [p for p in all_cells if p not in obstacles and p not in (a, b)]
        rng.shuffle(candidates)
        for cand in candidates:
            if len(obstacles) >= extra_target:
                break
            obstacles.add(cand)
            if bfs_shortest_path(grid_size, a, b, obstacles) is None:
                obstacles.remove(cand)

    markers = [
        {"label": "A", "col": a[0], "row": a[1], "color": PALETTE["cyan"]},
        {"label": "B", "col": b[0], "row": b[1], "color": PALETTE["rose"]},
    ]
    obs_list = [{"col": c, "row": r} for (c, r) in sorted(obstacles)]
    structured_data = {"grid_size": grid_size, "markers": markers, "obstacles": obs_list}
    answer, steps = solve_grid(structured_data, chosen_qtype)

    if chosen_qtype == "manhattan_distance":
        prompt = "Ignoring obstacles, what is the Manhattan distance (in grid steps) between marker A and marker B?"
        ans_type = "int"
    elif chosen_qtype == "bfs_shortest_path":
        prompt = "Avoiding all blocked X cells, what is the shortest orthogonal path length (in steps) from marker A to marker B?"
        ans_type = "int"
    elif chosen_qtype == "reachability":
        prompt = "Avoiding blocked X cells, is marker B reachable from marker A via orthogonal steps? Answer true or false."
        ans_type = "bool"
    else:
        prompt = "How many blocked X obstacle cells lie inside the inclusive rectangular bounding box between marker A and marker B?"
        ans_type = "int"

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
    draw.text((int(38 * scale), int(30 * scale)), f"Spatial Pathfinding Grid ({grid_size}x{grid_size})", fill=PALETTE["text"], font=load_font(int(19 * scale), bold=True))
    draw.text((int(38 * scale), int(56 * scale)), f"Seed {seed} | obstacles={len(obs_list)}", fill=PALETTE["muted"], font=load_font(int(12 * scale)))

    grid_box = min(w - int(180 * scale), h - int(155 * scale))
    cell_px = grid_box / grid_size
    start_x = int(round((w - grid_box) / 2))
    start_y = int(round(108 * scale))
    f_hdr = load_font(int(round(13 * scale)), bold=True)
    f_mk = load_font(int(round(max(12, cell_px * 0.4))), bold=True)

    for r in range(grid_size):
        draw.text((start_x - int(14 * scale), int(start_y + r * cell_px + cell_px / 2)), f"R{r+1}", fill=PALETTE["muted"], font=f_hdr, anchor="rm")
        for c in range(grid_size):
            if r == 0:
                draw.text((int(start_x + c * cell_px + cell_px / 2), start_y - int(14 * scale)), f"C{c+1}", fill=PALETTE["muted"], font=f_hdr, anchor="mm")
            x0 = int(round(start_x + c * cell_px))
            y0 = int(round(start_y + r * cell_px))
            x1 = int(round(start_x + (c + 1) * cell_px))
            y1 = int(round(start_y + (r + 1) * cell_px))
            is_obs = (c, r) in obstacles
            draw.rectangle([x0, y0, x1, y1], fill="#283044" if is_obs else "#10131D", outline=PALETTE["grid"], width=2)
            if is_obs:
                pad = max(4, int(cell_px * 0.18))
                draw.line([(x0 + pad, y0 + pad), (x1 - pad, y1 - pad)], fill="#94A3B8", width=max(2, int(2.5 * scale)))
                draw.line([(x1 - pad, y0 + pad), (x0 + pad, y1 - pad)], fill="#94A3B8", width=max(2, int(2.5 * scale)))

    for m in markers:
        cx = int(round(start_x + m["col"] * cell_px + cell_px / 2))
        cy = int(round(start_y + m["row"] * cell_px + cell_px / 2))
        rad = max(10, int(round(cell_px * 0.34)))
        draw.ellipse([cx - rad, cy - rad, cx + rad, cy + rad], fill=m["color"], outline="#F5F7FA", width=2)
        draw.text((cx, cy), m["label"], fill="#08090D", font=f_mk, anchor="mm")

    final_img = apply_post_effects(img, seed, difficulty)
    png_bytes = encode_deterministic_png(final_img)
    png_sha = sha256_hex(png_bytes)

    equivs = [str(answer)]
    if isinstance(answer, bool):
        equivs = ["true", "yes"] if answer else ["false", "no"]

    spec = TaskSpec(
        domain="grid",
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
