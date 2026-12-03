from __future__ import annotations

import math
from typing import Any
import numpy as np
from PIL import Image, ImageDraw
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

SHAPE_QTYPES = (
    "count_by_color",
    "count_by_type",
    "largest_area",
    "overlap_count",
)

SHAPE_COLORS = [
    ("Cyan", "#06B6D4"),
    ("Violet", "#8B5CF6"),
    ("Amber", "#F59E0B"),
    ("Emerald", "#10B981"),
    ("Rose", "#F43F5E"),
]
SHAPE_TYPES = ["circle", "triangle", "square", "pentagon", "hexagon"]


def _shape_area(shape: str, r: float) -> float:
    if shape == "circle":
        return math.pi * (r ** 2)
    sides = {"triangle": 3, "square": 4, "pentagon": 5, "hexagon": 6}[shape]
    return 0.5 * sides * (r ** 2) * math.sin(2.0 * math.pi / sides)


def _polygon_vertices(cx: float, cy: float, r: float, sides: int, rot_deg: float) -> list[tuple[float, float]]:
    pts: list[tuple[float, float]] = []
    for k in range(sides):
        ang = math.radians(rot_deg - 90.0 + (360.0 / sides) * k)
        pts.append((cx + r * math.cos(ang), cy + r * math.sin(ang)))
    return pts


def _draw_shape_mask(draw_obj: ImageDraw.ImageDraw, shape_obj: dict[str, Any], ox: int, oy: int) -> None:
    cx = shape_obj["cx"] - ox
    cy = shape_obj["cy"] - oy
    r = shape_obj["r"]
    if shape_obj["shape"] == "circle":
        draw_obj.ellipse([cx - r, cy - r, cx + r, cy + r], fill=1, outline=1, width=2)
    else:
        sides = {"triangle": 3, "square": 4, "pentagon": 5, "hexagon": 6}[shape_obj["shape"]]
        pts = _polygon_vertices(cx, cy, r, sides, shape_obj["rotation_deg"])
        draw_obj.polygon(pts, fill=1, outline=1, width=2)


def _shapes_overlap(a: dict[str, Any], b: dict[str, Any]) -> bool:
    dist = math.hypot(a["cx"] - b["cx"], a["cy"] - b["cy"])
    if dist >= a["r"] + b["r"] + 2.0:
        return False
    x0 = int(min(a["cx"] - a["r"], b["cx"] - b["r"])) - 3
    y0 = int(min(a["cy"] - a["r"], b["cy"] - b["r"])) - 3
    x1 = int(max(a["cx"] + a["r"], b["cx"] + b["r"])) + 3
    y1 = int(max(a["cy"] + a["r"], b["cy"] + b["r"])) + 3
    bw = max(1, x1 - x0 + 1)
    bh = max(1, y1 - y0 + 1)
    ma = Image.new("L", (bw, bh), 0)
    mb = Image.new("L", (bw, bh), 0)
    _draw_shape_mask(ImageDraw.Draw(ma), a, x0, y0)
    _draw_shape_mask(ImageDraw.Draw(mb), b, x0, y0)
    return bool(np.any(np.asarray(ma) & np.asarray(mb)))


def solve_shapes(structured_data: dict[str, Any], qtype: str, params: dict[str, Any]) -> tuple[Any, list[str]]:
    objs: list[dict[str, Any]] = structured_data["objects"]
    if qtype == "count_by_color":
        c = params["color"]
        cnt = sum(1 for o in objs if o["color"] == c)
        return cnt, [f"Objects with color {c}: {cnt}."]
    if qtype == "count_by_type":
        t = params["shape"]
        cnt = sum(1 for o in objs if o["shape"] == t)
        return cnt, [f"Objects with shape {t}: {cnt}."]
    if qtype == "largest_area":
        best = max(objs, key=lambda o: o["area"])
        label = f"{best['color']} {best['shape']}"
        return label, [f"Largest object has area {best['area']:.1f}px^2: {label}."]
    if qtype == "overlap_count":
        pairs = 0
        for i in range(len(objs)):
            for j in range(i + 1, len(objs)):
                if _shapes_overlap(objs[i], objs[j]):
                    pairs += 1
        return pairs, [f"Overlapping object pairs: {pairs}."]
    raise ValueError(f"Unsupported shapes qtype: {qtype}")


def generate(
    seed: int,
    difficulty: DifficultyVector,
    qtype: str | None = None,
    preset: PresetName | None = None,
) -> tuple[TaskSpec, bytes]:
    rng = make_rng(seed, "shapes")
    chosen_qtype = qtype if qtype in SHAPE_QTYPES else rng.choice(SHAPE_QTYPES)
    n = max(3, min(14, difficulty.n_elements))

    img, draw, w, h = create_canvas(difficulty)
    scale = difficulty.resolution_scale

    x_min, x_max = int(72 * scale), w - int(72 * scale)
    y_min, y_max = int(118 * scale), h - int(72 * scale)
    allow_overlap = chosen_qtype == "overlap_count"

    objects: list[dict[str, Any]] = []
    for i in range(n):
        shape = rng.choice(SHAPE_TYPES)
        color_name, color_hex = rng.choice(SHAPE_COLORS)
        r = int(round(rng.randint(24, 52) * scale))
        rot = float(difficulty.rotation_deg) + (rng.uniform(-15, 15) if abs(difficulty.rotation_deg) > 0.1 else 0.0)

        cx = rng.randint(x_min + r, max(x_min + r + 1, x_max - r))
        cy = rng.randint(y_min + r, max(y_min + r + 1, y_max - r))
        if not allow_overlap:
            for _ in range(120):
                cand_x = rng.randint(x_min + r, max(x_min + r + 1, x_max - r))
                cand_y = rng.randint(y_min + r, max(y_min + r + 1, y_max - r))
                if all(math.hypot(cand_x - o["cx"], cand_y - o["cy"]) >= (r + o["r"] + 12 * scale) for o in objects):
                    cx, cy = cand_x, cand_y
                    break
        elif i > 0 and i % 3 == 0:
            # Force deliberate overlap on some pairs in overlap_count tasks
            anchor = objects[rng.randrange(len(objects))]
            ang = rng.uniform(0, 2 * math.pi)
            dist = (r + anchor["r"]) * 0.45
            cx = max(x_min + r, min(x_max - r, int(round(anchor["cx"] + dist * math.cos(ang)))))
            cy = max(y_min + r, min(y_max - r, int(round(anchor["cy"] + dist * math.sin(ang)))))

        area = round(_shape_area(shape, float(r)), 2)
        objects.append(
            {
                "id": i + 1,
                "shape": shape,
                "color": color_name,
                "hex": color_hex,
                "cx": cx,
                "cy": cy,
                "r": r,
                "rotation_deg": round(rot, 2),
                "area": area,
            }
        )

    # Guarantee unique largest_area separated by value_gap_pct
    if chosen_qtype == "largest_area":
        objects.sort(key=lambda o: o["area"], reverse=True)
        second_area = objects[1]["area"]
        min_top_area = second_area * (1.0 + difficulty.value_gap_pct / 100.0)
        if objects[0]["area"] < min_top_area:
            factor = math.sqrt(min_top_area / max(1.0, objects[0]["area"]))
            new_r = min(int(88 * scale), int(math.ceil(objects[0]["r"] * factor)) + 2)
            objects[0]["r"] = new_r
            objects[0]["cx"] = max(x_min + new_r, min(x_max - new_r, objects[0]["cx"]))
            objects[0]["cy"] = max(y_min + new_r, min(y_max - new_r, objects[0]["cy"]))
            objects[0]["area"] = round(_shape_area(objects[0]["shape"], float(new_r)), 2)

    params: dict[str, Any] = {}
    if chosen_qtype == "count_by_color":
        target_color = rng.choice(SHAPE_COLORS)[0]
        params = {"color": target_color}
        prompt = f"How many {target_color}-colored geometric shapes appear in the image?"
        ans_type = "int"
    elif chosen_qtype == "count_by_type":
        target_shape = rng.choice(SHAPE_TYPES)
        params = {"shape": target_shape}
        prompt = f"How many {target_shape}s appear in the image?"
        ans_type = "int"
    elif chosen_qtype == "largest_area":
        prompt = 'What is the color and shape of the object with the largest pixel area (e.g., "Cyan hexagon")?'
        ans_type = "label"
    else:
        prompt = "How many pairs of geometric shapes overlap with each other?"
        ans_type = "int"

    structured_data = {"objects": objects, "params": params}
    answer, steps = solve_shapes(structured_data, chosen_qtype, params)

    draw.rounded_rectangle(
        [int(20 * scale), int(18 * scale), w - int(20 * scale), h - int(18 * scale)],
        radius=max(4, int(8 * scale)),
        fill=PALETTE["panel"],
        outline=PALETTE["grid"],
        width=1,
    )
    draw_clutter_layer(draw, w, h, seed, difficulty)
    draw.text((int(38 * scale), int(30 * scale)), "Synthetic Geometric Primitives Field", fill=PALETTE["text"], font=load_font(int(19 * scale), bold=True))
    draw.text((int(38 * scale), int(56 * scale)), f"Seed {seed} | objects={n}", fill=PALETTE["muted"], font=load_font(int(12 * scale)))

    for o in objects:
        if o["shape"] == "circle":
            draw.ellipse(
                [o["cx"] - o["r"], o["cy"] - o["r"], o["cx"] + o["r"], o["cy"] + o["r"]],
                fill=o["hex"],
                outline="#F5F7FA",
                width=2,
            )
        else:
            sides = {"triangle": 3, "square": 4, "pentagon": 5, "hexagon": 6}[o["shape"]]
            pts = _polygon_vertices(o["cx"], o["cy"], o["r"], sides, o["rotation_deg"])
            draw.polygon(pts, fill=o["hex"], outline="#F5F7FA", width=2)

    final_img = apply_post_effects(img, seed, difficulty)
    png_bytes = encode_deterministic_png(final_img)
    png_sha = sha256_hex(png_bytes)

    spec = TaskSpec(
        domain="shapes",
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
            accepted_equivalents=[str(answer), str(answer).lower()],
            tolerance=ToleranceRule(),
            reasoning_steps=steps,
        ),
        png_sha256=png_sha,
    )
    spec.spec_sha256 = sha256_hex(canonical_json(spec.model_dump(exclude={"spec_sha256", "id", "display_id"})))
    return spec, png_bytes
