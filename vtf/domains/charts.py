from __future__ import annotations

import math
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

CHART_QTYPES = (
    "tallest_bar",
    "value_difference",
    "rank_order",
    "trend_direction",
    "stacked_segment_value",
    "dual_axis_lookup",
    "log_scale_reading",
)


def solve_charts(structured_data: dict[str, Any], qtype: str, params: dict[str, Any]) -> tuple[Any, list[str]]:
    cats: list[str] = structured_data["categories"]
    if qtype == "tallest_bar":
        vals: list[int] = structured_data["values"]
        max_idx = max(range(len(vals)), key=lambda i: vals[i])
        return cats[max_idx], [f"Maximum value is {vals[max_idx]} at {cats[max_idx]}."]
    if qtype == "value_difference":
        vals = structured_data["values"]
        i, j = int(params["i"]), int(params["j"])
        diff = abs(vals[i] - vals[j])
        return diff, [f"|{vals[i]} - {vals[j]}| = {diff}."]
    if qtype == "rank_order":
        vals = structured_data["values"]
        ordered = [c for c, _ in sorted(zip(cats, vals), key=lambda x: (-x[1], x[0]))]
        return ordered, [f"Descending order: {', '.join(ordered)}."]
    if qtype == "trend_direction":
        vals = structured_data["values"]
        inc = all(vals[k] < vals[k + 1] for k in range(len(vals) - 1))
        dec = all(vals[k] > vals[k + 1] for k in range(len(vals) - 1))
        ans = "increasing" if inc else "decreasing" if dec else "mixed"
        return ans, [f"Sequence {vals} is strictly {ans if ans != 'mixed' else 'non-monotonic (mixed)'}."]
    if qtype == "stacked_segment_value":
        seg_a: list[int] = structured_data["segment_a"]
        seg_b: list[int] = structured_data["segment_b"]
        idx = int(params["idx"])
        seg = params["segment"]
        val = seg_a[idx] if seg == "Compute" else seg_b[idx]
        return val, [f"Bar {cats[idx]} segment {seg} = {val}."]
    if qtype == "dual_axis_lookup":
        sec: list[int] = structured_data["secondary_values"]
        idx = int(params["idx"])
        return sec[idx], [f"Secondary axis value at {cats[idx]} = {sec[idx]}."]
    if qtype == "log_scale_reading":
        vals = structured_data["values"]
        idx = int(params["idx"])
        return vals[idx], [f"Log10 scale bar {cats[idx]} = {vals[idx]}."]
    raise ValueError(f"Unsupported chart qtype: {qtype}")


def generate(
    seed: int,
    difficulty: DifficultyVector,
    qtype: str | None = None,
    preset: PresetName | None = None,
) -> tuple[TaskSpec, bytes]:
    rng = make_rng(seed, "charts")
    chosen_qtype = qtype if qtype in CHART_QTYPES else rng.choice(CHART_QTYPES)

    n = max(3, min(12, difficulty.n_elements))
    if chosen_qtype == "rank_order":
        n = min(n, 7)
    categories = [f"C{i + 1}" for i in range(n)]

    structured_data: dict[str, Any] = {
        "categories": categories,
        "chart_kind": chosen_qtype,
        "y_min": 0,
        "y_max": 100,
    }
    params: dict[str, Any] = {}

    if chosen_qtype in ("tallest_bar", "value_difference", "rank_order"):
        y_max = 100
        # Enforce value_gap_pct uniqueness on top bars (and all bars for rank_order)
        gap_min = max(2, int(round(y_max * difficulty.value_gap_pct / 100.0)))
        if chosen_qtype == "rank_order":
            step = max(2, min(gap_min, int((y_max - 12) // max(1, n - 1))))
            base_vals = [10 + i * step + rng.randint(0, max(0, step // 3)) for i in range(n)]
            # Ensure strictly increasing before shuffle
            for k in range(1, n):
                if base_vals[k] <= base_vals[k - 1] + 1:
                    base_vals[k] = base_vals[k - 1] + max(2, step)
            y_max = max(100, int(math.ceil((max(base_vals) + 10) / 20.0) * 20))
            rng.shuffle(base_vals)
            values = base_vals
        else:
            # Generate values then enforce gap_min between max and second max
            values = [rng.randint(15, 78) for _ in range(n)]
            peak_idx = rng.randrange(n)
            other_max = max(values[i] for i in range(n) if i != peak_idx)
            values[peak_idx] = min(98, max(values[peak_idx], other_max + gap_min))
            if values[peak_idx] - other_max < gap_min:
                # Lower other bars slightly to preserve exact gap_min
                for i in range(n):
                    if i != peak_idx and values[i] > values[peak_idx] - gap_min:
                        values[i] = max(8, values[peak_idx] - gap_min - rng.randint(1, 5))

        structured_data["values"] = values
        structured_data["y_max"] = y_max

        if chosen_qtype == "tallest_bar":
            prompt = f"Which category has the tallest bar in the chart? Answer with its label (e.g., C1)."
            ans_type = "label"
            tol = ToleranceRule()
        elif chosen_qtype == "value_difference":
            i, j = rng.sample(range(n), 2)
            params = {"i": i, "j": j}
            prompt = f"What is the absolute difference in value between {categories[i]} and {categories[j]}?"
            ans_type = "int"
            tol = ToleranceRule(abs_tol=3.0)
        else:
            prompt = f"List all {n} bar categories ordered from highest value to lowest value (comma-separated)."
            ans_type = "list"
            tol = ToleranceRule(order_sensitive=True)

    elif chosen_qtype == "trend_direction":
        mode = rng.choice(["increasing", "decreasing", "mixed"])
        step = max(3, int(round(difficulty.value_gap_pct * 0.5)))
        if mode == "increasing":
            values = [12 + i * step + rng.randint(0, 2) for i in range(n)]
            for k in range(1, n):
                if values[k] <= values[k - 1]:
                    values[k] = values[k - 1] + 3
        elif mode == "decreasing":
            values = [92 - i * step - rng.randint(0, 2) for i in range(n)]
            for k in range(1, n):
                if values[k] >= values[k - 1]:
                    values[k] = values[k - 1] - 3
            if min(values) < 8:
                shift = 8 - min(values)
                values = [v + shift for v in values]
        else:
            values = [rng.randint(20, 88) for _ in range(n)]
            # Guarantee non-monotonic
            if all(values[k] < values[k + 1] for k in range(n - 1)) or all(
                values[k] > values[k + 1] for k in range(n - 1)
            ):
                values[1], values[2] = max(values) - 5, min(values) + 3
        y_max = max(100, int(math.ceil((max(values) + 10) / 20.0) * 20))
        structured_data["values"] = values
        structured_data["y_max"] = y_max
        prompt = "What is the overall left-to-right trend direction of the bar series: increasing, decreasing, or mixed?"
        ans_type = "label"
        tol = ToleranceRule()

    elif chosen_qtype == "stacked_segment_value":
        seg_a = [rng.randint(15, 48) for _ in range(n)]
        seg_b = [rng.randint(12, 46) for _ in range(n)]
        y_max = 100
        structured_data["segment_a"] = seg_a
        structured_data["segment_b"] = seg_b
        structured_data["y_max"] = y_max
        idx = rng.randrange(n)
        segment = rng.choice(["Compute", "Memory"])
        params = {"idx": idx, "segment": segment}
        prompt = f"In the stacked bar chart, what is the value of the \"{segment}\" segment for category {categories[idx]}?"
        ans_type = "int"
        tol = ToleranceRule(abs_tol=3.0)

    elif chosen_qtype == "dual_axis_lookup":
        primary = [rng.randint(20, 88) for _ in range(n)]
        secondary = [rng.randint(100, 480) for _ in range(n)]
        structured_data["values"] = primary
        structured_data["secondary_values"] = secondary
        structured_data["y_max"] = 100
        structured_data["y2_max"] = 500
        idx = rng.randrange(n)
        params = {"idx": idx}
        prompt = f"Using the right-hand amber axis (0-500 scale), what is the marker value for {categories[idx]}?"
        ans_type = "int"
        tol = ToleranceRule(abs_tol=15.0)

    else:  # log_scale_reading
        allowed = [10, 25, 50, 100, 250, 500, 1000, 2500, 5000]
        values = [rng.choice(allowed) for _ in range(n)]
        structured_data["values"] = values
        structured_data["y_min"] = 1
        structured_data["y_max"] = 10000
        idx = rng.randrange(n)
        params = {"idx": idx}
        prompt = f"On the logarithmic (base-10) Y-axis chart, what is the value of bar {categories[idx]}?"
        ans_type = "int"
        tol = ToleranceRule(rel_tol=0.12)

    structured_data["params"] = params
    answer, steps = solve_charts(structured_data, chosen_qtype, params)

    # Render deterministically with Pillow
    img, draw, w, h = create_canvas(difficulty)
    scale = difficulty.resolution_scale

    pad_l = int(round(92 * scale))
    pad_r = int(round((100 if chosen_qtype == "dual_axis_lookup" else 48) * scale))
    pad_t = int(round(88 * scale))
    pad_b = int(round(78 * scale))
    plot_w = max(120, w - pad_l - pad_r)
    plot_h = max(100, h - pad_t - pad_b)

    draw.rounded_rectangle(
        [int(20 * scale), int(18 * scale), w - int(20 * scale), h - int(18 * scale)],
        radius=max(4, int(8 * scale)),
        fill=PALETTE["panel"],
        outline=PALETTE["grid"],
        width=1,
    )
    draw_clutter_layer(draw, w, h, seed, difficulty)

    f_title = load_font(int(round(19 * scale)), bold=True)
    f_sub = load_font(int(round(13 * scale)), bold=False)
    f_tick = load_font(int(round(13 * scale)), bold=False)
    draw.text((int(38 * scale), int(30 * scale)), f"Synthetic Benchmark Chart ({chosen_qtype})", fill=PALETTE["text"], font=f_title)
    draw.text((int(38 * scale), int(56 * scale)), f"Seed {seed} | n={n}", fill=PALETTE["muted"], font=f_sub)

    y_max = int(structured_data["y_max"])
    # Draw Y-axis ticks & gridlines
    if chosen_qtype == "log_scale_reading":
        ticks = [1, 10, 100, 1000, 10000]
        for tv in ticks:
            frac = math.log10(tv) / 4.0
            yy = int(round(pad_t + plot_h - frac * plot_h))
            draw.line([(pad_l, yy), (pad_l + plot_w, yy)], fill=PALETTE["grid"], width=1)
            draw.text((pad_l - int(10 * scale), yy - int(8 * scale)), str(tv), fill=PALETTE["text"], font=f_tick, anchor="ra")
    else:
        for step_i in range(5):
            tv = int(round((y_max / 4) * step_i))
            yy = int(round(pad_t + plot_h - (step_i / 4.0) * plot_h))
            draw.line([(pad_l, yy), (pad_l + plot_w, yy)], fill=PALETTE["grid"], width=1)
            draw.text((pad_l - int(10 * scale), yy - int(8 * scale)), str(tv), fill=PALETTE["text"], font=f_tick, anchor="ra")

    if chosen_qtype == "dual_axis_lookup":
        y2_max = int(structured_data["y2_max"])
        for step_i in range(5):
            tv2 = int(round((y2_max / 4) * step_i))
            yy = int(round(pad_t + plot_h - (step_i / 4.0) * plot_h))
            draw.text((pad_l + plot_w + int(10 * scale), yy - int(8 * scale)), str(tv2), fill=PALETTE["amber"], font=f_tick, anchor="la")

    # Axes lines
    draw.line([(pad_l, pad_t), (pad_l, pad_t + plot_h)], fill=PALETTE["muted"], width=2)
    draw.line([(pad_l, pad_t + plot_h), (pad_l + plot_w, pad_t + plot_h)], fill=PALETTE["muted"], width=2)

    slot_w = plot_w / n
    bar_w = max(8, int(round(slot_w * 0.56)))

    for idx, cat in enumerate(categories):
        cx = int(round(pad_l + idx * slot_w + slot_w / 2))
        x0 = int(round(cx - bar_w / 2))
        x1 = int(round(cx + bar_w / 2))
        base_y = pad_t + plot_h

        if chosen_qtype == "stacked_segment_value":
            v_a = structured_data["segment_a"][idx]
            v_b = structured_data["segment_b"][idx]
            h_a = int(round((v_a / y_max) * plot_h))
            h_b = int(round((v_b / y_max) * plot_h))
            draw.rectangle([x0, base_y - h_a, x1, base_y - 1], fill=PALETTE["violet"])
            draw.rectangle([x0, base_y - h_a - h_b, x1, base_y - h_a - 1], fill=PALETTE["cyan"])
        elif chosen_qtype == "log_scale_reading":
            v = structured_data["values"][idx]
            frac = math.log10(max(1, v)) / 4.0
            bh = int(round(frac * plot_h))
            draw.rectangle([x0, base_y - bh, x1, base_y - 1], fill=PALETTE["violet"])
        else:
            v = structured_data["values"][idx]
            bh = int(round((v / y_max) * plot_h))
            draw.rectangle([x0, base_y - bh, x1, base_y - 1], fill=PALETTE["violet"])

        # X-axis category label (nudged vertically if label_overlap > 0.3)
        y_lbl = base_y + int(10 * scale) + (int(8 * scale) if (difficulty.label_overlap > 0.35 and idx % 2 == 1) else 0)
        draw.text((cx, y_lbl), cat, fill=PALETTE["text"], font=f_tick, anchor="ma")

    # Legend for stacked or dual-axis
    if chosen_qtype == "stacked_segment_value":
        lx = w - int(240 * scale)
        ly = int(34 * scale)
        draw.rectangle([lx, ly, lx + int(12 * scale), ly + int(12 * scale)], fill=PALETTE["violet"])
        draw.text((lx + int(18 * scale), ly - int(1 * scale)), "Compute", fill=PALETTE["text"], font=f_sub)
        draw.rectangle([lx + int(105 * scale), ly, lx + int(117 * scale), ly + int(12 * scale)], fill=PALETTE["cyan"])
        draw.text((lx + int(123 * scale), ly - int(1 * scale)), "Memory", fill=PALETTE["text"], font=f_sub)

    if chosen_qtype == "dual_axis_lookup":
        pts: list[tuple[int, int]] = []
        y2_max = int(structured_data["y2_max"])
        for idx, v2 in enumerate(structured_data["secondary_values"]):
            cx = int(round(pad_l + idx * slot_w + slot_w / 2))
            py = int(round(pad_t + plot_h - (v2 / y2_max) * plot_h))
            pts.append((cx, py))
        if len(pts) >= 2:
            draw.line(pts, fill=PALETTE["amber"], width=max(2, int(3 * scale)))
        mr = max(4, int(6 * scale))
        for cx, py in pts:
            draw.ellipse([cx - mr, py - mr, cx + mr, py + mr], fill=PALETTE["amber"], outline=PALETTE["bg"], width=2)

    final_img = apply_post_effects(img, seed, difficulty)
    png_bytes = encode_deterministic_png(final_img)
    png_sha = sha256_hex(png_bytes)

    qspec = QuestionSpec(
        qtype=chosen_qtype,
        prompt=prompt,
        answer=answer,
        answer_type=ans_type,
        accepted_equivalents=[str(answer)],
        tolerance=tol,
        reasoning_steps=steps,
    )
    spec = TaskSpec(
        domain="charts",
        qtype=chosen_qtype,
        seed=seed,
        preset=preset,
        difficulty=difficulty,
        width=w,
        height=h,
        structured_data=structured_data,
        question=qspec,
        png_sha256=png_sha,
    )
    spec.spec_sha256 = sha256_hex(canonical_json(spec.model_dump(exclude={"spec_sha256", "id", "display_id"})))
    return spec, png_bytes
