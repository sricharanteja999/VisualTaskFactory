from __future__ import annotations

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

TABLE_QTYPES = (
    "cell_lookup",
    "row_col_sum",
    "filter_then_count",
    "max_in_column",
)


def solve_tables(structured_data: dict[str, Any], qtype: str, params: dict[str, Any]) -> tuple[Any, list[str]]:
    rows: list[dict[str, Any]] = structured_data["rows"]
    if qtype == "cell_lookup":
        mod = params["module"]
        col = params["col"]
        row = next(r for r in rows if r["module"] == mod)
        val = row[col]
        return val, [f"Row {mod}, column {col} = {val}."]
    if qtype == "row_col_sum":
        col = params["col"]
        total = sum(int(r[col]) for r in rows)
        return total, [f"Sum of {col} across {len(rows)} rows = {total}."]
    if qtype == "filter_then_count":
        thr = int(params["latency_lt"])
        status = params["status"]
        matched = [r["module"] for r in rows if int(r["latency"]) < thr and r["status"] == status]
        return len(matched), [f"Rows with latency < {thr} and status == {status}: {len(matched)} ({', '.join(matched)})."]
    if qtype == "max_in_column":
        col = params["col"]
        best = max(rows, key=lambda r: int(r[col]))
        return best["module"], [f"Maximum in {col} is {best[col]} at {best['module']}."]
    raise ValueError(f"Unsupported table qtype: {qtype}")


def generate(
    seed: int,
    difficulty: DifficultyVector,
    qtype: str | None = None,
    preset: PresetName | None = None,
) -> tuple[TaskSpec, bytes]:
    rng = make_rng(seed, "tables")
    chosen_qtype = qtype if qtype in TABLE_QTYPES else rng.choice(TABLE_QTYPES)
    n_rows = max(3, min(10, difficulty.n_elements))

    rows: list[dict[str, Any]] = []
    for i in range(n_rows):
        rows.append(
            {
                "module": f"M{i + 1:02d}",
                "latency": rng.randint(12, 96),
                "rps": rng.randint(120, 920),
                "errors": rng.randint(0, 25),
                "status": rng.choice(["PASS", "WARN", "PASS"]),
            }
        )

    # Guarantee unique max for max_in_column separated by value_gap_pct
    if chosen_qtype == "max_in_column":
        target_col = rng.choice(["latency", "rps"])
        peak_idx = rng.randrange(n_rows)
        other_max = max(int(rows[i][target_col]) for i in range(n_rows) if i != peak_idx)
        gap = max(2, int(round(other_max * difficulty.value_gap_pct / 100.0)))
        rows[peak_idx][target_col] = other_max + gap
        params = {"col": target_col}
        prompt = f"Which Module has the highest \"{target_col}\" value in the table?"
        ans_type = "label"
    elif chosen_qtype == "cell_lookup":
        target_row = rng.choice(rows)
        col = rng.choice(["latency", "rps", "errors"])
        params = {"module": target_row["module"], "col": col}
        prompt = f"What is the \"{col}\" value for module {target_row['module']}?"
        ans_type = "int"
    elif chosen_qtype == "row_col_sum":
        col = rng.choice(["latency", "errors"])
        params = {"col": col}
        prompt = f"What is the sum of the \"{col}\" column across all {n_rows} rows?"
        ans_type = "int"
    else:
        thr = rng.randint(45, 78)
        params = {"latency_lt": thr, "status": "PASS"}
        prompt = f"How many rows have \"latency\" strictly less than {thr} AND \"status\" equal to PASS?"
        ans_type = "int"

    headers = ["module", "latency", "rps", "errors", "status"]
    structured_data = {"headers": headers, "rows": rows, "params": params}
    answer, steps = solve_tables(structured_data, chosen_qtype, params)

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

    f_title = load_font(int(round(19 * scale)), bold=True)
    f_hdr = load_font(int(round(14 * scale)), bold=True)
    f_cell = load_font(int(round(14 * scale)), bold=False)
    draw.text((int(38 * scale), int(30 * scale)), "Synthetic Benchmark Specification Table", fill=PALETTE["text"], font=f_title)
    draw.text((int(38 * scale), int(56 * scale)), f"Seed {seed} | rows={n_rows}", fill=PALETTE["muted"], font=load_font(int(12 * scale)))

    tx0 = int(round(48 * scale))
    ty0 = int(round(98 * scale))
    tw = w - int(round(96 * scale))
    row_h = min(int(round(52 * scale)), int(round((h - ty0 - int(40 * scale)) / (n_rows + 1))))
    col_w = tw // len(headers)

    # Header bar
    draw.rectangle([tx0, ty0, tx0 + col_w * len(headers), ty0 + row_h], fill="#1C2235", outline=PALETTE["grid"], width=2)
    for ci, hdr in enumerate(headers):
        cx = tx0 + ci * col_w
        if ci > 0:
            draw.line([(cx, ty0), (cx, ty0 + row_h * (n_rows + 1))], fill=PALETTE["grid"], width=2)
        draw.text((cx + col_w // 2, ty0 + row_h // 2), hdr.upper(), fill=PALETTE["cyan"], font=f_hdr, anchor="mm")

    for ri, row in enumerate(rows):
        ry = ty0 + (ri + 1) * row_h
        bg = "#10131E" if ri % 2 == 0 else "#151927"
        draw.rectangle([tx0, ry, tx0 + col_w * len(headers), ry + row_h], fill=bg, outline=PALETTE["grid"], width=2)
        for ci, hdr in enumerate(headers):
            cx = tx0 + ci * col_w
            if ci > 0:
                draw.line([(cx, ry), (cx, ry + row_h)], fill=PALETTE["grid"], width=2)
            draw.text((cx + col_w // 2, ry + row_h // 2), str(row[hdr]), fill=PALETTE["text"], font=f_cell, anchor="mm")

    final_img = apply_post_effects(img, seed, difficulty)
    png_bytes = encode_deterministic_png(final_img)
    png_sha = sha256_hex(png_bytes)

    spec = TaskSpec(
        domain="tables",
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
            accepted_equivalents=[str(answer)],
            tolerance=ToleranceRule(),
            reasoning_steps=steps,
        ),
        png_sha256=png_sha,
    )
    spec.spec_sha256 = sha256_hex(canonical_json(spec.model_dump(exclude={"spec_sha256", "id", "display_id"})))
    return spec, png_bytes
