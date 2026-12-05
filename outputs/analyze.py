"""Analyze the two causal video runs and create dependency-free SVG figures."""
from __future__ import annotations
import csv
import math
import statistics
from collections import Counter, defaultdict
from pathlib import Path
from xml.sax.saxutils import escape

ROOT = Path(__file__).resolve().parent
NORMAL = ROOT / "normal"
MASKED = ROOT / "masked"


def rows(path):
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def norm(v):
    return math.sqrt(dot(v, v))


def sub(a, b):
    return tuple(x - y for x, y in zip(a, b))


def cross(a, b):
    return a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]


def radial_phi(state, observation):
    C = tuple(float(state[f"rotation_center_{c}_m"]) for c in "xyz")
    a = tuple(float(state[f"axis_{c}"]) for c in "xyz")
    p = tuple(float(observation[f"tvec_{c}_m"]) for c in "xyz")
    e = (1.0, 0.0, 0.0)
    e0 = sub(e, tuple(dot(e, a) * x for x in a))
    if norm(e0) < 1e-6:
        e = (0.0, 0.0, 1.0)
        e0 = sub(e, tuple(dot(e, a) * x for x in a))
    e0 = tuple(x / norm(e0) for x in e0)
    e90 = cross(a, e0)
    r = sub(p, C)
    return math.atan2(dot(r, e90), dot(r, e0))


def svg_chart(filename, title, series, xlim, ylim=None, markers=(), y_label="", break_gap=.09):
    width, height = 1100, 360
    left, right, top, bottom = 85, 28, 50, 52
    plot_w, plot_h = width - left - right, height - top - bottom
    all_y = [y for _, values, _ in series for x, y in values if xlim[0] <= x <= xlim[1]]
    if ylim is None:
        lo, hi = min(all_y), max(all_y)
        pad = max((hi - lo) * .08, .02)
        ylim = lo - pad, hi + pad
    ymin, ymax = ylim
    px = lambda x: left + (x - xlim[0]) / (xlim[1] - xlim[0]) * plot_w
    py = lambda y: top + (ymax - y) / (ymax - ymin) * plot_h
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
             '<rect width="100%" height="100%" fill="white"/>',
             f'<text x="{left}" y="26" font-family="Arial" font-size="20">{escape(title)}</text>',
             f'<rect x="{left}" y="{top}" width="{plot_w}" height="{plot_h}" fill="#fafafa" stroke="#333"/>']
    for j in range(5):
        y = top + j * plot_h / 4
        value = ymax - j * (ymax - ymin) / 4
        parts.append(f'<line x1="{left}" y1="{y:.1f}" x2="{left+plot_w}" y2="{y:.1f}" stroke="#ddd"/>')
        parts.append(f'<text x="{left-8}" y="{y+4:.1f}" text-anchor="end" font-family="Arial" font-size="12">{value:.2f}</text>')
    for j in range(6):
        x = left + j * plot_w / 5
        value = xlim[0] + j * (xlim[1] - xlim[0]) / 5
        parts.append(f'<text x="{x:.1f}" y="{height-23}" text-anchor="middle" font-family="Arial" font-size="12">{value:.2f}</text>')
    for label, t in markers:
        x = px(t)
        parts.append(f'<line x1="{x:.1f}" y1="{top}" x2="{x:.1f}" y2="{top+plot_h}" stroke="#999" stroke-dasharray="5 4"/>')
        parts.append(f'<text x="{x+3:.1f}" y="{top+15}" font-family="Arial" font-size="11">{escape(label)}</text>')
    for idx, (name, values, color) in enumerate(series):
        values = [(x, y) for x, y in values if xlim[0] <= x <= xlim[1] and math.isfinite(y)]
        path, last = [], None
        for x, y in values:
            command = 'M' if last is None or x - last[0] > break_gap or abs(y-last[1]) > math.pi else 'L'
            path.append(f'{command}{px(x):.2f},{py(y):.2f}')
            last = x, y
        if path:
            parts.append(f'<path d="{" ".join(path)}" fill="none" stroke="{color}" stroke-width="2"/>')
        parts.append(f'<line x1="{left+idx*200}" y1="{height-7}" x2="{left+idx*200+24}" y2="{height-7}" stroke="{color}" stroke-width="3"/>')
        parts.append(f'<text x="{left+idx*200+30}" y="{height-3}" font-family="Arial" font-size="12">{escape(name)}</text>')
    parts.append(f'<text x="{width-100}" y="{height-23}" font-family="Arial" font-size="12">time (s)</text>')
    if y_label:
        parts.append(f'<text x="10" y="35" font-family="Arial" font-size="12">{escape(y_label)}</text>')
    parts.append('</svg>')
    (ROOT / filename).write_text('\n'.join(parts), encoding="utf-8")


normal = rows(NORMAL / "states.csv")
masked = rows(MASKED / "states.csv")
observations = rows(NORMAL / "observations.csv")
residuals = rows(NORMAL / "residuals.csv")
filter_rows = rows(ROOT / "filter_test" / "filter_test.csv")
assert len(normal) == len(masked) == 4210
assert all(int(s["frame_id"]) == i for i, s in enumerate(normal))
assert all(int(s["frame_id"]) == i for i, s in enumerate(masked))
assert all(s["state_status"] == "masked" for s in masked[1200:1260])
assert not any(1200 <= int(o["frame_id"]) < 1260 for o in rows(MASKED / "observations.csv"))
assert len(filter_rows) == 601
assert all(int(r["n"]) == i for i, r in enumerate(filter_rows))
for run_dir, states in ((NORMAL, normal), (MASKED, masked)):
    grouped = defaultdict(list)
    for o in rows(run_dir / "observations.csv"):
        grouped[int(o["frame_id"])].append(o)
        if o["pnp_valid"] == "0":
            assert all(not o[k] for k in ("tvec_x_m", "tvec_y_m", "tvec_z_m",
                                           "reprojection_error_px", "distance_raw_m", "distance_filtered_m"))
        if o["used_for_distance_filter"] == "0":
            assert not o["distance_filtered_m"]
    for i, s in enumerate(states):
        records = grouped[i]
        assert [int(o["candidate_id"]) for o in records] == list(range(len(records)))
        assert [(float(o["center_u_px"]), float(o["center_v_px"])) for o in records] == sorted(
            (float(o["center_u_px"]), float(o["center_v_px"])) for o in records)
        for field in ("used_for_state", "used_for_distance_filter"):
            used = [o["plate_id"] for o in records if o[field] == "1"]
            assert len(used) == len(set(used))
        if s["state_status"] == "valid":
            assert all(s[k] for k in ("segment_id", "primary_plate_id",
                        "rotation_center_x_m", "rotation_center_y_m", "rotation_center_z_m",
                        "axis_x", "axis_y", "axis_z", "theta_rad", "omega_rad_s"))
            used = [o for o in records if o["used_for_state"] == "1"]
            assert used and min(used, key=lambda o: (float(o["reprojection_error_px"]),
                                                     int(o["candidate_id"])))["plate_id"] == s["primary_plate_id"]
        else:
            assert all(not s[k] for k in ("segment_id", "primary_plate_id",
                            "rotation_center_x_m", "rotation_center_y_m", "rotation_center_z_m",
                            "axis_x", "axis_y", "axis_z", "theta_rad", "omega_rad_s"))

valid = [s for s in normal if s["state_status"] == "valid"]
transitions = [(a, b) for a, b in zip(valid, valid[1:])
               if a["primary_plate_id"] != b["primary_plate_id"] and a["segment_id"] == b["segment_id"]]
strict = [(a, b) for a, b in transitions if float(b["time_s"]) - float(a["time_s"]) <= .1]
nearest = min(transitions, key=lambda p: float(p[1]["time_s"]) - float(p[0]["time_s"]))
example = next((a, b) for a, b in transitions if int(b["frame_id"]) >= 2000)
a, b = example
left, right = int(a["frame_id"]), int(b["frame_id"])
xlim = ((left-20)/119.997728, (right+20)/119.997728)
marks = [(a["primary_plate_id"], float(a["time_s"])), (b["primary_plate_id"], float(b["time_s"]))]

obs_by_frame = defaultdict(list)
for o in observations:
    obs_by_frame[int(o["frame_id"])].append(o)
radial = defaultdict(list)
for s in valid:
    i = int(s["frame_id"])
    for o in obs_by_frame[i]:
        if o["used_for_state"] == "1":
            radial[o["plate_id"]].append((float(s["time_s"]), radial_phi(s, o)))
svg_chart("transition_radial.svg", "Observed radial angle around a board transition",
          [(p, radial[p], c) for p, c in (("minus", "#d97706"), ("middle", "#2563eb"), ("plus", "#16a34a"))],
          xlim, (-math.pi, math.pi), marks, "phi (rad)")
svg_chart("transition_theta.svg", "Continuous middle-layer phase",
          [("theta", [(float(s["time_s"]), float(s["theta_rad"])) for s in valid], "#7c3aed")],
          xlim, markers=marks, y_label="theta (rad)")
svg_chart("transition_omega.svg", "Estimated angular speed",
          [("omega", [(float(s["time_s"]), float(s["omega_rad_s"])) for s in valid], "#dc2626")],
          xlim, markers=marks, y_label="omega (rad/s)")

middle = [(float(o["time_s"]), float(o["distance_raw_m"]), float(o["distance_filtered_m"]))
          for o in observations if o["plate_id"] == "middle" and o["used_for_distance_filter"] == "1"]
svg_chart("middle_distance.svg", "Middle plate distance: raw and filtered",
          [("raw", [(t, r) for t, r, f in middle], "#d97706"),
           ("filtered", [(t, f) for t, r, f in middle], "#2563eb")],
          (0, float(normal[-1]["time_s"])), break_gap=.08, y_label="distance (m)")
svg_chart("filter_test.svg", "Synthetic filter test: outlier and step",
          [("reference", [(float(r["time_s"]), float(r["reference_m"])) for r in filter_rows], "#444"),
           ("observed", [(float(r["time_s"]), float(r["observed_m"])) for r in filter_rows], "#d97706"),
           ("filtered", [(float(r["time_s"]), float(r["filtered_m"])) for r in filter_rows], "#2563eb")],
          (0, 6), break_gap=.02, y_label="distance (m)")

state_fields = [k for k in normal[0] if k not in ("frame_id", "time_s")]
columns = ["frame_id", "time_s"] + ["normal_" + k for k in state_fields] + [
    "masked_" + k for k in state_fields]
with (ROOT / "states_1080_1379_comparison.csv").open("w", newline="", encoding="utf-8") as handle:
    writer = csv.writer(handle)
    writer.writerow(columns)
    for i in range(1080, 1380):
        n, m = normal[i], masked[i]
        writer.writerow([i, n["time_s"]] + [n[k] for k in state_fields] +
                        [m[k] for k in state_fields])

first_normal = next((s for s in normal[1260:] if s["state_status"] == "valid"), None)
first_masked = next((s for s in masked[1260:] if s["state_status"] == "valid"), None)
pre_mask = next(s for s in reversed(masked[:1200]) if s["state_status"] == "valid")
res_values = [float(r["residual_m"]) for r in residuals]
omega_values = sorted(float(s["omega_rad_s"]) for s in valid)

lines = ["# 自动验证结果", "", f"- 解码帧：{len(normal)}；正常运行有效帧：{len(valid)}（{len(valid)/len(normal):.2%}）。",
         f"- 映射：见 `normal/run_summary.txt`；有效帧模型残差中位数 {statistics.median(res_values):.4f} m，观测数 {len(res_values)}，有效帧数 {len(valid)}。",
         f"- 有效帧角速度 P10/P50/P90：{omega_values[int(.1*(len(omega_values)-1))]:.4f} / {statistics.median(omega_values):.4f} / {omega_values[int(.9*(len(omega_values)-1))]:.4f} rad/s。",
         f"- 屏蔽帧：1200–1259 共 60 帧，全部为 `masked`；屏蔽运行有效帧 {sum(s['state_status']=='valid' for s in masked)}。",
         f"- 1260 后首个有效帧：基准 {first_normal['frame_id'] if first_normal else '未恢复'}，屏蔽 {first_masked['frame_id'] if first_masked else '未恢复'}；屏蔽后延迟 {(float(first_masked['time_s'])-float(masked[1260]['time_s'])) if first_masked else float('nan'):.4f} s。",
         f"- 屏蔽前末个有效帧 {pre_mask['frame_id']} 的段号 {pre_mask['segment_id']}；恢复段号 {first_masked['segment_id'] if first_masked else '未恢复'}。",
         f"- 满足 0.10 s 的不同主板有效状态交接：{len(strict)} 次。最近转场：{nearest[0]['frame_id']} ({nearest[0]['primary_plate_id']}) → {nearest[1]['frame_id']} ({nearest[1]['primary_plate_id']})，间隔 {float(nearest[1]['time_s'])-float(nearest[0]['time_s']):.4f} s。",
         f"- 图示转场：{left} ({a['primary_plate_id']}) → {right} ({b['primary_plate_id']})；间隔 {float(b['time_s'])-float(a['time_s']):.4f} s；θ 变化 {float(b['theta_rad'])-float(a['theta_rad']):.4f} rad，前一帧 ω × Δt = {float(a['omega_rad_s'])*(float(b['time_s'])-float(a['time_s'])):.4f} rad。",
         "", "## 图示转场区间逐帧记录", "", "| 帧 | 状态 | 参与板号 | θ (rad) | ω (rad/s) |", "|---:|---|---|---:|---:|"]
for i in range(left, right+1):
    s = normal[i]
    plates = "/".join(o["plate_id"] for o in obs_by_frame[i] if o["used_for_state"] == "1")
    lines.append(f"| {i} | {s['state_status']} | {plates} | {s['theta_rad']} | {s['omega_rad_s']} |")
(ROOT / "validation_summary.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
print("\n".join(lines[:10]))
