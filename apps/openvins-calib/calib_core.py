"""calib_core.py -- pure calibration logic for openvins-calib (no kit deps).

Corner detection helpers, coverage grid, quality report, EuRoC writers,
on-board intrinsics calibration (pinhole+radtan) and OpenVINS sensor.yaml
export. Unit-testable on any host with cv2+numpy.
"""
from __future__ import annotations

import csv
import json
import math
import os
import statistics

import cv2
import numpy as np

PATTERN = (6, 6)            # inner corners (7x7 squares target)
COV_COLS, COV_ROWS = 12, 8  # coverage heatmap grid
GYRO_ACTIVE_RAD_S = 0.15    # "rotating" threshold for excitation
DET_RATE_MIN = 0.60
COVERAGE_MIN = 0.50
ROT_ACTIVE_MIN = 0.25
ROT_RMS_MIN = 0.12


def detect_corners(gray, pattern=PATTERN, fast=True):
    """Return (found, corners Nx1x2 float32). FAST_CHECK keeps it cheap.
    Flags resolved defensively: stripped cv2 builds may lack the constants."""
    flags = 0
    for name in ("CALIB_CB_ADAPTIVE_THRESH", "CALIB_CB_NORMALIZE_IMAGE"):
        flags |= getattr(cv2, name, 0)
    if fast:
        flags |= getattr(cv2, "CALIB_CB_FAST_CHECK", 0)
    found, corners = cv2.findChessboardCorners(gray, pattern, flags)
    return bool(found), corners


def refine_corners(gray, corners):
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
    return cv2.cornerSubPix(gray, corners, (5, 5), (-1, -1), criteria)


def board_center_norm(corners, w, h):
    c = corners.reshape(-1, 2).mean(axis=0)
    return float(c[0] / w), float(c[1] / h)


def coverage_cell(cx, cy):
    col = min(COV_COLS - 1, max(0, int(cx * COV_COLS)))
    row = min(COV_ROWS - 1, max(0, int(cy * COV_ROWS)))
    return row * COV_COLS + col


def object_points(square_m, pattern=PATTERN):
    grid = np.mgrid[0:pattern[0], 0:pattern[1]].T.reshape(-1, 2)
    obj = np.zeros((grid.shape[0], 3), np.float32)
    obj[:, :2] = grid * float(square_m)
    return obj


# ---------------- EuRoC writers ----------------

def write_euroc_imu(path, samples):
    """samples: (t_ns, ax, ay, az, gx, gy, gz). EuRoC order: gyro then accel."""
    with open(path, "w", newline="") as fp:
        fp.write("#timestamp [ns],w_RS_S_x [rad s^-1],w_RS_S_y [rad s^-1],"
                 "w_RS_S_z [rad s^-1],a_RS_S_x [m s^-2],a_RS_S_y [m s^-2],"
                 "a_RS_S_z [m s^-2]\n")
        w = csv.writer(fp)
        for t, ax, ay, az, gx, gy, gz in samples:
            w.writerow([t] + [f"{v:.6f}" for v in (gx, gy, gz, ax, ay, az)])


def write_euroc_cam_csv(path, rows):
    """rows: (t_ns, filename)."""
    with open(path, "w", newline="") as fp:
        fp.write("#timestamp [ns],filename\n")
        w = csv.writer(fp)
        for t, fn in rows:
            w.writerow([t, fn])


def imu_summary(samples, t0_ns, duration_s):
    """Rate + per-phase gyro stats. phases = equal thirds of duration."""
    out = {"samples": len(samples), "rate_hz": None, "phases": []}
    if len(samples) < 10:
        return out
    ts = [s[0] for s in samples]
    out["rate_hz"] = round((len(ts) - 1) / ((ts[-1] - ts[0]) / 1e9), 2)
    out["ts_first"], out["ts_last"] = ts[0], ts[-1]
    diffs = [ts[i + 1] - ts[i] for i in range(len(ts) - 1)]
    # seq9: hoist median out of the comprehension — statistics.median sorts
    # on every call, so calling it per-diff was O(n^2 log n): ~23s on host /
    # many minutes on A53 for 18k samples (90s recording), which left the
    # finalize thread stuck in "finalizing" with no quality.json/meta.json.
    med = statistics.median(diffs)
    out["dt_med_ms"] = round(med / 1e6, 4)
    out["gaps_gt_1.5x_med"] = sum(1 for d in diffs if d > 1.5 * med)
    for p in range(3):
        lo = t0_ns + int(duration_s * p / 3 * 1e9)
        hi = t0_ns + int(duration_s * (p + 1) / 3 * 1e9)
        seg = [s for s in samples if lo <= s[0] < hi]
        if not seg:
            out["phases"].append({"n": 0, "gyro_rms": 0.0, "active_frac": 0.0})
            continue
        mags = [math.sqrt(s[4] ** 2 + s[5] ** 2 + s[6] ** 2) for s in seg]
        out["phases"].append({
            "n": len(seg),
            "gyro_rms": round(math.sqrt(sum(m * m for m in mags) / len(mags)), 4),
            "active_frac": round(sum(1 for m in mags if m > GYRO_ACTIVE_RAD_S) / len(mags), 3),
        })
    return out


# ---------------- quality report ----------------

def quality_report(det_rows, imu_sum, duration_s):
    """det_rows: dicts {elapsed, phase, found, cx, cy}. Returns report dict
    with overall pass, per-check results and i18n advice keys."""
    n = len(det_rows)
    found_rows = [r for r in det_rows if r["found"]]
    rate = len(found_rows) / n if n else 0.0
    cells = sorted({coverage_cell(r["cx"], r["cy"]) for r in found_rows})
    cov_frac = len(cells) / (COV_COLS * COV_ROWS)
    grid = [0] * (COV_COLS * COV_ROWS)
    for r in found_rows:
        grid[coverage_cell(r["cx"], r["cy"])] += 1
    phases = []
    for p in range(3):
        rows_p = [r for r in det_rows if r["phase"] == p]
        f_p = sum(1 for r in rows_p if r["found"])
        ip = (imu_sum.get("phases") or [{}] * 3)[p] if imu_sum else {}
        phases.append({
            "phase": p, "n": len(rows_p), "found": f_p,
            "rate": round(f_p / len(rows_p), 3) if rows_p else 0.0,
            "gyro_rms": ip.get("gyro_rms", 0.0),
            "active_frac": ip.get("active_frac", 0.0),
        })
    rot = phases[2]
    checks = [
        {"key": "target", "ok": len(found_rows) > 0,
         "value": len(found_rows), "min": 1},
        {"key": "detect_rate", "ok": rate >= DET_RATE_MIN,
         "value": round(rate, 3), "min": DET_RATE_MIN},
        {"key": "coverage", "ok": cov_frac >= COVERAGE_MIN,
         "value": round(cov_frac, 3), "min": COVERAGE_MIN},
        {"key": "rotation", "ok": (rot["active_frac"] >= ROT_ACTIVE_MIN
                                   or rot["gyro_rms"] >= ROT_RMS_MIN),
         "value": rot["active_frac"], "min": ROT_ACTIVE_MIN},
    ]
    advice = []
    if not checks[0]["ok"]:
        advice.append("no_target")
    else:
        if not checks[1]["ok"]:
            advice.append("low_detect")
        if not checks[2]["ok"]:
            advice.append("low_coverage")
        if not checks[3]["ok"]:
            advice.append("low_rotation")
    if checks[0]["ok"] and rate < 0.85:
        advice.append("motion_blur")
    overall = all(c["ok"] for c in checks)
    return {
        "pass": overall, "duration_s": duration_s,
        "frames_checked": n, "frames_found": len(found_rows),
        "detect_rate": round(rate, 3),
        "coverage_frac": round(cov_frac, 3), "coverage_cells": cells,
        "coverage_grid": grid, "cov_cols": COV_COLS, "cov_rows": COV_ROWS,
        "checks": checks, "phases": phases, "advice": advice,
        "imu": {k: imu_sum.get(k) for k in ("samples", "rate_hz", "dt_med_ms")} if imu_sum else {},
    }


# ---------------- intrinsics calibration ----------------

def calibrate_session(session_dir, square_m, pattern=PATTERN, max_views=150):
    """Re-detect corners on saved EuRoC PNGs (full res + subpix), run
    cv2.calibrateCamera, persist calib.json + sensor.yaml. Returns summary."""
    cam_dir = os.path.join(session_dir, "cam0")
    rows = []
    with open(os.path.join(cam_dir, "data.csv")) as fp:
        for line in fp:
            if line.startswith("#") or not line.strip():
                continue
            t, fn = line.strip().split(",")
            rows.append((int(t), fn))
    if not rows:
        raise ValueError("no frames in cam0/data.csv")
    step = max(1, len(rows) // max_views)
    sel = rows[::step][:max_views]
    objp = object_points(square_m, pattern)
    objs, imgs, used, per_view = [], [], [], []
    scatter = []
    size = None
    for t, fn in sel:
        path = os.path.join(cam_dir, "data", fn)
        gray = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        if gray is None:
            continue
        size = (gray.shape[1], gray.shape[0])
        found, corners = detect_corners(gray, pattern, fast=False)
        if not found:
            continue
        corners = refine_corners(gray, corners)
        objs.append(objp)
        imgs.append(corners)
        used.append(fn)
    if len(objs) < 5:
        raise ValueError(f"only {len(objs)} usable views (need >=5); "
                         "target rarely detected -- re-record")
    rms, K, dist, rvecs, tvecs = cv2.calibrateCamera(
        objs, imgs, size, None, None)
    errs = []
    for i in range(len(objs)):
        proj, _ = cv2.projectPoints(objs[i], rvecs[i], tvecs[i], K, dist)
        d = (proj.reshape(-1, 2) - imgs[i].reshape(-1, 2))
        e = float(np.linalg.norm(d, axis=1).mean())
        errs.append(e)
        per_view.append({"file": used[i], "err": round(e, 4)})
        if len(scatter) < 600:
            for j in range(0, d.shape[0], 2):
                scatter.append([round(float(d[j, 0]), 3), round(float(d[j, 1]), 3)])
    hist, edges = np.histogram(errs, bins=12, range=(0, max(1.0, max(errs) * 1.05)))
    fx, fy, cx, cy = (float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2]))
    k1, k2, p1, p2 = (float(dist[0, 0]), float(dist[0, 1]),
                      float(dist[0, 2]), float(dist[0, 3]))
    result = {
        "ok": True, "rms_px": round(float(rms), 4),
        "mean_err_px": round(float(sum(errs) / len(errs)), 4),
        "max_err_px": round(float(max(errs)), 4),
        "views_used": len(objs), "views_selected": len(sel),
        "resolution": list(size), "square_m": float(square_m),
        "pattern": list(pattern),
        "K": [[float(v) for v in row] for row in K],
        "intrinsics": {"fx": fx, "fy": fy, "cx": cx, "cy": cy},
        "distortion": {"model": "radtan", "k1": k1, "k2": k2, "p1": p1, "p2": p2},
        "per_view": per_view,
        "scatter": scatter,
        "hist": {"counts": [int(v) for v in hist],
                 "edges": [round(float(v), 3) for v in edges]},
    }
    with open(os.path.join(session_dir, "calib.json"), "w") as fp:
        json.dump(result, fp, indent=1)
    yaml_text = sensor_yaml(result)
    with open(os.path.join(session_dir, "sensor.yaml"), "w") as fp:
        fp.write(yaml_text)
    return result


def sensor_yaml(calib):
    """OpenVINS/kalibr camchain-style sensor.yaml. T_BS is an identity
    placeholder until host-side kalibr cam-imu runs (documented in UI)."""
    i, d = calib["intrinsics"], calib["distortion"]
    res = calib["resolution"]
    return (
        "# Generated by openvins-calib (on-board cv2.calibrateCamera)\n"
        "# pinhole + radtan, OpenVINS sensor.yaml convention.\n"
        "# T_BS: identity PLACEHOLDER -- replace with kalibr cam-imu result\n"
        "# (host side, run by MOSS). td (time offset) also from kalibr.\n"
        "cam0:\n"
        "  cam_overlaps: []\n"
        "  camera_model: pinhole\n"
        f"  distortion_coeffs: [{d['k1']:.8f}, {d['k2']:.8f}, {d['p1']:.8f}, {d['p2']:.8f}]\n"
        "  distortion_model: radtan\n"
        f"  intrinsics: [{i['fx']:.6f}, {i['fy']:.6f}, {i['cx']:.6f}, {i['cy']:.6f}]\n"
        f"  resolution: [{res[0]}, {res[1]}]\n"
        "  rostopic: /cam0/image_raw\n"
        "  T_BS: [1.0, 0.0, 0.0, 0.0,\n"
        "         0.0, 1.0, 0.0, 0.0,\n"
        "         0.0, 0.0, 1.0, 0.0,\n"
        "         0.0, 0.0, 0.0, 1.0]\n"
    )