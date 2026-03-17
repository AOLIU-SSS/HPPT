import os
import numpy as np
import pandas as pd
import openpyxl
from typing import Dict, Tuple, List, Optional

# =========================
# Input files
# =========================
THETA_FILES = {
    0:  ("0-Steady_Summary.xlsx",  "0-ObservationQ.xlsx"),
    30: ("30-Steady_Summary.xlsx", "30-ObservationQ.xlsx"),
    45: ("45-Steady_Summary.xlsx", "45-ObservationQ.xlsx"),
    60: ("60-Steady_Summary.xlsx", "60-ObservationQ.xlsx"),
    90: ("90-Steady_Summary.xlsx", "90-ObservationQ.xlsx"),
}

# =========================
# Settings
# =========================
INTERP_DT_MIN = 1.0            # 1-min grid
EXCLUDE_FIRST_MIN = 0.0       # exclude first minutes inside each stage
STEP_MIN = 10.0                # step for window start (increase => faster)
R2_MIN = 0.95
EPS_TARGET = 0.05              # <=5% acceptable
N_MIN = 30

# try multiple window lengths; smaller first tends to give earlier achievable windows
WIN_LEN_CANDIDATES = [60.0, 120.0, 240.0]

OUT_CSV = "Qs_results_earliest5pct_fast.csv"

# =========================
# Low-level helpers
# =========================
def interp_to_grid(t: np.ndarray, q: np.ndarray, t0: float, t1: float, dt: float) -> Tuple[np.ndarray, np.ndarray]:
    """Linear interpolation of (t,q) onto uniform grid [t0,t1] with step dt."""
    grid = np.arange(t0, t1 + 1e-9, dt)
    order = np.argsort(t)
    t_sorted = t[order]
    q_sorted = q[order]
    # remove duplicate times
    _, idx_unique = np.unique(t_sorted, return_index=True)
    t_u = t_sorted[idx_unique]
    q_u = q_sorted[idx_unique]
    qg = np.interp(grid, t_u, q_u)
    return grid, qg


def read_case_curve(ws) -> Tuple[np.ndarray, np.ndarray]:
    """Read Time(min) and Qout(L/s) from one sheet."""
    rows = ws.iter_rows(values_only=True)
    header = next(rows)

    def find_col(colname: str) -> int:
        for i, h in enumerate(header):
            if h == colname:
                return i
        raise ValueError(f"Column {colname} not found in sheet {ws.title}")

    it = find_col("Time(min)")
    iq = find_col("Qout(L/s)")

    t_list, q_list = [], []
    for r in rows:
        t = r[it]
        q = r[iq]
        if t is None or q is None:
            continue
        t_list.append(float(t))
        q_list.append(float(q))
    return np.asarray(t_list), np.asarray(q_list)


def window_ols_from_sums(
    n: np.ndarray,
    sx: np.ndarray,
    sy: np.ndarray,
    sxx: np.ndarray,
    sxy: np.ndarray,
    syy: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Vectorized OLS for Y = a + bX using window sums.
    Returns (a, b, r2) arrays.
    """
    # denominator for slope
    denom = n * sxx - sx * sx
    # avoid divide by zero
    safe = denom > 0

    b = np.full_like(denom, np.nan, dtype=float)
    a = np.full_like(denom, np.nan, dtype=float)
    r2 = np.full_like(denom, np.nan, dtype=float)

    b[safe] = (n[safe] * sxy[safe] - sx[safe] * sy[safe]) / denom[safe]
    a[safe] = (sy[safe] - b[safe] * sx[safe]) / n[safe]

    # SSE = Σ(y^2) - 2aΣy - 2bΣ(xy) + a^2 n + 2ab Σx + b^2 Σ(x^2)
    sse = np.full_like(denom, np.nan, dtype=float)
    sse[safe] = (
        syy[safe]
        - 2*a[safe]*sy[safe]
        - 2*b[safe]*sxy[safe]
        + (a[safe]**2)*n[safe]
        + 2*a[safe]*b[safe]*sx[safe]
        + (b[safe]**2)*sxx[safe]
    )
    # SST = Σ(y^2) - (Σy)^2 / n
    sst = np.full_like(denom, np.nan, dtype=float)
    sst[safe] = syy[safe] - (sy[safe]**2) / n[safe]

    ok = safe & (sst > 0)
    r2[ok] = 1.0 - (sse[ok] / sst[ok])

    return a, b, r2


def find_earliest_pass_fast(
    t_rel: np.ndarray,   # stage-relative time grid (0..T), step = 1 min
    q: np.ndarray,       # discharge on that grid
    q_true: float,
    win_lens: List[float],
    step_min: float,
    exclude_first: float,
    n_min: int,
    r2_min: float,
    eps_target: float
) -> Dict:
    """
    Find earliest window (min t_end) that achieves eps<=eps_target and r2>=r2_min.
    If none, return best-min-eps window.
    Outputs stage-relative fit_t_start_min, fit_t_end_min.
    """

    if not (np.isfinite(q_true) and q_true > 0):
        return {"fit_status": "FAIL_BAD_QTRUE"}

    # usable indices after exclude
    mask = t_rel >= exclude_first
    t = t_rel[mask]
    y = q[mask]
    if len(t) < n_min:
        return {"fit_status": "FAIL_TOO_FEW_POINTS_AFTER_EXCLUDE"}

    # X = t^{-1/2} (use t itself since t_rel, avoid 0)
    X = 1.0 / np.sqrt(np.clip(t, 1e-6, None))
    Y = y

    # cumulative sums for fast window sums
    # prepend 0 for easy window slicing
    cX  = np.concatenate([[0.0], np.cumsum(X)])
    cY  = np.concatenate([[0.0], np.cumsum(Y)])
    cXX = np.concatenate([[0.0], np.cumsum(X*X)])
    cXY = np.concatenate([[0.0], np.cumsum(X*Y)])
    cYY = np.concatenate([[0.0], np.cumsum(Y*Y)])

    # index mapping: window sums from i..j inclusive in array (0-based) => use prefix sums
    # We operate in index space of the masked arrays.
    N = len(t)

    # Candidate start indices (in masked index space), stepping by step_min (minutes)
    # Since grid is 1-min, step_min maps to integer step.
    step_idx = max(1, int(round(step_min)))
    start_idx_all = np.arange(0, N, step_idx)

    best_pass = None  # dict
    best_min_eps = None  # dict

    for W in win_lens:
        win_idx = int(round(W))  # since 1-min grid
        if win_idx < n_min:
            continue
        if N < win_idx:
            continue

        # valid start indices such that end index < N
        start_idx = start_idx_all[start_idx_all + win_idx <= N]
        if len(start_idx) == 0:
            continue
        end_idx = start_idx + win_idx  # end pointer in prefix sums (exclusive)

        n = np.full(len(start_idx), win_idx, dtype=float)

        # window sums using prefix arrays
        sx  = cX[end_idx]  - cX[start_idx]
        sy  = cY[end_idx]  - cY[start_idx]
        sxx = cXX[end_idx] - cXX[start_idx]
        sxy = cXY[end_idx] - cXY[start_idx]
        syy = cYY[end_idx] - cYY[start_idx]

        a, b, r2 = window_ols_from_sums(n, sx, sy, sxx, sxy, syy)

        # compute eps
        eps = np.abs(a - q_true) / q_true

        # validity mask
        valid = np.isfinite(a) & (a > 0) & np.isfinite(r2) & (r2 >= r2_min) & np.isfinite(eps)

        # track best-min-eps (among valid r2/a windows)
        if np.any(valid):
            idx_min = np.argmin(eps[valid])
            cand_i = np.where(valid)[0][idx_min]
            cand = {
                "fit_status": "NO_PASS",
                "pass_5pct": 0,
                "fit_t_start_min": float(t[start_idx[cand_i]]),
                "fit_t_end_min": float(t[end_idx[cand_i]-1]),  # inclusive end time
                "fit_win_len_min": float(W),
                "Qs_Ls": float(a[cand_i]),
                "slope": float(b[cand_i]),
                "r2": float(r2[cand_i]),
                "n_points": int(win_idx),
                "eps_s": float(eps[cand_i]),
                "eps_min": float(eps[cand_i]),
                "Qs_at_eps_min": float(a[cand_i]),
                "t_end_at_eps_min": float(t[end_idx[cand_i]-1]),
                "win_len_at_eps_min": float(W),
            }
            if best_min_eps is None or cand["eps_min"] < best_min_eps["eps_min"] or (
                cand["eps_min"] == best_min_eps["eps_min"] and cand["fit_t_end_min"] < best_min_eps["fit_t_end_min"]
            ):
                best_min_eps = cand

        # now check pass condition eps<=target
        pass_mask = valid & (eps <= eps_target)
        if np.any(pass_mask):
            # earliest by minimizing t_end, tie-breaker eps, then -r2
            pass_idx = np.where(pass_mask)[0]
            t_end_vals = t[end_idx[pass_idx]-1]
            # lexsort: primary t_end, secondary eps, tertiary -r2
            order = np.lexsort(( -r2[pass_idx], eps[pass_idx], t_end_vals ))
            k = pass_idx[order[0]]
            cand_pass = {
                "fit_status": "PASS",
                "pass_5pct": 1,
                "fit_t_start_min": float(t[start_idx[k]]),
                "fit_t_end_min": float(t[end_idx[k]-1]),
                "fit_win_len_min": float(W),
                "Qs_Ls": float(a[k]),
                "slope": float(b[k]),
                "r2": float(r2[k]),
                "n_points": int(win_idx),
                "eps_s": float(eps[k]),
            }

            # global earliest across W: compare by t_end first
            if best_pass is None:
                best_pass = cand_pass
            else:
                key_new = (cand_pass["fit_t_end_min"], cand_pass["eps_s"], -cand_pass["r2"], cand_pass["fit_win_len_min"])
                key_old = (best_pass["fit_t_end_min"], best_pass["eps_s"], -best_pass["r2"], best_pass["fit_win_len_min"])
                if key_new < key_old:
                    best_pass = cand_pass

    if best_pass is not None:
        # attach fallback fields if available
        if best_min_eps is not None:
            best_pass.update({
                "eps_min": best_min_eps.get("eps_min", np.nan),
                "Qs_at_eps_min": best_min_eps.get("Qs_at_eps_min", np.nan),
                "t_end_at_eps_min": best_min_eps.get("t_end_at_eps_min", np.nan),
                "win_len_at_eps_min": best_min_eps.get("win_len_at_eps_min", np.nan),
            })
        else:
            best_pass.update({"eps_min": np.nan, "Qs_at_eps_min": np.nan, "t_end_at_eps_min": np.nan, "win_len_at_eps_min": np.nan})
        return best_pass

    if best_min_eps is not None:
        return best_min_eps

    return {"fit_status": "FAIL_NO_VALID_WINDOWS"}


# =========================
# Summary loader (outputs z_wt, never GW)
# =========================
def load_summary(summary_path: str, theta: int) -> pd.DataFrame:
    df = pd.read_excel(summary_path)
    needed = [
        "案例", "阶段序号(1-5)", "阶段开始时间(min)", "阶段结束时间(min)",
        "真稳态流量Q_true(L/s)", "压力级别(0.3-0.6-1-0.6-0.3)", "GW"
    ]
    for c in needed:
        if c not in df.columns:
            raise ValueError(f"Missing column {c} in {summary_path}")

    out = df[needed].copy()
    out.insert(0, "theta_deg", theta)

    out = out.rename(columns={
        "案例": "case_id",
        "阶段序号(1-5)": "stage",
        "阶段开始时间(min)": "stage_start_min",
        "阶段结束时间(min)": "stage_end_min",
        "真稳态流量Q_true(L/s)": "Q_true_Ls",
        "压力级别(0.3-0.6-1-0.6-0.3)": "pressure_level",
        "GW": "z_wt",  # rename for output & paper
    })

    out["stage"] = pd.to_numeric(out["stage"], errors="coerce").astype(int)
    for col in ["stage_start_min", "stage_end_min", "Q_true_Ls", "pressure_level", "z_wt"]:
        out[col] = pd.to_numeric(out[col], errors="coerce")

    return out


# =========================
# Main
# =========================
def main():
    rows = []

    for theta, (summary_fp, obs_fp) in THETA_FILES.items():
        if not os.path.exists(summary_fp) or not os.path.exists(obs_fp):
            raise FileNotFoundError(f"Missing {summary_fp} or {obs_fp}")

        summary = load_summary(summary_fp, theta)

        wb = openpyxl.load_workbook(obs_fp, read_only=True, data_only=True)

        # Speed tip: iterate sheets once (case-level), fit all stages using summary lookup
        # Build mapping: case_id -> rows of stages
        by_case = {k: v for k, v in summary.groupby("case_id")}

        for case_id, gcase in by_case.items():
            if case_id not in wb.sheetnames:
                # output FAIL for all stages of this case
                for _, r in gcase.iterrows():
                    rows.append({
                        "theta_deg": theta,
                        "case_id": case_id,
                        "stage": int(r["stage"]),
                        "pressure_level": float(r["pressure_level"]),
                        "z_wt": float(r["z_wt"]),
                        "stage_duration_min": float(r["stage_end_min"] - r["stage_start_min"]),
                        "Q_true_Ls": float(r["Q_true_Ls"]),
                        "pass_5pct": 0,
                        "fit_status": "FAIL_NO_SHEET",
                        "fit_t_start_min": np.nan,
                        "fit_t_end_min": np.nan,
                        "fit_win_len_min": np.nan,
                        "Qs_Ls": np.nan,
                        "eps_s": np.nan,
                        "r2": np.nan,
                        "slope": np.nan,
                        "n_points": 0,
                        "eps_min": np.nan,
                        "Qs_at_eps_min": np.nan,
                        "t_end_at_eps_min": np.nan,
                        "win_len_at_eps_min": np.nan,
                    })
                continue

            # Read this case curve ONCE
            ws = wb[case_id]
            t_full, q_full = read_case_curve(ws)

            # For each stage in this case:
            for _, r in gcase.iterrows():
                stage = int(r["stage"])
                t0 = float(r["stage_start_min"])
                t1 = float(r["stage_end_min"])
                q_true = float(r["Q_true_Ls"])
                z_wt = float(r["z_wt"])
                p_level = float(r["pressure_level"])
                stage_dur = t1 - t0

                # slice raw by absolute time
                m = (t_full >= t0) & (t_full <= t1)
                if np.sum(m) < 5:
                    rows.append({
                        "theta_deg": theta, "case_id": case_id, "stage": stage,
                        "pressure_level": p_level, "z_wt": z_wt,
                        "stage_duration_min": stage_dur,
                        "Q_true_Ls": q_true,
                        "pass_5pct": 0,
                        "fit_status": "FAIL_NO_STAGE_DATA",
                        "fit_t_start_min": np.nan,
                        "fit_t_end_min": np.nan,
                        "fit_win_len_min": np.nan,
                        "Qs_Ls": np.nan,
                        "eps_s": np.nan,
                        "r2": np.nan,
                        "slope": np.nan,
                        "n_points": int(np.sum(m)),
                        "eps_min": np.nan,
                        "Qs_at_eps_min": np.nan,
                        "t_end_at_eps_min": np.nan,
                        "win_len_at_eps_min": np.nan,
                    })
                    continue

                t_raw = t_full[m]
                q_raw = q_full[m]

                # interpolate to 1-min grid within stage
                t_grid_abs, q_grid = interp_to_grid(t_raw, q_raw, t0, t1, INTERP_DT_MIN)
                t_rel = t_grid_abs - t0  # stage-relative time

                fit = find_earliest_pass_fast(
                    t_rel=t_rel,
                    q=q_grid,
                    q_true=q_true,
                    win_lens=WIN_LEN_CANDIDATES,
                    step_min=STEP_MIN,
                    exclude_first=EXCLUDE_FIRST_MIN,
                    n_min=N_MIN,
                    r2_min=R2_MIN,
                    eps_target=EPS_TARGET
                )

                # normalize output record
                rec = {
                    "theta_deg": theta,
                    "case_id": case_id,
                    "stage": stage,
                    "pressure_level": p_level,
                    "z_wt": z_wt,
                    "stage_duration_min": stage_dur,
                    "Q_true_Ls": q_true,
                }

                if fit.get("fit_status", "").startswith("FAIL"):
                    rec.update({
                        "pass_5pct": 0,
                        "fit_status": fit.get("fit_status"),
                        "fit_t_start_min": np.nan,
                        "fit_t_end_min": np.nan,
                        "fit_win_len_min": np.nan,
                        "Qs_Ls": np.nan,
                        "eps_s": np.nan,
                        "r2": np.nan,
                        "slope": np.nan,
                        "n_points": 0,
                        "eps_min": np.nan,
                        "Qs_at_eps_min": np.nan,
                        "t_end_at_eps_min": np.nan,
                        "win_len_at_eps_min": np.nan,
                    })
                else:
                    # PASS or NO_PASS
                    rec.update({
                        "pass_5pct": int(fit.get("pass_5pct", 0)),
                        "fit_status": fit.get("fit_status"),
                        "fit_t_start_min": fit.get("fit_t_start_min"),
                        "fit_t_end_min": fit.get("fit_t_end_min"),
                        "fit_win_len_min": fit.get("fit_win_len_min"),
                        "Qs_Ls": fit.get("Qs_Ls"),
                        "eps_s": fit.get("eps_s"),
                        "r2": fit.get("r2"),
                        "slope": fit.get("slope"),
                        "n_points": fit.get("n_points", 0),
                        "eps_min": fit.get("eps_min", fit.get("eps_s")),
                        "Qs_at_eps_min": fit.get("Qs_at_eps_min", fit.get("Qs_Ls")),
                        "t_end_at_eps_min": fit.get("t_end_at_eps_min", fit.get("fit_t_end_min")),
                        "win_len_at_eps_min": fit.get("win_len_at_eps_min", fit.get("fit_win_len_min")),
                    })

                rows.append(rec)

        wb.close()

    out = pd.DataFrame(rows)
    out.to_csv(OUT_CSV, index=False)

    print(f"Saved: {OUT_CSV}")
    print("\n=== PASS(<=5%) counts ===")
    print(out["pass_5pct"].value_counts(dropna=False))
    print("\n=== fit_status counts ===")
    print(out["fit_status"].value_counts(dropna=False).head(20))

    # stage=3 quick summary (recommended for main text)
    if "stage" in out.columns:
        tmp = out[out["stage"] == 3]
        if len(tmp) > 0:
            print("\n=== Stage 3 PASS rate ===")
            print(tmp["pass_5pct"].mean())

if __name__ == "__main__":
    main()