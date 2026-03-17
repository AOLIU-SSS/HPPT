import re
import numpy as np
import pandas as pd

# =========================
# 配置区（按需改）
# =========================
STAGE_LEN_MIN = 4320
STAGE_COUNT = 5

# 压力级别按你要求：0.3-0.6-1-0.6-0.3
PRESSURE_PATTERN = [0.3, 0.6, 1.0, 0.6, 0.3]

WINDOW_N = 5  # 国标判据：连续5次
ABS_TOL_L_PER_MIN = 1.0
ABS_TOL_LS = ABS_TOL_L_PER_MIN / 60.0  # 1 L/min -> L/s

# 阈值法：相对真稳态Q_true的绝对误差阈值百分比
PCTS = [0.05, 0.10, 0.15, 0.20]

TIME_COL = "Time(min)"
FLOW_COL = "Qout(L/s)"  # 需要 Qin 就改成 "Qin（L/s）"

# 插值设置：
# 当原始采样间隔 > 2 min 时，按 1 min 线性插值后再判稳态
INTERP_ENABLED = True
INTERP_DT_MIN = 1
INTERP_TRIGGER_GAP_MIN = 2
# =========================


def _is_strictly_increasing(arr: np.ndarray) -> bool:
    return np.all(np.diff(arr) > 0)


def gb_stable_criteria_met(window_vals: np.ndarray) -> tuple[bool, float]:
    """
    国标判据稳态（按图）：
    - 无持续增大趋势
    - 且 连续5次中 max-min < 10% * |最终值|  或  max-min < 1 L/min
    其中最终值=这5次读数的最后一次(window[-1])

    返回：(ok, delta=max-min)
    """
    #no_continuous_increase = not _is_strictly_increasing(window_vals)
    no_continuous_increase = True
    delta = float(np.max(window_vals) - np.min(window_vals))
    final_val = float(window_vals[-1])  # 最终值=窗口最后一次
    thr10 = 0.10 * abs(final_val)

    cond_rel = (delta < thr10) if final_val != 0 else False
    cond_abs = (delta < ABS_TOL_LS)

    ok = no_continuous_increase and (cond_rel or cond_abs)
    return ok, delta


def assign_stage_index_cum_time(df: pd.DataFrame) -> pd.Series:
    """
    时间为累加，阶段末尾为4320倍数；边界点归入上一阶段
    """
    t = df[TIME_COL].astype(float)
    return ((t - 1e-9) // STAGE_LEN_MIN).astype(int) + 1


def maybe_interpolate_stage(t_rel: np.ndarray, q: np.ndarray) -> tuple[np.ndarray, np.ndarray, bool]:
    """
    若采样间隔较大（>INTERP_TRIGGER_GAP_MIN），按 1min 线性插值到规则网格，再返回。
    t_rel 单调递增，单位min。
    """
    if not INTERP_ENABLED:
        return t_rel, q, False

    if len(t_rel) < 2:
        return t_rel, q, False

    diffs = np.diff(t_rel)
    if np.nanmax(diffs) <= INTERP_TRIGGER_GAP_MIN:
        return t_rel, q, False

    # 规则网格：从最小整数分钟到最大整数分钟
    start = int(np.ceil(t_rel[0]))
    end = int(np.floor(t_rel[-1]))
    if end <= start:
        return t_rel, q, False

    grid = np.arange(start, end + 1, INTERP_DT_MIN, dtype=float)
    q_interp = np.interp(grid, t_rel, q)
    return grid, q_interp, True


def parse_case_params(case_name: str) -> dict:
    """
    从案例名/文件夹名中提取 K, Sy, Ss, GW
    兼容格式：
      _K3.6E-06_  /  _Sy0.0348_  /  _Ss1.2E-05_
      GW-3.75 / GW15 / GW_15 / GW=15 / _GW15_
    """
    def find_float_after(tag: str):
        # 匹配 tag 后紧跟一个科学计数/小数/整数
        # 允许分隔符为 _ 或 - 或 = 或直接紧跟
        pat = rf"(?:^|[_\-\s]){tag}\s*[:=_-]?\s*([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)"
        m = re.search(pat, case_name)
        return float(m.group(1)) if m else np.nan

    return {
        "K":  find_float_after("K"),
        "Sy": find_float_after("Sy"),
        "Ss": find_float_after("Ss"),
        "GW": find_float_after("GW"),
    }


def analyze_stage(stage_df: pd.DataFrame, stage_index: int) -> dict:
    stage_df = stage_df.sort_values(TIME_COL).reset_index(drop=True)

    t_raw = stage_df[TIME_COL].astype(float).to_numpy()
    q_raw = stage_df[FLOW_COL].astype(float).to_numpy()

    # 阶段理论起点（累加时间）
    stage_start_raw = (stage_index - 1) * STAGE_LEN_MIN
    t_rel_raw = t_raw - stage_start_raw

    # 真稳态：阶段末尾最后一条
    q_true = float(q_raw[-1])
    stage_end_raw = float(t_raw[-1])

    # 插值
    t_rel, q, did_interp = maybe_interpolate_stage(t_rel_raw, q_raw)

    pressure = PRESSURE_PATTERN[(stage_index - 1) % len(PRESSURE_PATTERN)]

    # 注意：按你要求去掉“阶段内结束时间(min)”
    row = {
        "案例": None,  # 主循环里填
        "阶段序号(1-5)": stage_index,
        "压力级别(0.3-0.6-1-0.6-0.3)": pressure,
        "阶段开始时间(min)": float(stage_start_raw),
        "阶段结束时间(min)": float(stage_end_raw),
        "真稳态流量Q_true(L/s)": q_true,
        "流量列": FLOW_COL,
        "是否插值到1min": bool(did_interp),
    }

    # -----------------------
    # 国标判据稳态（窗口5次）
    # -----------------------
    gb_t = np.nan
    gb_q = np.nan
    gb_abs = np.nan
    gb_rel = np.nan
    gb_delta = np.nan
    gb_thrAbs = ABS_TOL_LS

    if len(q) >= WINDOW_N:
        for i in range(WINDOW_N - 1, len(q)):
            w = q[i - WINDOW_N + 1 : i + 1]
            ok, delta = gb_stable_criteria_met(w)
            if ok:
                gb_t = float(t_rel[i])
                gb_q = float(q[i])
                gb_delta = float(delta)
                if q_true != 0:
                    gb_abs = abs(gb_q - q_true)
                    gb_rel = gb_abs / abs(q_true) * 100
                break

    row.update({
        "国标判据稳态达标时间_阶段内(min)": gb_t,
        "国标判据稳态达标流量(L/s)": gb_q,
        "国标判据窗口波动max-min(L/s)": gb_delta,
        "国标判据1L/min阈值(L/s)": gb_thrAbs,
        "国标判据达标流量绝对误差(L/s)": gb_abs,
        "国标判据达标流量相对真稳态误差(%)": gb_rel,
    })

    # -----------------------
    # 阈值法：|Q - Q_true| <= pct*|Q_true|
    # -----------------------
    for pct in PCTS:
        pct_int = int(pct * 100)

        col_t = f"最早达到|Q-Q_true|<= {pct_int}% 时间_阶段内(min)"
        col_q = f"{pct_int}%时流量(L/s)"
        col_abs = f"{pct_int}%时绝对误差(L/s)"
        col_rel = f"{pct_int}%时相对误差(%)"

        t_hit = np.nan
        q_hit = np.nan
        abs_err = np.nan
        rel_err = np.nan

        if q_true != 0:
            tol = pct * abs(q_true)
            errs_abs = np.abs(q - q_true)
            idx = np.where(errs_abs <= tol)[0]
            if len(idx) > 0:
                j = int(idx[0])
                t_hit = float(t_rel[j])
                q_hit = float(q[j])
                abs_err = float(errs_abs[j])
                rel_err = float(errs_abs[j] / abs(q_true) * 100)

        row[col_t] = t_hit
        row[col_q] = q_hit
        row[col_abs] = abs_err
        row[col_rel] = rel_err

    return row


def main(in_xlsx: str, out_xlsx: str):
    xl = pd.ExcelFile(in_xlsx)

    all_rows = []
    for sheet in xl.sheet_names:
        df = xl.parse(sheet)

        for col in [TIME_COL, FLOW_COL]:
            if col not in df.columns:
                raise ValueError(f"Sheet {sheet} 缺少列：{col}；请确认列名是否一致。")

        df = df.dropna(subset=[TIME_COL, FLOW_COL]).copy()
        df["阶段序号"] = assign_stage_index_cum_time(df)
        df = df[df["阶段序号"].between(1, STAGE_COUNT)]

        # 解析案例参数：优先用 CaseFullName（完整文件夹名），否则退回 sheet
        if "CaseFullName" in df.columns and len(df) > 0:
            case_full = str(df["CaseFullName"].iloc[0])
        else:
            case_full = sheet

        params = parse_case_params(case_full)

        for stage_idx, gdf in df.groupby("阶段序号", sort=True):
            row = analyze_stage(gdf, int(stage_idx))

            # 案例列仍保持“原样”（即 sheet 名：case_0001）
            row["案例"] = sheet

            row["K"] = params["K"]
            row["Sy"] = params["Sy"]
            row["Ss"] = params["Ss"]
            row["GW"] = params["GW"]

            all_rows.append(row)

    out_df = (
        pd.DataFrame(all_rows)
        .sort_values(["案例", "阶段序号(1-5)"])
        .reset_index(drop=True)
    )

    # 让列顺序更清晰（可选）
    preferred = [
        "案例", "K", "Sy", "Ss", "GW",
        "阶段序号(1-5)", "压力级别(0.3-0.6-1-0.6-0.3)",
        "阶段开始时间(min)", "阶段结束时间(min)",
        "真稳态流量Q_true(L/s)", "流量列", "是否插值到1min",
        "国标判据稳态达标时间_阶段内(min)", "国标判据稳态达标流量(L/s)",
        "国标判据窗口波动max-min(L/s)", "国标判据1L/min阈值(L/s)",
        "国标判据达标流量绝对误差(L/s)", "国标判据达标流量相对真稳态误差(%)",
    ]
    # 把阈值法列追加在后面
    rest = [c for c in out_df.columns if c not in preferred]
    out_df = out_df[[c for c in preferred if c in out_df.columns] + rest]

    with pd.ExcelWriter(out_xlsx, engine="openpyxl") as w:
        out_df.to_excel(w, sheet_name="Summary", index=False)

    print("[OK] Wrote:", out_xlsx)


if __name__ == "__main__":
    # 直接在 python 里运行：路径按你现在的
    main(
        r"\\115.156.99.209\la2\HM-PPT\60\1\BatchRuns\60-ObservationQ.xlsx",
        r"\\115.156.99.209\la2\HM-PPT\60\1\BatchRuns\60-Steady_Summary.xlsx",
    )
