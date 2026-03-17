import pandas as pd

# ---- 1) 读外推结果（你发来的文件）----
qs = pd.read_csv("Qs_results.csv")  # 如果你是 final 版，文件名改成 Qs_results_final.csv

# ---- 2) 读5个倾角的Summary，取 z_wt（数据列名是 GW）----
def read_summary(theta):
    df = pd.read_excel(f"{theta}-Steady_Summary.xlsx")
    # 注意：这里 GW 只是数据列名，输出会改成 z_wt，论文里不出现 GW
    df = df[["案例", "阶段序号(1-5)", "GW"]].copy()
    df = df.rename(columns={"案例": "case_id", "阶段序号(1-5)": "stage", "GW": "z_wt"})
    df["theta_deg"] = theta
    # 统一类型，避免merge错位
    df["stage"] = df["stage"].astype(int)
    return df

sum_all = pd.concat([read_summary(t) for t in [0, 30, 45, 60, 90]], ignore_index=True)

# ---- 3) 合并 ----
qs["stage"] = qs["stage"].astype(int)
qs2 = qs.merge(sum_all, on=["theta_deg", "case_id", "stage"], how="left")

# ---- 4) 质量检查 ----
missing = qs2["z_wt"].isna().mean()
print(f"Missing z_wt ratio: {missing:.4%}")
if missing > 0:
    print(qs2.loc[qs2["z_wt"].isna(), ["theta_deg", "case_id", "stage"]].head(10))

# ---- 5) 输出 ----
qs2.to_csv("Qs_results_with_zwt.csv", index=False)
print("Saved: Qs_results_with_zwt.csv")