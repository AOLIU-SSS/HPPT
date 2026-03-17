import re
from pathlib import Path
import pandas as pd

# ====== 改这里：case父目录（BatchRuns那层）======
ROOT = Path(r"\\115.156.99.209\la2\HM-PPT\60\1\BatchRuns")
OUT_XLSX = ROOT / "60-ObservationQ.xlsx"

# 目标相对路径（在每个case目录下）
REL = Path("HM2013") / "Data" / "ObservationQ.dat"

# 行格式：
# 1     1(+):     2.58740 L/s(-):     0.00000 L/s
PAT = re.compile(
    r"^\s*(\d+)\s+(\d+)\(\+\):\s*([+-]?\d+(?:\.\d+)?)\s*L/s\(-\):\s*([+-]?\d+(?:\.\d+)?)\s*L/s\s*$"
)


def sanitize_sheet_name(name: str) -> str:
    name = re.sub(r"[:\\/?*\[\]]", "_", name).strip()
    if len(name) > 31:
        name = name[:31]
    return name or "Sheet"


def parse_observationq(path: Path) -> pd.DataFrame:
    rows = []
    with path.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            m = PAT.match(line)
            if not m:
                continue
            t_min = int(m.group(1))
            group = int(m.group(2))
            qout = float(m.group(3))
            qin = float(m.group(4))
            rows.append((t_min, group, qout, qin))
    return pd.DataFrame(rows, columns=["CaseFullName", "Time(min)", "Group", "Qout(L/s)", "Qin（L/s）"])


def find_dat(case_dir: Path) -> Path | None:
    # 首选固定路径
    p = case_dir / REL
    if p.exists():
        return p

    # 兼容大小写变体
    candidates = [
        case_dir / "HM2013" / "Data" / "ObservationQ.DAT",
        case_dir / "HM2013" / "DATA" / "ObservationQ.dat",
        case_dir / "HM2013" / "DATA" / "ObservationQ.DAT",
    ]
    for c in candidates:
        if c.exists():
            return c
    return None


def main():
    case_dirs = sorted([p for p in ROOT.iterdir() if p.is_dir() and p.name.lower().startswith("case_")])
    print("[INFO] ROOT =", ROOT)
    print("[INFO] case folders found =", len(case_dirs))

    if not case_dirs:
        print("[ERROR] 没找到 case_* 文件夹，请确认 ROOT 是否指向 BatchRuns")
        return

    used_sheet_names = set()
    sheets_data = []
    missing, empty = 0, 0

    for case_dir in case_dirs:
        dat_path = find_dat(case_dir)
        if dat_path is None:
            missing += 1
            print("[MISSING]", case_dir.name)
            continue

        # 解析数据
        df_raw = []
        with dat_path.open("r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                m = PAT.match(line)
                if not m:
                    continue
                t_min = int(m.group(1))
                group = int(m.group(2))
                qout = float(m.group(3))
                qin = float(m.group(4))
                df_raw.append((t_min, group, qout, qin))

        if not df_raw:
            empty += 1
            continue

        df = pd.DataFrame(df_raw, columns=["Time(min)", "Group", "Qout(L/s)", "Qin（L/s）"])

        # 把完整 case 名写入每行第一列，后续解析参数用它（不依赖sheet名）
        df.insert(0, "CaseFullName", case_dir.name)

        # sheet 名只用 case_XXXX（避免31字符截断）
        m_case = re.match(r"^(case_\d+)", case_dir.name, re.IGNORECASE)
        sheet = m_case.group(1) if m_case else case_dir.name
        sheet = sanitize_sheet_name(sheet)

        base = sheet
        i = 1
        while sheet in used_sheet_names:
            suffix = f"_{i}"
            sheet = (base[: 31 - len(suffix)] + suffix) if len(base) + len(suffix) > 31 else (base + suffix)
            i += 1
        used_sheet_names.add(sheet)

        sheets_data.append((sheet, df))

    print(f"[INFO] missing ObservationQ.dat cases = {missing}")
    print(f"[INFO] parsed empty cases = {empty}")
    print(f"[INFO] sheets to write = {len(sheets_data)}")

    if not sheets_data:
        print("[ERROR] 没有任何可写入的工作表。请确认 ObservationQ.dat 的实际路径是否就是 HM2013\\Data\\ObservationQ.dat")
        return

    with pd.ExcelWriter(OUT_XLSX, engine="openpyxl") as writer:
        for sheet, df in sheets_data:
            df.to_excel(writer, sheet_name=sheet, index=False)

    print(f"[OK] 输出：{OUT_XLSX}")


if __name__ == "__main__":
    main()
