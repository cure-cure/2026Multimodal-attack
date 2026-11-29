from pathlib import Path
import hashlib

root = Path(__file__).resolve().parent
note = ("**2026-11-29 A 指标交接更新：**`AC补充` 已提供 609 条冻结主测试指标与对照图。"
        "D 的四行结果已填入 `FINAL_TEST_RESULTS_FROM_A.csv`，演示口径见 "
        "`D_A_RESULTS_BRIEFING.md`。本页较早的‘待 A 指标’和‘实时链路未接入’段落为历史状态；"
        "新增实时链路尚无对应主测试准确率。\n\n")
for name in ("README.md", "DEMO_REHEARSAL.md", "WEEK7_DELIVERY_STATUS.md", "RECOVERY_ACCEPTANCE.md"):
    p = root / name
    body = p.read_text(encoding="utf-8-sig")
    if not body.startswith("**2026-11-29 A 指标交接更新"):
        p.write_text(note + body, encoding="utf-8")
lines = [f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}"
         for p in sorted(root.iterdir()) if p.is_file() and p.name != "SHA256SUMS.txt"]
(root / "SHA256SUMS.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
print("A handoff notice and", len(lines), "hashes updated")
