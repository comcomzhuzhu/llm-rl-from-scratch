"""项目记忆骨架的一致性检查：只查四件事，不判断内容好坏。

1. `AGENTS.md` 行数是否 ≤ 120（它是唯一自动加载的入口，必须有上限）；
2. `docs/DECISIONS.md` 是否存在重复的决策 ID（索引表行与标题行都算「定义」）；
3. `docs/decisions/*.md` 是否都在 `docs/INDEX.md` 或 `docs/DECISIONS.md` 里登记；
4. 文档中的相对链接目标文件是否存在（只查 `AGENTS.md` 与 `docs/**/*.md`）。

用法：
    python tools/check_memory.py

输出：逐项 PASS/FAIL，FAIL 行给出「文件:行号」与原因；退出码 1 表示有不合格项。
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
AGENTS = ROOT / "AGENTS.md"
DOCS = ROOT / "docs"
DECISIONS = DOCS / "DECISIONS.md"
INDEX = DOCS / "INDEX.md"
DEC_DIR = DOCS / "decisions"

MAX_AGENTS_LINES = 120

# 索引表行：| D-001 | ...       标题行：## D-001 ...
ID_ROW_RE = re.compile(r"^\|\s*(D-\d{3})\s*\|")
ID_HEAD_RE = re.compile(r"^#{2,4}\s+(D-\d{3})(?:\s|$)")
# 行内链接与图片：[文字](目标) / ![说明](目标)
LINK_RE = re.compile(r"!?\[[^\]]*\]\(\s*([^)\s]+)")


def _read(path: Path) -> str:
    return path.read_text(encoding="utf-8")


def check_agents_lines(problems: list[str]) -> None:
    if not AGENTS.exists():
        problems.append(f"AGENTS.md:1  文件不存在：{AGENTS}")
        return
    lines = _read(AGENTS).splitlines()
    if len(lines) > MAX_AGENTS_LINES:
        problems.append(
            f"AGENTS.md:1  实际 {len(lines)} 行，超过上限 {MAX_AGENTS_LINES} 行"
        )


def check_decision_ids(problems: list[str]) -> None:
    if not DECISIONS.exists():
        problems.append(f"docs/DECISIONS.md:1  文件不存在：{DECISIONS}")
        return
    # 索引表行与正文章节标题本就各出现一次（表是索引、标题是正文），不算重复；
    # 只在「同为索引表」或「同为标题」的范围内查重。
    rows: dict[str, list[int]] = {}
    heads: dict[str, list[int]] = {}
    for lineno, line in enumerate(_read(DECISIONS).splitlines(), 1):
        row = ID_ROW_RE.match(line)
        if row:
            rows.setdefault(row.group(1), []).append(lineno)
            continue
        head = ID_HEAD_RE.match(line)
        if head:
            heads.setdefault(head.group(1), []).append(lineno)
    for label, bucket in (("索引表", rows), ("章节标题", heads)):
        for decision_id, linenos in sorted(bucket.items()):
            if len(linenos) > 1:
                where = "、".join(f"第 {n} 行" for n in linenos)
                problems.append(
                    f"docs/DECISIONS.md:{linenos[0]}  {decision_id} 在{label}中重复（{where}）"
                )


def check_decisions_registered(problems: list[str]) -> None:
    if not DEC_DIR.is_dir():
        problems.append(f"docs/decisions:1  目录不存在：{DEC_DIR}")
        return
    registered_sources = []
    for path in (INDEX, DECISIONS):
        if path.exists():
            registered_sources.append(_read(path))
    for path in sorted(DEC_DIR.glob("*.md")):
        name = path.name
        if not any(name in text for text in registered_sources):
            rel = path.relative_to(ROOT).as_posix()
            problems.append(
                f"{rel}:1  未在 docs/INDEX.md 或 docs/DECISIONS.md 中登记"
            )


def check_relative_links(problems: list[str]) -> None:
    targets = [AGENTS]
    if DOCS.is_dir():
        targets += sorted(DOCS.rglob("*.md"))
    for path in targets:
        if not path.exists():
            continue
        for lineno, line in enumerate(_read(path).splitlines(), 1):
            for match in LINK_RE.finditer(line):
                raw = match.group(1)
                if raw.startswith("#") or re.match(r"^[A-Za-z][A-Za-z0-9+.-]*:", raw):
                    continue  # 页内锚点 / http(s) / mailto / computer: 等外部协议
                target = raw.split("#", 1)[0].split("?", 1)[0]
                if not target:
                    continue
                target = target.replace("%20", " ")
                resolved = (path.parent / target).resolve()
                if not resolved.exists():
                    rel = path.relative_to(ROOT).as_posix()
                    problems.append(
                        f"{rel}:{lineno}  相对链接指向不存在的文件：{raw}"
                    )


CHECKS = [
    ("AGENTS.md 行数上限", check_agents_lines),
    ("决策 ID 不重复", check_decision_ids),
    ("decisions 已登记", check_decisions_registered),
    ("相对链接可达", check_relative_links),
]


def main() -> int:
    failed = 0
    for index, (name, check) in enumerate(CHECKS, 1):
        problems: list[str] = []
        check(problems)
        if problems:
            failed += 1
            print(f"FAIL  [{index}/{len(CHECKS)}] {name}")
            for item in problems:
                print(f"      {item}")
        else:
            print(f"PASS  [{index}/{len(CHECKS)}] {name}")

    if failed:
        print(f"\n{failed}/{len(CHECKS)} 项不合格")
        return 1
    print(f"\n{len(CHECKS)}/{len(CHECKS)} 项合格")
    return 0


if __name__ == "__main__":
    sys.exit(main())
