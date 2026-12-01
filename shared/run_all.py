"""一键跑通全部可执行示例，并把真实输出落盘。

    python shared/run_all.py              # 跑 numpy 示例 + 生成图 + 校验计算器
    python shared/run_all.py --with-torch # 连同 RLHF/torch_grpo 一起跑（需 torch）
    python shared/run_all.py --list       # 只看清单

输出：
    shared/outputs/<module>.txt           每个 demo 的原始 stdout/stderr
    shared/figures/*                      重新生成的图
    shared/outputs/run-summary.txt        汇总
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "shared" / "outputs"

NUMPY_DEMOS = [
    ("llm/scratch", "common"),
    ("llm/scratch", "tokenizer_demo"),
    ("llm/scratch", "tensor_strides"),
    ("llm/scratch", "matrix_products"),
    ("llm/scratch", "activations"),
    ("llm/scratch", "norm"),
    ("llm/scratch", "positional"),
    ("llm/scratch", "attention"),
    ("llm/scratch", "ffn"),
    ("llm/scratch", "transformer_block"),
    ("llm/scratch", "sampling"),
    ("llm/scratch", "autograd"),
    ("llm/scratch", "training_loop"),
    ("llm/scratch", "paged_kv_sim"),
    ("llm/scratch", "flash_decoding_sim"),
    ("llm/scratch", "quant_hessian_demo"),
    ("llm/scratch", "inference_ledger"),
    ("llm/scratch", "optimization_ledger"),
    ("llm/scratch", "verify_infer_ops"),
    ("llm/scratch", "verify_train_ops"),
    ("rl/scratch", "common"),
    ("rl/scratch", "dp_gridworld"),
    ("rl/scratch", "sarsa_qlearning"),
    ("rl/scratch", "td_lambda"),
    ("rl/scratch", "linear_fa_divergence"),
    ("rl/scratch", "policy_gradient"),
    ("rl/scratch", "gae"),
    ("rl/scratch", "ppo_clip"),
    ("rl/scratch", "sac_soft_bellman"),
    ("rl/scratch", "dpo_grpo"),
    ("rlhf/numpy", "sft"),
    ("rlhf/numpy", "reward_model"),
    ("rlhf/numpy", "ppo"),
    ("rlhf/numpy", "dpo"),
    ("rlhf/numpy", "grpo"),
]

TORCH_DEMOS = [
    ("rlhf/torch_grpo", "grpo_bandit"),
    ("rlhf/torch_grpo", "grpo_char_lm"),
]


def module_name(path: str, name: str) -> str:
    return path.replace("/", ".") + "." + name


def run_one(mod: str) -> tuple[bool, float, str]:
    t0 = time.perf_counter()
    proc = subprocess.run([sys.executable, "-m", mod], cwd=ROOT,
                          capture_output=True, text=True, encoding="utf-8", errors="replace")
    dt = time.perf_counter() - t0
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{mod.replace('.', '_')}.txt").write_text(
        f"$ python -m {mod}\nexit={proc.returncode}  elapsed={dt:.2f}s\n\n"
        f"--- stdout ---\n{proc.stdout}\n--- stderr ---\n{proc.stderr}",
        encoding="utf-8",
    )
    tail = (proc.stdout.strip().splitlines() or [""])[-1]
    return proc.returncode == 0, dt, tail


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--with-torch", action="store_true", help="同时运行 torch GRPO 示例")
    ap.add_argument("--list", action="store_true")
    args = ap.parse_args()

    demos = NUMPY_DEMOS + (TORCH_DEMOS if args.with_torch else [])
    if args.list:
        for path, name in demos:
            print(f"python -m {module_name(path, name)}")
        return

    results = []
    for path, name in demos:
        mod = module_name(path, name)
        ok, dt, tail = run_one(mod)
        results.append((mod, ok, dt, tail))
        print(f"{'PASS' if ok else 'FAIL'}  {mod:<38} {dt:6.2f}s  {tail[:70]}")

    # 图与计算器
    fig = subprocess.run([sys.executable, "-m", "shared.gen_figures"], cwd=ROOT,
                         capture_output=True, text=True, encoding="utf-8", errors="replace")
    print(f"{'PASS' if fig.returncode == 0 else 'FAIL'}  shared.gen_figures"
          f"{'' if fig.returncode == 0 else '  ' + fig.stderr[-200:]}")
    calc = subprocess.run([sys.executable, "tools/verify_calculator.py"], cwd=ROOT,
                          capture_output=True, text=True, encoding="utf-8", errors="replace")
    print(f"{'PASS' if calc.returncode == 0 else 'FAIL'}  tools.verify_calculator")
    if calc.returncode != 0:
        print(calc.stdout[-800:], calc.stderr[-800:])

    passed = sum(1 for _, ok, _, _ in results if ok)
    lines = [
        "一键运行汇总",
        f"时间：{time.strftime('%Y-%m-%d %H:%M:%S')}",
        f"Python：{sys.version.split()[0]}",
        f"示例：{passed}/{len(results)} 通过；图：{'OK' if fig.returncode == 0 else 'FAIL'}；"
        f"计算器校验：{'OK' if calc.returncode == 0 else 'FAIL'}",
        "",
        f"{'module':<40}{'结果':<6}{'秒':>7}  最后一行输出",
    ]
    for mod, ok, dt, tail in results:
        lines.append(f"{mod:<40}{'PASS' if ok else 'FAIL':<6}{dt:>7.2f}  {tail[:90]}")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "run-summary.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f"\n{passed}/{len(results)} 通过；汇总写入 shared/outputs/run-summary.txt")
    if passed != len(results) or fig.returncode or calc.returncode:
        sys.exit(1)


if __name__ == "__main__":
    main()
