"""Time mesoq against QuTiP and Kwant and write a report.

Usage::

    python benchmarks/run_benchmarks.py [--quick] [--repeat 5] [--out benchmarks/results]

Writes ``results.json``, ``results.md`` (a Markdown table) and
``speedup.png``. Reference packages that are not installed are skipped.
"""

from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))

from cases import Case, all_cases


def best_time(fn, repeat: int) -> float:  # type: ignore[no-untyped-def]
    fn()  # warm-up (imports, caches)
    times = []
    for _ in range(repeat):
        t0 = time.perf_counter()
        fn()
        times.append(time.perf_counter() - t0)
    return min(times)


def run(case: Case, repeat: int) -> dict[str, object]:
    row: dict[str, object] = {"case": case.name, "size": case.size, "reference": case.reference_name}
    row["mesoq_s"] = best_time(case.ours, repeat)
    if case.reference is not None:
        row["reference_s"] = best_time(case.reference, repeat)
        a, b = np.asarray(case.ours()), np.asarray(case.reference())
        row["max_abs_diff"] = float(np.max(np.abs(a - b)))
        row["speedup"] = float(row["reference_s"]) / float(row["mesoq_s"])  # type: ignore[arg-type]
    return row


def to_markdown(rows: list[dict[str, object]]) -> str:
    lines = [
        "| Case | Size | mesoq (ms) | Reference | Reference (ms) | Speed-up | max abs diff |",
        "|---|---:|---:|---|---:|---:|---:|",
    ]
    for r in rows:
        ref = r.get("reference_s")
        lines.append(
            f"| {r['case']} | {r['size']} | {1e3 * float(r['mesoq_s']):.1f} | {r['reference']} | "  # type: ignore[arg-type]
            + (
                f"{1e3 * float(ref):.1f} | {float(r['speedup']):.2f}x | {float(r['max_abs_diff']):.1e} |"  # type: ignore[arg-type]
                if ref is not None
                else "not installed | – | – |"
            )
        )
    return "\n".join(lines)


def plot(rows: list[dict[str, object]], path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    names = sorted({str(r["case"]) for r in rows if "speedup" in r})
    for name in names:
        sub = [r for r in rows if r["case"] == name and "speedup" in r]
        ax.plot([r["size"] for r in sub], [r["speedup"] for r in sub], "o-", label=name)
    ax.axhline(1.0, color="0.5", lw=0.8, ls="--")
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xlabel("problem size (Fock levels or QPC width)")
    ax.set_ylabel("speed-up (reference time / mesoq time)")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--out", type=Path, default=Path(__file__).parent / "results")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    rows = []
    for case in all_cases(args.quick):
        row = run(case, args.repeat)
        print(row, flush=True)
        rows.append(row)
    meta = {
        "python": platform.python_version(),
        "machine": platform.machine(),
        "processor": platform.processor(),
    }
    for mod in ("numpy", "scipy", "qutip", "kwant", "mesoq"):
        try:
            meta[mod] = __import__(mod).__version__
        except ImportError:
            meta[mod] = "not installed"
    (args.out / "results.json").write_text(json.dumps({"meta": meta, "rows": rows}, indent=2))
    md = to_markdown(rows)
    header = ", ".join(f"{k} {v}" for k, v in meta.items())
    (args.out / "results.md").write_text(f"<!-- {header} -->\n\n{md}\n")
    plot(rows, args.out / "speedup.png")
    print(md)


if __name__ == "__main__":
    main()
