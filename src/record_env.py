"""
Record the run environment - the evidence behind the Reproducibility section
of the paper and §3 of the results report.

Run this in the environment the analysis used (conda env `pharmml`):

    conda activate pharmml
    python src/record_env.py

Output:
    results/environment.txt    a readable table plus the full pip freeze
    results/environment.json   the machine-readable form
    environment.yml            conda env export, where conda is available
"""

import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
RES.mkdir(exist_ok=True)

# keep this in the order §3 of the report uses
CORE = [
    ("RDKit", "rdkit", ("rdkitVersion", "__version__")),
    ("XGBoost", "xgboost", ("__version__",)),
    ("scikit-learn", "sklearn", ("__version__",)),
    ("NumPy", "numpy", ("__version__",)),
    ("pandas", "pandas", ("__version__",)),
    ("SciPy", "scipy", ("__version__",)),
    ("statsmodels", "statsmodels", ("__version__",)),
    ("LightGBM", "lightgbm", ("__version__",)),
]


def ver(mod, attrs):
    try:
        m = __import__(mod)
    except Exception as e:
        return f"IMPORT FAIL ({type(e).__name__})"
    for a in attrs:
        v = getattr(m, a, None)
        if v:
            return str(v)
    return "no version attribute"


def run(cmd):
    try:
        return subprocess.run(
            cmd, shell=True, capture_output=True, text=True, timeout=180
        ).stdout.strip()
    except Exception as e:
        return f"(failed: {e})"


def main():
    py = ".".join(map(str, sys.version_info[:3]))
    core = {label: ver(mod, attrs) for label, mod, attrs in CORE}

    meta = {
        "recorded_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "python": py,
        "python_executable": sys.executable,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "conda_env": run("echo $CONDA_DEFAULT_ENV") or "(not a conda env)",
        "core": core,
    }

    lines = []
    lines.append("run environment")
    lines.append("=" * 70)
    lines.append(f"recorded (UTC)   {meta['recorded_utc']}")
    lines.append(f"platform         {meta['platform']} / {meta['machine']}")
    lines.append(f"conda env        {meta['conda_env']}")
    lines.append(f"python           {meta['python_executable']}")
    lines.append("")
    lines.append("core packages (compare with §3 of the report and Methods)")
    lines.append("-" * 70)
    lines.append(f"  {'Python':<16} {py}")
    for label in core:
        lines.append(f"  {label:<16} {core[label]}")

    fails = [k for k, v in core.items() if v.startswith("IMPORT FAIL")]
    lines.append("")
    if fails:
        lines.append(f"  [warning] {len(fails)} imports failed: {', '.join(fails)}")
        lines.append(
            "         check that this is the environment the analysis used "
            "(conda activate pharmml, then run again)."
        )
    else:
        lines.append("  every import succeeded - this is the analysis environment.")

    lines.append("")
    lines.append("=" * 70)
    lines.append("full pip freeze")
    lines.append("=" * 70)
    lines.append(run(f'"{sys.executable}" -m pip freeze'))

    (RES / "environment.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (RES / "environment.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8"
    )

    yml = run("conda env export --no-builds")
    if yml and not yml.startswith("(failed") and "name:" in yml:
        (ROOT / "environment.yml").write_text(yml + "\n", encoding="utf-8")
        wrote_yml = True
    else:
        wrote_yml = False

    print("\n".join(lines[: len(core) + 12]))
    print()
    print(f"saved: {RES/'environment.txt'}")
    print(f"      {RES/'environment.json'}")
    print(
        f"      {ROOT/'environment.yml'}"
        if wrote_yml
        else "      environment.yml - conda env export failed, skipped"
    )
    if fails:
        sys.exit(1)


if __name__ == "__main__":
    main()
