"""Merge the .env files of your two old projects into one .env for JARVIS.

    python tools/merge_env.py --insta ../insta-agent/.env --github ../gitpilot/.env

* Starts from .env.example, so you get the comments and every setting.
* Values from your old files are copied in. Key NAMES are printed, never values.
* If both files set the same key differently, the GitHub value wins, except DRY_RUN where "true" wins (safer).
* Refuses to overwrite an existing .env unless you pass --force.
"""
from __future__ import annotations

import argparse
import os
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LINE = re.compile(r"^\s*([A-Za-z_][A-Za-z0-9_]*)\s*=(.*)$")


def read_env(path: Path) -> dict[str, str]:
    out: dict[str, str] = {}
    for raw in path.read_text(encoding="utf-8", errors="replace").splitlines():
        m = LINE.match(raw)
        if m and not raw.lstrip().startswith("#"):
            out[m.group(1)] = m.group(2).strip()
    return out


def merge(insta: dict[str, str], github: dict[str, str]) -> tuple[dict[str, str], list[str]]:
    merged, conflicts = dict(insta), []
    for k, v in github.items():
        if k in merged and merged[k] != v and v and merged[k]:
            conflicts.append(k)
            if k == "DRY_RUN":
                v = "true" if "true" in (v.lower(), merged[k].lower()) else "false"
        if v or k not in merged:
            merged[k] = v
    return merged, conflicts


def render(template: str, values: dict[str, str]) -> str:
    used, lines = set(), []
    for raw in template.splitlines():
        m = LINE.match(raw)
        if m and not raw.lstrip().startswith("#") and m.group(1) in values:
            used.add(m.group(1))
            lines.append(f"{m.group(1)}={values[m.group(1)]}")
        else:
            lines.append(raw)
    extra = [k for k in values if k not in used]
    if extra:
        lines += ["", "# --- carried over from your old projects ---"] + [f"{k}={values[k]}" for k in extra]
    return "\n".join(lines) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--insta", type=Path, help="old Instagram project .env")
    ap.add_argument("--github", type=Path, help="old GitHub project .env")
    ap.add_argument("--out", type=Path, default=ROOT / ".env")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    if not (a.insta or a.github):
        ap.error("give at least one of --insta / --github")
    if a.out.exists() and not a.force:
        print(f"{a.out} already exists. Use --force to overwrite it.")
        return 1
    parts = []
    for label, p in (("insta", a.insta), ("github", a.github)):
        if p:
            if not p.is_file():
                print(f"Cannot find {p}")
                return 1
            parts.append(read_env(p))
            print(f"read {len(parts[-1])} keys from {label}: {', '.join(sorted(parts[-1]))}")
        else:
            parts.append({})
    merged, conflicts = merge(*parts)
    if conflicts:
        print("keys set differently in both files (GitHub value kept):", ", ".join(conflicts))
    a.out.write_text(render((ROOT / ".env.example").read_text(encoding="utf-8"), merged), encoding="utf-8")
    try:
        os.chmod(a.out, 0o600)
    except OSError:
        pass
    print(f"wrote {a.out} ({len(merged)} keys). Open it and check, then run: python main.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())
