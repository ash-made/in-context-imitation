#!/usr/bin/env python3
"""Summarise lerobot-eval runs copied into stage0_results/.

Expected layout (what the rsync commands in the README produce):
  stage0_results/eval/<date>/<time>_<job>/eval_info.json   (one folder per lerobot-eval run)
  stage0_results/logs/*.log                                (the `|& tee` logs of those runs)

Usage:
  python scripts/summarise_evals.py stage0_results
      Markdown table with one row per eval folder. The policy column is read from the
      matching log (matched through the "Output dir" line the eval prints at startup).

  python scripts/summarise_evals.py stage0_results --compare 2026-11-24/23-03-15 2026-11-25/11-34-49
      Paired comparison of two eval folders (substring match on the folder name).
      Valid only if both runs used the same seed, so that episode i started from the
      same initial state in both (lerobot-eval's default seed is 1000).
"""
import argparse
import json
import re
import sys
from math import comb
from pathlib import Path

ANSI = re.compile(r"\x1b\[[0-9;]*[A-Za-z]")


def read_logs(log_dir: Path) -> dict[str, str]:
    """Map '<date>/<time>_<job>' -> policy path, from every log that has an Output dir line."""
    out = {}
    if not log_dir.is_dir():
        return out
    for f in sorted(log_dir.glob("*.log")):
        text = ANSI.sub("", f.read_text(errors="ignore"))
        m_dir = re.search(r"Output dir\s*:\s*(\S+)", text)
        m_pol = re.search(r"pretrained_path'?\s*:\s*(?:PosixPath\()?'([^']+)'", text)
        if not m_dir:
            continue
        key = "/".join(Path(m_dir.group(1)).parts[-2:])
        out[key] = m_pol.group(1) if m_pol else "(policy path not found in log)"
    return out


def load_eval(path: Path) -> dict:
    info = json.loads(path.read_text())
    o = info["overall"]
    successes, max_rewards, videos = [], [], []
    for task in info.get("per_task", []):
        successes.extend(task["metrics"]["successes"])
        max_rewards.extend(task["metrics"].get("max_rewards", []))
        videos.extend(task["metrics"].get("video_paths", []))
    return {
        "n": o["n_episodes"],
        "k": o["n_success"],
        "pct": o["pc_success"],
        "ci": o["pc_success_ci95"],
        "reward": o["avg_max_reward"],
        "successes": successes,
        "max_rewards": max_rewards,
        "videos": videos,
    }


def find_evals(root: Path) -> dict[str, Path]:
    found = {}
    for p in sorted((root / "eval").glob("*/*/eval_info.json")):
        found["/".join(p.parent.parts[-2:])] = p
    return found


def table(root: Path) -> None:
    evals = find_evals(root)
    policies = read_logs(root / "logs")
    print("| Eval folder | Policy | Episodes | Success | 95% CI | Avg max reward |")
    print("|---|---|---|---|---|---|")
    for key, path in evals.items():
        e = load_eval(path)
        pol = policies.get(key, "(no matching log)")
        print(
            f"| `{key}` | `{pol}` | {e['n']} | {e['k']}/{e['n']} ({e['pct']:.1f}%) | "
            f"{e['ci'][0]:.1f} to {e['ci'][1]:.1f} | {e['reward']:.3f} |"
        )


def pick(evals: dict[str, Path], needle: str) -> str:
    hits = [k for k in evals if needle in k]
    if len(hits) != 1:
        sys.exit(f"'{needle}' matches {len(hits)} eval folders: {hits}")
    return hits[0]


def compare(root: Path, a_name: str, b_name: str) -> None:
    evals = find_evals(root)
    a_key, b_key = pick(evals, a_name), pick(evals, b_name)
    a, b = load_eval(evals[a_key]), load_eval(evals[b_key])
    sa, sb = a["successes"], b["successes"]
    if len(sa) != len(sb):
        sys.exit(f"Different episode counts ({len(sa)} vs {len(sb)}); compare equal-length runs.")
    both = sum(x and y for x, y in zip(sa, sb))
    only_a = sum(x and not y for x, y in zip(sa, sb))
    only_b = sum(y and not x for x, y in zip(sa, sb))
    neither = len(sa) - both - only_a - only_b
    n, k = only_a + only_b, min(only_a, only_b)
    p = min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2**n) if n else 1.0
    print(f"A = {a_key}: {a['k']}/{a['n']} ({a['pct']:.1f}%)")
    print(f"B = {b_key}: {b['k']}/{b['n']} ({b['pct']:.1f}%)")
    print(f"both succeeded: {both} | only A: {only_a} | only B: {only_b} | neither: {neither}")
    print(f"exact McNemar test (two-sided) on the discordant episodes: p = {p:.3f}")
    print("Valid only if both runs used the same seed (same initial states).")


def episodes(root: Path, name: str) -> None:
    evals = find_evals(root)
    key = pick(evals, name)
    e = load_eval(evals[key])
    print(f"{key}: {e['k']}/{e['n']} succeeded")
    print("| Episode | Outcome | Max reward | Video |")
    print("|---|---|---|---|")
    for i, video in enumerate(e["videos"]):
        ok = "success" if e["successes"][i] else "FAIL"
        r = e["max_rewards"][i] if i < len(e["max_rewards"]) else float("nan")
        print(f"| {i} | {ok} | {r:.3f} | `{Path(video).name}` |")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root", type=Path, help="the stage0_results directory")
    ap.add_argument("--compare", nargs=2, metavar=("A", "B"), help="two eval folder names (substrings)")
    ap.add_argument("--episodes", metavar="A", help="list outcomes of the rendered episodes of one eval folder")
    args = ap.parse_args()
    if args.compare:
        compare(args.root, *args.compare)
    elif args.episodes:
        episodes(args.root, args.episodes)
    else:
        table(args.root)
