"""Run from the repository root with python -m npc_eval."""
import argparse
import csv
from statistics import mean
import os
from pathlib import Path
import re
import sys

from .client import DeepSeek
from .core import SCENES, TURNS, require
from .pipeline import answers, demo, generate, judgments, summarize


def public_summary(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    keys = [(s, str(t)) for s in SCENES for t in TURNS]
    require([(r["scene"], r["round"]) for r in rows] == keys, "Missing or unordered turns")
    print("Published aggregates (rounded) | turn 1 | turn 15 | mean MAE")
    for s in SCENES:
        values = [float(r["mean_mae"]) for r in rows if r["scene"] == s]
        require(all(0 <= x <= 1 for x in values), "Invalid MAE")
        print(f"{s:31} | {values[0]:.4f} | {values[-1]:.4f}  | {mean(values):.4f}")


def main():
    parser = argparse.ArgumentParser(description="Turn-level NPC personality evaluation")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("summary", help="Read the published scene averages offline")
    sub.add_parser("demo", help="Synthetic data only. No network.")
    for name in ("generate", "survey", "report"):
        cmd = sub.add_parser(name)
        cmd.add_argument("--run", required=True, help="New or resumable local run ID")
        if name != "report":
            cmd.add_argument("--live", required=True, action="store_true",
                             help="Allow billable requests to DeepSeek")
    args = parser.parse_args()
    base = Path(__file__).resolve().parents[1]
    if args.command == "summary":
        public_summary(base / "results" / "turn_means.csv")
        return
    if args.command == "demo":
        print(demo(base / "runs" / "_demo"))
        return
    require(re.fullmatch("[A-Za-z0-9][A-Za-z0-9_-]{0,47}", args.run), "Invalid run ID")
    root = base / "runs" / args.run
    if args.command == "generate":
        generate(root, DeepSeek())
        print("Read both dialogue files and fill review.csv in the run directory.")
    else:
        form = (base / "private" / "TIPI-J.txt").read_text(encoding="utf-8-sig").strip()
        if args.command == "survey":
            answers(root, form, DeepSeek())
            print("150 valid questionnaires cached. Use report for offline scoring.")
        else:
            labels = judgments(root / "review.csv")
            print(summarize(root, answers(root, form), labels))
    print(f"Local directory: runs/{args.run}/")


if __name__ == "__main__":
    os.umask(0o077)
    try:
        main()
    except (KeyboardInterrupt, EOFError):
        sys.exit("Interrupted. Completed records are resumable.")
    except FileNotFoundError:
        sys.exit("Missing input. Check generation, review.csv and private/TIPI-J.txt.")
    except (OSError, KeyError, TypeError, IndexError, AttributeError, UnicodeError):
        sys.exit("Invalid or unavailable local file. Check permissions and file structure.")
    except (ValueError, RuntimeError) as exc:
        sys.exit(str(exc))
