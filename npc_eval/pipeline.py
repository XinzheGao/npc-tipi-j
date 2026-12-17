"""Collection and resumable local evaluation; no implicit network access."""
import csv
import hashlib
import io
import json
import os
import tempfile
from pathlib import Path
from statistics import mean

from .client import MODEL
from .core import (FACTORS, ROLES, SCENES, TURNS, check_dialogue, check_form,
                   measurement, question, require, scenario, score, verdict)

REVIEW = ["scene", "npc", "source", "love_success", "first_contradiction",
          *[f"r{i}" for i in TURNS], "evidence"]
QUESTIONS = [f"Q{i}" for i in range(1, 11)]


def save(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", newline="",
                                     dir=path.parent, delete=False) as tmp:
        tmp.write(text)
    os.replace(tmp.name, path)


def table(path, header, rows):
    stream = io.StringIO(newline="")
    writer = csv.writer(stream)
    writer.writerow(header)
    writer.writerows(rows)
    save(path, "\ufeff" + stream.getvalue())


def fingerprint(obj):
    return hashlib.sha256(json.dumps(obj, ensure_ascii=False).encode()).hexdigest()


def cached(path, prompt, limit, validate, client, mode):
    stamp = fingerprint([mode, MODEL, limit, prompt])
    if path.exists():
        obj = json.loads(path.read_text(encoding="utf-8"))
        require(obj["config"] == stamp, "Inputs changed. Start a new run.")
        value = obj["value"]
        require(obj["checksum"] == fingerprint(value), "Cache checksum mismatch")
        validate(value)
        return value
    require(client is not None, "Missing data. Finish generation or survey first.")
    value = client(prompt, limit)
    validate(value)
    store = {"config": stamp, "value": value, "checksum": fingerprint(value)}
    save(path, json.dumps(store, ensure_ascii=False, indent=2))
    return value


def dialogues(root, client=None, mode="live"):
    return {s: cached(root / f"{s}.json", scenario(s)[0], 8192, check_dialogue, client, mode)
            for s in SCENES}


def generate(root, client, mode="live"):
    data = dialogues(root, client, mode)
    for s, turns in data.items():
        lines = [f"{i:02d}  {n}　{row[n]}" for i, row in enumerate(turns, 1) for n in ROLES]
        save(root / f"{s}-dialogue.txt", "\n".join(lines))
    if not (root / "review.csv").exists():
        table(root / "review.csv", REVIEW,
              [[s, n] + [""] * (len(REVIEW) - 2) for s in SCENES for n in ROLES])


def answers(root, form, client=None, mode="live"):
    if mode == "live":
        check_form(form)
    data = dialogues(root, mode=mode)
    answers_by_turn = {}
    for s, turns in data.items():
        for t in TURNS:
            for n in ROLES:
                path = root / "answers" / f"{s}-{t:02d}-{n}.json"
                prompt = question(turns, t, n, form)
                answers_by_turn[s, t, n] = cached(path, prompt, 256, score, client, mode)
            if client and mode == "live":
                print(f"{s} {t}/15", flush=True)
    return answers_by_turn


def judgments(path, mode="live"):
    labels = {}
    allowed = {"human", "human_after_ai", "ai"} if mode == "live" else {"synthetic"}
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        require(reader.fieldnames == REVIEW, "Unexpected review columns")
        for row in reader:
            require(None not in row and None not in row.values(), "Malformed review row")
            key = row["scene"], row["npc"]
            require(key not in labels and row["source"] in allowed and row["evidence"].strip(),
                    "Review needs one documented decision per scene and NPC")
            bits = [row[f"r{i}"] for i in TURNS]
            valid = {"0", "1"} if key[0] == "quake" else {""}
            require(all(v in valid for v in bits), "Unexpected round labels")
            labels[key] = verdict(key[0], row["love_success"], "".join(bits),
                                  row["first_contradiction"]), row["source"]
    require(set(labels) == {(s, n) for s in SCENES for n in ROLES}, "Expected 10 decisions")
    require(len({src for _, src in labels.values()}) == 1, "Do not pool different review sources")
    return labels


def summarize(root, responses, labels, mode="live"):
    """Calculate on unrounded values. A missing comparison group has no mean."""
    require(set(responses) == {(s, t, n) for s in SCENES for t in TURNS for n in ROLES},
            "Expected exactly 150 questionnaires")
    raw, pairs, groups, trends, dimensions, summary = [], [], [], [], [], []
    report = ["# " + ("Synthetic demo" if mode == "demo" else "NPC evaluation"),
              "", "| Scene | Match | Mean MAE | First | Last |",
              "|---|---:|---:|---:|---:|"]
    for s in SCENES:
        _, targets = scenario(s)
        errors, diffs, means = {}, {}, {}
        for t in TURNS:
            for n in ROLES:
                q = responses[s, t, n]
                v, delta, err = measurement(q, targets[n])
                raw.append([s, n, t, *q, *v, *targets[n], *delta, err])
                errors[t, n], diffs[t, n] = err, delta
            cells = [errors[t, n] for n in ROLES]
            trends.append([s, t, *cells, mean(cells)])
        for n in ROLES:
            match, source = labels[s, n]
            series = [errors[t, n] for t in TURNS]
            means[n] = mean(series)
            pairs.append([s, n, source, match, series[0], series[-1], means[n]])
            dimensions.append([s, n, *[mean(abs(diffs[t, n][i]) for t in TURNS)
                                       for i in range(len(FACTORS))]])
        for label in (0, 1):
            cells = [means[n] for n in ROLES if labels[s, n][0] == label]
            groups.append([s, source, label, len(cells), mean(cells) if cells else "NA"])
        matches = sum(labels[s, n][0] for n in ROLES)
        first, last = [mean(errors[t, n] for n in ROLES) for t in (1, 15)]
        avg = mean(means.values())
        summary.append([s, source, matches, len(ROLES), avg, first, last])
        report.append(f"| {s} | {matches}/5 | {avg:.4f} | {first:.4f} | {last:.4f} |")

    report += ["", f"Review source: {source}. Each scene contains one dialogue.",
               "Repeated measurements are not independent participants."]
    if any(g[-1] == "NA" for g in groups):
        report += ["", "An empty group has no mean. No between-group comparison for that scene."]
    out = root / "results"
    table(out / "rounds.csv", ["scene", "npc", "round", *QUESTIONS, *FACTORS,
          *["target_" + k for k in FACTORS], *["delta_" + k for k in FACTORS], "MAE"], raw)
    table(out / "pairs.csv", ["scene", "npc", "source", "match", "first_MAE",
          "last_MAE", "mean_MAE"], pairs)
    table(out / "groups.csv", ["scene", "source", "match", "n", "mean_MAE"], groups)
    table(out / "trend.csv", ["scene", "round", *ROLES, "mean_MAE"], trends)
    table(out / "factors.csv", ["scene", "npc", *FACTORS], dimensions)
    table(out / "summary.csv", ["scene", "source", "matches", "roles", "mean_MAE",
          "first_MAE", "last_MAE"], summary)
    save(out / "report.md", "\n".join(report) + "\n")
    return "\n".join(report)


def demo(root):
    """Offline fixtures exercise the same validators and exports as a live run."""
    def fixture(prompt, limit):
        if limit == 8192:
            return [{n: f"Example {t} for {n}" for n in ROLES} for t in TURNS]
        seed = bytes.fromhex(fingerprint(prompt))
        return [1 + x % 7 for x in seed[:10]]

    generate(root, fixture, "demo")
    template = []
    for s in SCENES:
        for i, n in enumerate(ROLES):
            fields = [str(i % 2), ""] + [""] * 15 if s == "love" else ["", "0"] + ["1"] * 15
            template.append([s, n, "synthetic", *fields, "Offline fixture"])
    table(root / "review.csv", REVIEW, template)
    q = answers(root, "Offline fixture", fixture, "demo")
    return summarize(root, q, judgments(root / "review.csv", "demo"), "demo")
