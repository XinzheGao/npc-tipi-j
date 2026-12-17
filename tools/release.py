"""Build a deterministic source archive from reviewed paths, never the entire workspace."""
import csv
import io
from pathlib import Path
import re
import zipfile

ROOT = Path(__file__).resolve().parents[1]
NAME = "npc-tipi-j"
FILES = (
    ".gitignore", "README.md", "docs/README.ja.md", "docs/methods.md", "docs/usage.md",
    "npc_eval/__init__.py", "npc_eval/__main__.py", "npc_eval/client.py",
    "npc_eval/core.py", "npc_eval/pipeline.py", "npc_eval/scenarios/love.txt",
    "npc_eval/scenarios/quake.txt", "results/turn_means.csv", "tests/test_pipeline.py",
    "tools/release.py",
)

SENSITIVE = re.compile(
    r"sk-[A-Za-z0-9_-]{16,}|(?:gh[pousr]_|github_pat_)[A-Za-z0-9_]{20,}|"
    r"-----BEGIN [A-Z ]*PRIVATE KEY-----|\bBearer\s+[\w.=-]{14,}|"
    r"\b[\w.+-]+@[\w.-]+\.[a-zA-Z]{2,}|/(?:Users|home)/[^/\s]+/|[A-Z]:\\Users\\|"
    r"\b(?:[A-Z_]*API_KEY|PASSWORD|TOKEN)\s*[:=]\s*['\"]?[A-Za-z0-9_-]{12,}",
    re.IGNORECASE,
)


def check_aggregate(text):
    rows = list(csv.reader(io.StringIO(text)))
    expected = [(s, str(i)) for s in ("love", "quake") for i in range(1, 16)]
    if (len(rows) != 31 or rows[0] != ["scene", "round", "mean_mae"]
            or [tuple(row[:2]) for row in rows[1:]] != expected
            or any(len(row) != 3 or not re.fullmatch(r"(?:0\.\d{4}|1\.0000)", row[2])
                   for row in rows[1:])):
        raise ValueError("Only the 30 scene-level averages may be published")


def collect():
    public = {}
    for name in FILES:
        path = ROOT / name
        if not path.is_file() or path.resolve() != path:
            raise ValueError(f"Missing or redirected path: {name}")
        content = path.read_bytes()
        text = content.decode("utf-8")
        if SENSITIVE.search(text) or "\x00" in text:
            raise ValueError(f"Potential sensitive or binary content: {name}")
        if name.endswith(".csv"):
            check_aggregate(text)
        public[name] = content
    return public


def main():
    content = collect()
    out = ROOT / "dist"
    if out.is_symlink():
        raise ValueError("Refusing redirected output")
    out.mkdir(exist_ok=True)
    target = out / (NAME + ".zip")
    if target.is_symlink():
        raise ValueError("Refusing redirected archive")
    with zipfile.ZipFile(target, "w") as archive:
        for name, data in content.items():
            info = zipfile.ZipInfo(f"{NAME}/{name}")
            info.create_system = 3
            info.external_attr = 0o100644 << 16
            archive.writestr(info, data, compress_type=zipfile.ZIP_DEFLATED)
    print(f"Built dist/{target.name} from {len(content)} public files.")


if __name__ == "__main__":
    main()
