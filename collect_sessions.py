#!/usr/bin/env python3
"""Collect the AI agent sessions that worked in your project into one ZIP.

Usage, from your project directory:

    python collect_sessions.py

It finds Claude Code, Codex and OpenCode sessions on this machine whose working
directory was your project directory (or a folder inside it) and writes them to
sessions.zip. Only text is included (binary files such as PDFs are left out),
and transcripts are not redacted, so check them for secrets such as
API keys before you submit.

It cannot see web chats (claude.ai, ChatGPT, ...) or other machines. Run it on
each machine your team used.

Requires only Python 3.9+.
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path


def cwd_of(record: dict):
    """The working directory a transcript record was written from, if it has one."""
    payload = record.get("payload")  # Codex wraps each record's content in a payload
    return record.get("cwd") or (
        payload.get("cwd") if isinstance(payload, dict) else None
    )


def worked_in(log: Path, project: Path) -> bool:
    with log.open(encoding="utf-8", errors="replace") as f:
        for line in f:
            if '"cwd"' not in line:
                continue
            record = json.loads(line)
            cwd = cwd_of(record) if isinstance(record, dict) else None
            if isinstance(cwd, str) and (
                Path(cwd) == project or project in Path(cwd).parents
            ):
                return True
    return False


def is_text(path: Path) -> bool:
    try:
        path.read_bytes().decode("utf-8")
    except UnicodeDecodeError:
        return False
    return True


def claude_code_sessions(project: Path) -> list:
    """[(file, name in the ZIP)] for each matching session log and its text side files."""
    root = (
        Path(os.environ.get("CLAUDE_CONFIG_DIR", Path.home() / ".claude")) / "projects"
    )
    files = []
    for log in sorted(root.glob("*/*.jsonl")):
        if not worked_in(log, project):
            continue
        # Subagent transcripts and large tool results live in a folder named after the session.
        # Tool results can be binary downloads such as PDFs, which are left out.
        side = [
            p
            for sub in ("subagents", "tool-results")
            for p in sorted((log.parent / log.stem / sub).rglob("*"))
            if p.is_file() and is_text(p)
        ]
        files += [
            (p, f"claude_code/{p.relative_to(root).as_posix()}") for p in [log] + side
        ]
    return files


def codex_sessions(project: Path) -> list:
    root = Path(os.environ.get("CODEX_HOME", Path.home() / ".codex")) / "sessions"
    return [
        (log, f"codex/{log.name}")
        for log in sorted(root.rglob("*.jsonl"))
        if worked_in(log, project)
    ]


def opencode_sessions(project: Path) -> list:
    """[(session id, exported JSON)] for the OpenCode sessions of this project."""
    if shutil.which("opencode") is None:
        return []

    def run(*args: str) -> str:
        return subprocess.run(
            ["opencode", "session", *args],
            cwd=project,
            check=True,
            capture_output=True,
            text=True,
        ).stdout

    listed = json.loads(run("list", "--format", "json", "--max-count", "10000"))
    return [(s["id"], run("export", s["id"])) for s in listed]


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "--project-dir",
        type=Path,
        default=Path.cwd(),
        help="the directory your sessions worked in (default: the current directory)",
    )
    ap.add_argument(
        "--out",
        type=Path,
        default=None,
        help="where to write the ZIP (default: <project-dir>/sessions.zip)",
    )
    args = ap.parse_args()
    project = args.project_dir.resolve()
    if not project.is_dir():
        sys.exit(f"{project} is not a directory.")
    out = (args.out or project / "sessions.zip").resolve()

    files = claude_code_sessions(project) + codex_sessions(project)
    exports = opencode_sessions(project)
    logs = [
        arc for _, arc in files if arc.endswith(".jsonl") and "/subagents/" not in arc
    ]
    if not (logs or exports):
        sys.exit(
            f"No Claude Code, Codex or OpenCode sessions found for {project}.\n"
            "If your sessions worked in another directory, pass --project-dir."
        )

    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for path, arc in files:
            z.write(path, arc)
        for sid, text in exports:
            z.writestr(f"opencode/{sid}.json", text)

    print(f"Sessions that worked in {project}:")
    for arc in logs:
        print(f"  {arc}")
    for sid, _ in exports:
        print(f"  opencode/{sid}.json")
    print(f"\nWrote {out} ({out.stat().st_size / 2**20:.1f} MB)")
    print("Check it for secrets such as API keys before you submit.")


if __name__ == "__main__":
    main()
