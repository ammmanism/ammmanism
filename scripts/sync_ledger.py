"""Sync the upstream OSS ledger block in README.md from the GitHub API.

The profile section is "Upstream Open-Source Contributions", so PRs in the
user's own repositories are excluded by default (pass --include-own to keep
them). Only the block between <!-- LEDGER:START --> and <!-- LEDGER:END -->
is rewritten; everything else is byte-preserved.

State mapping: merged -> "merged ✅", open -> "in review",
closed without merge -> "closed (feedback incorporated)".
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.parse
import urllib.request
from pathlib import Path

START = "<!-- LEDGER:START -->"
END = "<!-- LEDGER:END -->"
API = "https://api.github.com/search/issues"
USER = "ammmanism"


def fetch_prs(user: str, include_own: bool, token: str | None) -> list[dict]:
    query = f"author:{user} type:pr"
    if not include_own:
        query += f" -user:{user}"
    params = urllib.parse.urlencode(
        {"q": query, "per_page": 100, "sort": "created", "order": "desc"}
    )
    headers = {
        "Accept": "application/vnd.github+json",
        "User-Agent": "ammmanism-ledger-sync",
        "X-GitHub-Api-Version": "2022-11-28",
    }
    if token:
        headers["Authorization"] = f"Bearer {token}"
    request = urllib.request.Request(f"{API}?{params}", headers=headers)
    with urllib.request.urlopen(request, timeout=30) as response:
        payload = json.load(response)
    if "items" not in payload:
        raise SystemExit(f"unexpected API payload: {payload}")
    return payload["items"]


def status(item: dict) -> str:
    if (item.get("pull_request") or {}).get("merged_at"):
        return "merged ✅"
    if item["state"] == "open":
        return "in review"
    return "closed (feedback incorporated)"


def repo_name(item: dict) -> str:
    owner, repo = item["repository_url"].rsplit("/", 2)[-2:]
    return f"{owner}/{repo}"


def render(items: list[dict]) -> list[str]:
    rows = [
        "| Repository | PR | Subsystem & Invariant Fixed | Status |",
        "|---|---|---|---|",
    ]
    ordered = sorted(items, key=lambda i: (i["created_at"], i["number"]), reverse=True)
    for item in ordered:
        repo = repo_name(item)
        title = item["title"].replace("|", "\\|")
        rows.append(
            f"| [{repo}](https://github.com/{repo}) | "
            f"[#{item['number']}]({item['html_url']}) | {title} | {status(item)} |"
        )
    return rows


def rewrite(readme: str, block: list[str]) -> str:
    start = readme.find(START)
    end = readme.find(END)
    if start == -1 or end == -1 or end < start:
        raise SystemExit(f"missing or misordered markers: {START} / {END}")
    return (
        readme[: start + len(START)]
        + "\n"
        + "\n".join(block)
        + "\n"
        + readme[end:]
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--readme", type=Path, default=Path("README.md"))
    parser.add_argument(
        "--include-own",
        action="store_true",
        help="include PRs in the user's own repositories",
    )
    parser.add_argument(
        "--fixture",
        type=Path,
        help="read a saved API payload instead of calling GitHub",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="do not write; exit 1 if the block would change",
    )
    args = parser.parse_args()

    if args.fixture:
        items = json.loads(args.fixture.read_text(encoding="utf-8"))["items"]
    else:
        token = os.environ.get("GH_TOKEN") or os.environ.get("GITHUB_TOKEN")
        items = fetch_prs(USER, args.include_own, token)

    readme = args.readme.read_text(encoding="utf-8")
    updated = rewrite(readme, render(items))
    changed = updated != readme
    if changed and not args.check:
        args.readme.write_text(updated, encoding="utf-8")
    print(f"{'changed' if changed else 'unchanged'}: {args.readme}")
    return 1 if args.check and changed else 0


if __name__ == "__main__":
    sys.exit(main())
