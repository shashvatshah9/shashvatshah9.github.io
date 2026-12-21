#!/usr/bin/env python3
"""Mirror Substack posts into _posts as link-out stubs.

Reads the Substack RSS feed and writes one small Markdown file per entry into
_posts/, so Substack writing shows up in the site's post listing alongside
native posts. The stub carries the title, date and excerpt; the full piece
stays on Substack and the listing title links straight there (minimal-mistakes
renders front-matter `link:` that way).

Standard library only, so it runs on a bare GitHub Actions runner.

Usage:
    python3 scripts/sync_substack.py [--feed URL] [--posts-dir DIR] [--dry-run]
"""

from __future__ import annotations

import argparse
import html
import os
import re
import sys
import unicodedata
import urllib.error
import urllib.request
import xml.etree.ElementTree as ET
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime

DEFAULT_FEED = "https://sss9772.substack.com/feed"
DEFAULT_POSTS_DIR = "_posts"
MARKER = "substack_sync: true"
EXCERPT_CHARS = 280
USER_AGENT = "jekyll-substack-sync/1.0 (+https://github.com/features/actions)"


def fetch(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=60) as resp:
        return resp.read()


def text_of(item: ET.Element, tag: str) -> str:
    node = item.find(tag)
    return (node.text or "").strip() if node is not None else ""


def strip_html(raw: str) -> str:
    """Flatten feed HTML to a single line of readable text."""
    text = re.sub(r"(?is)<(script|style).*?</\1>", " ", raw)
    text = re.sub(r"(?s)<[^>]+>", " ", text)
    text = html.unescape(text)
    return re.sub(r"\s+", " ", text).strip()


def slugify(title: str) -> str:
    norm = unicodedata.normalize("NFKD", title)
    ascii_only = norm.encode("ascii", "ignore").decode("ascii").lower()
    slug = re.sub(r"[^a-z0-9]+", "-", ascii_only).strip("-")
    return (slug[:70].rstrip("-")) or "substack-post"


def yaml_quote(value: str) -> str:
    return '"' + value.replace("\\", "\\\\").replace('"', '\\"') + '"'


def truncate(text: str, limit: int = EXCERPT_CHARS) -> str:
    if len(text) <= limit:
        return text
    cut = text[:limit]
    space = cut.rfind(" ")
    if space > limit * 0.6:
        cut = cut[:space]
    return cut.rstrip(" .,;:—-") + "…"


def parse_date(raw: str) -> datetime:
    try:
        return parsedate_to_datetime(raw).astimezone(timezone.utc)
    except (TypeError, ValueError):
        return datetime.now(timezone.utc)


def existing_links(posts_dir: str) -> set[str]:
    """URLs already represented by a synced stub, so re-runs don't duplicate."""
    links: set[str] = set()
    if not os.path.isdir(posts_dir):
        return links
    for name in os.listdir(posts_dir):
        if not name.endswith((".md", ".markdown")):
            continue
        path = os.path.join(posts_dir, name)
        try:
            with open(path, encoding="utf-8") as fh:
                head = fh.read(2048)
        except OSError:
            continue
        if MARKER not in head:
            continue
        match = re.search(r'^link:\s*"?([^"\n]+)"?\s*$', head, re.MULTILINE)
        if match:
            links.add(match.group(1).strip())
    return links


def render(title: str, date: datetime, link: str, excerpt: str) -> str:
    body = excerpt or "Published on Substack."
    return (
        "---\n"
        "layout: single\n"
        f"title: {yaml_quote(title)}\n"
        f"date: {date.strftime('%Y-%m-%d %H:%M:%S %z')}\n"
        f"link: {yaml_quote(link)}\n"
        f"canonical_url: {yaml_quote(link)}\n"
        f"excerpt: {yaml_quote(excerpt)}\n"
        "categories:\n  - substack\n"
        "author_profile: true\n"
        f"{MARKER}\n"
        "---\n\n"
        f"{body}\n\n"
        f"[Read the full post on Substack →]({link})\n"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--feed", default=os.environ.get("SUBSTACK_FEED", DEFAULT_FEED))
    parser.add_argument("--posts-dir", default=DEFAULT_POSTS_DIR)
    parser.add_argument("--dry-run", action="store_true", help="report without writing")
    args = parser.parse_args()

    try:
        raw = fetch(args.feed)
    except (urllib.error.URLError, OSError) as exc:
        print(f"error: could not fetch {args.feed}: {exc}", file=sys.stderr)
        return 1

    try:
        root = ET.fromstring(raw)
    except ET.ParseError as exc:
        print(f"error: feed is not valid XML: {exc}", file=sys.stderr)
        return 1

    items = root.findall("./channel/item")
    if not items:
        print("no items in feed; nothing to do")
        return 0

    os.makedirs(args.posts_dir, exist_ok=True)
    seen = existing_links(args.posts_dir)
    written = 0

    for item in items:
        link = text_of(item, "link")
        title = text_of(item, "title")
        if not link or not title:
            continue
        if link in seen:
            continue

        date = parse_date(text_of(item, "pubDate"))
        description = text_of(item, "description")
        if not description:
            encoded = item.find("{http://purl.org/rss/1.0/modules/content/}encoded")
            description = (encoded.text or "") if encoded is not None else ""
        excerpt = truncate(strip_html(description))

        filename = f"{date.strftime('%Y-%m-%d')}-{slugify(title)}.md"
        path = os.path.join(args.posts_dir, filename)

        if args.dry_run:
            print(f"would write {path}  <- {link}")
        else:
            with open(path, "w", encoding="utf-8") as fh:
                fh.write(render(title, date, link, excerpt))
            print(f"wrote {path}")
        seen.add(link)
        written += 1

    print(f"{written} new post(s) from {len(items)} feed item(s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
