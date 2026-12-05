import argparse
import datetime as dt
import json
import re
import sys
import time
import urllib.error
import urllib.robotparser
import urllib.request
from html.parser import HTMLParser
from pathlib import Path

from validate_dataset import unsafe_terms


ROOT = Path(__file__).resolve().parent
BASE_URL = "https://archive.pib.gov.in/newsite/PrintRelease.aspx?relid="
USER_AGENT = "defence-slm-dataset-research/1.0"
BLOCK_TAGS = {"br", "div", "h1", "h2", "h3", "h4", "li", "p", "table", "td", "tr"}


class PageText(HTMLParser):
    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts = []
        self.title_parts = []
        self.ignored = 0
        self.in_title = False

    def handle_starttag(self, tag, attrs):
        if tag in {"script", "style"}:
            self.ignored += 1
        if tag == "title":
            self.in_title = True
        if not self.ignored and tag in BLOCK_TAGS:
            self.parts.append(" ")

    def handle_endtag(self, tag):
        if tag in {"script", "style"} and self.ignored:
            self.ignored -= 1
        if tag == "title":
            self.in_title = False
        if not self.ignored and tag in BLOCK_TAGS:
            self.parts.append(" ")

    def handle_data(self, data):
        if self.in_title:
            self.title_parts.append(data)
        if not self.ignored:
            self.parts.append(data)


def compact(text):
    return re.sub(r"\s+", " ", text).strip()


def check_robots_policy(text, urls):
    if re.search(r"<!doctype|<html\b", text, re.IGNORECASE):
        raise ValueError("robots.txt returned an HTML page instead of a readable policy")
    agents = re.findall(r"(?im)^[ \t]*user-agent[ \t]*:[ \t]*([^#\r\n]*)", text)
    if len(agents) != 1 or not re.fullmatch(r"[A-Za-z_-]+|\*", agents[0].strip()):
        raise ValueError("robots.txt has unsupported or ambiguous user-agent groups")
    rules = [
        (kind.lower(), path.strip())
        for kind, path in re.findall(r"(?im)^[ \t]*(allow|disallow)[ \t]*:[ \t]*([^#\r\n]*)", text)
        if path.strip()
    ]
    if any(re.search(r"[*$%]", path) for _, path in rules):
        raise ValueError("robots.txt uses pattern or encoded rules this collector cannot safely interpret")
    allowed = [path for kind, path in rules if kind == "allow"]
    disallowed = [path for kind, path in rules if kind == "disallow"]
    if any(a.startswith(d) or d.startswith(a) for a in allowed for d in disallowed):
        raise ValueError("robots.txt uses overlapping rules this collector cannot safely interpret")
    policy = urllib.robotparser.RobotFileParser()
    policy.parse(text.splitlines())
    for url in urls:
        if not policy.can_fetch(USER_AGENT, url):
            raise ValueError(f"robots.txt disallows collection of {url}")


def verify_robots(specs):
    url = "https://archive.pib.gov.in/robots.txt"
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            data = response.read(1_000_001)
    except urllib.error.HTTPError as exc:
        if exc.code in (404, 410):
            return
        raise
    if len(data) > 1_000_000:
        raise ValueError("robots.txt exceeds the supported size")
    check_robots_policy(data.decode("utf-8-sig"), [BASE_URL + spec["source_id"].split("_", 1)[1] for spec in specs])


def fetch_source(spec):
    url = BASE_URL + spec["source_id"].split("_", 1)[1]
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=30) as response:
        page = response.read().decode("utf-8")
    parser = PageText()
    parser.feed(page)
    text = compact("".join(parser.parts))
    title = compact("".join(parser.title_parts))
    if "title_override" in spec:
        if spec["title_override"] not in text:
            raise ValueError(f"{spec['source_id']}: corrected title not found in the release")
        title = spec["title_override"]

    date_match = re.search(r"\b(\d{1,2}-[A-Za-z]+-\d{4})\s+\d{1,2}:\d{2}\s+IST\b", text)
    if not date_match:
        raise ValueError(f"{spec['source_id']}: publication date not found")
    published = dt.datetime.strptime(date_match.group(1), "%d-%B-%Y").date().isoformat()
    if published != spec["published"]:
        raise ValueError(f"{spec['source_id']}: expected date {spec['published']}, found {published}")

    spans = []
    for index, (start, end) in enumerate(spec["spans"]):
        start = compact(start)
        end = compact(end)
        first = text.find(start)
        last = text.find(end, first + len(start)) if first >= 0 else -1
        if first < 0 or last < 0:
            raise ValueError(
                f"{spec['source_id']} span {index}: anchor missing "
                f"(start={first >= 0}, end={last >= 0}); start={start!r}; end={end!r}"
            )
        span = text[first:last + len(end)]
        if len(span.split()) > 1800:
            raise ValueError(f"{spec['source_id']} span {index}: unexpectedly large excerpt")
        flags = unsafe_terms(span)
        if flags:
            raise ValueError(f"{spec['source_id']} span {index}: safety screening flagged {', '.join(flags)}")
        spans.append(span)

    return {
        "source_id": spec["source_id"],
        "title": title,
        "publisher": "Press Information Bureau, Government of India",
        "published": published,
        "accessed_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "url": url,
        "terms_url": "https://archive.pib.gov.in/newsite/terms.aspx",
        "split": spec["split"],
        "spans": spans,
        **({"summary_span": spec["summary_span"]} if "summary_span" in spec else {}),
    }


def main():
    parser = argparse.ArgumentParser(description="Fetch only reviewed PIB excerpt ranges.")
    parser.add_argument("--dry-run", action="store_true", help="Check sources without writing snapshots.")
    args = parser.parse_args()
    specs = json.loads((ROOT / "sources_catalog.json").read_text(encoding="utf-8"))
    try:
        verify_robots(specs)
    except (urllib.error.URLError, TimeoutError, UnicodeError, ValueError) as exc:
        print(f"ERROR: cannot verify source collection policy: {exc}; snapshot not changed.", file=sys.stderr)
        return 1
    sources = []
    errors = []
    for spec in specs:
        try:
            source = fetch_source(spec)
            sources.append(source)
            print(f"{source['source_id']}: {len(source['spans'])} spans; {source['title']}")
        except (urllib.error.URLError, TimeoutError, UnicodeError, ValueError) as exc:
            errors.append(str(exc))
            print(f"ERROR: {exc}", file=sys.stderr)
        time.sleep(0.35)
    if errors:
        print(f"Collection failed for {len(errors)} source(s); no snapshot written.", file=sys.stderr)
        return 1
    if not args.dry_run:
        output = ROOT / "source_texts.jsonl"
        output.write_text(
            "".join(json.dumps(source, ensure_ascii=False) + "\n" for source in sources),
            encoding="utf-8",
        )
        print(f"Wrote {len(sources)} attributed, selected source snapshots to {output.name}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
