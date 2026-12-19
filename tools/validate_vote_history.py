#!/usr/bin/env python3
"""Validate the self-contained vote-history explainer and its evidence manifest."""
import argparse
import hashlib
import json
import re
import subprocess
import sys
import tempfile
from html.parser import HTMLParser
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HTML = ROOT / "docs/explainer/vote-history.html"
MANIFEST = ROOT / "docs/data/vote-history/measurements.json"


class Page(HTMLParser):
    def __init__(self):
        super().__init__()
        self.ids = []
        self.links = []
        self.scripts = []
        self.in_inline_script = False

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if "id" in attrs:
            self.ids.append(attrs["id"])
        if tag in ("a", "link") and attrs.get("href"):
            self.links.append(attrs["href"])
        if tag == "script" and "src" not in attrs:
            self.in_inline_script = True

    def handle_endtag(self, tag):
        if tag == "script":
            self.in_inline_script = False

    def handle_data(self, data):
        if self.in_inline_script:
            self.scripts.append(data)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence-root", type=Path,
                        help="optional parent used to verify every evidence/... source path and hash")
    args = parser.parse_args()
    page = Page()
    text = HTML.read_text()
    page.feed(text)
    if len(page.ids) != len(set(page.ids)):
        raise AssertionError("duplicate HTML ids")
    required_ids = {"baseRows", "walkRows", "treatRows", "prev", "next", "dots", "treatCaption", "themeBtn"}
    if not required_ids <= set(page.ids):
        raise AssertionError(f"missing interactive elements: {required_ids - set(page.ids)}")
    for link in page.links:
        if link.startswith(("http://", "https://", "#", "mailto:")):
            continue
        target = (HTML.parent / link.split("#")[0]).resolve()
        if not target.is_file():
            raise AssertionError(f"broken local link: {link}")
    data = json.loads(MANIFEST.read_text())
    census = data["deployed_census"]
    assert census["error_bits"] == 117 and census["dominant_transition_errors"] == 113
    assert census["other_errors"] == census["error_bits"] - census["dominant_transition_errors"]
    assert census["dominant_transition_rate"] == 113 / 59486767
    assert data["directed_predecessor_experiment"]["with_predecessor_failing_records"] == 36 * 32
    assert data["compact48"]["extra_acts_per_vote"] == 5 and data["compact48"]["extra_dq"] == 0
    assert data["compact48"]["tile532_baseline_slot1_priming_events"] == 257
    assert data["compact48"]["tile532_compact48_slot1_priming_events"] == 9
    assert data["compact48"]["tile532_baseline_post1_history_events_at_bit5868"] == 52
    assert data["compact48"]["tile532_compact48_post1_history_events_at_bit5868"] == 0
    assert data["priming_vote"]["tile532_baseline_slot1_priming_events"] == 257
    assert data["priming_vote"]["tile532_compact48_slot1_priming_events"] == 9
    assert data["priming_vote"]["single_vote_compatible_plus16_plane4"] == 10
    assert data["priming_vote"]["causation"].startswith("UNMEASURED")
    assert data["site_specificity"]["dominant_class_error_sites"] == 42
    assert data["site_specificity"]["same_columns_other_35_anchor_errors"] == 0
    assert data["site_specificity"]["mirror_prev11_current10_opportunities"] == 0
    assert data["anchor1540"]["plane5_compatible_positions"] == 245
    assert data["anchor1540"]["plane6_compatible_positions"] == 295
    assert data["anchor1540"]["census_physical_byte"] == 245
    assert not data["anchor1540"]["census_error_is_on_layer2_candidate_column"]
    assert not data["anchor1540"]["raw_failing_vote_capture"]
    for needle in ("113 / 117", "59,486,767", "291 failing runs in 800 untreated runs",
                   "all nine remaining compact48 events", "245 bit positions at plane 5", "295 at plane 6",
                   "42 bank/anchor/column sites", "The mirror case is untested", "Containment is not qualification",
                   "discarded bank-3 priming vote", "not proof of priming causation"):
        if needle not in text:
            raise AssertionError(f"page is missing scoped claim: {needle}")
    if args.evidence_root:
        checked = 0
        def walk(node):
            nonlocal checked
            if isinstance(node, dict):
                for key, value in node.items():
                    if key.endswith("_sha256"):
                        source_key = key[:-7]
                        source = node.get(source_key) or node.get(source_key + "_source")
                        if not isinstance(source, str) or not source.startswith("evidence/"):
                            raise AssertionError(f"hash without evidence path: {source_key}")
                        path = args.evidence_root / source
                        if not path.is_file() or sha256(path) != value:
                            raise AssertionError(f"source hash mismatch: {source}")
                        checked += 1
                    else:
                        walk(value)
            elif isinstance(node, list):
                for value in node:
                    walk(value)
        walk(data)
        if checked != 12:
            raise AssertionError(f"expected 12 source hashes, checked {checked}")
    with tempfile.TemporaryDirectory(prefix="vote_history_validate_") as tmp:
        script = Path(tmp) / "inline.js"
        script.write_text("".join(page.scripts))
        subprocess.run(["node", "--check", str(script)], check=True)
        env = dict(__import__("os").environ)
        env["VOTE_HISTORY_HTML"] = str(HTML)
        subprocess.run(["node", str(ROOT / "tools/validate_vote_history.js")], check=True, env=env)
    print(f"vote-history: PASS ids={len(page.ids)} links={len(page.links)} "
          f"manifest=consistent interactive=PASS evidence_hashes={'12' if args.evidence_root else 'not requested'}")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"vote-history: FAIL: {exc}", file=sys.stderr)
        raise
