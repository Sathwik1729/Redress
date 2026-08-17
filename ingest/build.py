#!/usr/bin/env python3
"""Parse an eCFR part into JSONL nodes and print an ingest report.

    python build.py data/title-12-part-1006.xml --out out/

The report is the point. Silent ingestion is how a corpus ends up with a
thousand paragraphs whose citations are subtly wrong, which surfaces much later
as answers that cite the wrong provision. Every number below is a place that
can go wrong, printed whether or not anyone asks.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from ecfr.parse import INTERPRETATION, parse_part  # noqa: E402
from ecfr.supplement import parse_supplement, to_nodes  # noqa: E402
from ecfr.xref import ABSOLUTE, RELATIVE, STATUTORY  # noqa: E402


def _serialise(node) -> dict:
    data = asdict(node)
    data["path"] = list(node.path)
    data["xrefs"] = [asdict(ref) for ref in node.xrefs]
    data["token_estimate"] = node.token_estimate
    return data


def _bar(value: float, width: int = 24) -> str:
    filled = round(value * width)
    return "█" * filled + "·" * (width - filled)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("xml", type=Path)
    parser.add_argument("--out", type=Path, default=Path("out"))
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args()

    parsed = parse_part(args.xml)
    rule_nodes, root = parsed.nodes, parsed.root
    part = root.get("N") or "?"

    rule_index = {node.node_id: node for node in rule_nodes}
    comments, unparsed_anchors = parse_supplement(root, part=f"{part}.0")
    comment_nodes, orphans = to_nodes(comments, rule_index, part=part)

    all_nodes = rule_nodes + comment_nodes

    args.out.mkdir(parents=True, exist_ok=True)
    nodes_path = args.out / f"part-{part}-nodes.jsonl"
    with nodes_path.open("w") as handle:
        for node in all_nodes:
            handle.write(json.dumps(_serialise(node)) + "\n")

    xref_path = args.out / f"part-{part}-xrefs.jsonl"
    resolvable = unresolvable = 0
    with xref_path.open("w") as handle:
        for node in all_nodes:
            for ref in node.xrefs:
                target_exists = ref.target in rule_index
                if ref.kind in (ABSOLUTE, RELATIVE):
                    if target_exists:
                        resolvable += 1
                    else:
                        unresolvable += 1
                handle.write(
                    json.dumps(
                        {
                            "from": node.node_id,
                            "kind": ref.kind,
                            "target": ref.target,
                            "resolved": target_exists,
                            "raw": ref.raw,
                        }
                    )
                    + "\n"
                )

    if args.quiet:
        return 0

    depths = Counter(node.depth for node in rule_nodes)
    kinds = Counter(ref.kind for node in all_nodes for ref in node.xrefs)
    sections = sorted({node.section for node in rule_nodes}, key=_section_key)
    resolved_comments = sum(1 for c in comments if c.resolved)
    comment_rate = resolved_comments / len(comments) if comments else 1.0
    xref_total = resolvable + unresolvable
    xref_rate = resolvable / xref_total if xref_total else 1.0

    print(f"\n  eCFR ingest — Part {part}")
    print(f"  {'─' * 62}")
    print(f"  source            {args.xml}")
    print(f"  sections          {len(sections)}")
    print(f"  rule nodes        {len(rule_nodes)}")
    print(f"  comment nodes     {len(comment_nodes)}")
    print(f"  total indexed     {len(all_nodes)}")
    print(f"  est. tokens       {sum(n.token_estimate for n in all_nodes):,}")

    print(f"\n  depth distribution")
    for depth in sorted(depths):
        label = "section" if depth == 0 else f"level {depth}"
        print(f"    {label:<10} {depths[depth]:>4}  {_bar(depths[depth] / max(depths.values()))}")

    print(f"\n  linkage")
    if comments:
        print(f"    comments bound to a rule   {resolved_comments}/{len(comments)}"
              f"   {comment_rate:6.1%}  {_bar(comment_rate)}")
    else:
        # Distinguish "this part has no Official Interpretations" from
        # "the supplement parser found nothing", which 0/0 = 100% would hide.
        print(f"    comments bound to a rule   —        no Supplement I in this part")
    print(f"    internal xrefs resolved    {resolvable}/{xref_total}"
          f"   {xref_rate:6.1%}  {_bar(xref_rate)}")
    from collections import Counter as _Counter
    _dupes = {k: v for k, v in _Counter(n.node_id for n in all_nodes).items() if v > 1}
    print(f"    anchors unparsed           {len(unparsed_anchors)}")
    # A comment id must identify one provision. Where two comment blocks anchor
    # to the same paragraph and both number from 1, the id is ambiguous and the
    # extra rows are not citable -- reported here rather than silently colliding
    # in whatever store loads them next.
    print(f"    ambiguous comment ids      {len(_dupes)}"
          f"   ({sum(_dupes.values()) - len(_dupes)} non-citable rows)")
    print(f"    markers unplaced           {len(parsed.unresolved_markers)}")

    print(f"\n  cross-reference kinds")
    for kind in (ABSOLUTE, RELATIVE, STATUTORY):
        print(f"    {kind:<12} {kinds.get(kind, 0):>4}")

    if unparsed_anchors:
        print(f"\n  ⚠ unparsed commentary anchors")
        for heading in unparsed_anchors[:10]:
            print(f"    · {heading}")

    if orphans:
        print(f"\n  ⚠ comments whose target provision was not found ({len(orphans)})")
        for comment in orphans[:10]:
            print(f"    · {comment.comment_id:<24} anchor: {comment.raw_anchor}")

    print(f"\n  wrote  {nodes_path}")
    print(f"  wrote  {xref_path}\n")
    return 0


def _section_key(section: str) -> tuple:
    part, _, num = section.partition(".")
    return (int(part), int(num) if num.isdigit() else 0)


if __name__ == "__main__":
    raise SystemExit(main())
