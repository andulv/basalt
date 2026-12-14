#!/usr/bin/env python3
"""Check and summarize the bounded JSONL research trace. No external dependencies."""
import argparse
import collections
import gzip
import json
from pathlib import Path


def summarize(path):
    opener = gzip.open if str(path).endswith(".gz") else open
    kinds = collections.Counter()
    events = collections.Counter()
    pending = None
    complete = 0
    invalid = 0
    seq = 0
    errors = []
    geometry = None
    footer = None
    moves = collections.Counter()
    with opener(path, "rt", encoding="utf-8") as stream:
        for line_no, line in enumerate(stream, 1):
            try:
                e = json.loads(line)
            except (ValueError, UnicodeError) as exc:
                errors.append(f"line {line_no}: {exc}")
                break
            if e["seq"] != seq + 1:
                errors.append(f"line {line_no}: sequence gap {seq} -> {e['seq']}")
            seq = e["seq"]
            event = e["event"]
            events[event] += 1
            if event == "start":
                geometry = e
            elif event == "window_begin":
                if pending is not None:
                    invalid += 1
                pending = {"id": e["window"], "rows": sum(e["rows"]), "layers": set(),
                           "kinds": collections.Counter(), "bad": False}
            elif event == "demand":
                if pending is None or e["window"] != pending["id"]:
                    errors.append(f"line {line_no}: demand outside window")
                    continue
                layer = e["layer"]
                expected_k = geometry["top_k"] if geometry else e["k"]
                if (layer in pending["layers"] or e["rows"] != pending["rows"]
                        or e["k"] != expected_k
                        or len(e["ids"]) != e["rows"] * e["k"]
                        or len(e["kind"]) != len(e["ids"])
                        or (geometry and not 0 <= layer < geometry["layers"])):
                    pending["bad"] = True
                pending["layers"].add(layer)
                for expert, kind in zip(e["ids"], e["kind"]):
                    if expert >= 0:
                        if geometry and expert >= geometry["experts_per_layer"]:
                            pending["bad"] = True
                        pending["kinds"][kind] += 1
            elif event == "window_end":
                if (pending is not None and geometry and pending["id"] == e["window"]
                        and not pending["bad"] and e["ok"] and e["complete_routes"]
                        and len(pending["layers"]) == geometry["layers"]):
                    complete += 1
                    kinds.update(pending["kinds"])
                else:
                    invalid += 1
                pending = None
            elif event == "moves":
                phase = e["phase"]
                for item in e["moves"]:
                    if phase == "planned":
                        moves["planned"] += 1
                        moves["planned_in_bytes"] += item[3]
                        moves["planned_out_bytes"] += item[4]
                    elif phase in ("ready", "published_unsettled"):
                        moves[phase + ("_ok" if item[5] == 1 else "_failed")] += 1
            elif event == "end":
                footer = e
    if pending is not None:
        invalid += 1
    total = sum(kinds.values())
    if footer is None:
        errors.append("missing footer: file may still be open or truncated")
    elif footer["complete_windows"] != complete:
        errors.append("writer and reader complete-window counts differ")
    if geometry is None:
        errors.append("missing start event")
    if not complete:
        errors.append("no complete windows")
    return {"file": str(path), "events": dict(events), "complete_windows": complete,
            "incomplete_windows": invalid, "route_entries": total,
            "execution_kinds": {str(k): v for k, v in kinds.items()},
            "vram_hit_fraction": kinds[0] / total if total else None,
            "moves": dict(moves), "stop_reason": footer["reason"] if footer else None,
            "errors": errors}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trace", type=Path)
    args = parser.parse_args()
    result = summarize(args.trace)
    print(json.dumps(result, indent=2))
    raise SystemExit(1 if result["errors"] else 0)
