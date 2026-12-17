#!/usr/bin/env python3
"""Create isolated v0.8 test configs beside the live v2 config. No server changes."""
import argparse
import copy
import json
import os
from pathlib import Path
import shutil

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("source", type=Path, help="Live v2 config (read-only)")
p.add_argument("--profile", type=Path, help="Explicit Flash-Next initial expert profile to freeze")
p.add_argument("--resident-gib", type=int, default=48, help="Candidate RAM-expert cap, not a reservation")
p.add_argument("--port", type=int, default=9932)
args = p.parse_args()
if not 1 <= args.port <= 65535 or args.port == 9931 or args.resident_gib <= 0:
    p.error("Use a test port other than 9931 and a positive resident budget")
source = args.source.absolute()
raw = json.loads(source.read_text())
if raw.get("version", 2) != 2 or not isinstance(raw.get("models"), list):
    p.error("Expected a v2 router configuration")
def select(alias):
    entries = [m for m in raw["models"] if m.get("alias") == alias]
    if len(entries) != 1:
        p.error("Expected exactly one model with alias " + alias)
    return entries[0]

flash = select("qwen3.8-flash-next-iq3_s")
qwen4 = select("qwen4-35b-a3b-nvfp4")
if raw.get("server", {}).get("port") in (args.port, str(args.port)):
    p.error("Test port equals source config port")
# Keep configs beside the source so relative paths retain their original meaning.
root = source.parent
engine = raw.get("engine", {})
effective = dict(engine, **flash)
profile = args.profile
if profile is None:
    for key in ("expert-profile-save", "expert-profile"):
        if effective.get(key):
            candidate = root / Path(str(effective[key])).expanduser()
            if candidate.is_file():
                profile = candidate
                break
    if profile is None and (effective.get("expert-profile") or effective.get("expert-profile-save")):
        p.error("Configured profile not found; pass --profile with the actual starting profile")
out = root / "rtx5060-v080-test-data"
names = ("flash-auto", "flash-ram", "flash-decay98", "flash-swaps32", "qwen4-mtp8")
paths = {name: root / ("rtx5060-v080-" + name + ".json") for name in names}
if out.exists() or any(path.exists() for path in paths.values()):
    p.error("Test output already exists. Archive it or use a clean test directory; no files overwritten")
if profile is not None:
    profile = profile.expanduser().absolute()
    if not profile.is_file():
        p.error("Initial expert profile does not exist")
os.umask(0o077)
out.mkdir(mode=0o700)
if profile is not None:
    frozen = out / "flash-initial.prof"
    shutil.copyfile(profile, frozen)
    frozen.chmod(0o400)
else:
    frozen = None
    print("No explicit profile: use the same upstream bundled profile for every Flash-Next arm")

common = {"gpu": 0, "expert-cache": "auto", "kv-pool": True, "vision": "dynamic",
          "fit-max-tokens": True, "grammar": True, "conversation-cache-mib": 16384,
          "conversation-cache-slots": 6, "conversation-cache-min-tokens": 1024,
          "conversation-cache-disk-mib": 32768}
flash_settings = {"max-context": 262144, "max-running": 1, "kv": "k8v5", "spec": 4,
                  "resident-experts": True, "adapt-every": 1, "adapt-swaps": 96,
                  "adapt-decay": 0.85, "prefill": "auto", "prefill-cpu-share": 0.6,
                  "short-read": 64}
qwen4_settings = {"max-context": 524288, "max-running": 4, "kv": "int8", "spec": 8,
                  "drafter": "mtp", "ple-io": "direct", "ple-inflight": 256}
def make(name, selected, settings, changes):
    cfg = copy.deepcopy(raw)
    cfg["version"] = 2
    cfg["models"] = [copy.deepcopy(selected)]
    e = cfg.setdefault("engine", {})
    s = cfg.setdefault("server", {})
    m = cfg["models"][0]
    s.update({"host": "127.0.0.1", "port": args.port})
    for k in ("web-host", "web-port", "model-cache-mib", "max-loaded-models", "idle-unload"):
        s.pop(k, None)
    for obj in (e, m):
        # Avoid saving a learned profile over the production source.
        for k in ("sampling-log", "expert-profile-save", "expert-profile-save-every",
                  "resident-budget-gib", "vram-reserve-mib", "gpu-mode", "gpu-share",
                  "gpu-plan", "plan-reclaim-mib", "conversation-cache-dir"):
            obj.pop(k, None)
    m.update(common)
    m.update(settings)
    m.update(changes)
    cache = out / name / "conversations"
    cache.mkdir(parents=True)
    m["conversation-cache-dir"] = str(cache)
    if selected is flash:
        # Keep the same starting expert ranking even if a production profile is learned.
        if frozen is not None:
            e.pop("expert-profile", None)
            m["expert-profile"] = str(frozen)
        else:
            e.pop("expert-profile", None)
            m.pop("expert-profile", None)
    with paths[name].open("x") as f:
        json.dump(cfg, f, indent=2)
        f.write("\n")
    print(paths[name])

make("flash-auto", flash, flash_settings, {})
make("flash-ram", flash, flash_settings, {"resident-budget-gib": args.resident_gib})
make("flash-decay98", flash, flash_settings, {"resident-budget-gib": args.resident_gib, "adapt-decay": 0.98})
make("flash-swaps32", flash, flash_settings, {"resident-budget-gib": args.resident_gib, "adapt-decay": 0.98, "adapt-swaps": 32})
make("qwen4-mtp8", qwen4, qwen4_settings, {})
