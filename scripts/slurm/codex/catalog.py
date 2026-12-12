"""Codex's own model-catalog entry for one model, with the tools that no Codex setting removes taken out."""

import json, subprocess, sys

exe, slug = sys.argv[1], sys.argv[2]
cat = json.loads(
    subprocess.run([exe, "debug", "models"], stdout=subprocess.PIPE, universal_newlines=True, check=True).stdout
)
entry = [m for m in cat["models"] if m.get("slug") == slug]
if not entry:
    sys.exit(f"{slug} is not in the catalog of {exe}")
m = entry[0]
m["experimental_supported_tools"] = []
print(json.dumps({"models": [m]}))
