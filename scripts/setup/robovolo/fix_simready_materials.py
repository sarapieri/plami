#!/usr/bin/env python3
"""Fix the SimReady materials on Isaac Sim 6: point their MDL references back to the built-in OmniPBR module.

The asset download rewrites the references to a local copy whose imports are missing, so the materials render flat red.
Backups of every changed layer go to <assets_root>/../mdl_backup/.
usage: python3 fix_simready_materials.py [--dry-run] <RoboLab>/assets/objects/simready
"""
import re, shutil, sys
from pathlib import Path

dry = "--dry-run" in sys.argv
args = [a for a in sys.argv[1:] if not a.startswith("--")]
if not args:
    sys.exit(__doc__)
root = Path(args[0])
backup = root.parent / "mdl_backup"
pat = re.compile(r"@(?:\.\./|\./)?source_assets/(OmniPBR(?:_[A-Za-z]+)?)\.mdl@")
changed, assets = 0, set()
for layer in sorted(root.rglob("*.usda")):
    text = layer.read_text(errors="replace")
    new, n = pat.subn(lambda m: f"@{m.group(1)}.mdl@", text)
    if n == 0:
        continue
    asset = layer.relative_to(root).parts[1]
    assets.add(asset)
    changed += 1
    print(f"{'would change' if dry else 'changed'} {layer.relative_to(root)}: {n} reference(s) -> built-in OmniPBR")
    if not dry:
        dest = backup / asset / layer.name
        if not dest.exists():
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(layer, dest)
        layer.write_text(new, encoding="utf-8")
print(f"{'dry run: ' if dry else ''}{changed} layer(s) in {len(assets)} asset(s): {', '.join(sorted(assets))}")
