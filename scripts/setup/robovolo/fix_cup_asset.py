#!/usr/bin/env python3
"""Fix the SimReady coffee cup for Isaac Lab 3: remove the nested rigid bodies so the asset is a single rigid body.

Run inside the Isaac container:  python.sh fix_cup_asset.py [--dry-run] <RoboLab>/assets/objects/simready/food_and_drink/coffee_cup_e01
"""
import sys
from pathlib import Path
from pxr import Usd, UsdPhysics

try:
    from pxr import PhysxSchema
except ImportError:
    PhysxSchema = None

dry = "--dry-run" in sys.argv
args = [a for a in sys.argv[1:] if not a.startswith("--")]
if not args:
    sys.exit(__doc__)
asset = Path(args[0])
payloads = asset / "source" / "payloads"
layers = [
    payloads / "base.usda",
    payloads / "instances.usda",
    payloads / "Physics" / "physics.usda",
    payloads / "Physics" / "physx.usda",
]
for layer in layers:
    if not layer.exists():
        continue
    stage = Usd.Stage.Open(str(layer))
    changed = []
    for prim in stage.TraverseAll():
        if prim.HasAPI(UsdPhysics.RigidBodyAPI):
            changed.append(f"RigidBodyAPI off {prim.GetPath()}")
            dry or prim.RemoveAPI(UsdPhysics.RigidBodyAPI)
        if PhysxSchema is not None and prim.HasAPI(PhysxSchema.PhysxRigidBodyAPI):
            changed.append(f"PhysxRigidBodyAPI off {prim.GetPath()}")
            dry or prim.RemoveAPI(PhysxSchema.PhysxRigidBodyAPI)
        if prim.HasAPI(UsdPhysics.MassAPI):
            changed.append(f"MassAPI off {prim.GetPath()}")
            dry or prim.RemoveAPI(UsdPhysics.MassAPI)
            for name in ("physics:mass", "physics:centerOfMass", "physics:diagonalInertia"):
                attr = prim.GetAttribute(name)
                if attr and attr.IsAuthored():
                    dry or attr.Clear()
        if (
            prim.GetTypeName() in ("PhysicsFixedJoint", "PhysicsJoint", "PhysicsRevoluteJoint", "PhysicsPrismaticJoint")
            and prim.IsActive()
        ):
            changed.append(f"joint deactivated {prim.GetPath()}")
            dry or prim.SetActive(False)
    print(f"{layer.relative_to(asset)}: {len(changed)} change(s)" + ("" if changed else " (nothing to do)"))
    for c in changed:
        print("   ", c)
    if changed and not dry:
        stage.GetRootLayer().Save()
wrapper = asset / f"{asset.name}.usda"
st = Usd.Stage.Open(str(wrapper))
rb = [p.GetPath().pathString for p in st.Traverse() if p.HasAPI(UsdPhysics.RigidBodyAPI)]
print("composed RigidBodyAPI prims", "(dry run, unchanged)" if dry else "after the patch", ":", rb)
