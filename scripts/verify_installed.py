"""Verify the add-on installed in Blender's user preferences (not the source tree)."""
from __future__ import annotations

import sys
from pathlib import Path

import bpy

print("VERIFY_BLENDER", bpy.app.version_string)
print("VERIFY_ENABLED", "armorform_blender" in bpy.context.preferences.addons)
import armorform_blender  # noqa: E402

print("VERIFY_MODULE", Path(armorform_blender.__file__).resolve())
assert "armorform_blender" in Path(armorform_blender.__file__).parts
scene = bpy.context.scene
print("VERIFY_PROP", hasattr(scene, "armorform"))
print("VERIFY_CUT_OPTION", hasattr(scene.armorform, "auto_extend"), scene.armorform.auto_extend)
assert hasattr(scene.armorform, "auto_extend") and scene.armorform.auto_extend
for option in ("symmetry_x", "inner_surface", "rim_faces"):
    print("VERIFY_OPTION", option, getattr(scene.armorform, option))
    assert hasattr(scene.armorform, option)
cube = bpy.data.objects.get("Cube")
body, cache, count, warnings = None, None, 0, None
bpy.ops.armorform.load_sample()
body = scene.armorform.target
print("VERIFY_SAMPLE", body.name if body else None, len(scene.armorform.strokes), "cube_hidden", cube.hide_get() if cube else None)
assert body is not None and len(scene.armorform.strokes) == 4
result = bpy.ops.armorform.generate_armor()
armor = bpy.data.objects.get(scene.armorform.armor_name)
print("VERIFY_GENERATE", result, scene.armorform.last_ok, scene.armorform.last_triangles, scene.armorform.last_loops, scene.armorform.last_seconds)
assert scene.armorform.last_ok and armor is not None
assert 12000 < scene.armorform.last_triangles < 20000 and scene.armorform.last_loops == 4
print("VERIFY_RETOPO", scene.armorform.last_quads, "quads", "bezier", len(scene.armorform.strokes[0].bezier_json))
assert scene.armorform.last_quads > 1000
assert scene.armorform.strokes[0].bezier_json.startswith("[[[")
print("VERIFY_MATERIALS", [m.name for m in armor.data.materials])
print("VERIFY_PASS")
