"""Integration tests of the real add-on inside background Blender."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import bpy
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import armorform_blender  # noqa: E402
from armorform_blender import bridge, core, samples  # noqa: E402

armorform_blender.register()
scene = bpy.context.scene
assert hasattr(scene, "armorform")
settings = scene.armorform
# Start from a clean scene; tests are run with --factory-startup.
body, cache, count, warnings = samples.load_sample(bpy.context)
assert count == 4 and not warnings, (count, warnings)
assert len(scene.armorform.strokes) == 4
for stroke in scene.armorform.strokes:
    seg = json.loads(stroke.bezier_json)
    assert len(seg) >= 1 and len(seg[0]) == 4
print("PASS bezier control points:", [(s.name, len(json.loads(s.bezier_json)), len(json.loads(s.points_json))) for s in scene.armorform.strokes])
print("PASS sample load:", count, "openings", [s.name for s in scene.armorform.strokes])

ok, msg = bridge.generate_and_handle(scene, rebuild_target=False, context=bpy.context)
assert ok, msg
armor = bridge.get_armor_object(scene)
assert armor is not None
assert 12000 < scene.armorform.last_triangles < 20000  # radial-wrapped quad mesh
assert scene.armorform.last_loops == 4
assert len(armor.data.materials) == 2 and armor.data.materials[0].name.startswith("AF_Bronze")
assert sum(len(p.vertices) - 2 for p in armor.data.polygons) == scene.armorform.last_triangles
assert sum(1 for p in armor.data.polygons if len(p.vertices) == 4) == scene.armorform.last_quads
assert scene.armorform.last_quads > 1000
assert armor.get("armorform_generator") == "ARMORFORM" and armor.get("armorform_target") == body.name
assert settings.last_quads / len(armor.data.polygons) > 0.9  # quad-dominant welded seam
assert settings.last_quads == sum(1 for p in armor.data.polygons if len(p.vertices) == 4)
cold_seconds = settings.last_seconds
print("PASS generate:", msg, "loops", scene.armorform.last_loops)

# Update parameters via Blender property assignment (the panel sliders use these paths).
settings.thickness_mm = 10.0
settings.fit = 50
settings.smoothness = 0
settings.material = "steel"
# Timers aren't guaranteed to run in a short background script, so generate explicitly.
ok, msg = bridge.generate_and_handle(scene, rebuild_target=False, context=bpy.context)
assert ok
assert abs(settings.last_clearance - 15.75) < 0.001
assert sum(len(p.vertices) - 2 for p in armor.data.polygons) == settings.last_triangles
assert armor.data.materials[0].name == "AF_Steel_Outer"
print("PASS parameters & material:", msg, "clearance", round(settings.last_clearance, 2))

# Repeated parameter rebuilds reuse the cut region / remeshed base surface.
settings.thickness_mm = 8.0
started = time.perf_counter()
ok, msg = bridge.generate_and_handle(scene, rebuild_target=False, context=bpy.context)
wall = time.perf_counter() - started
assert ok and settings.last_seconds < cold_seconds * 0.8, (cold_seconds, settings.last_seconds)
print("PASS cached parameter rebuild:", round(cold_seconds, 3), "->", round(settings.last_seconds, 3), "s wall", round(wall, 3))

# Independent shell options: outer only, two open surfaces, or closed two-wall shell.
settings.inner_surface = False
settings.rim_faces = True
ok, _msg = bridge.generate_and_handle(scene, rebuild_target=False, context=bpy.context)
assert ok and armor.get("armorform_inner_surface") is False
assert all(p.material_index == 0 for p in armor.data.polygons)
outer_only_quads = settings.last_quads
settings.inner_surface = True
settings.rim_faces = False
ok, _msg = bridge.generate_and_handle(scene, rebuild_target=False, context=bpy.context)
assert ok and armor.get("armorform_rim_faces") is False
open_two_quads = settings.last_quads
assert open_two_quads / len(armor.data.polygons) > 0.9
assert any(p.material_index == 1 for p in armor.data.polygons)
settings.rim_faces = True
ok, _msg = bridge.generate_and_handle(scene, rebuild_target=False, context=bpy.context)
assert ok and armor.get("armorform_rim_faces") is True
assert settings.last_quads > open_two_quads > outer_only_quads
print("PASS shell options: external/rim toggles", outer_only_quads, open_two_quads, settings.last_quads)

# Disabling one opening and re-enabling via operator keeps strokes and refreshes marks.
assert bpy.ops.armorform.stroke_toggle(index=3) == {"FINISHED"}
assert not settings.strokes[3].enabled
assert len(bpy.data.collections[bridge.MARKS_COLLECTION].objects) == 12  # 4 outline curves per cut plane
assert bpy.ops.armorform.stroke_toggle(index=3) == {"FINISHED"}
assert settings.strokes[3].enabled
assert len(bpy.data.collections[bridge.MARKS_COLLECTION].objects) == 16
print("PASS toggle opening")

# Delete / re-add, then reset seed.
assert bpy.ops.armorform.stroke_delete(index=3) == {"FINISHED"}
assert len(settings.strokes) == 3
settings.seed_manual = True
settings.seed_x = 0.0
settings.seed_y = 1.64
ok, msg = bridge.generate_and_handle(scene, rebuild_target=False, context=bpy.context)
assert ok, msg
assert settings.last_triangles > 8000 or settings.last_triangles != 0
assert bpy.ops.armorform.reset_seed() == {"FINISHED"}
assert not settings.seed_manual
print("PASS delete/reset seed")

# Reload sample resets strokes.
samples.load_sample(bpy.context)
assert len(settings.strokes) == 4
ok, msg = bridge.generate_and_handle(scene, rebuild_target=False, context=bpy.context)
assert ok
print("PASS reload sample")

# Export GLB using the add-on's export operator (execute path, filepath supplied).
out_glb = ROOT / "artifacts" / "test-export.glb"
out_glb.parent.mkdir(exist_ok=True)
if out_glb.exists():
    out_glb.unlink()
result = bpy.ops.armorform.export_armor("EXEC_DEFAULT", filepath=str(out_glb))
assert result == {"FINISHED"}, result
assert out_glb.exists() and out_glb.stat().st_size > 50000, out_glb
magic = out_glb.read_bytes()[:4]
assert magic == b"glTF", magic
print("PASS export GLB:", out_glb.stat().st_size, "bytes")

# Clear openings deletes armor and shows an actionable message.
assert bpy.ops.armorform.clear_openings() == {"FINISHED"}
assert len(settings.strokes) == 0
assert bridge.get_armor_object(scene) is None
assert "开口" in settings.last_message
print("PASS clear openings + failure message:", settings.last_message)

# Bézier cut pair (the modal adds the mirrored copy when symmetry is enabled).
seg = core.fit_bezier_curve([(0.12, 1.22), (0.16, 1.18), (0.22, 1.12), (0.24, 1.09)])
bridge.add_bezier_stroke(settings, "右测试切面", bridge.SAMPLE_COLOR, seg)
bridge.add_bezier_stroke(
    settings, "左测试切面", bridge.SAMPLE_COLOR, core.mirror_bezier_segments(seg)
)
assert len(settings.strokes) == 2
assert len(settings.strokes[0].bezier_json) > 20
right_controls = np.asarray(json.loads(settings.strokes[0].bezier_json))
left_controls = np.asarray(json.loads(settings.strokes[1].bezier_json))
assert np.allclose(left_controls[:, :, 0], -right_controls[:, :, 0], atol=1e-6)
ok, msg = bridge.generate_and_handle(scene, rebuild_target=False, context=bpy.context)
assert ok, msg
print("PASS mirror Bézier cuts:", settings.last_triangles, "tris")

# Delete sample objects to verify target invalidation is safe.
body = bpy.data.objects.get("AF_Mannequin_Body")
if body:
    bpy.data.objects.remove(body, do_unlink=True)
    bridge.invalidate_cache()
print("ALL ADDON INTEGRATION CHECKS PASSED")
