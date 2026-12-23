"""Quick Workbench preview render of a saved ARMORFORM scene (for visual checks)."""
from __future__ import annotations

import math
import sys
from pathlib import Path

import bpy
from mathutils import Vector

ROOT = Path(__file__).resolve().parents[1]
args = sys.argv[sys.argv.index("--") + 1 :] if "--" in sys.argv else []
blend_path = Path(args[0]) if len(args) > 0 else ROOT / "artifacts" / "sample-armor.blend"
out_front = Path(args[1]) if len(args) > 1 else ROOT / "artifacts" / "render-front.png"
out_quarter = Path(args[2]) if len(args) > 2 else ROOT / "artifacts" / "render-threequarter.png"

bpy.ops.wm.open_mainfile(filepath=str(blend_path))
scene = bpy.context.scene
for obj in list(bpy.data.objects):
    if obj.name in {"Cube", "Light", "Camera"}:
        bpy.data.objects.remove(obj, do_unlink=True)

scene.render.engine = "BLENDER_WORKBENCH"
scene.render.resolution_x = 1000
scene.render.resolution_y = 1000
scene.render.resolution_percentage = 100
scene.render.image_settings.file_format = "PNG"
scene.view_settings.view_transform = "Standard"
shading = scene.display.shading
shading.light = "STUDIO"
shading.color_type = "MATERIAL"
shading.show_shadows = True
shading.shadow_intensity = 0.22
shading.show_cavity = True
shading.cavity_type = "BOTH"
shading.show_specular_highlight = True
try:
    shading.background_type = "VIEWPORT"
    shading.background_color = (0.065, 0.073, 0.082)
except Exception as exc:
    print("background setting:", exc)
try:
    scene.world.color = (0.015, 0.018, 0.021)
except Exception:
    pass

cam_data = bpy.data.cameras.new("PreviewCamera")
cam = bpy.data.objects.new("PreviewCamera", cam_data)
scene.collection.objects.link(cam)
scene.camera = cam
cam_data.type = "ORTHO"
cam_data.ortho_scale = 2.08


def aim(cam_obj, location, target):
    cam_obj.location = location
    direction = Vector(target) - Vector(location)
    cam_obj.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()


aim(cam, (0, -6, 0.98), (0, 0, 0.98))
scene.render.filepath = str(out_front)
bpy.ops.render.render(write_still=True)
print("RENDERED", out_front)

aim(cam, (2.5, -5.4, 2.15), (0, 0, 0.97))
cam_data.ortho_scale = 2.2
scene.render.filepath = str(out_quarter)
bpy.ops.render.render(write_still=True)
print("RENDERED", out_quarter)
