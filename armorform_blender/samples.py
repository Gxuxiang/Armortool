"""Built-in CC0 sample mannequin and its four example openings."""

from __future__ import annotations

import math

import bpy
import numpy as np
from mathutils import Quaternion

from . import bridge, core

# Same front-elevation drafting paths as the web prototype, in normalised working metres.
NECK_PATH = [
    (-0.084 + 0.168 * i / 24, 1.533 + 0.007 * ((-0.084 + 0.168 * i / 24) / 0.084) ** 2)
    for i in range(25)
]
WAIST_PATH = [
    (-0.134 + 0.268 * i / 28, 1.074 - 0.005 * (1 - ((-0.134 + 0.268 * i / 28) / 0.134) ** 2))
    for i in range(29)
]


def _cubic(p0, p1, p2, p3, steps=24):
    out = []
    for i in range(steps + 1):
        t = i / steps
        u = 1.0 - t
        out.append(
            (
                u**3 * p0[0] + 3 * u * u * t * p1[0] + 3 * u * t * t * p2[0] + t**3 * p3[0],
                u**3 * p0[1] + 3 * u * u * t * p1[1] + 3 * u * t * t * p2[1] + t**3 * p3[1],
            )
        )
    return out


RIGHT_ARMHOLE_PATH = _cubic((0.264, 1.466), (0.267, 1.415), (0.226, 1.365), (0.199, 1.351), 24)
LEFT_ARMHOLE_PATH = [(-x, y) for x, y in RIGHT_ARMHOLE_PATH]


def sample_paths() -> list[tuple[str, list[tuple[float, float]]]]:
    return [
        ("领口", NECK_PATH),
        ("左袖窿", LEFT_ARMHOLE_PATH),
        ("右袖窿", RIGHT_ARMHOLE_PATH),
        ("腰线", WAIST_PATH),
    ]


def add_example_openings(scene, cache: bridge.TargetCache) -> tuple[int, list[str]]:
    settings = scene.armorform
    added = 0
    warnings: list[str] = []
    for label, path in sample_paths():
        segments = core.fit_bezier_curve(np.asarray(path, dtype=np.float64))
        if len(segments) == 0:
            warnings.append(f"{label} 切割线无效")
            continue
        if bridge.add_bezier_stroke(settings, label, bridge.SAMPLE_COLOR, segments, enabled=True) is not None:
            added += 1
    bridge.rebuild_marks(scene, cache)
    return added, warnings


def frame_front_view(context, cache: bridge.TargetCache) -> bool:
    """Put the viewport in an orthographic front view framed on the target."""
    try:
        if context is None or context.area is None or context.area.type != "VIEW_3D":
            return False
        space = context.space_data
        rv3d = space.region_3d
        if rv3d is None:
            return False
        rv3d.view_perspective = "ORTHO"
        rv3d.view_rotation = Quaternion((1.0, 0.0, 0.0), math.radians(90.0))
        rv3d.view_location = cache.world_center
        region = next(
            (r for r in context.area.regions if r.type == "WINDOW"), context.region
        )
        aspect = max(0.2, region.width / max(1, region.height))
        span = max(cache.height_world, cache.world_width / aspect) * 1.15
        rv3d.view_distance = span
        try:
            space.clip_end = max(space.clip_end, span * 6.0)
        except Exception:
            pass
        context.area.tag_redraw()
        return True
    except Exception:
        return False


def load_sample(context) -> tuple[bpy.types.Object, bridge.TargetCache, int, list[str]]:
    """Create/reuse the bundled sample and reset the add-on around it."""
    scene = context.scene
    settings = scene.armorform
    # On a factory-default startup file the 2 m Cube sits directly in front of the
    # sample. Hide only those untouched startup helpers (non-destructively); never touch
    # a scene that contains the user's own objects.
    existing_names = {obj.name for obj in scene.objects}
    if existing_names == {"Cube", "Light", "Camera"}:
        cube = bpy.data.objects.get("Cube")
        if cube is not None and cube.type == "MESH" and all(abs(d - 2.0) < 1e-3 for d in cube.dimensions):
            cube.hide_set(True)
        light = bpy.data.objects.get("Light")
        if light is not None:
            light.hide_set(True)
    body = bridge.create_sample_object(scene)
    # Assignment fires the target update callback (which clears old strokes and armour).
    settings.target = body
    bridge.reset_working_state(scene)
    cache = bridge.get_target_cache(scene, rebuild=True, depsgraph=context.evaluated_depsgraph_get())
    count, warnings = add_example_openings(scene, cache)
    settings.active_stroke_index = 0
    frame_front_view(context, cache)
    bridge.redraw_view3d(context)
    return body, cache, count, warnings
