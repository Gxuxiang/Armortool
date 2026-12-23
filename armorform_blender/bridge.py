"""Blender-facing bridge: target snapshots, marks, materials, shell objects and timers."""

from __future__ import annotations

import json
import math
import hashlib
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import bpy
import numpy as np
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree

from . import core

STROKE_LIFT_M = core.STROKE_WIDTH_M * 0.5 * 0.95
MARK_RADIUS_M = core.STROKE_WIDTH_M * 0.5
ARMOR_COLLECTION = "ARMORFORM"
MARKS_COLLECTION = "ARMORFORM Marks"
SAMPLE_COLLECTION = "ARMORFORM Sample"
SAMPLE_ASSET = Path(__file__).resolve().parent / "assets" / "sample_mannequin.npz"
SAMPLE_COLOR = "#ff6048"
STROKE_PALETTE = ["#ff664f", "#ffb454", "#ff7f9e", "#6bcbff", "#9ddc76", "#cba5ff"]

VERSION = "0.1.0"


class ArmorBuildError(Exception):
    """User-facing build error."""


@dataclass
class TargetCache:
    scene_name: str
    object_name: str
    object_pointer: int
    positions: np.ndarray  # normalised working coords (X right, Y up, Z front)
    indices: np.ndarray
    normals: np.ndarray
    bvh: BVHTree
    scale: float  # 1.8 / source height (scene units -> working units)
    cx: float
    cy: float
    zmin: float
    height_world: float

    @property
    def world_per_unit(self) -> float:
        return self.height_world / 1.8

    @property
    def world_center(self) -> Vector:
        return Vector((self.cx, self.cy, self.zmin + self.height_world * 0.5))

    @property
    def world_height(self) -> float:
        return self.height_world

    @property
    def world_width(self) -> float:
        return float(self.positions[:, 0].max() - self.positions[:, 0].min()) * self.world_per_unit

    def work_to_world_array(self, pts: np.ndarray) -> np.ndarray:
        w = self.world_per_unit
        out = np.empty((len(pts), 3), dtype=np.float64)
        out[:, 0] = pts[:, 0] * w + self.cx
        out[:, 1] = -pts[:, 2] * w + self.cy
        out[:, 2] = pts[:, 1] * w + self.zmin
        return out

    def world_to_work_vec(self, v: Vector) -> Vector:
        return Vector(((v.x - self.cx) * self.scale, (v.z - self.zmin) * self.scale, -(v.y - self.cy) * self.scale))

    def world_dir_to_work_vec(self, v: Vector) -> Vector:
        return Vector((v.x * self.scale, v.z * self.scale, -v.y * self.scale))

    def work_to_world_vec(self, v: Iterable[float]) -> Vector:
        w = self.world_per_unit
        return Vector((v[0] * w + self.cx, -v[2] * w + self.cy, v[1] * w + self.zmin))

    def raycast_work(self, origin: Iterable[float], direction: Iterable[float]):
        loc, nrm, idx, dist = self.bvh.ray_cast(Vector(origin), Vector(direction).normalized())
        if loc is None:
            return None
        return loc, nrm, idx, dist


# ---------------------------------------------------------------------------
# Target snapshot
# ---------------------------------------------------------------------------

_cache_key: tuple[str, int] | None = None
_cache: TargetCache | None = None
_region_cache: dict[str, Any] | None = None


def invalidate_cache() -> None:
    global _cache_key, _cache, _region_cache
    _cache_key = None
    _cache = None
    _region_cache = None


def _extract_world_mesh(obj: bpy.types.Object, depsgraph) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    ev = obj.evaluated_get(depsgraph)
    mesh = ev.to_mesh()
    try:
        if mesh is None or len(mesh.vertices) == 0 or len(mesh.polygons) == 0:
            raise ArmorBuildError("制作对象没有可用的几何表面。")
        co = np.empty(len(mesh.vertices) * 3, dtype=np.float64)
        mesh.vertices.foreach_get("co", co)
        co = co.reshape(-1, 3)
        mw = np.asarray(ev.matrix_world, dtype=np.float64)
        world = co @ mw[:3, :3].T + mw[:3, 3]
        mesh.calc_loop_triangles()
        tri = np.empty(len(mesh.loop_triangles) * 3, dtype=np.int64)
        mesh.loop_triangles.foreach_get("vertices", tri)
        tri = tri.reshape(-1, 3)
        if np.linalg.det(mw[:3, :3]) < 0:
            tri = tri[:, [0, 2, 1]]
        return world, tri.astype(np.int64), mw
    finally:
        ev.to_mesh_clear()


def build_target_cache(obj: bpy.types.Object, depsgraph, scene_name: str = "") -> TargetCache:
    if obj.type != "MESH":
        raise ArmorBuildError("制作对象必须是网格（Mesh）对象。")
    world, tri, _mw = _extract_world_mesh(obj, depsgraph)
    if not np.isfinite(world).all():
        raise ArmorBuildError("制作对象包含无效坐标，无法生成甲片。")
    mn = world.min(axis=0)
    mx = world.max(axis=0)
    height = float(mx[2] - mn[2])
    if height <= 1e-7:
        raise ArmorBuildError("制作对象高度为零，无法生成甲片。")

    s = 1.8 / height
    cx = float((mn[0] + mx[0]) * 0.5)
    cy = float((mn[1] + mx[1]) * 0.5)
    zmin = float(mn[2])
    # Normalised working coordinates, mirroring the web prototype.
    work = np.empty_like(world)
    work[:, 0] = (world[:, 0] - cx) * s
    work[:, 1] = (world[:, 2] - zmin) * s
    work[:, 2] = -(world[:, 1] - cy) * s

    # Weld coincident vertices (UV seams, split geometry) before topology work.
    q = np.round(work / 1e-5).astype(np.int64)
    _uniq, first, inverse = np.unique(q, axis=0, return_index=True, return_inverse=True)
    positions = work[first]
    indices = inverse[tri].astype(np.int64)
    a, b, c = indices[:, 0], indices[:, 1], indices[:, 2]
    indices = indices[(a != b) & (b != c) & (a != c)]
    if len(indices) == 0:
        raise ArmorBuildError("制作对象没有可用的三角面。")
    tri_pts = positions[indices]
    areas = np.linalg.norm(np.cross(tri_pts[:, 1] - tri_pts[:, 0], tri_pts[:, 2] - tri_pts[:, 0]), axis=1)
    indices = indices[areas > 1e-16].astype(np.int64)
    if len(indices) == 0:
        raise ArmorBuildError("制作对象没有有效的三角面。")

    normals = core.compute_vertex_normals(positions, indices)
    bvh = BVHTree.FromPolygons(positions.tolist(), indices.tolist(), all_triangles=True)
    return TargetCache(
        scene_name=scene_name,
        object_name=obj.name,
        object_pointer=obj.as_pointer(),
        positions=positions,
        indices=indices,
        normals=normals,
        bvh=bvh,
        scale=s,
        cx=cx,
        cy=cy,
        zmin=zmin,
        height_world=height,
    )


def get_target_cache(scene, rebuild: bool = False, depsgraph=None) -> TargetCache:
    global _cache, _cache_key
    settings = scene.armorform
    target = settings.target
    if target is None:
        raise ArmorBuildError("请先选择制作对象（角色素模网格）。")
    try:
        key = (scene.name, int(target.as_pointer()))
    except ReferenceError:
        raise ArmorBuildError("制作对象已不存在，请重新选择。")
    if not rebuild and _cache is not None and _cache_key == key:
        return _cache
    if depsgraph is None:
        depsgraph = bpy.context.evaluated_depsgraph_get()
    cache = build_target_cache(target, depsgraph, scene.name)
    _cache_key = key
    _cache = cache
    return cache


def is_target_sample(settings) -> bool:
    target = settings.target
    return bool(target is not None and target.get("armorform_sample") == "body")


# ---------------------------------------------------------------------------
# Scene data helpers
# ---------------------------------------------------------------------------


def ensure_collection(scene, name: str) -> bpy.types.Collection:
    col = bpy.data.collections.get(name)
    if col is None:
        col = bpy.data.collections.new(name)
    try:
        if col.name not in scene.collection.children:
            scene.collection.children.link(col)
    except Exception:
        # If the collection belongs to another hierarchy, make a local one.
        col = bpy.data.collections.new(f"{name} ({scene.name})")
        scene.collection.children.link(col)
    return col


def _remove_object(obj: bpy.types.Object) -> None:
    data = obj.data
    try:
        bpy.data.objects.remove(obj, do_unlink=True)
    except Exception:
        return
    if data is not None and getattr(data, "users", 0) == 0:
        try:
            if isinstance(data, bpy.types.Curve):
                bpy.data.curves.remove(data)
            elif isinstance(data, bpy.types.Mesh):
                bpy.data.meshes.remove(data)
        except Exception:
            pass


def get_armor_object(scene) -> bpy.types.Object | None:
    settings = scene.armorform
    obj = bpy.data.objects.get(settings.armor_name) if settings.armor_name else None
    if obj is not None and obj.get("armorform_generated"):
        return obj
    for candidate in scene.objects:
        if candidate.get("armorform_generated"):
            return candidate
    return None


def delete_armor(scene) -> None:
    obj = get_armor_object(scene)
    if obj is not None:
        _remove_object(obj)
    scene.armorform.armor_name = ""


def reset_status(settings) -> None:
    settings.last_ok = False
    settings.last_message = ""
    settings.last_triangles = 0
    settings.last_quads = 0
    settings.last_seconds = 0.0
    settings.last_loops = 0
    settings.last_clearance = 0.0
    settings.armor_stale = False


def reset_working_state(scene, clear_stats: bool = True) -> None:
    settings = scene.armorform
    settings.strokes.clear()
    settings.active_stroke_index = 0
    settings.seed_manual = False
    settings.seed_x = 0.0
    settings.seed_y = 0.0
    delete_armor(scene)
    invalidate_cache()
    if clear_stats:
        reset_status(settings)


def set_failure(scene, message: str) -> None:
    settings = scene.armorform
    delete_armor(scene)
    settings.last_ok = False
    settings.last_message = message
    settings.last_triangles = 0
    settings.last_quads = 0
    settings.last_seconds = 0.0
    settings.last_loops = 0
    settings.last_clearance = 0.0
    settings.armor_stale = False


def find_scene_for_settings(settings):
    for scene in bpy.data.scenes:
        try:
            if scene.armorform == settings:
                return scene
        except Exception:
            continue
    return None


def redraw_view3d(context=None) -> None:
    wm = getattr(bpy.context, "window_manager", None)
    if wm is None:
        return
    for window in wm.windows:
        for area in window.screen.areas:
            if area.type == "VIEW_3D":
                area.tag_redraw()


def _hex_to_rgb(hex_color: str) -> tuple[float, float, float]:
    h = hex_color.strip().lstrip("#")
    if len(h) == 3:
        h = "".join(c * 2 for c in h)
    return tuple(int(h[i : i + 2], 16) / 255.0 for i in (0, 2, 4))


def _srgb_to_linear(v: float) -> float:
    return v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4


def hex_to_linear(hex_color: str) -> tuple[float, float, float, float]:
    r, g, b = _hex_to_rgb(hex_color)
    return (_srgb_to_linear(r), _srgb_to_linear(g), _srgb_to_linear(b), 1.0)


def hex_to_srgb_rgba(hex_color: str) -> tuple[float, float, float, float]:
    r, g, b = _hex_to_rgb(hex_color)
    return (r, g, b, 1.0)


# ---------------------------------------------------------------------------
# Materials
# ---------------------------------------------------------------------------

ARMOR_MATERIALS: dict[str, dict[str, Any]] = {
    "bronze": {
        "label": "古铜",
        "outer_hex": "#9d7b54",
        "outer_metallic": 0.80,
        "outer_roughness": 0.42,
        "liner_hex": "#2d231a",
        "liner_roughness": 0.78,
    },
    "steel": {
        "label": "素钢",
        "outer_hex": "#8e999f",
        "outer_metallic": 0.84,
        "outer_roughness": 0.40,
        "liner_hex": "#2c3236",
        "liner_roughness": 0.72,
    },
    "obsidian": {
        "label": "玄铁",
        "outer_hex": "#46505b",
        "outer_metallic": 0.82,
        "outer_roughness": 0.40,
        "liner_hex": "#171a1e",
        "liner_roughness": 0.80,
    },
}


def _principled_material(
    name: str,
    hex_color: str,
    metallic: float,
    roughness: float,
    viewport_hex: str | None = None,
) -> bpy.types.Material:
    mat = bpy.data.materials.get(name)
    if mat is None:
        mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    bsdf = nt.nodes.get("Principled BSDF")
    if bsdf is None:
        nt.nodes.clear()
        out = nt.nodes.new("ShaderNodeOutputMaterial")
        bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
        nt.links.new(bsdf.outputs[0], out.inputs["Surface"])
    col = hex_to_linear(hex_color)
    bsdf.inputs["Base Color"].default_value = col
    bsdf.inputs["Metallic"].default_value = metallic
    bsdf.inputs["Roughness"].default_value = roughness
    mat.diffuse_color = hex_to_srgb_rgba(viewport_hex or hex_color)
    mat.metallic = metallic
    mat.roughness = roughness
    return mat


def get_armor_materials(material_key: str) -> tuple[bpy.types.Material, bpy.types.Material]:
    spec = ARMOR_MATERIALS.get(material_key, ARMOR_MATERIALS["bronze"])
    title = material_key.capitalize()
    outer = _principled_material(
        f"AF_{title}_Outer", spec["outer_hex"], spec["outer_metallic"], spec["outer_roughness"]
    )
    liner = _principled_material(f"AF_{title}_Liner", spec["liner_hex"], 0.25, spec["liner_roughness"])
    return outer, liner


def get_clay_material() -> bpy.types.Material:
    return _principled_material("AF_Clay", "#898680", 0.02, 0.78)


def get_dark_sample_material() -> bpy.types.Material:
    return _principled_material("AF_Sample_Eyes", "#2d2f31", 0.05, 0.45)


def get_mark_material(hex_color: str) -> bpy.types.Material:
    key = hex_color.strip().lstrip("#").upper()
    name = f"AF_Mark_{key}"
    mat = bpy.data.materials.get(name)
    if mat is None:
        mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    em = nt.nodes.new("ShaderNodeEmission")
    em.inputs["Color"].default_value = hex_to_linear(hex_color)
    em.inputs["Strength"].default_value = 1.8
    nt.links.new(em.outputs[0], out.inputs["Surface"])
    mat.diffuse_color = hex_to_srgb_rgba(hex_color)
    mat.roughness = 0.5
    mat.metallic = 0.0
    return mat


# ---------------------------------------------------------------------------
# Curves for opening marks
# ---------------------------------------------------------------------------


def set_curve_points(curve: bpy.types.Curve, world_points: np.ndarray) -> None:
    while len(curve.splines) > 0:
        curve.splines.remove(curve.splines[0])
    if len(world_points) == 0:
        curve.update_tag()
        return
    sp = curve.splines.new("POLY")
    sp.points.add(len(world_points) - 1)
    co = np.ones((len(world_points), 4), dtype=np.float32)
    co[:, :3] = world_points
    sp.points.foreach_set("co", co.ravel())
    curve.update_tag()


def set_bezier_curve(curve: bpy.types.Curve, world_segments: np.ndarray) -> None:
    """Replace a Curve's splines with one cubic Bézier spline (shape s,4,3)."""
    while len(curve.splines) > 0:
        curve.splines.remove(curve.splines[0])
    seg = np.asarray(world_segments, dtype=np.float64)
    if seg.ndim != 3 or seg.shape[1:] != (4, 3) or len(seg) == 0:
        curve.update_tag()
        return
    sp = curve.splines.new("BEZIER")
    sp.bezier_points.add(len(seg))
    sp.use_endpoint_u = True
    sp.resolution_u = 10
    knots = np.vstack([seg[0, 0][None, :], seg[:, 3]])
    hl = knots.copy()
    hr = knots.copy()
    hl[1:] = seg[:, 2]
    hr[:-1] = seg[:, 1]
    for i, bp in enumerate(sp.bezier_points):
        bp.handle_left_type = "FREE"
        bp.handle_right_type = "FREE"
        bp.co = Vector(knots[i])
        bp.handle_left = Vector(hl[i])
        bp.handle_right = Vector(hr[i])
    curve.update_tag()


def create_bezier_curve_object(
    collection: bpy.types.Collection,
    name: str,
    world_segments: np.ndarray,
    color_hex: str,
    radius_world: float,
) -> bpy.types.Object | None:
    if len(world_segments) == 0:
        return None
    cu = bpy.data.curves.new(name, "CURVE")
    cu.dimensions = "3D"
    cu.resolution_u = 1
    cu.bevel_depth = radius_world
    cu.bevel_resolution = 1
    cu.use_fill_caps = True
    set_bezier_curve(cu, world_segments)
    cu.materials.append(get_mark_material(color_hex))
    obj = bpy.data.objects.new(name, cu)
    collection.objects.link(obj)
    obj.hide_render = True
    obj.hide_select = True
    obj["armorform_mark"] = True
    obj["armorform_spline"] = "BEZIER"
    obj.color = hex_to_srgb_rgba(color_hex)
    return obj


def create_curve_object(
    collection: bpy.types.Collection,
    name: str,
    world_points: np.ndarray,
    color_hex: str,
    radius_world: float,
) -> bpy.types.Object | None:
    if len(world_points) < 2:
        return None
    cu = bpy.data.curves.new(name, "CURVE")
    cu.dimensions = "3D"
    cu.resolution_u = 1
    cu.bevel_depth = radius_world
    cu.bevel_resolution = 1
    cu.use_fill_caps = True
    set_curve_points(cu, world_points)
    cu.materials.append(get_mark_material(color_hex))
    obj = bpy.data.objects.new(name, cu)
    collection.objects.link(obj)
    obj.hide_render = True
    obj.hide_select = True
    obj["armorform_mark"] = True
    obj.color = hex_to_srgb_rgba(color_hex)
    return obj


def _clear_mark_collection(collection: bpy.types.Collection) -> None:
    for obj in list(collection.objects):
        _remove_object(obj)


def cut_plane_depths(cache: TargetCache) -> tuple[float, float]:
    """Working-space front/back extents for a cutting sheet through the target."""
    z_min = float(cache.positions[:, 2].min())
    z_max = float(cache.positions[:, 2].max())
    margin = max(0.18, (z_max - z_min) * 0.22 + 0.06)
    return z_max + margin, z_min - margin


def create_cut_outline(
    collection: bpy.types.Collection,
    name: str,
    cache: TargetCache,
    segments: np.ndarray,
    color: str,
    radius_world: float,
) -> None:
    """Visualise a Bézier cut as the outline of a sheet extruded through the target.

    The drawn line is extruded along the front view depth: its front and back edges
    plus two connectors read as a thin cutting plane in perspective, while in the
    front orthographic view they reduce to the line the user actually drew.
    """
    seg = np.asarray(segments, dtype=np.float64)
    if seg.ndim != 3 or seg.shape[1:] != (4, 2) or len(seg) == 0:
        return
    front_z, back_z = cut_plane_depths(cache)
    n_seg = len(seg)
    flat = seg.reshape(-1, 2)
    front_work = np.column_stack([flat, np.full(len(flat), front_z, dtype=np.float64)])
    back_work = np.column_stack([flat, np.full(len(flat), back_z, dtype=np.float64)])
    front_world = cache.work_to_world_array(front_work).reshape(n_seg, 4, 3)
    back_world = cache.work_to_world_array(back_work).reshape(n_seg, 4, 3)
    create_bezier_curve_object(collection, f"{name}_F", front_world, color, radius_world)
    create_bezier_curve_object(collection, f"{name}_B", back_world, color, radius_world * 0.62)
    for seg_index, point_index, tag in ((0, 0, "A"), (-1, 3, "B")):
        connector = np.vstack([front_world[seg_index, point_index], back_world[seg_index, point_index]])
        create_curve_object(collection, f"{name}_C{tag}", connector, color, radius_world * 0.46)


def stroke_bezier_segments(stroke) -> np.ndarray | None:
    """Read a stroke's cubic Bézier segments, fitting old polyline-only strokes lazily."""
    try:
        raw = json.loads(stroke.bezier_json) if stroke.bezier_json else None
        seg = np.asarray(raw, dtype=np.float64) if raw is not None else None
        if seg is not None and seg.ndim == 3 and seg.shape[1:] == (4, 2) and len(seg) > 0:
            return seg
    except Exception:
        pass
    try:
        pts = np.asarray(json.loads(stroke.points_json), dtype=np.float64)[:, :2]
    except Exception:
        return None
    seg = core.fit_bezier_curve(pts)
    if len(seg) == 0:
        return None
    stroke.bezier_json = json.dumps(
        np.round(seg, 7).tolist(), separators=(",", ":"), ensure_ascii=False
    )
    return seg


def rebuild_marks(scene, cache: TargetCache | None = None) -> None:
    settings = scene.armorform
    col = ensure_collection(scene, MARKS_COLLECTION)
    _clear_mark_collection(col)
    try:
        if cache is None:
            cache = get_target_cache(scene)
    except Exception:
        return
    radius = MARK_RADIUS_M * cache.world_per_unit
    for i, stroke in enumerate(settings.strokes):
        if not stroke.enabled:
            continue
        seg = stroke_bezier_segments(stroke)
        if seg is None:
            continue
        create_cut_outline(col, f"AF_Cut_{i:02d}", cache, seg, stroke.color, radius)


# ---------------------------------------------------------------------------
# Freehand cut strokes
# ---------------------------------------------------------------------------


def stroke_from_xy_path(cache: TargetCache, path: Iterable[Iterable[float]]) -> list[list[float]]:
    """Example cut strokes are plain 2D drafts; no surface hit is required anymore."""
    del cache  # kept in the signature for sample code readability
    return [[float(pair[0]), float(pair[1]), 0.0] for pair in path]


def next_stroke_name(settings) -> str:
    return f"切面 {len(settings.strokes) + 1:02d}"


def add_stroke(
    settings,
    name: str,
    color: str,
    points: Iterable[Iterable[float]],
    back_points: Iterable[Iterable[float]] | None = None,
    enabled: bool = True,
    bezier_segments: Iterable[Iterable[Iterable[float]]] | None = None,
):
    item = settings.strokes.add()
    item.name = name
    item.color = color
    item.enabled = enabled
    pts = [[round(float(v), 7) for v in p[:3]] for p in points]
    bts = [[round(float(v), 7) for v in p[:3]] for p in (back_points or [])]
    item.points_json = json.dumps(pts, separators=(",", ":"), ensure_ascii=False)
    item.back_points_json = json.dumps(bts, separators=(",", ":"), ensure_ascii=False)
    if bezier_segments is not None:
        seg = np.asarray(bezier_segments, dtype=np.float64)
        item.bezier_json = json.dumps(
            np.round(seg, 7).tolist(), separators=(",", ":"), ensure_ascii=False
        )
    settings.active_stroke_index = max(0, len(settings.strokes) - 1)
    return item


def add_bezier_stroke(settings, name: str, color: str, segments, enabled: bool = True):
    """Add a cut stroke from cubic Bézier controls; dense XY samples feed the solver."""
    seg = np.asarray(segments, dtype=np.float64)
    if seg.ndim != 3 or seg.shape[1:] != (4, 2) or len(seg) == 0:
        return None
    sampled = core.sample_bezier_segments(seg, samples_per_segment=5)
    pts = np.column_stack([sampled[:, 0], sampled[:, 1], np.zeros(len(sampled))])
    return add_stroke(settings, name, color, pts, [], enabled, bezier_segments=seg)


def openings_for_solver(settings) -> list[dict]:
    result = []
    for stroke in settings.strokes:
        try:
            pts = np.asarray(json.loads(stroke.points_json), dtype=np.float64)
        except Exception:
            continue
        result.append({"enabled": bool(stroke.enabled), "points": pts})
    return result


# ---------------------------------------------------------------------------
# Armour mesh creation and regeneration
# ---------------------------------------------------------------------------


def _apply_armor_mesh(scene, geo: core.ArmorGeometry, cache: TargetCache, settings) -> bpy.types.Object:
    world_verts = cache.work_to_world_array(geo.positions)
    mesh = bpy.data.meshes.new("AF_Armor_Mesh")
    mesh.from_pydata(world_verts.tolist(), [], [list(face) for face in geo.faces])
    mesh.update(calc_edges=True)
    mesh.validate(verbose=False)
    n_poly = len(mesh.polygons)
    if n_poly:
        mesh.polygons.foreach_set("use_smooth", np.ones(n_poly, dtype=bool))
        mesh.polygons.foreach_set("material_index", geo.material_indices.astype(np.int32))
    outer, liner = get_armor_materials(settings.material)
    mesh.materials.append(outer)
    mesh.materials.append(liner)
    mesh.update()

    obj = get_armor_object(scene)
    if obj is None:
        col = ensure_collection(scene, ARMOR_COLLECTION)
        obj = bpy.data.objects.new("ARMORFORM_Armor", mesh)
        col.objects.link(obj)
        obj["armorform_generated"] = True
    else:
        old_mesh = obj.data
        obj.data = mesh
        if old_mesh is not None and old_mesh.users == 0:
            bpy.data.meshes.remove(old_mesh)

    # Armor vertices are written in world space, so the object itself must stay at the
    # origin. This also repairs an armor object the user may have nudged before a rebuild.
    obj.matrix_world = Matrix.Identity(4)
    obj.name = obj.name or "ARMORFORM_Armor"
    obj["armorform_generated"] = True
    obj["armorform_generator"] = "ARMORFORM"
    obj["armorform_version"] = VERSION
    obj["armorform_target"] = cache.object_name
    obj["armorform_thickness_mm"] = round(float(settings.thickness_mm), 3)
    obj["armorform_fit"] = int(settings.fit)
    obj["armorform_smoothness"] = int(settings.smoothness)
    obj["armorform_material"] = settings.material
    obj["armorform_clearance_mm"] = round(geo.clearance_m * 1000.0, 3)
    obj["armorform_triangles"] = int(geo.triangles)
    obj["armorform_boundary_loops"] = int(geo.boundary_loops)
    obj["armorform_quads"] = int(geo.quads)
    obj["armorform_inner_surface"] = bool(geo.inner_surface)
    obj["armorform_rim_faces"] = bool(geo.rim_faces)

    settings.armor_name = obj.name
    settings.last_ok = True
    settings.last_message = ""
    settings.last_triangles = int(geo.triangles)
    settings.last_loops = int(geo.boundary_loops)
    settings.last_clearance = float(geo.clearance_m * 1000.0)
    settings.last_quads = int(geo.quads)
    settings.armor_stale = False
    return obj


def _region_surface_key(cache: TargetCache, settings) -> str:
    h = hashlib.sha1()
    h.update(b"armorform-retopo-surface-v1\0")
    h.update(cache.object_name.encode("utf-8"))
    h.update(str(len(cache.positions)).encode("ascii"))
    for stroke in settings.strokes:
        h.update(b"\x01" if stroke.enabled else b"\x00")
        h.update(stroke.points_json.encode("utf-8"))
    h.update(b"|seed|")
    h.update(b"1" if settings.seed_manual else b"0")
    h.update(("%.7f,%.7f" % (settings.seed_x, settings.seed_y)).encode("ascii"))
    h.update(b"|auto_extend|")
    h.update(b"1" if settings.auto_extend else b"0")
    return h.hexdigest()


def _get_region_surface(scene, cache: TargetCache, settings):
    """Solve the cut region and remesh it; cache for parameter-only rebuilds.

    Solving the region (silhouette rasterisation, flood fill, signed field) and the
    layered-grid resampling only depend on the cuts / seed / target, not on thickness,
    fit, smoothness, materials or shell options. Caching that base surface is what
    makes live parameter sliders responsive.
    """
    global _region_cache
    key = _region_surface_key(cache, settings)
    if _region_cache is not None and _region_cache.get("cache") is cache and _region_cache.get("key") == key:
        return _region_cache["surface"]
    openings = openings_for_solver(settings)
    seed = (settings.seed_x, settings.seed_y) if settings.seed_manual else None
    scalar, grid = core.solve_region(
        cache.positions,
        cache.indices,
        openings,
        seed=seed,
        auto_extend=bool(settings.auto_extend),
    )
    patch = core.clip_patch(cache.positions, cache.normals, cache.indices, scalar)
    if len(patch.indices) == 0:
        raise core.RegionError("没有甲面落在填充区域里。请调整开口或重新设置起点。")
    surface = core.retopologize_surface(patch, grid=grid)
    _region_cache = {"cache": cache, "key": key, "surface": surface}
    return surface


def regenerate_armor(scene, rebuild_target: bool = False, depsgraph=None, context=None) -> core.ArmorGeometry:
    settings = scene.armorform
    if settings.target is None:
        raise ArmorBuildError("请先选择制作对象（角色素模网格）。")
    if context is not None and depsgraph is None:
        depsgraph = context.evaluated_depsgraph_get()
    try:
        cache = get_target_cache(scene, rebuild=rebuild_target, depsgraph=depsgraph)
        t0 = time.perf_counter()
        surface = _get_region_surface(scene, cache, settings)
        clearance = core.clearance_for(settings.fit)
        thickness = max(0.001, float(settings.thickness_mm) / 1000.0)
        iterations = core.smooth_iterations_for(settings.smoothness)
        geo = core.build_armor_geometry(
            surface,
            clearance,
            thickness,
            iterations,
            inner_surface=bool(settings.inner_surface),
            rim_faces=bool(settings.rim_faces),
        )
        _apply_armor_mesh(scene, geo, cache, settings)
        settings.last_seconds = float(time.perf_counter() - t0)
    except core.RegionError as exc:
        raise ArmorBuildError(str(exc)) from exc
    return geo


def generate_and_handle(scene, rebuild_target: bool = True, context=None) -> tuple[bool, str]:
    try:
        geo = regenerate_armor(scene, rebuild_target=rebuild_target, context=context)
        return True, f"甲片已生成：{geo.triangles:,} 三角面，耗时 {scene.armorform.last_seconds:.2f} 秒"
    except (ArmorBuildError, core.RegionError) as exc:
        message = str(exc)
        set_failure(scene, message)
        return False, message


def refresh_existing_armor(scene, context=None) -> bool:
    settings = scene.armorform
    if get_armor_object(scene) is None:
        return False
    try:
        regenerate_armor(scene, rebuild_target=False, context=context)
        return True
    except (ArmorBuildError, core.RegionError) as exc:
        set_failure(scene, str(exc))
        return False


# ---------------------------------------------------------------------------
# Debounced live rebuild for slider updates
# ---------------------------------------------------------------------------

_rebuild_pending_scene: str | None = None
_rebuild_registered = False


def _run_debounced_rebuild():
    global _rebuild_registered, _rebuild_pending_scene
    _rebuild_registered = False
    name = _rebuild_pending_scene
    _rebuild_pending_scene = None
    scene = bpy.data.scenes.get(name) if name else None
    if scene is None or not hasattr(scene, "armorform"):
        return None
    settings = scene.armorform
    if settings.auto_update and get_armor_object(scene) is not None:
        refresh_existing_armor(scene)
        redraw_view3d()
    return None


def schedule_rebuild(settings) -> None:
    global _rebuild_registered, _rebuild_pending_scene
    if not settings.auto_update:
        return
    scene = find_scene_for_settings(settings)
    if scene is None or get_armor_object(scene) is None:
        return
    _rebuild_pending_scene = scene.name
    if not _rebuild_registered:
        try:
            bpy.app.timers.register(_run_debounced_rebuild, first_interval=0.10, persistent=False)
            _rebuild_registered = True
        except Exception:
            _rebuild_registered = False


def cancel_rebuild_timer() -> None:
    global _rebuild_registered, _rebuild_pending_scene
    if _rebuild_registered:
        try:
            bpy.app.timers.unregister(_run_debounced_rebuild)
        except Exception:
            pass
    _rebuild_registered = False
    _rebuild_pending_scene = None


# ---------------------------------------------------------------------------
# Sample scene integration
# ---------------------------------------------------------------------------


def create_sample_object(scene):
    """Return the sample body object from an existing sample or create it from the NPZ."""
    existing = next((o for o in scene.objects if o.get("armorform_sample") == "body"), None)
    if existing is not None:
        return existing
    with np.load(SAMPLE_ASSET) as data:
        body_pos = data["body_positions"].astype(np.float64)
        body_tri = data["body_triangles"].astype(np.int64)
        eye_pos = data["eye_positions"].astype(np.float64)
        eye_tri = data["eye_triangles"].astype(np.int64)
    col = ensure_collection(scene, SAMPLE_COLLECTION)
    body_mesh = bpy.data.meshes.new("AF_Mannequin_Body")
    body_mesh.from_pydata(body_pos.tolist(), [], body_tri.tolist())
    body_mesh.update(calc_edges=True)
    if len(body_mesh.polygons):
        body_mesh.polygons.foreach_set("use_smooth", np.ones(len(body_mesh.polygons), dtype=bool))
    body_mesh.materials.append(get_clay_material())
    body_mesh.update()
    body = bpy.data.objects.new("AF_Mannequin_Body", body_mesh)
    col.objects.link(body)
    body["armorform_sample"] = "body"
    body["armorform_sample_credit"] = "MakeHuman / anny CC0 base, baked for ARMORFORM"

    if len(eye_pos) and len(eye_tri):
        eye_mesh = bpy.data.meshes.new("AF_Mannequin_Eyes")
        eye_mesh.from_pydata(eye_pos.tolist(), [], eye_tri.tolist())
        eye_mesh.update(calc_edges=True)
        if len(eye_mesh.polygons):
            eye_mesh.polygons.foreach_set("use_smooth", np.ones(len(eye_mesh.polygons), dtype=bool))
        eye_mesh.materials.append(get_dark_sample_material())
        eye_mesh.update()
        eyes = bpy.data.objects.new("AF_Mannequin_Eyes", eye_mesh)
        col.objects.link(eyes)
        eyes["armorform_sample"] = "eyes"
    return body
