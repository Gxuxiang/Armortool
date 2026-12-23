"""Bake the bundled sample mannequin from the CC0 MakeHuman/anny GLB.

Run inside Blender:

    blender --background --factory-startup --python scripts/build_sample.py

Output: armorform_blender/assets/sample_mannequin.npz

The baked coordinates are normalised Blender-world coordinates (x centred, feet at
z=0, height 1.8) so the add-on can create a clean sample object in any .blend file.
"""
from __future__ import annotations

import sys
from pathlib import Path

import bpy
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "public" / "sample" / "human-base.glb"
OUTPUT = ROOT / "armorform_blender" / "assets" / "sample_mannequin.npz"

# Must match SAMPLE_MORPH_PRESET in the web engine.
MORPHS = {
    "bodyMasculine": 1.0,
    "bodyMuscular": 0.4,
    "bodyThinner": 0.08,
    "chestWider": 0.2,
    "chestDeeper": 0.2,
    "chestVShape": 0.32,
    "chestPectorals": 0.5,
    "bustSmaller": 0.72,
    "shouldersWider": 0.48,
    "torsoLatsWider": 0.38,
    "waistNarrower": 0.22,
    "bellyToned": 0.42,
    "armsMuscular": 0.4,
    "neckThicker": 0.1,
    "thighsMuscular": 0.2,
    "calvesMuscular": 0.16,
}


def bake_object(obj, depsgraph):
    ob_eval = obj.evaluated_get(depsgraph)
    mesh = ob_eval.to_mesh()
    mw = np.asarray(ob_eval.matrix_world, dtype=np.float64)
    co = np.empty(len(mesh.vertices) * 3, dtype=np.float64)
    mesh.vertices.foreach_get("co", co)
    co = co.reshape(-1, 3) @ mw[:3, :3].T + mw[:3, 3]
    mesh.calc_loop_triangles()
    tri = np.empty(len(mesh.loop_triangles) * 3, dtype=np.int32)
    mesh.loop_triangles.foreach_get("vertices", tri)
    tri = tri.reshape(-1, 3).astype(np.int64)
    ob_eval.to_mesh_clear()
    if np.linalg.det(mw[:3, :3]) < 0:
        tri = tri[:, [0, 2, 1]]
    return co, tri


def weld(co, tri, eps=1e-5):
    q = np.round(co / eps).astype(np.int64)
    _u, first, inverse = np.unique(q, axis=0, return_index=True, return_inverse=True)
    out_pos = co[first]
    out_tri = inverse[tri]
    ok = (out_tri[:, 0] != out_tri[:, 1]) & (out_tri[:, 1] != out_tri[:, 2]) & (out_tri[:, 0] != out_tri[:, 2])
    return out_pos, out_tri[ok]


def main():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=str(SOURCE))
    depsgraph = bpy.context.evaluated_depsgraph_get()
    body = bpy.data.objects.get("Body")
    eyes = bpy.data.objects.get("Eyes")
    if body is None:
        raise RuntimeError("Body object missing from source GLB")
    if body.data.shape_keys:
        blocks = body.data.shape_keys.key_blocks
        for name, value in MORPHS.items():
            if name in blocks:
                blocks[name].value = value
            else:
                print("Missing morph", name)
        body.data.update_tag()
        body.data.shape_keys.update_tag()
    bpy.context.view_layer.update()
    depsgraph = bpy.context.evaluated_depsgraph_get()

    body_co, body_tri = bake_object(body, depsgraph)
    eye_co, eye_tri = bake_object(eyes, depsgraph) if eyes is not None else (np.zeros((0, 3)), np.zeros((0, 3), dtype=np.int64))

    # Normalise the body to 1.8 m tall, x centred, feet on z=0.
    mn = body_co.min(axis=0)
    mx = body_co.max(axis=0)
    height = mx[2] - mn[2]
    scale = 1.8 / height
    cx = (mn[0] + mx[0]) * 0.5
    cy = (mn[1] + mx[1]) * 0.5

    def normalise(p):
        out = p.copy()
        out[:, 0] = (p[:, 0] - cx) * scale
        out[:, 1] = (p[:, 1] - cy) * scale
        out[:, 2] = (p[:, 2] - mn[2]) * scale
        return out

    body_world = normalise(body_co)
    eye_world = normalise(eye_co)
    body_world, body_tri = weld(body_world, body_tri)
    eye_world, eye_tri = weld(eye_world, eye_tri)

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        OUTPUT,
        body_positions=body_world.astype(np.float32),
        body_triangles=body_tri.astype(np.int32),
        eye_positions=(eye_world if len(eye_world) else np.zeros((0, 3), dtype=np.float32)).astype(np.float32),
        eye_triangles=(eye_tri if len(eye_tri) else np.zeros((0, 3), dtype=np.int32)).astype(np.int32),
    )
    print("SAMPLE", OUTPUT, "bytes", OUTPUT.stat().st_size, "body", body_world.shape, len(body_tri), "eyes", eye_world.shape, len(eye_tri))
    print("BOUNDS", body_world.min(axis=0), body_world.max(axis=0))
    print("WORKING", "height", 1.8, "x", body_world[:, 0].min(), body_world[:, 0].max())


if __name__ == "__main__":
    main()
