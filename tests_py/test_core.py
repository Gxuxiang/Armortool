"""Core geometry tests for the Blender add-on (run inside Blender for mathutils).

    blender --background --factory-startup --python tests_py/test_core.py
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from armorform_blender import core  # noqa: E402


def plane_patch(cols=6, rows=6, size=0.5):
    xs = np.linspace(-size / 2, size / 2, cols)
    ys = np.linspace(-size / 2, size / 2, rows)
    xx, yy = np.meshgrid(xs, ys)
    pos = np.column_stack([xx.ravel(), yy.ravel(), np.zeros(cols * rows)])
    idx = []
    for r in range(rows - 1):
        for c in range(cols - 1):
            i00 = r * cols + c
            i10 = i00 + 1
            i01 = i00 + cols
            i11 = i01 + 1
            idx.extend([(i00, i10, i11), (i00, i11, i01)])
    idx = np.asarray(idx, dtype=np.int64)
    nrm = core.compute_vertex_normals(pos, idx)
    return pos, nrm, idx


def bumpy_patch(cols=31, rows=31, size=0.6):
    xs = np.linspace(-size / 2, size / 2, cols)
    ys = np.linspace(-size / 2, size / 2, rows)
    xx, yy = np.meshgrid(xs, ys)
    rr = np.sqrt(xx * xx + yy * yy)
    zz = 0.038 * np.exp(-(xx * xx + yy * yy) / 0.012) - 0.014 * np.exp(
        -(((rr - 0.16) ** 2) / 0.002)
    )
    pos = np.column_stack([xx.ravel(), yy.ravel(), zz.ravel()])
    idx = []
    for r in range(rows - 1):
        for c in range(cols - 1):
            i00 = r * cols + c
            idx.extend([(i00, i00 + 1, i00 + cols + 1), (i00, i00 + cols + 1, i00 + cols)])
    idx = np.asarray(idx, dtype=np.int64)
    nrm = core.compute_vertex_normals(pos, idx)
    return pos, nrm, idx


def cylinder(radial=64, height=16, radius=0.4, y0=0.0, y1=1.6):
    pos = []
    idx = []
    for j in range(height + 1):
        y = y0 + (y1 - y0) * j / height
        for i in range(radial):
            a = i / radial * 2 * np.pi
            pos.append((radius * np.cos(a), y, radius * np.sin(a)))
    for j in range(height):
        for i in range(radial):
            i1 = (i + 1) % radial
            a = j * radial + i
            b = j * radial + i1
            c = (j + 1) * radial + i
            d = (j + 1) * radial + i1
            idx.append((a, c, d))
            idx.append((a, d, b))
    bottom_center = len(pos)
    pos.append((0.0, y0, 0.0))
    top_center = len(pos)
    pos.append((0.0, y1, 0.0))
    for i in range(radial):
        i1 = (i + 1) % radial
        idx.append((bottom_center, i, i1))
        idx.append((top_center, height * radial + i1, height * radial + i))
    pos = np.asarray(pos, dtype=np.float64)
    idx = np.asarray(idx, dtype=np.int64)
    return pos, idx


def horizontal_opening(y, ident):
    pts = [(x, y, 0.4) for x in np.linspace(-0.392, 0.392, 41)]
    return {"id": ident, "enabled": True, "points": pts}


class GeometryTests(unittest.TestCase):
    def test_normals_and_clip(self):
        pos, nrm, idx = plane_patch()
        self.assertTrue(np.allclose(nrm[:, 2], 1.0))
        # Keep the x <= 0 half-plane.
        scalar = -pos[:, 0]
        patch = core.clip_patch(pos, nrm, idx, scalar)
        self.assertGreater(len(patch.indices), 0)
        self.assertLessEqual(float(patch.positions[:, 0].max()), 1e-6)
        self.assertAlmostEqual(float(patch.positions[:, 0].min()), -0.25, places=6)

    def test_closed_shell_plane(self):
        pos, nrm, idx = plane_patch(6, 6, 0.5)
        patch = core.Patch(pos, nrm, idx)
        surface = core.resample_surface(patch, n_long=20)
        # The generated lattice is independent of the coarse 6x6 source patch.
        self.assertNotEqual(len(surface.positions), len(patch.positions))
        self.assertTrue(all(len(face) == 4 for face in surface.faces))
        self.assertEqual(surface.boundary_loops, 1)
        geo = core.build_armor_geometry(surface, 0.01, 0.01, 0)
        self.assertEqual(geo.quads, len(geo.faces))
        self.assertEqual(geo.boundary_edges, 0)
        self.assertEqual(geo.boundary_loops, 1)
        self.assertGreater(geo.volume_m3, 0.0023)
        self.assertLess(geo.volume_m3, 0.0027)
        self.assertAlmostEqual(float(geo.positions[:, 2].max()), 0.02, places=5)
        self.assertAlmostEqual(float(geo.positions[:, 2].min()), 0.01, places=5)

    def test_bumpy_relief_smoothing(self):
        pos, nrm, idx = bumpy_patch()
        patch = core.Patch(pos, nrm, idx)
        surface = core.resample_surface(patch, n_long=28)
        raw = core.build_armor_geometry(surface, 0.006, 0.006, 0)
        smooth = core.build_armor_geometry(surface, 0.006, 0.006, 45)
        self.assertLess(smooth.surface_area_m2, raw.surface_area_m2 * 0.998)
        self.assertGreater(smooth.volume_m3, 0.0)
        # Boundary vertices remain pinned to the exact raw offset.
        bverts = np.unique(surface.boundary_edges.reshape(-1))
        self.assertGreater(len(bverts), 0)
        self.assertTrue(np.allclose(smooth.positions[bverts], raw.positions[bverts], atol=1e-12))

    def test_shell_surface_toggles(self):
        pos, nrm, idx = plane_patch(8, 8, 0.5)
        surface = core.resample_surface(core.Patch(pos, nrm, idx), n_long=20)

        outer_only = core.build_armor_geometry(
            surface, 0.01, 0.02, 0, inner_surface=False, rim_faces=True
        )
        self.assertEqual(len(outer_only.positions), len(surface.positions))
        self.assertEqual(len(outer_only.faces), len(surface.faces))
        self.assertEqual(outer_only.boundary_edges, len(surface.boundary_edges))
        self.assertEqual(outer_only.volume_m3, 0.0)
        self.assertEqual(int(outer_only.material_indices.max()), 0)
        self.assertFalse(outer_only.rim_faces)  # ignored without inner surface

        two_open = core.build_armor_geometry(
            surface, 0.01, 0.02, 0, inner_surface=True, rim_faces=False
        )
        self.assertEqual(two_open.boundary_edges, len(surface.boundary_edges) * 2)
        self.assertEqual(two_open.volume_m3, 0.0)
        self.assertEqual(int((two_open.material_indices == 1).sum()), len(surface.faces))
        self.assertFalse(two_open.rim_faces)

        closed = core.build_armor_geometry(
            surface, 0.01, 0.02, 0, inner_surface=True, rim_faces=True
        )
        self.assertEqual(closed.boundary_edges, 0)
        self.assertGreater(closed.volume_m3, 0.0)
        self.assertTrue(closed.rim_faces)
        self.assertEqual(closed.vertices, len(surface.positions) * 2)

    def test_boundary_loop_count(self):
        # A square patch has one boundary loop; a ring with a hole has two.
        pos, nrm, idx = plane_patch(5, 5, 0.5)
        edges = core.extract_boundary_edges(idx, len(pos))
        self.assertEqual(core._count_boundary_loops(edges, len(pos)), 1)


class RegionTests(unittest.TestCase):
    def test_dilate(self):
        m = np.zeros((7, 9), dtype=np.uint8)
        m[3, 4] = 1
        g = core.dilate_mask(m, 2)
        self.assertEqual(int(g.sum()), 13)
        self.assertEqual(int(g[3, 6]), 1)
        self.assertEqual(int(g[1, 4]), 1)
        self.assertEqual(int(g[1, 1]), 0)

    def test_no_marks_error(self):
        pos, idx = cylinder()
        with self.assertRaises(core.RegionError) as ctx:
            core.solve_region(pos, idx, [])
        self.assertIn("开口", str(ctx.exception))

    def test_full_band_wraps_flanks_and_ends_in_two_cut_loops(self):
        pos, idx = cylinder()
        ops = [horizontal_opening(0.55, "waist"), horizontal_opening(1.3, "neck")]
        scalar, grid = core.solve_region(pos, idx, ops, seed=None)
        self.assertTrue(grid.seed_auto)
        self.assertGreater(grid.seed_y, 0.55)
        self.assertLess(grid.seed_y, 1.3)
        self.assertGreater(grid.area_m2, 0.55)
        self.assertLess(grid.area_m2, 0.72)
        nrm = core.compute_vertex_normals(pos, idx)
        patch = core.clip_patch(pos, nrm, idx, scalar)
        self.assertGreater(len(patch.indices), 500)
        min_z = float(patch.positions[:, 2].min())
        max_z = float(patch.positions[:, 2].max())
        self.assertLess(min_z, -0.35)
        self.assertGreater(max_z, 0.35)
        boundary = core.extract_boundary_edges(patch.indices, len(patch.positions))
        self.assertGreater(len(boundary), 80)
        for a, b in boundary:
            ym = (patch.positions[a, 1] + patch.positions[b, 1]) / 2.0
            # Near the silhouette the automatic end-seal can bend the cut contour a few
            # millimetres; it still belongs to the same two loop components.
            self.assertTrue(abs(ym - 0.55) < 0.04 or abs(ym - 1.3) < 0.04, f"unexpected boundary at y={ym}")
        self.assertEqual(core._count_boundary_loops(boundary, len(patch.positions)), 2)
        # With a RegionGrid the layered resampler knows which boundaries are cuts and
        # which belong to the natural silhouette.
        surface = core.resample_surface(patch, grid=grid)
        self.assertEqual(surface.boundary_loops, 2)
        quad_fraction = sum(1 for face in surface.faces if len(face) == 4) / len(surface.faces)
        self.assertGreater(quad_fraction, 0.95)
        geo = core.build_armor_geometry(surface, 0.005, 0.006, 18)
        self.assertGreater(geo.volume_m3, 0)
        self.assertEqual(geo.boundary_loops, 2)
        self.assertEqual(geo.boundary_edges, 0)

    def test_bezier_fit_sampling_and_mirror(self):
        straight = core.fit_bezier_curve([(0.0, 0.0), (0.1, 0.0), (0.4, 0.0)])
        self.assertGreater(len(straight), 1)
        sampled = core.sample_bezier_segments(straight, 5)
        self.assertTrue(np.allclose(sampled[[0, -1]], [(0.0, 0.0), (0.4, 0.0)]))
        self.assertTrue(np.allclose(sampled[:, 1], 0.0, atol=1e-9))
        curved = core.fit_bezier_curve(
            [(0.0, 0.0), (0.05, 0.1), (0.15, 0.13), (0.3, 0.02)]
        )
        cs = core.sample_bezier_segments(curved, 6)
        self.assertTrue(np.allclose(cs[[0, -1]], [(0.0, 0.0), (0.3, 0.02)]))
        self.assertGreater(float(cs[:, 1].max()), 0.05)
        mirrored = core.mirror_bezier_segments(curved)
        ms = core.sample_bezier_segments(mirrored, 6)
        self.assertTrue(np.allclose(ms[:, 0], -cs[:, 0]))
        self.assertTrue(np.allclose(ms[:, 1], cs[:, 1]))

    def test_manual_seed_selection_and_outside_error(self):
        pos, idx = cylinder()
        ops = [horizontal_opening(0.55, "waist"), horizontal_opening(1.3, "neck")]
        with self.assertRaises(core.RegionError) as ctx:
            core.solve_region(pos, idx, ops, seed=(5.0, 5.0))
        self.assertIn("起点", str(ctx.exception))
        scalar, grid = core.solve_region(pos, idx, ops, seed=(0.0, 0.3))
        self.assertFalse(grid.seed_auto)
        self.assertLess(grid.area_m2, 0.52)
        self.assertGreater(grid.area_m2, 0.35)

    def test_short_internal_stroke_becomes_a_pass_through_cut(self):
        """A freehand cut-plane stroke does not need to touch the silhouette itself."""
        pos, idx = cylinder()
        # Only 20 cm wide inside a 80 cm wide silhouette, like a short stroke drawn in
        # the middle of the blob from the sketch.
        short = {
            "id": "short",
            "enabled": True,
            "points": [(x, 1.0, 0.0) for x in np.linspace(-0.10, 0.10, 21)],
        }
        scalar, grid = core.solve_region(
            pos, idx, [short], seed=(0.0, 1.35), auto_extend=True
        )
        # Cut plane extends to the outline on both ends -> only the upper cap remains.
        self.assertLess(grid.area_m2, 0.7)
        self.assertGreater(grid.area_m2, 0.3)
        patch = core.clip_patch(pos, core.compute_vertex_normals(pos, idx), idx, scalar)
        self.assertGreater(len(patch.indices), 20)
        self.assertGreater(float(patch.positions[:, 1].min()), 0.92)
        # Without pass-through completion the short stroke is just a slit; flood fill
        # walks around its ends and the whole silhouette is selected.
        _scalar2, grid2 = core.solve_region(
            pos, idx, [short], seed=(0.0, 1.35), auto_extend=False
        )
        self.assertGreater(grid2.area_m2, 1.0)

    def test_radial_wrap_is_a_clean_closed_torso_grid(self):
        pos, idx = cylinder()
        ops = [horizontal_opening(0.55, "waist"), horizontal_opening(1.3, "neck")]
        scalar, grid = core.solve_region(pos, idx, ops, seed=None)
        nrm = core.compute_vertex_normals(pos, idx)
        patch = core.clip_patch(pos, nrm, idx, scalar)
        surface = core.retopologize_surface(patch, grid)
        # The radial wrap is accepted (not the layered fallback) when it preserves
        # both cut loops; its boundary is snapped to matching source loops.
        self.assertEqual(surface.boundary_loops, 2)
        self.assertTrue(all(len(face) == 4 for face in surface.faces))
        self.assertEqual(surface.silhouette_caps, 0)
        geo = core.build_armor_geometry(surface, 0.005, 0.006, 18)
        self.assertEqual(geo.boundary_edges, 0)
        self.assertEqual(geo.boundary_loops, 2)
        self.assertGreater(geo.volume_m3, 0.0)


if __name__ == "__main__":
    result = unittest.main(argv=[sys.argv[0]], verbosity=2, exit=False)
    if not result.result.wasSuccessful():
        raise SystemExit(1)
