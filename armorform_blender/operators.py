"""Operators for the ARMORFORM add-on: sample, opening brush, generate and export."""

from __future__ import annotations

import math
import traceback

import bpy
import numpy as np
from bpy.props import IntProperty, StringProperty
from bpy.types import Operator
from bpy_extras.io_utils import ExportHelper
from bpy_extras.view3d_utils import region_2d_to_origin_3d
from mathutils import Vector

from . import bridge, core, samples


def _redraw(context):
    try:
        if context.area is not None:
            context.area.tag_redraw()
    except Exception:
        pass


def _refresh_after_stroke_edit(context, rebuild_target=False):
    """Rebuild mark curves and keep an existing plate in sync with the opening list."""
    scene = context.scene
    cache = None
    try:
        cache = bridge.get_target_cache(
            scene, rebuild=rebuild_target, depsgraph=context.evaluated_depsgraph_get()
        )
    except Exception:
        cache = None
    bridge.rebuild_marks(scene, cache)
    if bridge.get_armor_object(scene) is not None:
        bridge.refresh_existing_armor(scene, context=context)
    _redraw(context)


class ARMORFORM_OT_use_selected(Operator):
    bl_idname = "armorform.use_selected"
    bl_label = "使用选中网格"
    bl_description = "把当前选中的网格设为制作对象"
    bl_options = {"REGISTER"}

    @classmethod
    def poll(cls, context):
        obj = context.active_object
        return obj is not None and obj.type == "MESH"

    def execute(self, context):
        obj = context.active_object
        context.scene.armorform.target = obj
        self.report({"INFO"}, f"制作对象：{obj.name}")
        return {"FINISHED"}


class ARMORFORM_OT_load_sample(Operator):
    bl_idname = "armorform.load_sample"
    bl_label = "载入示例素模"
    bl_description = "在当前场景载入自带的 CC0 素模并填好四处示例开口"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        try:
            _body, _cache, count, warnings = samples.load_sample(context)
        except Exception as exc:
            traceback.print_exc()
            self.report({"ERROR"}, f"载入示例失败：{exc}")
            return {"CANCELLED"}
        if warnings:
            self.report({"WARNING"}, f"示例已载入，{len(warnings)} 条开口未命中；请检查素模。")
        else:
            self.report({"INFO"}, f"示例素模已载入，{count} 处示例开口")
        _redraw(context)
        return {"FINISHED"}


class ARMORFORM_OT_example_openings(Operator):
    bl_idname = "armorform.example_openings"
    bl_label = "示例切面"
    bl_description = "用四张示例切割面替换当前切割面（领口、左右袖窿、腰线）"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return bridge.is_target_sample(context.scene.armorform)

    def execute(self, context):
        scene = context.scene
        settings = scene.armorform
        try:
            cache = bridge.get_target_cache(scene, rebuild=True, depsgraph=context.evaluated_depsgraph_get())
        except Exception as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}
        settings.strokes.clear()
        settings.seed_manual = False
        added, warnings = samples.add_example_openings(scene, cache)
        settings.active_stroke_index = 0
        if bridge.get_armor_object(scene) is not None:
            bridge.refresh_existing_armor(scene, context=context)
        _redraw(context)
        self.report({"INFO"} if not warnings else {"WARNING"}, f"已载入 {added} 条示例开口")
        return {"FINISHED"}


class ARMORFORM_OT_clear_openings(Operator):
    bl_idname = "armorform.clear_openings"
    bl_label = "清空切割面"
    bl_description = "删除全部切割线"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return len(context.scene.armorform.strokes) > 0

    def execute(self, context):
        scene = context.scene
        settings = scene.armorform
        settings.strokes.clear()
        settings.active_stroke_index = 0
        settings.seed_manual = False
        if bridge.get_armor_object(scene) is not None:
            bridge.set_failure(scene, "先画出至少一条切割线（开口），再生成铠甲。")
        bridge.rebuild_marks(scene)
        _redraw(context)
        return {"FINISHED"}


def _stroke_index(settings, index: int) -> int | None:
    if len(settings.strokes) == 0:
        return None
    if index < 0:
        index = max(0, min(len(settings.strokes) - 1, settings.active_stroke_index))
    if index >= len(settings.strokes):
        return None
    return index


class ARMORFORM_OT_stroke_toggle(Operator):
    bl_idname = "armorform.stroke_toggle"
    bl_label = "启用或停用开口"
    bl_description = "停用后切割线仍保留，但不参与切割甲面"
    bl_options = {"REGISTER", "UNDO"}

    index: IntProperty(default=-1, options={"HIDDEN"})

    def execute(self, context):
        settings = context.scene.armorform
        idx = _stroke_index(settings, self.index)
        if idx is None:
            return {"CANCELLED"}
        settings.strokes[idx].enabled = not settings.strokes[idx].enabled
        _refresh_after_stroke_edit(context)
        return {"FINISHED"}


class ARMORFORM_OT_stroke_delete(Operator):
    bl_idname = "armorform.stroke_delete"
    bl_label = "删除开口"
    bl_description = "删除这一条切割线"
    bl_options = {"REGISTER", "UNDO"}

    index: IntProperty(default=-1, options={"HIDDEN"})

    def execute(self, context):
        settings = context.scene.armorform
        idx = _stroke_index(settings, self.index)
        if idx is None:
            return {"CANCELLED"}
        settings.strokes.remove(idx)
        settings.active_stroke_index = max(0, min(idx, len(settings.strokes) - 1))
        _refresh_after_stroke_edit(context)
        return {"FINISHED"}


class ARMORFORM_OT_reset_seed(Operator):
    bl_idname = "armorform.reset_seed"
    bl_label = "恢复自动起点"
    bl_description = "回到由切割面中心自动确定填充起点"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return context.scene.armorform.seed_manual

    def execute(self, context):
        settings = context.scene.armorform
        settings.seed_manual = False
        settings.seed_x = 0.0
        settings.seed_y = 0.0
        _refresh_after_stroke_edit(context)
        return {"FINISHED"}


class ARMORFORM_OT_reset_params(Operator):
    bl_idname = "armorform.reset_params"
    bl_label = "恢复默认参数"
    bl_description = "把厚度、贴合度、表面平滑度、材质与壳体选项恢复为默认值"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        settings = context.scene.armorform
        settings.thickness_mm = 6.0
        settings.fit = 84
        settings.smoothness = 52
        settings.material = "bronze"
        settings.auto_update = True
        settings.inner_surface = True
        settings.rim_faces = True
        if bridge.get_armor_object(context.scene) is not None:
            bridge.generate_and_handle(context.scene, rebuild_target=False, context=context)
        _redraw(context)
        return {"FINISHED"}


class ARMORFORM_OT_delete_armor(Operator):
    bl_idname = "armorform.delete_armor"
    bl_label = "删除甲片"
    bl_description = "删除自动生成的甲片对象，保留切割面与制作对象"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return bridge.get_armor_object(context.scene) is not None

    def execute(self, context):
        bridge.delete_armor(context.scene)
        bridge.reset_status(context.scene.armorform)
        bridge.redraw_view3d(context)
        _redraw(context)
        return {"FINISHED"}


class ARMORFORM_OT_generate_armor(Operator):
    bl_idname = "armorform.generate_armor"
    bl_label = "生成铠甲"
    bl_description = "根据开口围出的区域生成或实时更新闭合甲片"
    bl_options = {"REGISTER", "UNDO"}

    def execute(self, context):
        ok, message = bridge.generate_and_handle(context.scene, rebuild_target=True, context=context)
        bridge.redraw_view3d(context)
        _redraw(context)
        if ok:
            self.report({"INFO"}, message)
            return {"FINISHED"}
        # Failure is shown in the panel; also report it so it isn't silent in the status bar.
        self.report({"ERROR"}, message)
        return {"CANCELLED"}


class ARMORFORM_OT_export_armor(Operator, ExportHelper):
    bl_idname = "armorform.export_armor"
    bl_label = "导出甲片 GLB"
    bl_description = "只把自动生成的甲片导出为二进制 glTF（.glb）"
    bl_options = {"REGISTER"}

    filename_ext = ".glb"
    filter_glob: StringProperty(default="*.glb", options={"HIDDEN"})

    @classmethod
    def poll(cls, context):
        return bridge.get_armor_object(context.scene) is not None

    def invoke(self, context, event):
        if bridge.get_armor_object(context.scene) is None:
            self.report({"ERROR"}, "还没有生成可导出的甲片。")
            return {"CANCELLED"}
        if not self.filepath:
            self.filepath = "Armorform_Plate.glb"
        return ExportHelper.invoke(self, context, event)

    def execute(self, context):
        scene = context.scene
        armor = bridge.get_armor_object(scene)
        if armor is None:
            self.report({"ERROR"}, "还没有生成可导出的甲片。")
            return {"CANCELLED"}
        view_layer = context.view_layer
        previous_selection = [o for o in view_layer.objects if o.select_get()]
        previous_active = view_layer.objects.active
        was_hidden = False
        try:
            was_hidden = armor.hide_get()
        except Exception:
            pass
        try:
            for obj in previous_selection:
                obj.select_set(False)
            if was_hidden:
                armor.hide_set(False)
            armor.select_set(True)
            view_layer.objects.active = armor
            result = bpy.ops.export_scene.gltf(
                filepath=self.filepath,
                export_format="GLB",
                use_selection=True,
                export_apply=True,
            )
            if "FINISHED" not in result:
                self.report({"ERROR"}, "glTF 导出没有完成。")
                return {"CANCELLED"}
            self.report({"INFO"}, f"甲片已导出：{self.filepath}")
            return {"FINISHED"}
        except Exception as exc:
            traceback.print_exc()
            self.report({"ERROR"}, f"导出失败：{exc}")
            return {"CANCELLED"}
        finally:
            try:
                for obj in view_layer.objects:
                    obj.select_set(False)
                for obj in previous_selection:
                    if obj.name in view_layer.objects:
                        obj.select_set(True)
                view_layer.objects.active = previous_active
                if was_hidden and armor.name in bpy.data.objects:
                    armor.hide_set(True)
            except Exception:
                pass


class ARMORFORM_OT_draw_openings(Operator):
    bl_idname = "armorform.draw_openings"
    bl_label = "切面笔"
    bl_description = "在正视图画出切割线：每一笔沿视线方向生成切割面，不需要画在模型表面上"
    bl_options = {"REGISTER"}

    @classmethod
    def poll(cls, context):
        return bool(
            context.scene.armorform.target is not None
            and context.area is not None
            and context.area.type == "VIEW_3D"
            and context.region is not None
        )

    # -- setup / teardown --------------------------------------------------
    def invoke(self, context, event):
        scene = context.scene
        settings = scene.armorform
        if settings.target is None:
            self.report({"ERROR"}, "请先选择制作对象（角色素模网格）。")
            return {"CANCELLED"}
        try:
            cache = bridge.get_target_cache(
                scene, rebuild=True, depsgraph=context.evaluated_depsgraph_get()
            )
        except Exception as exc:
            self.report({"ERROR"}, str(exc))
            return {"CANCELLED"}

        self._scene_name = scene.name
        self._cache = cache
        self._area = context.area
        # Panel buttons are clicked in the UI sidebar, so context.region is that
        # narrow button region -- not the 3D viewport. Always keep the viewport
        # WINDOW region for mouse ray reconstruction and modal coordinates.
        self._region = next(
            (r for r in context.area.regions if r.type == "WINDOW"), context.region
        )
        self._rv3d = context.space_data.region_3d
        self._window = context.window
        self._preview = None
        self._mirror_preview = None
        self._points: list[Vector] = []
        self._drawing = False
        self._collection = bridge.ensure_collection(scene, bridge.MARKS_COLLECTION)
        self._cursor_set = False
        self._status_set = False
        self._armor_was_hidden = True
        self._armor_was_present = False

        armor = bridge.get_armor_object(scene)
        if armor is not None:
            self._armor_was_present = True
            try:
                self._armor_was_hidden = armor.hide_get()
            except Exception:
                self._armor_was_hidden = False
            if not self._armor_was_hidden:
                try:
                    armor.hide_set(True)
                except Exception:
                    pass

        samples.frame_front_view(context, cache)
        try:
            context.view_layer.update()
        except Exception:
            pass
        try:
            context.window.cursor_modal_set("CROSSHAIR")
            self._cursor_set = True
        except Exception:
            pass
        try:
            context.workspace.status_text_set(
                "甲构切面笔：左键画贝塞尔切割线 · Shift+左键 设起点 · Enter 完成 · Esc/右键 退出"
            )
            self._status_set = True
        except Exception:
            pass

        self._wm = context.window_manager
        self._wm.modal_handler_add(self)
        self._tag(context)
        return {"RUNNING_MODAL"}

    def _tag(self, context=None):
        try:
            self._area.tag_redraw()
        except Exception:
            pass
        try:
            if context is not None and context.area is not None:
                context.area.tag_redraw()
        except Exception:
            pass

    def _cleanup(self, context):
        self._drawing = False
        if self._preview is not None:
            bridge._remove_object(self._preview)
            self._preview = None
        if self._mirror_preview is not None:
            bridge._remove_object(self._mirror_preview)
            self._mirror_preview = None
        try:
            if self._cursor_set:
                context.window.cursor_modal_restore()
        except Exception:
            pass
        try:
            if self._status_set:
                context.workspace.status_text_set(None)
        except Exception:
            pass
        scene = bpy.data.scenes.get(self._scene_name)
        if scene is not None:
            armor = bridge.get_armor_object(scene)
            if armor is not None and self._armor_was_present and not self._armor_was_hidden:
                try:
                    armor.hide_set(False)
                except Exception:
                    pass
            try:
                bridge.redraw_view3d(context)
            except Exception:
                pass
        self._tag(context)

    def cancel(self, context):
        self._cleanup(context)
        return {"CANCELLED"}

    # -- screen-space sampling (no surface raycast) ------------------------
    def _screen_work_point(self, event) -> Vector | None:
        """Map any front-view pixel to the normalised X/Z drafting plane.

        The line lives in empty view space, so no mesh hit is needed. The projection
        is valid for the whole viewport, including the area around the silhouette.
        """
        coord = (event.mouse_region_x, event.mouse_region_y)
        origin = region_2d_to_origin_3d(self._region, self._rv3d, coord)
        if origin is None:
            return None
        cache = self._cache
        return Vector(
            (
                (origin.x - cache.cx) * cache.scale,
                (origin.z - cache.zmin) * cache.scale,
                0.0,
            )
        )

    def _push_point(self, point: Vector) -> bool:
        if self._points:
            last = self._points[-1]
            if (point.x - last.x) ** 2 + (point.y - last.y) ** 2 < 0.0035**2:
                return False
        self._points.append(Vector(point))
        self._update_preview()
        return True

    def _update_preview(self):
        scene = bpy.data.scenes.get(self._scene_name)
        if scene is None:
            return
        settings = scene.armorform
        color = bridge.STROKE_PALETTE[len(settings.strokes) % len(bridge.STROKE_PALETTE)]
        if len(self._points) < 2:
            for attr in ("_preview", "_mirror_preview"):
                obj = getattr(self, attr, None)
                if obj is not None:
                    bridge._remove_object(obj)
                    setattr(self, attr, None)
            return
        pts = np.asarray([(p.x, p.y) for p in self._points], dtype=np.float64)
        segments = core.fit_bezier_curve(pts)
        if len(segments) == 0:
            return
        radius = bridge.MARK_RADIUS_M * self._cache.world_per_unit
        world = self._bezier_world(segments)
        self._preview = self._set_bezier_preview(
            self._preview, "AF_Preview_Stroke", world, color, radius
        )
        mirror_is_distinct = float(np.max(np.abs(segments[:, :, 0]))) > 0.0015
        if settings.symmetry_x and mirror_is_distinct:
            mworld = self._bezier_world(core.mirror_bezier_segments(segments))
            self._mirror_preview = self._set_bezier_preview(
                self._mirror_preview, "AF_Preview_Mirror", mworld, color, radius * 0.86
            )
        elif self._mirror_preview is not None:
            bridge._remove_object(self._mirror_preview)
            self._mirror_preview = None
        self._tag()
        try:
            self._area.tag_redraw()
        except Exception:
            pass

    def _bezier_world(self, segments: np.ndarray) -> np.ndarray:
        """Put a normalised Bézier chain on the cutting sheet's front plane."""
        front_z, _back_z = bridge.cut_plane_depths(self._cache)
        seg = np.asarray(segments, dtype=np.float64)
        flat = seg.reshape(-1, 2)
        work = np.column_stack([flat, np.full(len(flat), front_z, dtype=np.float64)])
        return self._cache.work_to_world_array(work).reshape(len(seg), 4, 3)

    def _set_bezier_preview(self, obj, name: str, world: np.ndarray, color: str, radius: float):
        if obj is None or obj.name not in bpy.data.objects:
            return bridge.create_bezier_curve_object(
                self._collection, name, world, color, radius
            )
        bridge.set_bezier_curve(obj.data, world)
        return obj

    # -- gesture handling --------------------------------------------------
    def _start_stroke(self, point: Vector):
        self._points = [Vector(point)]
        self._drawing = True
        self._update_preview()

    def _finish_stroke(self, event, context):
        self._drawing = False
        if not self._points:
            return
        final = self._screen_work_point(event)
        last = self._points[-1]
        if final is not None and (final.x - last.x) ** 2 + (final.y - last.y) ** 2 >= 0.0025**2:
            self._points.append(Vector(final))
        pts = self._points[:]
        self._points = []
        for attr in ("_preview", "_mirror_preview"):
            obj = getattr(self, attr, None)
            if obj is not None:
                bridge._remove_object(obj)
                setattr(self, attr, None)
        if len(pts) < 2:
            self._tag(context)
            return
        segments = core.fit_bezier_curve(np.asarray([(p.x, p.y) for p in pts], dtype=np.float64))
        if len(segments) == 0:
            self._tag(context)
            return
        scene = bpy.data.scenes.get(self._scene_name)
        if scene is None:
            return
        settings = scene.armorform
        color = bridge.STROKE_PALETTE[len(settings.strokes) % len(bridge.STROKE_PALETTE)]
        bridge.add_bezier_stroke(
            settings, bridge.next_stroke_name(settings), color, segments, enabled=True
        )
        if settings.symmetry_x and float(np.max(np.abs(segments[:, :, 0]))) > 0.0015:
            bridge.add_bezier_stroke(
                settings,
                bridge.next_stroke_name(settings),
                color,
                core.mirror_bezier_segments(segments),
                enabled=True,
            )
        # Rebuild persistent mark curves, then keep an already generated plate in sync.
        bridge.rebuild_marks(scene, self._cache)
        if bridge.get_armor_object(scene) is not None:
            if not bridge.refresh_existing_armor(scene, context=context):
                # Keep the modal session alive; the failure message is in the panel.
                pass
            armor = bridge.get_armor_object(scene)
            if armor is not None:
                try:
                    armor.hide_set(True)
                except Exception:
                    pass
        self._tag(context)

    def modal(self, context, event):
        scene = bpy.data.scenes.get(self._scene_name)
        if scene is None:
            return {"CANCELLED"}

        if event.type in {"ESC", "RET", "NUMPAD_ENTER", "RIGHTMOUSE"} and event.value == "PRESS":
            self._cleanup(context)
            return {"FINISHED"}

        if event.type == "LEFTMOUSE":
            if event.value == "PRESS":
                point = self._screen_work_point(event)
                if point is None:
                    return {"RUNNING_MODAL"}
                if event.shift:
                    settings = scene.armorform
                    settings.seed_manual = True
                    settings.seed_x = float(point.x)
                    settings.seed_y = float(point.y)
                    if bridge.get_armor_object(scene) is not None:
                        bridge.refresh_existing_armor(scene, context=context)
                        armor = bridge.get_armor_object(scene)
                        if armor is not None:
                            try:
                                armor.hide_set(True)
                            except Exception:
                                pass
                    self._tag(context)
                else:
                    self._start_stroke(point)
                return {"RUNNING_MODAL"}
            if event.value == "RELEASE":
                if self._drawing:
                    self._finish_stroke(event, context)
                return {"RUNNING_MODAL"}

        if event.type == "MOUSEMOVE" and self._drawing:
            point = self._screen_work_point(event)
            if point is not None:
                self._push_point(point)
            return {"RUNNING_MODAL"}

        # Keep the view locked while the cut-plane brush is active: rotating the view
        # would change what "front-view cutting plane" means for later strokes.
        return {"RUNNING_MODAL"}


CLASSES = (
    ARMORFORM_OT_use_selected,
    ARMORFORM_OT_load_sample,
    ARMORFORM_OT_example_openings,
    ARMORFORM_OT_clear_openings,
    ARMORFORM_OT_stroke_toggle,
    ARMORFORM_OT_stroke_delete,
    ARMORFORM_OT_reset_seed,
    ARMORFORM_OT_reset_params,
    ARMORFORM_OT_generate_armor,
    ARMORFORM_OT_delete_armor,
    ARMORFORM_OT_export_armor,
    ARMORFORM_OT_draw_openings,
)


def register():
    for cls in CLASSES:
        bpy.utils.register_class(cls)


def unregister():
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)
