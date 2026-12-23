"""Property groups and update callbacks for the ARMORFORM add-on."""

from __future__ import annotations

import bpy
from bpy.props import (
    BoolProperty,
    CollectionProperty,
    EnumProperty,
    FloatProperty,
    IntProperty,
    PointerProperty,
    StringProperty,
)


def _on_target_changed(self, context):
    from . import bridge

    scene = bridge.find_scene_for_settings(self)
    if scene is not None:
        bridge.reset_working_state(scene)
        bridge.redraw_view3d(context)


def _on_param_changed(self, context):
    from . import bridge

    scene = bridge.find_scene_for_settings(self)
    if scene is None:
        return
    if bridge.get_armor_object(scene) is None:
        return
    if self.auto_update:
        bridge.schedule_rebuild(self)
    else:
        self.armor_stale = True
        bridge.redraw_view3d(context)


def _on_auto_update_changed(self, context):
    from . import bridge

    if not self.auto_update:
        return
    scene = bridge.find_scene_for_settings(self)
    if scene is not None and self.armor_stale and bridge.get_armor_object(scene) is not None:
        bridge.schedule_rebuild(self)


def _on_cut_auto_extend_changed(self, context):
    from . import bridge

    scene = bridge.find_scene_for_settings(self)
    if scene is None or bridge.get_armor_object(scene) is None:
        bridge.redraw_view3d(context)
        return
    if self.auto_update:
        bridge.schedule_rebuild(self)
    else:
        self.armor_stale = True
    bridge.redraw_view3d(context)


class ARMORFORM_Stroke(bpy.types.PropertyGroup):
    enabled: BoolProperty(
        name="启用",
        description="停用后仍保留切割线，但不参与切割甲面",
        default=True,
    )
    color: StringProperty(
        name="颜色",
        default="#ff6048",
        maxlen=16,
        options={"HIDDEN"},
    )
    points_json: StringProperty(
        name="正面点",
        default="[]",
        options={"HIDDEN"},
    )
    back_points_json: StringProperty(
        name="背面补全点",
        default="[]",
        options={"HIDDEN"},
    )
    bezier_json: StringProperty(
        name="贝塞尔控制点",
        description="若干段三次 Bézier 的 [起点, 控制点1, 控制点2, 终点]（归一化 X/Y）",
        default="[]",
        options={"HIDDEN"},
    )


class ARMORFORM_Settings(bpy.types.PropertyGroup):
    target: PointerProperty(
        name="制作对象",
        description="铠甲将贴合到这个网格对象的表面上",
        type=bpy.types.Object,
        poll=lambda self, obj: obj.type == "MESH",
        update=_on_target_changed,
    )

    thickness_mm: FloatProperty(
        name="厚度",
        description="甲片外壁与内壁的距离（毫米）",
        default=6.0,
        min=1.0,
        max=20.0,
        soft_min=1.0,
        soft_max=20.0,
        precision=1,
        step=10,
        subtype="NONE",
        update=_on_param_changed,
    )
    fit: IntProperty(
        name="贴合度",
        description="越高内壁越贴近素模，越低甲片整体越宽松外浮",
        default=84,
        min=0,
        max=100,
        subtype="PERCENTAGE",
        update=_on_param_changed,
    )
    smoothness: IntProperty(
        name="表面平滑度",
        description="桥接凹槽并柔化素模起伏；越高甲面越平顺，同时固定开口轮廓",
        default=52,
        min=0,
        max=100,
        subtype="PERCENTAGE",
        update=_on_param_changed,
    )
    material: EnumProperty(
        name="甲面材质",
        description="甲片外壁的金属材质",
        items=[
            ("bronze", "古铜", "暖金 · 锻打质感"),
            ("steel", "素钢", "冷银 · 抛光质感"),
            ("obsidian", "玄铁", "墨色 · 哑光质感"),
        ],
        default="bronze",
        update=_on_param_changed,
    )
    auto_update: BoolProperty(
        name="实时重塑",
        description="调整厚度、贴合度、平滑度或材质时，已生成的甲片立即更新",
        default=True,
        update=_on_auto_update_changed,
    )
    inner_surface: BoolProperty(
        name="生成内表面",
        description="生成沿素模法线偏移的内层表面；关闭后只保留单层外表面",
        default=True,
        update=_on_param_changed,
    )
    rim_faces: BoolProperty(
        name="生成边缘面",
        description="沿切割边界把外表面与内表面缝起来；需要先生成内表面",
        default=True,
        update=_on_param_changed,
    )
    auto_extend: BoolProperty(
        name="两端自动延伸到轮廓",
        description="每条切割线的两端自动延伸到最近的模型外轮廓，让画在内部的短切割线也能完整贯穿形体",
        default=True,
        update=_on_cut_auto_extend_changed,
    )
    symmetry_x: BoolProperty(
        name="左右对称 (X)",
        description="开启后，每画一条切割线会自动在其左右镜像位置生成一条相同的贝塞尔切割线",
        default=False,
    )

    strokes: CollectionProperty(type=ARMORFORM_Stroke)
    active_stroke_index: IntProperty(default=0, min=0)

    seed_manual: BoolProperty(default=False, options={"HIDDEN"})
    seed_x: FloatProperty(default=0.0, options={"HIDDEN"})
    seed_y: FloatProperty(default=0.0, options={"HIDDEN"})

    armor_name: StringProperty(default="", options={"HIDDEN"})
    armor_stale: BoolProperty(default=False, options={"HIDDEN"})
    last_ok: BoolProperty(default=False, options={"HIDDEN"})
    last_message: StringProperty(default="", options={"HIDDEN"})
    last_triangles: IntProperty(default=0, options={"HIDDEN"})
    last_quads: IntProperty(default=0, options={"HIDDEN"})
    last_loops: IntProperty(default=0, options={"HIDDEN"})
    last_seconds: FloatProperty(default=0.0, options={"HIDDEN"})
    last_clearance: FloatProperty(default=0.0, options={"HIDDEN"})


CLASSES = (ARMORFORM_Stroke, ARMORFORM_Settings)


def register():
    for cls in CLASSES:
        bpy.utils.register_class(cls)
    bpy.types.Scene.armorform = PointerProperty(type=ARMORFORM_Settings)


def unregister():
    if hasattr(bpy.types.Scene, "armorform"):
        del bpy.types.Scene.armorform
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)
