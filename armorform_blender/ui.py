"""Blender UI: 3D View sidebar tab 甲构, stroke UIList and a compact guide subpanel."""

from __future__ import annotations

import textwrap

import bpy
from bpy.types import Panel, UIList

from . import bridge


def _wrap(text: str, width: int = 21) -> list[str]:
    lines: list[str] = []
    for paragraph in str(text).splitlines() or [""]:
        if not paragraph:
            lines.append("")
        else:
            lines.extend(textwrap.wrap(paragraph, width=width, break_long_words=True, replace_whitespace=False))
    return lines


def _wrapped_label(layout, text: str, icon: str = "NONE", width: int = 21):
    lines = _wrap(text, width)
    if not lines:
        return
    col = layout.column(align=True)
    for i, line in enumerate(lines):
        if i == 0 and icon != "NONE":
            col.label(text=line, icon=icon)
        else:
            col.label(text=line)


class ARMORFORM_UL_strokes(UIList):
    bl_idname = "ARMORFORM_UL_strokes"

    def draw_item(self, context, layout, data, item, icon, active_data, active_propname, index):
        row = layout.row(align=True)
        row.label(text=item.name, icon="DOT")
        op = row.operator(
            "armorform.stroke_toggle",
            text="",
            emboss=False,
            icon="HIDE_OFF" if item.enabled else "HIDE_ON",
        )
        op.index = index
        op = row.operator("armorform.stroke_delete", text="", emboss=False, icon="X")
        op.index = index


class ARMORFORM_PT_main(Panel):
    bl_idname = "ARMORFORM_PT_main"
    bl_label = "甲构 ARMORFORM"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "甲构"

    def draw(self, context):
        layout = self.layout
        settings = context.scene.armorform
        target = settings.target
        armor = bridge.get_armor_object(context.scene)

        # 01 — object ------------------------------------------------------------
        header = layout.row(align=True)
        header.label(text="01 · 载入素模", icon="OBJECT_DATA")
        col = layout.column(align=True)
        col.prop(settings, "target", text="")
        row = col.row(align=True)
        row.scale_y = 1.05
        row.operator("armorform.use_selected", text="使用当前选中网格", icon="RESTRICT_SELECT_OFF")

        if target is not None:
            box = layout.box()
            box.label(text=target.name, icon="MESH_DATA")
            box.label(text="按目标高度归一为 1.8 m 计算")
            box.label(text="偏移与壁厚随角色高度等比换算")
        else:
            _wrapped_label(layout, "先在场景中导入并选中角色网格，再设为制作对象。", "INFO")
        row = layout.row(align=True)
        row.operator("armorform.load_sample", text="载入示例素模（CC0）", icon="OUTLINER_OB_MESH")
        layout.separator()

        # 02 — cut planes / openings --------------------------------------------
        layout.label(text="02 · 开口切割面", icon="GREASEPENCIL")
        row = layout.row()
        row.scale_y = 1.28
        row.operator("armorform.draw_openings", text="进入切面笔", icon="GREASEPENCIL")
        guide = layout.column(align=True)
        guide.label(text="画贝塞尔切割线，松开生成切面")
        guide.label(text="Shift+左键 设起点 · Enter 完成 · Esc/右键 退出")

        box = layout.box()
        if len(settings.strokes) > 0:
            row = box.row()
            row.template_list(
                "ARMORFORM_UL_strokes",
                "",
                settings,
                "strokes",
                settings,
                "active_stroke_index",
                rows=3,
            )
        else:
            box.label(text="尚无切割面", icon="INFO")
        row = layout.row(align=True)
        row.operator("armorform.example_openings", text="示例切面", icon="LIGHT")
        row.operator("armorform.clear_openings", text="清空", icon="TRASH")
        layout.prop(settings, "symmetry_x", text="左右对称（X）")
        layout.prop(settings, "auto_extend", text="两端自动延伸至外轮廓")
        if settings.seed_manual:
            row = layout.row(align=True)
            row.label(text="填充起点：手动", icon="TRACKER")
            row.operator("armorform.reset_seed", text="恢复自动", icon="LOOP_BACK")
        else:
            layout.label(text="填充起点：自动（切面中心）", icon="TRACKER")
        layout.separator()

        # 03 — parameters --------------------------------------------------------
        layout.label(text="03 · 锻造参数", icon="MODIFIER")
        col = layout.column(align=True)
        col.prop(settings, "thickness_mm", text="厚度 (mm)")
        col.prop(settings, "fit", text="贴合度")
        col.prop(settings, "smoothness", text="表面平滑度")
        col.prop(settings, "auto_update", text="参数变化时实时重塑")
        col.prop(settings, "inner_surface", text="生成内表面（内衬）")
        sub = col.row()
        sub.enabled = settings.inner_surface
        sub.prop(settings, "rim_faces", text="生成边缘面（封边）")
        layout.label(text="甲面材质")
        layout.prop(settings, "material", expand=True)
        if settings.armor_stale and armor is not None:
            layout.label(text="参数已改，点击下方按钮更新甲片", icon="INFO")
        layout.separator()

        # 04 — result / actions --------------------------------------------------
        layout.label(text="04 · 生成与导出", icon="CHECKMARK")
        box = layout.box()
        col = box.column(align=True)
        if settings.last_message:
            _wrapped_label(col, settings.last_message, icon="ERROR")
        elif settings.last_ok and armor is not None:
            col.label(
                text=f"甲片已生成 · {settings.last_triangles:,} 三角面 · {settings.last_seconds:.2f} 秒",
                icon="CHECKMARK",
            )
            if settings.inner_surface and settings.rim_faces:
                mode = "封闭双壁"
            elif settings.inner_surface:
                mode = "双层开口"
            else:
                mode = "单层外表面"
            col.label(text=f"重排 {settings.last_quads:,} 四边面 · {mode} · {settings.last_loops} 环")
            if settings.inner_surface:
                col.label(
                    text=f"内壁间隙 {settings.last_clearance:.1f} mm · 壁厚 {settings.thickness_mm:.1f} mm"
                )
            else:
                lift = settings.last_clearance + settings.thickness_mm
                col.label(text=f"仅外壁 · 离体抬升 {lift:.1f} mm")
        else:
            col.label(text="还没有生成甲片", icon="INFO")

        row = layout.row()
        row.scale_y = 1.35
        row.operator(
            "armorform.generate_armor",
            text="重新生成铠甲" if armor is not None else "生成铠甲",
            icon="MODIFIER",
        )
        if armor is not None:
            row = layout.row(align=True)
            row.operator("armorform.export_armor", text="导出甲片 GLB", icon="EXPORT")
            row.operator("armorform.delete_armor", text="", icon="TRASH")
        layout.operator("armorform.reset_params", text="恢复默认参数", icon="LOOP_BACK", emboss=False)


class ARMORFORM_PT_help(Panel):
    bl_idname = "ARMORFORM_PT_help"
    bl_label = "甲构 · 使用说明与参数含义"
    bl_space_type = "VIEW_3D"
    bl_region_type = "UI"
    bl_category = "甲构"
    bl_options = {"DEFAULT_CLOSED"}

    def draw(self, context):
        layout = self.layout
        col = layout.column(align=True)
        _wrapped_label(
            col,
            "切面笔在正视图里画贝塞尔切割线（松手后拟合为三次贝塞尔曲线），工具沿视线方向把它拉伸成切割面并切过素模，不需要画在表面上。领口、左右袖窿、腰线四条线就能围出一片胸甲。",
            icon="INFO",
        )
        layout.separator()
        col = layout.column(align=True)
        col.label(text="厚度", icon="DOT")
        _wrapped_label(col, "甲片内外壁的间距。越大越像厚重板甲，切割边缘也越厚。")
        col.label(text="贴合度", icon="DOT")
        _wrapped_label(col, "越高内壁越贴近素模；越低甲片整体向外浮起，轮廓更宽松。")
        col.label(text="表面平滑度", icon="DOT")
        _wrapped_label(col, "桥接素模凹槽、柔化起伏，同时固定切割边界并保留离模间隙。")
        layout.separator()
        col = layout.column(align=True)
        col.label(text="边界与提示", icon="INFO")
        _wrapped_label(
            col,
            "切面笔自动切到正交正视图并锁定视角。开启“左右对称（X）”时，每画一条线会同时生成镜像的贝塞尔切割线。“两端自动延伸至外轮廓”会把形体内部的短线补到轮廓，让切割贯穿。",
        )
        _wrapped_label(
            col,
            "甲片使用重新排布的四边形拓扑：在投影里均匀采样后贴回模型表面，而不是沿用素模原来的三角网格。可分别关闭“生成内表面”（只留外壁）与“生成边缘面”（保留开放切割边）；关闭边缘面需要内表面存在。",
        )
        _wrapped_label(
            col,
            "甲片按单个“制作对象”生成，读取其当前静态表面（含修改器与形态键）。肩带、披风等独立网格请先合并或另行处理。",
        )
        layout.separator()
        _wrapped_label(layout, "所有求解与建模都在本机 Blender 内完成。", icon="CHECKMARK")


CLASSES = (ARMORFORM_UL_strokes, ARMORFORM_PT_main, ARMORFORM_PT_help)


def register():
    for cls in CLASSES:
        bpy.utils.register_class(cls)


def unregister():
    for cls in reversed(CLASSES):
        bpy.utils.unregister_class(cls)
