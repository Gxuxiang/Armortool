"""ARMORFORM — automatic fitted armour plates in Blender.

Open the 3D Viewport sidebar (N) and choose the “甲构” tab. Use the opening brush to
draft neckline / armhole / waist boundaries on the active character mesh, then generate
a closed, adjustable plate that follows the body surface.
"""

from __future__ import annotations

import bpy

from . import bridge, operators, properties, samples, ui

bl_info = {
    "name": "甲构 ARMORFORM · 自动成甲",
    "author": "ARMORFORM",
    "version": (0, 1, 0),
    "blender": (4, 2, 0),
    "location": "3D Viewport > N-panel > 甲构",
    "description": "在正视图画切割线生成贯穿切割面，自动生成贴合素模、厚度/贴合度/平滑度可调的闭合甲片",
    "category": "Mesh",
    "doc_url": "",
    "tracker_url": "",
}

_history_handlers = []


def _invalidate_on_history_change(*_args):
    bridge.invalidate_cache()


def register():
    properties.register()
    operators.register()
    ui.register()

    _history_handlers.clear()
    _history_handlers.extend(
        [
            (bpy.app.handlers.load_post, _invalidate_on_history_change),
            (bpy.app.handlers.undo_post, _invalidate_on_history_change),
            (bpy.app.handlers.redo_post, _invalidate_on_history_change),
        ]
    )
    for handler_list, handler in _history_handlers:
        if handler not in handler_list:
            handler_list.append(handler)


def unregister():
    bridge.cancel_rebuild_timer()
    for handler_list, handler in _history_handlers:
        if handler in handler_list:
            handler_list.remove(handler)
    _history_handlers.clear()
    ui.unregister()
    operators.unregister()
    properties.unregister()
