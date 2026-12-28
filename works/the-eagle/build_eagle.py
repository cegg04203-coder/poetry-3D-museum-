"""
Blender headless asset builder for Alfred, Lord Tennyson's "The Eagle" 3D Museum Hall.

Generates and exports:
  works/the-eagle/models/eagle_on_crag.glb

Usage:
  blender --background --python works/the-eagle/build_eagle.py
  blender --background --python works/the-eagle/build_eagle.py -- --preview

Orientation convention:
  Modeled in Blender (+Z up, eagle facing -Y) and exported with export_yup=True so
  Three.js receives +Y up, base resting on y = 0, front facing +Z.
"""

import math
import os
import random
import sys

import bpy
import bmesh
from mathutils import Vector, Matrix, Euler, noise
import numpy as np


# ---------------------------------------------------------------------------
# Paths & Scene Helpers (copied verbatim from works/the-raven/build_assets.py)
# ---------------------------------------------------------------------------

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(SCRIPT_DIR, "models")
os.makedirs(MODELS_DIR, exist_ok=True)


def clear_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    for mesh in list(bpy.data.meshes):
        bpy.data.meshes.remove(mesh)
    for mat in list(bpy.data.materials):
        bpy.data.materials.remove(mat)
    for img in list(bpy.data.images):
        bpy.data.images.remove(img)


def link_obj(obj):
    bpy.context.collection.objects.link(obj)
    return obj


def make_mesh_object(name, bm, material=None, smooth=True):
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    mesh.polygons.foreach_set("use_smooth", [bool(smooth)] * len(mesh.polygons))
    mesh.update()
    obj = bpy.data.objects.new(name, mesh)
    obj["flat_shaded"] = not bool(smooth)
    link_obj(obj)
    if material is not None:
        obj.data.materials.append(material)
    return obj


def add_subsurf(obj, levels=1):
    mod = obj.modifiers.new(name="Subsurf", type="SUBSURF")
    mod.levels = levels
    mod.render_levels = levels
    mod.uv_smooth = "PRESERVE_BOUNDARIES"
    return mod


def add_bevel(obj, width=0.008, segments=2):
    mod = obj.modifiers.new(name="Bevel", type="BEVEL")
    mod.width = width
    mod.segments = segments
    mod.limit_method = "ANGLE"
    mod.angle_limit = math.radians(32.0)
    return mod


def finalize_and_check_objects(objects, label):
    """Apply modifiers, apply scale/rotation, recalc outward normals, report stats."""
    bpy.ops.object.select_all(action="DESELECT")
    total_tris = 0
    min_v = Vector((1e9, 1e9, 1e9))
    max_v = Vector((-1e9, -1e9, -1e9))

    for obj in objects:
        if obj.type != "MESH":
            continue
        bpy.context.view_layer.objects.active = obj
        obj.select_set(True)

        # Apply modifiers in order
        for mod in list(obj.modifiers):
            try:
                bpy.ops.object.modifier_apply(modifier=mod.name)
            except Exception as exc:
                print(f"[warn] modifier_apply {mod.name} on {obj.name}: {exc}")

        # Apply transforms (Scale & Rotation) so scale is (1, 1, 1)
        bpy.ops.object.transform_apply(location=False, rotation=True, scale=True)

        # Ensure outward normals while preserving per-object flat/smooth shading
        bm = bmesh.new()
        bm.from_mesh(obj.data)
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        bm.to_mesh(obj.data)
        bm.free()
        use_smooth = not bool(obj.get("flat_shaded", False))
        obj.data.polygons.foreach_set("use_smooth", [use_smooth] * len(obj.data.polygons))
        obj.data.update()

        # Count triangles & bounds
        obj.data.calc_loop_triangles()
        total_tris += len(obj.data.loop_triangles)
        mw = obj.matrix_world
        for v in obj.data.vertices:
            wv = mw @ v.co
            min_v.x = min(min_v.x, wv.x)
            min_v.y = min(min_v.y, wv.y)
            min_v.z = min(min_v.z, wv.z)
            max_v.x = max(max_v.x, wv.x)
            max_v.y = max(max_v.y, wv.y)
            max_v.z = max(max_v.z, wv.z)

        obj.select_set(False)

    # Shift everything cleanly so lowest point sits at Z = 0
    if abs(min_v.z) > 1e-4:
        for obj in objects:
            obj.location.z -= min_v.z
        max_v.z -= min_v.z
        min_v.z = 0.0

    # Apply location offset into object origins or leave clean origin at base center
    bpy.ops.object.select_all(action="DESELECT")
    for obj in objects:
        obj.select_set(True)
    if objects:
        bpy.context.view_layer.objects.active = objects[0]
        bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)

    size = max_v - min_v
    print(
        f"[asset] {label}: {len(objects)} meshes, {total_tris:,} tris, "
        f"bbox=({size.x:.3f}, {size.y:.3f}, {size.z:.3f})m, z=[{min_v.z:.3f}, {max_v.z:.3f}]"
    )
    return total_tris


def export_glb(objects, filepath):
    bpy.ops.object.select_all(action="DESELECT")
    for obj in objects:
        obj.select_set(True)
    if objects:
        bpy.context.view_layer.objects.active = objects[0]

    bpy.ops.export_scene.gltf(
        filepath=filepath,
        export_format="GLB",
        use_selection=True,
        export_yup=True,
        export_apply=True,
        export_normals=True,
        export_texcoords=True,
        export_materials="EXPORT",
        export_image_format="AUTO",
    )
    fsize_kb = os.path.getsize(filepath) / 1024.0
    print(f"[export] Wrote {filepath} ({fsize_kb:.1f} KB)")


# ---------------------------------------------------------------------------
# Procedural NumPy PBR Texture Generators (copied verbatim from raven)
# ---------------------------------------------------------------------------

def _periodic_fbm(res, freq_list, seed=42):
    rng = np.random.default_rng(seed)
    y = np.linspace(0.0, 2.0 * math.pi, res, endpoint=False)
    x = np.linspace(0.0, 2.0 * math.pi, res, endpoint=False)
    X, Y = np.meshgrid(x, y)
    acc = np.zeros((res, res), dtype=np.float32)
    amp_sum = 0.0
    for freq, amp in freq_list:
        for _ in range(3):
            kx = rng.integers(-freq, freq + 1)
            ky = rng.integers(-freq, freq + 1)
            if kx == 0 and ky == 0:
                kx = freq
            phase = rng.uniform(0.0, 2.0 * math.pi)
            acc += amp * np.sin(kx * X + ky * Y + phase)
            amp_sum += amp
    acc = acc / max(amp_sum, 1e-6)
    return 0.5 + 0.5 * np.clip(acc * 1.45, -1.0, 1.0)


def _image_from_rgba(name, rgba_float, colorspace="sRGB"):
    h, w, _ = rgba_float.shape
    img = bpy.data.images.new(name, width=w, height=h, alpha=True, float_buffer=False)
    img.colorspace_settings.name = colorspace
    img.pixels.foreach_set(np.clip(rgba_float, 0.0, 1.0).astype(np.float32).ravel())
    img.pack()
    return img


def _height_to_normal_image(name, height_2d, strength=1.8):
    # Central finite differences (periodic wrap)
    dx = (np.roll(height_2d, -1, axis=1) - np.roll(height_2d, 1, axis=1)) * strength
    dy = (np.roll(height_2d, -1, axis=0) - np.roll(height_2d, 1, axis=0)) * strength
    nz = np.ones_like(height_2d)
    nx = -dx
    ny = -dy
    inv = 1.0 / np.sqrt(nx * nx + ny * ny + nz * nz + 1e-8)
    rgba = np.empty((height_2d.shape[0], height_2d.shape[1], 4), dtype=np.float32)
    rgba[..., 0] = nx * inv * 0.5 + 0.5
    rgba[..., 1] = ny * inv * 0.5 + 0.5
    rgba[..., 2] = nz * inv * 0.5 + 0.5
    rgba[..., 3] = 1.0
    return _image_from_rgba(name, rgba, colorspace="Non-Color")


def _set_bsdf_input(bsdf, names, value):
    for n in names:
        if n in bsdf.inputs:
            inp = bsdf.inputs[n]
            try:
                if inp.type == "RGBA" and isinstance(value, (int, float)):
                    inp.default_value = (value, value, value, 1.0)
                else:
                    inp.default_value = value
            except Exception:
                pass
            return inp
    return None


def make_pbr_material(
    name,
    base_img=None,
    rough_img=None,
    normal_img=None,
    base_color=(0.8, 0.8, 0.8, 1.0),
    metallic=0.0,
    roughness=0.5,
    normal_strength=0.6,
    specular=0.45,
    sheen_weight=0.0,
    sheen_roughness=0.5,
    sheen_tint=(1.0, 1.0, 1.0, 1.0),
):
    mat = bpy.data.materials.new(name=name)
    if not mat.use_nodes:
        mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    out.location = (420, 0)
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.location = (120, 0)
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    _set_bsdf_input(bsdf, ["Base Color"], base_color)
    _set_bsdf_input(bsdf, ["Metallic"], metallic)
    _set_bsdf_input(bsdf, ["Roughness"], roughness)
    _set_bsdf_input(bsdf, ["Specular IOR Level", "Specular"], specular)
    if sheen_weight > 0.0:
        _set_bsdf_input(bsdf, ["Sheen Weight", "Sheen"], sheen_weight)
        _set_bsdf_input(bsdf, ["Sheen Roughness"], sheen_roughness)
        _set_bsdf_input(bsdf, ["Sheen Tint"], sheen_tint)

    if base_img is not None:
        tex = nt.nodes.new("ShaderNodeTexImage")
        tex.image = base_img
        tex.location = (-280, 220)
        nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])

    if rough_img is not None:
        rtex = nt.nodes.new("ShaderNodeTexImage")
        rtex.image = rough_img
        rtex.location = (-280, -20)
        nt.links.new(rtex.outputs["Color"], bsdf.inputs["Roughness"])

    if normal_img is not None:
        ntex = nt.nodes.new("ShaderNodeTexImage")
        ntex.image = normal_img
        ntex.location = (-440, -280)
        nmap = nt.nodes.new("ShaderNodeNormalMap")
        nmap.location = (-160, -280)
        nmap.inputs["Strength"].default_value = normal_strength
        nt.links.new(ntex.outputs["Color"], nmap.inputs["Color"])
        nt.links.new(nmap.outputs["Normal"], bsdf.inputs["Normal"])

    return mat


# ---------------------------------------------------------------------------
# Eagle & Crag Materials (512x512 procedural textures packed into GLB)
# ---------------------------------------------------------------------------

def build_materials():
    mats = {}
    res = 512
    yy, xx = np.mgrid[0:res, 0:res] / float(res)

    # 1. Dark golden-brown feather plumage (rich layered umber-to-burnished-gold, matte-velvet roughness)
    f_macro = _periodic_fbm(res, [(2, 1.0), (4, 0.60), (8, 0.30)], seed=71)
    f_streaks = _periodic_fbm(res, [(3, 0.40), (8, 0.55), (18, 0.45), (32, 0.25)], seed=131)
    barb_y = np.roll(f_streaks, 10, axis=0) * 0.5 + f_streaks * 0.5
    # Imbricated feather-scallop micro-pattern so torso reads as layered plumage, not a smooth sphere
    row_id = np.floor(yy * 14.0)
    scallop_u = (xx * 10.0 + (row_id % 2) * 0.5) % 1.0 - 0.5
    scallop_v = (yy * 14.0) % 1.0
    scallop_rim = np.exp(-((scallop_v - (0.78 - 0.55 * scallop_u * scallop_u)) / 0.14) ** 2)
    scallop_shadow = np.clip(scallop_v, 0.0, 1.0) ** 0.75
    # Fine directional feather barbs & rachis
    barbs = 0.5 + 0.5 * np.sin((yy * 28.0 - np.abs(xx - 0.5) * 14.0) * 2.0 * math.pi + f_macro * 3.6)
    rachis = np.exp(-((xx - 0.5) / 0.026) ** 2)
    tip_glow = np.clip((yy - 0.54) / 0.46, 0.0, 1.0) ** 1.45
    feather_h = (
        0.28 * barb_y
        + 0.16 * barbs
        + 0.26 * f_macro
        + 0.20 * scallop_shadow
        + 0.10 * rachis
    )

    col_dark = np.zeros((res, res, 4), dtype=np.float32)
    # Deep espresso-umber base with warm antique-gold variation along feather margins & tips
    shade = 0.54 + 0.42 * f_macro + 0.18 * barb_y + 0.14 * scallop_shadow
    gold_edge = np.clip(tip_glow * 0.72 + scallop_rim * 0.34 * (0.45 + 0.55 * f_macro), 0.0, 1.0)
    col_dark[..., 0] = np.clip(0.115 * shade + 0.115 * gold_edge, 0.035, 0.34)
    col_dark[..., 1] = np.clip(0.072 * shade + 0.074 * gold_edge, 0.022, 0.23)
    col_dark[..., 2] = np.clip(0.036 * shade + 0.026 * gold_edge, 0.012, 0.11)
    col_dark[..., 3] = 1.0

    rough_dark = np.zeros((res, res, 4), dtype=np.float32)
    # High matte-velvet roughness (0.72-0.90) to eliminate plastic/spherical specular glare
    rv = np.clip(0.82 - 0.06 * barbs - 0.04 * scallop_rim + 0.08 * (1.0 - f_macro), 0.70, 0.92)
    rough_dark[..., 0] = rough_dark[..., 1] = rough_dark[..., 2] = rv
    rough_dark[..., 3] = 1.0

    base_dark_img = _image_from_rgba("eagle_feather_dark_base", col_dark, "sRGB")
    rough_dark_img = _image_from_rgba("eagle_feather_dark_rough", rough_dark, "Non-Color")
    norm_dark_img = _height_to_normal_image("eagle_feather_dark_norm", feather_h, strength=2.2)

    mats["feather_dark"] = make_pbr_material(
        "Feather_DarkGoldBrown",
        base_img=base_dark_img,
        rough_img=rough_dark_img,
        normal_img=norm_dark_img,
        base_color=(0.13, 0.08, 0.038, 1.0),
        metallic=0.0,
        roughness=0.82,
        normal_strength=0.58,
        specular=0.22,
        sheen_weight=0.45,
        sheen_roughness=0.68,
        sheen_tint=(0.76, 0.54, 0.26, 1.0),
    )

    # 2. Golden nape / hackle feathers (dark umber roots blending into burnished antique-gold tips)
    nape_grad = np.clip((yy - 0.12) / 0.88, 0.0, 1.0) ** 0.85
    col_gold = np.zeros((res, res, 4), dtype=np.float32)
    gshade = 0.62 + 0.36 * f_macro + 0.18 * barb_y + 0.08 * barbs
    col_gold[..., 0] = np.clip((0.14 + 0.28 * nape_grad) * gshade, 0.06, 0.54)
    col_gold[..., 1] = np.clip((0.085 + 0.185 * nape_grad) * gshade, 0.035, 0.36)
    col_gold[..., 2] = np.clip((0.038 + 0.068 * nape_grad) * gshade, 0.015, 0.15)
    col_gold[..., 3] = 1.0

    rough_gold = np.zeros((res, res, 4), dtype=np.float32)
    rgv = np.clip(0.76 - 0.07 * barbs + 0.08 * (1.0 - f_macro), 0.64, 0.88)
    rough_gold[..., 0] = rough_gold[..., 1] = rough_gold[..., 2] = rgv
    rough_gold[..., 3] = 1.0

    mats["feather_gold"] = make_pbr_material(
        "Feather_GoldNape",
        base_img=_image_from_rgba("eagle_feather_gold_base", col_gold, "sRGB"),
        rough_img=_image_from_rgba("eagle_feather_gold_rough", rough_gold, "Non-Color"),
        normal_img=norm_dark_img,
        base_color=(0.36, 0.23, 0.088, 1.0),
        metallic=0.0,
        roughness=0.76,
        normal_strength=0.46,
        specular=0.26,
        sheen_weight=0.52,
        sheen_roughness=0.58,
        sheen_tint=(0.90, 0.68, 0.32, 1.0),
    )

    # 3. Lighter brown feather tips / wing margins (muted bronze-umber)
    col_tip = np.zeros((res, res, 4), dtype=np.float32)
    tshade = 0.64 + 0.34 * f_macro + 0.16 * barb_y
    col_tip[..., 0] = np.clip(0.25 * tshade, 0.07, 0.46)
    col_tip[..., 1] = np.clip(0.16 * tshade, 0.045, 0.31)
    col_tip[..., 2] = np.clip(0.078 * tshade, 0.022, 0.16)
    col_tip[..., 3] = 1.0
    mats["feather_tip"] = make_pbr_material(
        "Feather_Tip",
        base_img=_image_from_rgba("eagle_feather_tip_base", col_tip, "sRGB"),
        rough_img=rough_dark_img,
        normal_img=norm_dark_img,
        base_color=(0.25, 0.16, 0.078, 1.0),
        metallic=0.0,
        roughness=0.80,
        normal_strength=0.48,
        specular=0.24,
        sheen_weight=0.42,
        sheen_roughness=0.64,
        sheen_tint=(0.82, 0.62, 0.34, 1.0),
    )

    # 4. Weathered horn beak & dark beak tip (desaturated amber-horn, natural keratin sheen)
    b_fbm = _periodic_fbm(res, [(4, 0.8), (12, 0.4), (24, 0.2)], seed=88)
    b_lines = 0.5 + 0.5 * np.sin((xx * 22.0 + b_fbm * 1.4) * 2.0 * math.pi)
    beak_col = np.zeros((res, res, 4), dtype=np.float32)
    beak_col[..., 0] = np.clip(0.56 * (0.84 + 0.24 * b_fbm), 0.24, 0.72)
    beak_col[..., 1] = np.clip(0.43 * (0.82 + 0.22 * b_fbm), 0.18, 0.56)
    beak_col[..., 2] = np.clip(0.21 * (0.80 + 0.20 * b_fbm), 0.08, 0.30)
    beak_col[..., 3] = 1.0
    mats["beak_horn"] = make_pbr_material(
        "Beak_Horn",
        base_img=_image_from_rgba("eagle_beak_horn_base", beak_col, "sRGB"),
        normal_img=_height_to_normal_image("eagle_beak_horn_norm", b_fbm * 0.6 + b_lines * 0.4, strength=1.7),
        base_color=(0.56, 0.43, 0.21, 1.0),
        metallic=0.0,
        roughness=0.44,
        normal_strength=0.42,
        specular=0.42,
    )

    mats["beak_tip"] = make_pbr_material(
        "Beak_Tip",
        base_color=(0.11, 0.095, 0.078, 1.0),
        metallic=0.02,
        roughness=0.38,
        specular=0.48,
    )

    # 5. Scaly weathered dark-amber / grey-brown keratin foot skin & cere (no plastic yellow!)
    s1 = np.sin(xx * 34.0 * math.pi) * np.sin(yy * 34.0 * math.pi)
    s2 = np.sin((xx * 34.0 + 0.5) * math.pi) * np.sin((yy * 34.0 + 0.5) * math.pi)
    scales = np.maximum(np.abs(s1), np.abs(s2))
    foot_grit = _periodic_fbm(res, [(6, 0.6), (16, 0.4), (32, 0.25)], seed=93)
    scale_h = 0.68 * scales + 0.32 * foot_grit
    foot_col = np.zeros((res, res, 4), dtype=np.float32)
    # Dark dusty grey-brown in scale crevices, low-saturation dark amber-taupe on scale crests
    crest = np.clip(scales, 0.0, 1.0)
    fsh = 0.68 + 0.36 * foot_grit
    foot_col[..., 0] = np.clip((0.20 + 0.20 * crest) * fsh, 0.10, 0.46)
    foot_col[..., 1] = np.clip((0.165 + 0.145 * crest) * fsh, 0.08, 0.35)
    foot_col[..., 2] = np.clip((0.115 + 0.065 * crest) * fsh, 0.05, 0.22)
    foot_col[..., 3] = 1.0

    foot_rough = np.zeros((res, res, 4), dtype=np.float32)
    # Matte keratin roughness strictly in 0.68-0.78 range
    frv = np.clip(0.77 - 0.08 * crest + 0.04 * (foot_grit - 0.5), 0.68, 0.78)
    foot_rough[..., 0] = foot_rough[..., 1] = foot_rough[..., 2] = frv
    foot_rough[..., 3] = 1.0

    mats["foot_skin"] = make_pbr_material(
        "Foot_Skin",
        base_img=_image_from_rgba("eagle_foot_skin_base", foot_col, "sRGB"),
        rough_img=_image_from_rgba("eagle_foot_skin_rough", foot_rough, "Non-Color"),
        normal_img=_height_to_normal_image("eagle_foot_skin_norm", scale_h, strength=5.0),
        base_color=(0.32, 0.25, 0.16, 1.0),
        metallic=0.0,
        roughness=0.73,
        normal_strength=0.92,
        specular=0.26,
    )

    # 6. Weathered dark horn talons (deep charcoal-black keratin, low specular so never chalky)
    mats["talon_horn"] = make_pbr_material(
        "Talon_Horn",
        normal_img=_height_to_normal_image("eagle_talon_norm", b_fbm * 0.5 + b_lines * 0.5, strength=1.8),
        base_color=(0.032, 0.028, 0.024, 1.0),
        metallic=0.0,
        roughness=0.52,
        normal_strength=0.45,
        specular=0.22,
    )

    # 7. Amber eagle eye (slight emission so piercing gaze reads cleanly) + dark pupil
    eye_mat = make_pbr_material(
        "Eye_Amber",
        base_color=(0.92, 0.56, 0.08, 1.0),
        metallic=0.05,
        roughness=0.10,
        specular=0.85,
    )
    bsdf = next(n for n in eye_mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED")
    _set_bsdf_input(bsdf, ["Emission Color", "Emission"], (0.95, 0.58, 0.10, 1.0))
    _set_bsdf_input(bsdf, ["Emission Strength"], 0.35)
    mats["eye_amber"] = eye_mat

    mats["eye_pupil"] = make_pbr_material(
        "Eye_Pupil",
        base_color=(0.02, 0.02, 0.025, 1.0),
        metallic=0.0,
        roughness=0.08,
        specular=0.90,
    )

    # 8. Sharp dark slate/granite crag rock (crisp strata cracks + mineral bump + subtle edge moss)
    r_macro = _periodic_fbm(res, [(2, 1.0), (5, 0.72), (11, 0.48), (22, 0.30)], seed=311)
    r_fine = _periodic_fbm(res, [(24, 0.75), (48, 0.55)], seed=419)
    # Ridged fracture lines + sharp sedimentary/metamorphic bedding planes
    ridge = 1.0 - np.abs(r_macro * 2.0 - 1.0)
    strata_raw = np.abs(np.sin((yy * 11.0 + r_macro * 2.2) * math.pi))
    strata_crack = np.power(strata_raw, 0.38)
    rock_h = 0.40 * r_macro + 0.24 * ridge + 0.20 * strata_crack + 0.16 * r_fine
    crevice = np.clip((strata_crack * 0.6 + r_macro * 0.4 - 0.22) / 0.78, 0.0, 1.0)

    # Subtle weathered olive-grey alpine moss tucked into rock strata seams
    lich_fbm = _periodic_fbm(res, [(4, 0.9), (10, 0.55), (22, 0.35)], seed=521)
    moss_mask = np.clip((lich_fbm - 0.68) / 0.24, 0.0, 0.42) * np.clip(1.0 - strata_crack * 0.55, 0.25, 1.0)
    rock_col = np.zeros((res, res, 4), dtype=np.float32)
    rsh = 0.40 + 0.76 * rock_h
    base_r = np.clip((0.225 + 0.045 * ridge) * rsh * (0.62 + 0.38 * crevice), 0.06, 0.42)
    base_g = np.clip((0.225 + 0.040 * ridge) * rsh * (0.62 + 0.38 * crevice), 0.06, 0.41)
    base_b = np.clip((0.235 + 0.035 * (1.0 - strata_crack)) * rsh * (0.64 + 0.36 * crevice), 0.065, 0.43)
    rock_col[..., 0] = base_r * (1.0 - moss_mask) + 0.17 * rsh * moss_mask
    rock_col[..., 1] = base_g * (1.0 - moss_mask) + 0.215 * rsh * moss_mask
    rock_col[..., 2] = base_b * (1.0 - moss_mask) + 0.125 * rsh * moss_mask
    rock_col[..., 3] = 1.0

    rock_rough = np.zeros((res, res, 4), dtype=np.float32)
    rrv = np.clip(0.86 + 0.12 * (1.0 - crevice) + 0.06 * (r_fine - 0.5), 0.76, 0.98)
    rock_rough[..., 0] = rock_rough[..., 1] = rock_rough[..., 2] = rrv
    rock_rough[..., 3] = 1.0

    mats["rock"] = make_pbr_material(
        "Rock_Weathered",
        base_img=_image_from_rgba("crag_rock_base", rock_col, "sRGB"),
        rough_img=_image_from_rgba("crag_rock_rough", rock_rough, "Non-Color"),
        normal_img=_height_to_normal_image("crag_rock_norm", rock_h, strength=7.2),
        base_color=(0.22, 0.22, 0.23, 1.0),
        metallic=0.0,
        roughness=0.92,
        normal_strength=1.12,
        specular=0.22,
    )

    # 9. Edge moss / lichen patches (deep muted olive-slate alpine moss)
    lich_col = np.zeros((res, res, 4), dtype=np.float32)
    lsh = 0.56 + 0.48 * lich_fbm
    lich_col[..., 0] = np.clip(0.20 * lsh, 0.07, 0.36)
    lich_col[..., 1] = np.clip(0.255 * lsh, 0.09, 0.42)
    lich_col[..., 2] = np.clip(0.145 * lsh, 0.05, 0.25)
    lich_col[..., 3] = 1.0
    mats["lichen"] = make_pbr_material(
        "Rock_Lichen",
        base_img=_image_from_rgba("crag_lichen_base", lich_col, "sRGB"),
        normal_img=_height_to_normal_image("crag_lichen_norm", lich_fbm * 0.65 + r_fine * 0.35, strength=4.2),
        base_color=(0.20, 0.255, 0.145, 1.0),
        metallic=0.0,
        roughness=0.96,
        normal_strength=0.82,
        specular=0.14,
    )

    return mats


# ---------------------------------------------------------------------------
# Geometry Primitive Helpers
# ---------------------------------------------------------------------------

def _orthonormal_frame(tangent):
    t = tangent.normalized()
    ref = Vector((0.0, 0.0, 1.0)) if abs(t.z) < 0.90 else Vector((1.0, 0.0, 0.0))
    b1 = t.cross(ref).normalized()
    b2 = t.cross(b1).normalized()
    return t, b1, b2


def tube_along_path(bm, points, radii, segs=10, cap_start=True, cap_end=True, scale_xy=None, uv_layer=None):
    """Add a smooth solid tube swept along a 3D polyline with optional oval scaling."""
    n = len(points)
    if n < 2:
        return []
    if uv_layer is None:
        uv_layer = bm.loops.layers.uv.verify()

    rings = []
    prev_b1 = None
    for i in range(n):
        if i == 0:
            tangent = points[1] - points[0]
        elif i == n - 1:
            tangent = points[-1] - points[-2]
        else:
            tangent = points[i + 1] - points[i - 1]
        if tangent.length < 1e-6:
            tangent = Vector((0.0, 0.0, 1.0))
        t = tangent.normalized()
        if prev_b1 is None:
            _, b1, b2 = _orthonormal_frame(t)
        else:
            # Parallel transport to minimize twist
            b1 = prev_b1 - t * prev_b1.dot(t)
            if b1.length < 1e-5:
                _, b1, b2 = _orthonormal_frame(t)
            else:
                b1.normalize()
                b2 = t.cross(b1).normalized()
        prev_b1 = b1

        r = radii[i]
        sx, sy = (1.0, 1.0) if scale_xy is None else (
            scale_xy[i] if isinstance(scale_xy, (list, tuple)) and isinstance(scale_xy[0], (list, tuple)) else scale_xy
        )
        ring = []
        for s in range(segs):
            ang = 2.0 * math.pi * s / segs
            offset = b1 * (math.cos(ang) * r * sx) + b2 * (math.sin(ang) * r * sy)
            ring.append(bm.verts.new(points[i] + offset))
        rings.append(ring)

    faces = []
    for i in range(n - 1):
        v0 = i / max(1, n - 1)
        v1 = (i + 1) / max(1, n - 1)
        for s in range(segs):
            sn = (s + 1) % segs
            u0 = s / segs
            u1 = (s + 1) / segs
            try:
                f = bm.faces.new((rings[i][s], rings[i][sn], rings[i + 1][sn], rings[i + 1][s]))
                uvs = [(u0, v0), (u1, v0), (u1, v1), (u0, v1)]
                for loop, uv in zip(f.loops, uvs):
                    loop[uv_layer].uv = uv
                faces.append(f)
            except ValueError:
                pass

    if cap_start:
        c = bm.verts.new(points[0])
        for s in range(segs):
            sn = (s + 1) % segs
            try:
                f = bm.faces.new((rings[0][sn], rings[0][s], c))
                for loop in f.loops:
                    loop[uv_layer].uv = (0.5, 0.0)
                faces.append(f)
            except ValueError:
                pass

    if cap_end:
        c = bm.verts.new(points[-1])
        for s in range(segs):
            sn = (s + 1) % segs
            try:
                f = bm.faces.new((rings[-1][s], rings[-1][sn], c))
                for loop in f.loops:
                    loop[uv_layer].uv = (0.5, 1.0)
                faces.append(f)
            except ValueError:
                pass

    return faces


def add_feather_blade(
    bm,
    matrix,
    length=0.30,
    width=0.052,
    camber=0.022,
    thickness=0.0055,
    segs_len=6,
    segs_w=2,
    asym=0.22,
    tip_droop=0.02,
    mat_index=0,
    tip_mat_index=None,
):
    """
    Create a solid 3D feather blade (closed upper + lower surfaces + perimeter sides),
    with a lanceolate silhouette, raised central rachis, asymmetric vanes, and longitudinal camber.
    Local feather coords: +Y = root->tip, +X = width, +Z = dorsal/up.
    """
    uv_layer = bm.loops.layers.uv.verify()
    top_grid = []
    bot_grid = []

    for iy in range(segs_len + 1):
        t = iy / float(segs_len)
        y = t * length
        # Lanceolate profile: swells rapidly past quill, tapers cleanly to point
        profile = math.sin(math.pow(t, 0.68) * math.pi)
        if t > 0.72:
            profile *= 1.0 - 0.18 * ((t - 0.72) / 0.28)
        profile = max(0.06 if t < 0.99 else 0.025, profile)

        half_w_in = width * 0.5 * (1.0 + asym) * profile
        half_w_out = width * 0.5 * (1.0 - asym) * profile

        # Longitudinal arch + gentle droop near tip
        z_curve = camber * math.sin(t * math.pi) - tip_droop * (t ** 2.1)
        thick_t = thickness * (1.0 - 0.72 * t)

        row_top = []
        row_bot = []
        for ix in range(segs_w + 1):
            u = ix / float(segs_w)  # 0..1 across vane
            s = u * 2.0 - 1.0       # -1..+1
            x = s * (half_w_out if s < 0 else half_w_in)
            # Transverse curve + subtle raised central rachis ridge
            rachis = math.exp(-((s) / 0.26) ** 2)
            z_arch = -0.0045 * (s * s) * profile + 0.0028 * rachis * (1.0 - 0.65 * t)
            half_th = thick_t * (0.45 + 0.65 * rachis) * (1.0 - 0.35 * abs(s))

            p_top = matrix @ Vector((x, y, z_curve + z_arch + half_th))
            p_bot = matrix @ Vector((x, y, z_curve + z_arch - half_th))
            row_top.append(bm.verts.new(p_top))
            row_bot.append(bm.verts.new(p_bot))
        top_grid.append(row_top)
        bot_grid.append(row_bot)

    def _set_face(verts, uvs, mi):
        try:
            f = bm.faces.new(verts)
            f.material_index = mi
            for lp, uv in zip(f.loops, uvs):
                lp[uv_layer].uv = uv
            return f
        except ValueError:
            return None

    # Upper & lower surfaces
    for iy in range(segs_len):
        v0 = iy / float(segs_len)
        v1 = (iy + 1) / float(segs_len)
        use_mi = tip_mat_index if (tip_mat_index is not None and iy >= segs_len - 2) else mat_index
        for ix in range(segs_w):
            u0 = ix / float(segs_w)
            u1 = (ix + 1) / float(segs_w)
            _set_face(
                (top_grid[iy][ix], top_grid[iy][ix + 1], top_grid[iy + 1][ix + 1], top_grid[iy + 1][ix]),
                [(u0, v0), (u1, v0), (u1, v1), (u0, v1)],
                use_mi,
            )
            _set_face(
                (bot_grid[iy][ix + 1], bot_grid[iy][ix], bot_grid[iy + 1][ix], bot_grid[iy + 1][ix + 1]),
                [(u1, v0), (u0, v0), (u0, v1), (u1, v1)],
                use_mi,
            )

    # Perimeter side walls so every feather has real 3D thickness
    for iy in range(segs_len):
        v0 = iy / float(segs_len)
        v1 = (iy + 1) / float(segs_len)
        use_mi = tip_mat_index if (tip_mat_index is not None and iy >= segs_len - 2) else mat_index
        # Left outer edge (ix = 0)
        _set_face(
            (bot_grid[iy][0], top_grid[iy][0], top_grid[iy + 1][0], bot_grid[iy + 1][0]),
            [(0.0, v0), (0.0, v0), (0.0, v1), (0.0, v1)],
            use_mi,
        )
        # Right inner edge (ix = segs_w)
        _set_face(
            (top_grid[iy][segs_w], bot_grid[iy][segs_w], bot_grid[iy + 1][segs_w], top_grid[iy + 1][segs_w]),
            [(1.0, v0), (1.0, v0), (1.0, v1), (1.0, v1)],
            use_mi,
        )
    # Root and tip end caps
    end_mi = tip_mat_index if tip_mat_index is not None else mat_index
    for ix in range(segs_w):
        u0 = ix / float(segs_w)
        u1 = (ix + 1) / float(segs_w)
        _set_face(
            (top_grid[0][ix], top_grid[0][ix + 1], bot_grid[0][ix + 1], bot_grid[0][ix]),
            [(u0, 0.0), (u1, 0.0), (u1, 0.0), (u0, 0.0)],
            mat_index,
        )
        _set_face(
            (bot_grid[segs_len][ix], bot_grid[segs_len][ix + 1], top_grid[segs_len][ix + 1], top_grid[segs_len][ix]),
            [(u0, 1.0), (u1, 1.0), (u1, 1.0), (u0, 1.0)],
            end_mi,
        )


def add_uv_ellipsoid(bm, center, radii, rot_euler=None, segments=20, rings=14, noise_amp=0.0, noise_freq=4.0, uv_layer=None):
    """Build a UV sphere deformed into an ellipsoid with optional organic feather-tuft noise."""
    if uv_layer is None:
        uv_layer = bm.loops.layers.uv.verify()
    sub = bmesh.new()
    bmesh.ops.create_uvsphere(sub, u_segments=segments, v_segments=rings, radius=1.0)
    rot_m = Euler(rot_euler, "XYZ").to_matrix() if rot_euler is not None else Matrix.Identity(3)

    vert_map = {}
    for v in sub.verts:
        p = Vector((v.co.x * radii[0], v.co.y * radii[1], v.co.z * radii[2]))
        if noise_amp > 0.0:
            n = noise.fractal(v.co * noise_freq + Vector((1.7, 3.2, 5.1)), 0.55, 2.0, 3)
            p += v.co.normalized() * (n * noise_amp)
        wp = center + (rot_m @ p)
        vert_map[v.index] = bm.verts.new(wp)

    for f in sub.faces:
        try:
            nf = bm.faces.new([vert_map[v.index] for v in f.verts])
            for lp, ov in zip(nf.loops, f.verts):
                ang = math.atan2(ov.co.y, ov.co.x) / (2.0 * math.pi) + 0.5
                lat = 0.5 + math.asin(max(-1.0, min(1.0, ov.co.z))) / math.pi
                lp[uv_layer].uv = (ang, lat)
        except ValueError:
            pass
    sub.free()


# ---------------------------------------------------------------------------
# Crag Builder (layered jagged weathered summit ledge with carved talon fissures)
# ---------------------------------------------------------------------------

def _cleave_rock_bmesh(bm, center, planes):
    """Slice a rock bmesh along tilted cleavage planes to create crisp geological facets."""
    for normal_dir, offset in planes:
        nrm = Vector(normal_dir).normalized()
        plane_co = center + nrm * offset
        geom = bm.verts[:] + bm.edges[:] + bm.faces[:]
        res = bmesh.ops.bisect_plane(
            bm,
            geom=geom,
            plane_co=plane_co,
            plane_no=nrm,
            clear_outer=True,
            clear_inner=False,
        )
        cut_edges = [e for e in res["geom_cut"] if isinstance(e, bmesh.types.BMEdge)]
        if cut_edges:
            bmesh.ops.contextual_create(bm, geom=cut_edges)


def build_crag(mats, subsurf_level=0):
    """
    Construct a sharp, steep, cleaved alpine crag peaking around Z = 1.60 m with
    stepped geological strata, razor-edged ridges, deep fissures, and a sheer
    forward-jutting promontory ledge along -Y where the eagle's talons bite in.
    Returns (list_of_mesh_objects, foot_ledge_anchors).
    """
    objs = []
    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.verify()

    n_layers = 22
    n_segs = 44
    base_z = 0.0
    top_z = 1.60

    # Dominant angular facet directions for bold planar rock cleavage (not a round cylinder)
    facet_angles = [i * (2.0 * math.pi / 9.0) + 0.18 * math.sin(i * 2.3) for i in range(9)]

    rings = []
    for li in range(n_layers):
        t = li / float(n_layers - 1)  # 0 at bottom, 1 at top lip
        # Wide monolithic cliff base skirt cleanly enveloping the procedural cliff pillar, tapering sharply to summit
        base_r = 2.48 * (1.0 - t) ** 1.42 + 0.35
        if t > 0.72:
            # Crisp overhanging shelf jutting out just beneath the summit ledge
            flare = math.sin((t - 0.72) / 0.28 * math.pi) * 0.13
            base_r += flare

        # Sharp stepped horizontal geological strata (sawtooth fracture ledges, not smooth sine)
        strata_phase = (t * 6.5) % 1.0
        strata_step = (0.095 if strata_phase < 0.32 else -0.055 * ((strata_phase - 0.32) / 0.68)) * (1.0 - 0.35 * t)
        z = base_z + t * top_z

        ring = []
        for si in range(n_segs):
            ang = 2.0 * math.pi * si / n_segs
            ca = math.cos(ang)
            sa = math.sin(ang)

            # Planar rock-face faceting: pull vertices toward nearest flat cleavage plane
            min_da = min(abs(math.atan2(math.sin(ang - fa), math.cos(ang - fa))) for fa in facet_angles)
            facet_scale = 1.0 / max(0.84, math.cos(min_da * 0.85))
            # Sharp vertical dihedral ridges along cleavage seams
            ridge_spike = max(0.0, 1.0 - abs(min_da - 0.32) / 0.10) * 0.085 * (1.0 - 0.25 * t)

            # Bold angular forward (-Y) cliff prow/nose + jagged rear spine
            ang_front = math.atan2(sa, ca)
            dist_to_front = abs(math.atan2(math.sin(ang_front + math.pi * 0.5), math.cos(ang_front + math.pi * 0.5)))
            promontory = max(0.0, 1.0 - dist_to_front / 0.68) ** 1.35 * (0.20 * t + 0.06)
            dist_to_back = abs(math.atan2(math.sin(ang_front - math.pi * 0.5), math.cos(ang_front - math.pi * 0.5)))
            back_ridge = max(0.0, 1.0 - dist_to_back / 0.80) ** 1.25 * (0.30 * (1.0 - 0.28 * t))

            # Multi-scale ridged fracture noise & deep Voronoi vertical/oblique fissures
            sample_p = Vector((ca * 1.65, sa * 1.65, t * 3.1)) + Vector((3.1, -2.4, 1.8))
            fn = noise.fractal(sample_p, 0.70, 2.15, 4)
            ridged = (1.0 - abs(fn)) * 2.0 - 1.0
            dists, _ = noise.voronoi(sample_p * 1.55)
            fissure_gap = dists[1] - dists[0]
            fissure_carve = -0.175 * max(0.0, 1.0 - fissure_gap / 0.18) ** 1.2

            r = (base_r + promontory + back_ridge) * (0.92 + 0.08 * facet_scale)
            r += strata_step + ridge_spike + ridged * (0.14 - 0.04 * t) + fn * (0.16 - 0.05 * t) + fissure_carve
            # Ensure bottom skirt never pinches inside the procedural cliff pillar (no poke-through holes)
            min_skirt_r = 2.28 * (1.0 - t / 0.32) if t < 0.32 else 0.24
            r = max(min_skirt_r, r)

            # Undercut sheer cliff face directly under the front (-Y) perch lip
            if sa < -0.58 and 0.62 < t < 0.94:
                undercut = math.sin((t - 0.62) / 0.32 * math.pi) * 0.12 * ((-sa - 0.58) / 0.42)
                r -= undercut

            # Offset summit slightly back (+Y) so forward promontory forms a sharp cliff lip over -Y abyss
            x = ca * r
            y = sa * r + 0.18 * t

            # Keep summit front (-Y) rock behind the sculpted perch corner lip (y >= -0.455) so talons never clip
            if li >= n_layers - 4 and sa < -0.55 and abs(x) < 0.30:
                y = max(y, -0.445)

            # Crisp stepped height breaks along rim; flat cleaved perch right under eagle
            z_off = (noise.noise(sample_p * 1.35) * 0.095 + fissure_carve * 0.35) * (0.35 + 0.65 * t)
            if li >= n_layers - 2:
                if sa < -0.55 and abs(ca) < 0.62:
                    # Crisp angular cliff lip where talons clasp
                    z_off = 0.012 * math.sin(x * 9.0) if li == n_layers - 1 else -0.025
                elif sa > 0.30:
                    # Sharp jagged rear crag tooth rising behind eagle
                    tooth = max(0.0, (sa - 0.30) / 0.70)
                    z_off += 0.24 * tooth + 0.06 * abs(math.sin(x * 5.2))

            # Carve sharp V-notched talon crevices on the front rim (-Y)
            if li >= n_layers - 3 and sa < -0.58:
                for fx_center in (-0.095, 0.095):
                    for dx in (-0.036, 0.0, 0.036):
                        gdist = abs(x - (fx_center + dx))
                        if gdist < 0.018:
                            notch = 1.0 - gdist / 0.018
                            z_off -= 0.038 * notch
                            y += 0.026 * notch

            v = bm.verts.new(Vector((x, y, z + z_off)))
            ring.append(v)
        rings.append(ring)

    # Connect cliff side walls
    for li in range(n_layers - 1):
        v0 = li / float(n_layers - 1) * 2.2
        v1 = (li + 1) / float(n_layers - 1) * 2.2
        for si in range(n_segs):
            sn = (si + 1) % n_segs
            u0 = si / float(n_segs) * 2.2
            u1 = (si + 1) / float(n_segs) * 2.2
            f = bm.faces.new((rings[li][si], rings[li][sn], rings[li + 1][sn], rings[li + 1][si]))
            f.material_index = 0
            for lp, uv in zip(f.loops, [(u0, v0), (u1, v0), (u1, v1), (u0, v1)]):
                lp[uv_layer].uv = uv

    # Close crag top with fractured stepped rock slabs (no smooth dome)
    top_ring = rings[-1]
    center_xy = Vector((0.0, 0.18, 0.0))
    mid_ring = []
    for si in range(n_segs):
        tv = top_ring[si].co
        mp = tv.lerp(Vector((center_xy.x, center_xy.y, top_z + 0.12)), 0.46)
        fn_top = noise.fractal(mp * 2.6 + Vector((2.1, -1.4, 0.7)), 0.68, 2.1, 3)
        mp.z += fn_top * 0.075
        if mp.y < -0.14 and abs(mp.x) < 0.28:
            # Keep eagle perch pad solid and level right at z ~ 1.60
            mp.z = 1.602 + 0.008 * math.sin(mp.x * 11.0)
        mid_ring.append(bm.verts.new(mp))

    apex_v = bm.verts.new(Vector((0.03, 0.24, top_z + 0.18)))
    for si in range(n_segs):
        sn = (si + 1) % n_segs
        f1 = bm.faces.new((top_ring[si], top_ring[sn], mid_ring[sn], mid_ring[si]))
        f2 = bm.faces.new((mid_ring[si], mid_ring[sn], apex_v))
        for f in (f1, f2):
            f.material_index = 0
            for lp in f.loops:
                co = lp.vert.co
                lp[uv_layer].uv = (co.x * 0.85 + 0.5, co.y * 0.85 + 0.5)

    # Close bottom cleanly so mesh is watertight
    bot_c = bm.verts.new(Vector((0.0, 0.0, 0.0)))
    for si in range(n_segs):
        sn = (si + 1) % n_segs
        f = bm.faces.new((rings[0][sn], rings[0][si], bot_c))
        for lp in f.loops:
            lp[uv_layer].uv = (0.5, 0.5)

    # Assign subtle alpine moss ONLY to a few upward-facing rock ledge crevices away from bare claw edge
    bm.normal_update()
    for f in bm.faces:
        fc = f.calc_center_median()
        if (
            f.normal.z > 0.64
            and fc.z > 0.85
            and not (fc.y < -0.18 and abs(fc.x) < 0.26)
        ):
            m_noise = noise.fractal(fc * 3.4 + Vector((5.2, -3.1, 1.9)), 0.6, 2.0, 3)
            if m_noise > 0.28:
                f.material_index = 1
            else:
                f.material_index = 0
        else:
            f.material_index = 0

    # Flat-shaded sharp rock facets (no Subsurf rounding!)
    crag_obj = make_mesh_object("Crag_Summit", bm, material=mats["rock"], smooth=False)
    crag_obj.data.materials.append(mats["lichen"])
    objs.append(crag_obj)

    # Scatter 4 sharp cleaved granite talus slabs wedged tightly into upper crag shoulders
    boulder_specs = [
        (Vector((0.44, 0.18, 1.38)), (0.21, 0.16, 0.15), (0.25, 0.42, 0.85), 11),
        (Vector((-0.48, 0.24, 1.32)), (0.25, 0.18, 0.19), (-0.32, 0.22, 1.42), 23),
        (Vector((0.56, -0.06, 1.18)), (0.22, 0.18, 0.20), (0.42, -0.24, 0.42), 37),
        (Vector((0.26, 0.40, 1.56)), (0.19, 0.15, 0.18), (-0.18, 0.35, 0.62), 67),
    ]
    for idx, (pos, rad, rot, bseed) in enumerate(boulder_specs):
        bbm = bmesh.new()
        uv_l = bbm.loops.layers.uv.verify()
        bmesh.ops.create_icosphere(bbm, subdivisions=2, radius=1.0)
        rot_m = Euler(rot, "XYZ").to_matrix()
        for v in bbm.verts:
            nv = noise.fractal(v.co * 2.1 + Vector((bseed, bseed * 0.4, 1.2)), 0.68, 2.1, 3)
            scaled = Vector((v.co.x * rad[0], v.co.y * rad[1], v.co.z * rad[2])) * (0.82 + 0.38 * nv)
            v.co = pos + (rot_m @ scaled)
        # Cleave 3 crisp fracture planes onto each boulder for authentic angular granite silhouette
        _cleave_rock_bmesh(bbm, pos, [
            ((0.7, -0.5, 0.6), min(rad) * 0.72),
            ((-0.8, -0.3, 0.4), min(rad) * 0.78),
            ((0.1, 0.8, 0.55), min(rad) * 0.74),
        ])
        bbm.normal_update()
        for f in bbm.faces:
            f.material_index = 1 if (f.normal.z > 0.76 and idx in (0, 1, 3)) else 0
            for lp in f.loops:
                lp[uv_l].uv = (lp.vert.co.x * 1.6, lp.vert.co.y * 1.6 + lp.vert.co.z)
        bobj = make_mesh_object(f"Crag_Boulder_{idx+1}", bbm, material=mats["rock"], smooth=False)
        bobj.data.materials.append(mats["lichen"])
        objs.append(bobj)

    # Sharp cleaved rocky promontory ledge directly under the eagle's talons (-Y lip at y = -0.470)
    p_lip = Vector((0.0, -0.33, 1.525))
    bm_lip = bmesh.new()
    uv_l = bm_lip.loops.layers.uv.verify()
    bmesh.ops.create_icosphere(bm_lip, subdivisions=2, radius=1.0)
    for v in bm_lip.verts:
        p = Vector((v.co.x * 0.33, v.co.y * 0.22, v.co.z * 0.165))
        nv = noise.fractal(v.co * 2.5 + Vector((8.1, -3.2, 2.5)), 0.68, 2.1, 3)
        p += Vector((nv * 0.036, nv * 0.026, nv * 0.018))
        v.co = p_lip + p
    # Cleave crisp upper perch plane (z = 1.600) and sheer slightly undercut front cliff edge (y = -0.470 at top)
    _cleave_rock_bmesh(bm_lip, p_lip, [
        ((0.0, 0.0, 1.0), 0.075),           # crisp top perch shelf at z = 1.600
        ((0.0, -0.96, -0.28), 0.114),       # front cliff lip at y = -0.470 (z=1.600), undercut to y = -0.435 (z=1.48)
        ((0.86, -0.46, 0.22), 0.255),       # angular right cleavage bevel
        ((-0.86, -0.46, 0.22), 0.255),      # angular left cleavage bevel
    ])
    bm_lip.normal_update()
    for f in bm_lip.faces:
        f.material_index = 0
        for lp in f.loops:
            lp[uv_l].uv = (lp.vert.co.x * 1.6 + 0.5, lp.vert.co.y * 1.6 + lp.vert.co.z)
    lip_obj = make_mesh_object("Crag_Perch_Corner", bm_lip, material=mats["rock"], smooth=False)
    objs.append(lip_obj)

    perch_info = {
        "left_foot": Vector((-0.092, -0.398, 1.602)),
        "right_foot": Vector((0.092, -0.398, 1.602)),
    }
    return objs, perch_info


# ---------------------------------------------------------------------------
# Eagle Builder (pose: perched, forward lean ~35 deg, clasping crag, wings half-spread)
# ---------------------------------------------------------------------------

def _feather_matrix(origin, direction, dorsal_normal, roll=0.0):
    """Build a 4x4 transform matrix where local +Y = direction, local +Z = dorsal_normal."""
    y_ax = direction.normalized()
    z_ax = dorsal_normal - y_ax * dorsal_normal.dot(y_ax)
    if z_ax.length < 1e-5:
        z_ax = Vector((0.0, 0.0, 1.0)) if abs(y_ax.z) < 0.9 else Vector((1.0, 0.0, 0.0))
        z_ax = z_ax - y_ax * z_ax.dot(y_ax)
    z_ax.normalize()
    x_ax = y_ax.cross(z_ax).normalized()
    if abs(roll) > 1e-5:
        rot = Matrix.Rotation(roll, 3, y_ax)
        x_ax = rot @ x_ax
        z_ax = rot @ z_ax
    m = Matrix((
        (x_ax.x, y_ax.x, z_ax.x, origin.x),
        (x_ax.y, y_ax.y, z_ax.y, origin.y),
        (x_ax.z, y_ax.z, z_ax.z, origin.z),
        (0.0,    0.0,    0.0,    1.0),
    ))
    return m


def _build_eagle_foot(bm_skin, bm_talon, foot_anchor, side=1.0, perch_y_edge=-0.470):
    """
    Build weathered scaly tarsus + 4 slender, articulated crooked toes (3 front arching
    cleanly OVER the sharp y=-0.470 cliff lip and curling down the outside face, 1 rear hallux)
    with distinct rounded knuckle joints and hooked dark-horn talons biting into the rock face.
    side = -1 for left foot (-X), +1 for right foot (+X).
    """
    uv_skin = bm_skin.loops.layers.uv.verify()
    uv_talon = bm_talon.loops.layers.uv.verify()

    ankle = foot_anchor + Vector((0.0, 0.024, 0.148))
    pad = foot_anchor + Vector((0.0, 0.0, 0.015))

    # Slender sinewy tarsus with subtle ankle/metatarsal contour
    tarsus_pts = [
        ankle + Vector((0.0, 0.02, 0.03)),
        ankle.lerp(pad, 0.35) + Vector((side * 0.003, 0.010, 0.0)),
        ankle.lerp(pad, 0.72) + Vector((side * 0.002, 0.004, 0.0)),
        pad + Vector((0.0, 0.0, 0.008)),
    ]
    tarsus_rad = [0.023, 0.0175, 0.0165, 0.019]
    tube_along_path(bm_skin, tarsus_pts, tarsus_rad, segs=10, uv_layer=uv_skin)

    # 3 slender forward toes arching cleanly OVER the y=-0.470 crag lip (no rock clipping!)
    # foot_anchor.y = -0.398 -> lip is 0.072m ahead; toes clear y=-0.482..-0.506 then curl down & inward
    front_specs = [
        # (x_splay, over_len, drop_depth, base_r, claw_len)
        (-side * 0.046, 0.092, 0.082, 0.0086, 0.052),  # inner
        (0.0,           0.112, 0.096, 0.0098, 0.060),  # middle (longest)
        (side * 0.050,  0.095, 0.084, 0.0088, 0.052),  # outer
    ]
    for dx, fwd, drop, r0, claw_len in front_specs:
        # 8-point crooked articulated arc: arches up slightly over top shelf, clears the -0.470 lip,
        # then bends sharply downward down the outer cliff face and curls back toward the rock
        pts = [
            pad + Vector((dx * 0.15, -0.004, 0.004)),
            pad + Vector((dx * 0.36, -fwd * 0.34, 0.014)),   # high proximal arch above shelf
            pad + Vector((dx * 0.56, -fwd * 0.64, 0.015)),   # 1st knuckle just before lip
            pad + Vector((dx * 0.72, -fwd * 0.88, 0.004)),   # clears sharp cliff edge cleanly!
            pad + Vector((dx * 0.84, -fwd * 1.02, -drop * 0.28)),  # 2nd knuckle outside rock face
            pad + Vector((dx * 0.92, -fwd * 1.00, -drop * 0.60)),  # curling down sheer cliff wall
            pad + Vector((dx * 0.95, -fwd * 0.88, -drop * 0.86)),  # 3rd knuckle tucking inward
            pad + Vector((dx * 0.94, -fwd * 0.72, -drop * 1.02)),  # distal toe tip pressing rock
        ]
        # Pronounced rounded phalangeal knuckle bulges alternating with slender shafts
        rads = [
            r0 * 1.04,
            r0 * 0.80,
            r0 * 1.22,  # 1st knuckle
            r0 * 0.76,
            r0 * 1.18,  # 2nd knuckle
            r0 * 0.74,
            r0 * 1.06,  # 3rd knuckle
            r0 * 0.64,
        ]
        tube_along_path(bm_skin, pts, rads, segs=10, uv_layer=uv_skin)

        # Curved needle-sharp dark-horn talon continuing cleanly inward (+Y) to bite into the rock face
        p_end = pts[-1]
        t_dir = (pts[-1] - pts[-2]).normalized()
        c_pts = [
            p_end,
            p_end + t_dir * (claw_len * 0.34) + Vector((0.0, 0.008, -claw_len * 0.10)),
            p_end + t_dir * (claw_len * 0.60) + Vector((0.0, 0.024, -claw_len * 0.28)),
            p_end + Vector((0.0, 0.042, -claw_len * 0.62)),
        ]
        c_rads = [r0 * 0.74, r0 * 0.52, r0 * 0.28, 0.0016]
        tube_along_path(bm_talon, c_pts, c_rads, segs=8, cap_start=False, cap_end=True, uv_layer=uv_talon)

    # 1 strong articulated rear hallux clamping backward & gripping down into the rock top
    h_pts = [
        pad + Vector((0.0, 0.012, 0.006)),
        pad + Vector((-side * 0.006, 0.042, 0.014)),
        pad + Vector((-side * 0.010, 0.072, 0.012)),
        pad + Vector((-side * 0.013, 0.098, -0.002)),
        pad + Vector((-side * 0.015, 0.112, -0.018)),
    ]
    h_rads = [0.0115, 0.0086, 0.0118, 0.0080, 0.0068]
    tube_along_path(bm_skin, h_pts, h_rads, segs=10, uv_layer=uv_skin)

    hp = h_pts[-1]
    hc_pts = [
        hp,
        hp + Vector((0.0, 0.012, -0.018)),
        hp + Vector((0.0, 0.004, -0.040)),
        hp + Vector((0.0, -0.012, -0.050)),
    ]
    hc_rads = [0.0078, 0.0056, 0.0032, 0.0015]
    tube_along_path(bm_talon, hc_pts, hc_rads, segs=8, cap_start=False, cap_end=True, uv_layer=uv_talon)


def _build_wing_feathers(bm_wing, bm_bone, shoulder, side=1.0):
    """
    Build one broad, powerful half-spread poised wing with smooth swept arch,
    meaty feathered leading-edge shield, and 5 densely overlapping tiers of 3D feathers.
    Material slots on bm_wing: 0=feather_dark, 1=feather_tip, 2=feather_gold.
    """
    # Smooth majestic swept arch: shoulder -> elbow -> wrist -> tip (no awkward zigzag kink)
    p_sh = shoulder
    p_el = p_sh + Vector((side * 0.17, 0.06, 0.015))
    p_wr = p_sh + Vector((side * 0.36, 0.04, 0.085))
    p_tp = p_sh + Vector((side * 0.60, 0.14, -0.015))

    # Full feathered arm fairing tapers organically deep inside shoulder torso
    bone_pts = [p_sh + Vector((-side * 0.06, 0.02, -0.01)), p_sh, p_el, p_wr, p_wr.lerp(p_tp, 0.55), p_tp]
    bone_rads = [0.072, 0.068, 0.052, 0.042, 0.026, 0.012]
    tube_along_path(bm_bone, bone_pts, bone_rads, segs=10, scale_xy=(0.72, 1.32))

    def _lerp_leading(u):
        if u < 0.34:
            return p_sh.lerp(p_el, u / 0.34)
        elif u < 0.68:
            return p_el.lerp(p_wr, (u - 0.34) / 0.34)
        else:
            return p_wr.lerp(p_tp, (u - 0.68) / 0.32)

    dorsal_base = Vector((side * 0.14, -0.26, 0.95)).normalized()

    # Tier 1: Primaries (10 broad dramatic fanning flight feathers)
    for i in range(10):
        f = i / 9.0
        root = p_wr.lerp(p_tp, f * 0.90) + Vector((0.0, 0.01, -0.008))
        ang_out = math.radians(lerp_val(34.0, 88.0, f))
        ang_down = math.radians(lerp_val(-22.0, -6.0, f))
        direction = Vector((
            side * math.sin(ang_out) * math.cos(ang_down),
            math.cos(ang_out) * math.cos(ang_down),
            math.sin(ang_down),
        )).normalized()
        flen = 0.46 * (0.80 + 0.24 * math.sin(f * math.pi * 0.90 + 0.2))
        fwid = 0.072 * (1.0 - 0.24 * f)
        dors = (dorsal_base + Vector((side * 0.08 * f, 0.0, 0.0))).normalized()
        m = _feather_matrix(root, direction, dors, roll=side * math.radians(5.0 - 10.0 * f))
        add_feather_blade(
            bm_wing, m,
            length=flen, width=fwid, camber=0.022, thickness=0.0056,
            segs_len=6, segs_w=2, asym=side * 0.22, tip_droop=0.030,
            mat_index=0, tip_mat_index=1,
        )

    # Tier 2: Secondaries (12 lush wide overlapping trailing feathers)
    for i in range(12):
        f = i / 11.0
        root = p_sh.lerp(p_wr, 0.08 + 0.88 * f) + Vector((0.0, 0.02, -0.004))
        ang_out = math.radians(lerp_val(12.0, 38.0, f))
        ang_down = math.radians(lerp_val(-26.0, -18.0, f))
        direction = Vector((
            side * math.sin(ang_out) * math.cos(ang_down),
            math.cos(ang_out) * math.cos(ang_down),
            math.sin(ang_down),
        )).normalized()
        flen = lerp_val(0.32, 0.37, f)
        fwid = 0.080
        m = _feather_matrix(root, direction, dorsal_base, roll=side * math.radians(4.0))
        add_feather_blade(
            bm_wing, m,
            length=flen, width=fwid, camber=0.019, thickness=0.0056,
            segs_len=5, segs_w=2, asym=side * 0.16, tip_droop=0.022,
            mat_index=0, tip_mat_index=1,
        )

    # Tier 3: Greater coverts (13 overlapping shield feathers shifted +normal)
    for i in range(13):
        f = i / 12.0
        root = _lerp_leading(0.06 + 0.86 * f) + dorsal_base * 0.016
        ang_out = math.radians(lerp_val(14.0, 72.0, f))
        ang_down = math.radians(lerp_val(-20.0, -10.0, f))
        direction = Vector((
            side * math.sin(ang_out) * math.cos(ang_down),
            math.cos(ang_out) * math.cos(ang_down),
            math.sin(ang_down),
        )).normalized()
        flen = lerp_val(0.22, 0.27, math.sin(f * math.pi))
        fwid = 0.070
        m = _feather_matrix(root, direction, dorsal_base, roll=side * math.radians(2.0 - 5.0 * f))
        add_feather_blade(
            bm_wing, m,
            length=flen, width=fwid, camber=0.016, thickness=0.0056,
            segs_len=4, segs_w=2, asym=side * 0.12, tip_droop=0.014,
            mat_index=0, tip_mat_index=1,
        )

    # Tier 4: Median / lesser coverts (14 plump layered feathers wrapping leading edge)
    for i in range(14):
        f = i / 13.0
        root = _lerp_leading(0.02 + 0.88 * f) + dorsal_base * 0.030
        ang_out = math.radians(lerp_val(16.0, 76.0, f))
        ang_down = math.radians(lerp_val(-16.0, -8.0, f))
        direction = Vector((
            side * math.sin(ang_out) * math.cos(ang_down),
            math.cos(ang_out) * math.cos(ang_down),
            math.sin(ang_down),
        )).normalized()
        flen = lerp_val(0.13, 0.165, math.sin(f * math.pi))
        fwid = 0.062
        m = _feather_matrix(root, direction, dorsal_base, roll=side * math.radians(-2.0))
        add_feather_blade(
            bm_wing, m,
            length=flen, width=fwid, camber=0.014, thickness=0.0058,
            segs_len=4, segs_w=2, asym=0.0, tip_droop=0.010,
            mat_index=2 if (i % 3 == 0) else 0, tip_mat_index=1,
        )

    # Tier 5: Scapulars (8 overlapping feathers bridging wing root to back)
    for i in range(8):
        f = i / 7.0
        root = p_sh + Vector((-side * 0.03 + side * 0.09 * f, 0.02 + 0.10 * f, 0.048 - 0.02 * f))
        direction = Vector((side * (0.18 + 0.22 * f), 0.90, -0.34)).normalized()
        m = _feather_matrix(root, direction, dorsal_base, roll=side * math.radians(8.0))
        add_feather_blade(
            bm_wing, m,
            length=0.22 - 0.03 * f, width=0.068, camber=0.015, thickness=0.0058,
            segs_len=4, segs_w=2, asym=0.0, tip_droop=0.012,
            mat_index=0, tip_mat_index=2 if i < 2 else 1,
        )


def lerp_val(a, b, t):
    return a + (b - a) * t


def build_eagle(mats, perch_info):
    objs = []
    left_foot = perch_info["left_foot"]
    right_foot = perch_info["right_foot"]
    mid_feet = (left_foot + right_foot) * 0.5

    # Coordinate anchors: eagle stands at mid_feet, leans forward (~35 deg) over -Y abyss
    torso_center = mid_feet + Vector((0.0, 0.04, 0.39))
    neck_base = torso_center + Vector((0.0, -0.14, 0.19))
    head_center = neck_base + Vector((0.0, -0.10, 0.145))

    # --- 1. Body, Neck, Feathered Thighs & Wing Bones ---
    bm_body = bmesh.new()
    # Main torso ellipsoid tilted forward (-34 deg around X: -Y head tilts UP, +Y tail tilts DOWN)
    add_uv_ellipsoid(
        bm_body, torso_center, (0.158, 0.275, 0.148),
        rot_euler=(math.radians(-34.0), 0.0, 0.0),
        segments=24, rings=16, noise_amp=0.006, noise_freq=5.2,
    )
    # Fuller breast keel
    add_uv_ellipsoid(
        bm_body, torso_center + Vector((0.0, -0.09, 0.03)), (0.142, 0.175, 0.142),
        rot_euler=(math.radians(-28.0), 0.0, 0.0),
        segments=18, rings=12, noise_amp=0.005, noise_freq=6.0,
    )
    # Streamlined rump tapering cleanly into tail root (no bulbous separate lobe)
    add_uv_ellipsoid(
        bm_body, torso_center + Vector((0.0, 0.19, -0.11)), (0.105, 0.155, 0.082),
        rot_euler=(math.radians(-32.0), 0.0, 0.0),
        segments=16, rings=10, noise_amp=0.004, noise_freq=5.5,
    )
    # Muscular neck tube
    neck_pts = [
        torso_center + Vector((0.0, -0.10, 0.12)),
        neck_base,
        neck_base.lerp(head_center, 0.55) + Vector((0.0, -0.01, 0.01)),
        head_center + Vector((0.0, 0.03, -0.01)),
    ]
    tube_along_path(bm_body, neck_pts, [0.118, 0.092, 0.078, 0.068], segs=16)

    # Heavily feathered thighs ("trousers") connecting torso to yellow tarsi
    for side, f_anchor in ((-1.0, left_foot), (1.0, right_foot)):
        hip = torso_center + Vector((side * 0.105, -0.02, -0.12))
        ankle = f_anchor + Vector((0.0, 0.02, 0.14))
        thigh_pts = [
            hip,
            hip.lerp(ankle, 0.52) + Vector((side * 0.012, -0.025, 0.01)),
            ankle + Vector((0.0, 0.01, 0.02)),
        ]
        tube_along_path(bm_body, thigh_pts, [0.088, 0.064, 0.036], segs=12)

    # --- 2. Head, Brow Ridges (Golden Nape / Head uses rich golden-brown) ---
    bm_head = bmesh.new()
    # Flat-crowned noble raptor skull pitched downward ~20 deg
    add_uv_ellipsoid(
        bm_head, head_center, (0.074, 0.108, 0.068),
        rot_euler=(math.radians(-18.0), 0.0, 0.0),
        segments=20, rings=14, noise_amp=0.003, noise_freq=7.0,
    )
    # Pronounced fierce overhanging supraorbital brow ridges
    for side in (-1.0, 1.0):
        brow_c = head_center + Vector((side * 0.056, -0.044, 0.020))
        add_uv_ellipsoid(
            bm_head, brow_c, (0.028, 0.054, 0.016),
            rot_euler=(math.radians(-24.0), side * math.radians(22.0), side * math.radians(-18.0)),
            segments=12, rings=8,
        )

    # Sleek, thin, tightly shingled golden nape hackles flowing seamlessly into the dorsal mantle
    nape_rows = [
        # (z_off, y_off, rx, ry, count, length, width, arc_deg)
        (0.116, -0.044, 0.060, 0.062, 11, 0.085, 0.026, 84.0),
        (0.080, -0.024, 0.070, 0.072, 13, 0.098, 0.028, 90.0),
        (0.044, -0.002, 0.082, 0.082, 14, 0.110, 0.030, 96.0),
        (0.008,  0.024, 0.094, 0.092, 15, 0.120, 0.032, 100.0),
        (-0.028, 0.054, 0.106, 0.102, 15, 0.128, 0.034, 96.0),
    ]
    for r_idx, (z_off, y_off, rx, ry, count, flen, fwid, arc_deg) in enumerate(nape_rows):
        for i in range(count):
            t = (i / float(count - 1)) * 2.0 - 1.0
            stagger = (0.5 / count) if (r_idx % 2 == 1) else 0.0
            ang = max(-1.0, min(1.0, t + stagger)) * math.radians(arc_deg)
            origin = neck_base + Vector((
                math.sin(ang) * rx,
                y_off + math.cos(ang) * ry,
                z_off - 0.008 * abs(t),
            ))
            # Lie flush along the curved neck-to-back streamline
            prog = r_idx / 4.0
            stream_y = 0.80 + 0.08 * math.cos(ang) + 0.06 * prog
            stream_z = -0.60 + 0.10 * prog
            stream_x = math.sin(ang) * (0.20 + 0.08 * prog)
            dir_v = Vector((stream_x, stream_y, stream_z)).normalized()
            nrm = Vector((math.sin(ang) * 0.88, math.cos(ang) * 0.65, 0.52 + 0.18 * prog)).normalized()
            roll_jitter = -math.sin(ang) * math.radians(5.0)
            m = _feather_matrix(origin, dir_v, nrm, roll=roll_jitter)
            add_feather_blade(
                bm_head, m,
                length=flen, width=fwid, camber=0.0042, thickness=0.0018,
                segs_len=4, segs_w=2, asym=0.0, tip_droop=0.003, mat_index=0,
            )

    # Flush dorsal mantle, back & rump feather shingles seated right ON the -34 deg torso surface
    # Local spine points rotated by -34 deg around X: y' = 0.829*y + 0.559*z, z' = -0.559*y + 0.829*z
    dorsal_rows = [
        # (y_off, z_off, half_w, count, flen, fwid, pitch_deg)
        (-0.02,  0.192, 0.115, 9,  0.145, 0.048, -32.0),
        ( 0.04,  0.150, 0.126, 10, 0.155, 0.050, -34.0),
        ( 0.10,  0.105, 0.124, 9,  0.160, 0.050, -34.0),
        ( 0.16,  0.056, 0.110, 8,  0.160, 0.048, -34.0),
        ( 0.22,  0.005, 0.094, 7,  0.155, 0.046, -32.0),
        ( 0.27, -0.045, 0.076, 6,  0.145, 0.044, -30.0),
    ]
    for r_idx, (dy, dz, hw, count, flen, fwid, p_deg) in enumerate(dorsal_rows):
        for i in range(count):
            t = (i / float(count - 1)) * 2.0 - 1.0
            arch_z = -0.042 * (t * t)
            origin = torso_center + Vector((t * hw, dy + 0.016 * abs(t), dz + arch_z))
            pitch = math.radians(p_deg)
            yaw = t * math.radians(10.0)
            dir_v = Vector((
                math.sin(yaw) * math.cos(pitch),
                math.cos(yaw) * math.cos(pitch),
                math.sin(pitch),
            )).normalized()
            nrm = Vector((t * 0.42, 0.48, 0.80)).normalized()
            m = _feather_matrix(origin, dir_v, nrm, roll=-t * math.radians(12.0))
            add_feather_blade(
                bm_body, m,
                length=flen, width=fwid, camber=0.005, thickness=0.0020,
                segs_len=4, segs_w=2, asym=0.0, tip_droop=0.004, mat_index=0,
            )

    # Sleek, flush breast feather layers breaking up chest silhouette
    for row in range(3):
        count = 7 + row
        for i in range(count):
            t = (i / float(count - 1)) * 2.0 - 1.0
            ang = t * math.radians(56.0)
            origin = torso_center + Vector((
                math.sin(ang) * (0.112 + 0.012 * row),
                -0.195 - 0.020 * (2 - row) + 0.042 * abs(t),
                0.145 - 0.078 * row,
            ))
            dir_v = Vector((math.sin(ang) * 0.16, -0.22 + 0.10 * row, -0.94)).normalized()
            nrm = Vector((math.sin(ang) * 0.58, -0.82, 0.24)).normalized()
            m = _feather_matrix(origin, dir_v, nrm)
            add_feather_blade(
                bm_body, m,
                length=0.105, width=0.036, camber=0.006, thickness=0.0024,
                segs_len=4, segs_w=2, asym=0.0, tip_droop=0.005, mat_index=0,
            )

    # --- 3. Eyes (Amber Iris + Black Pupil) ---
    bm_eye_amber = bmesh.new()
    bm_eye_pupil = bmesh.new()
    for side in (-1.0, 1.0):
        eye_pos = head_center + Vector((side * 0.056, -0.046, 0.006))
        add_uv_ellipsoid(bm_eye_amber, eye_pos, (0.017, 0.017, 0.017), segments=14, rings=10)
        pupil_pos = eye_pos + Vector((side * 0.011, -0.012, -0.002))
        add_uv_ellipsoid(bm_eye_pupil, pupil_pos, (0.009, 0.009, 0.009), segments=10, rings=8)

    # --- 4. Hooked Beak (Yellow Cere + Tall Upper Mandible + Dark Hook Tip + Lower Mandible) ---
    bm_beak = bmesh.new()
    bm_beak_tip = bmesh.new()
    bm_skin = bmesh.new()

    beak_root = head_center + Vector((0.0, -0.095, -0.012))
    # Yellow cere collar at beak base
    cere_pts = [beak_root + Vector((0.0, 0.024, 0.004)), beak_root + Vector((0.0, -0.010, -0.002))]
    tube_along_path(bm_skin, cere_pts, [0.036, 0.028], segs=12, scale_xy=(0.76, 1.15))

    # Upper mandible extending straight out then curving sharply downward into robust lethal hook
    upper_pts = [
        beak_root + Vector((0.0, 0.006, 0.004)),
        beak_root + Vector((0.0, -0.040, 0.000)),
        beak_root + Vector((0.0, -0.078, -0.014)),
        beak_root + Vector((0.0, -0.102, -0.036)),
    ]
    upper_rads = [0.030, 0.026, 0.020, 0.0145]
    tube_along_path(bm_beak, upper_pts, upper_rads, segs=12, scale_xy=(0.62, 1.24))

    # Seamless dark-horn hooked tip continuing the upper mandible curve
    hook_pts = [
        beak_root + Vector((0.0, -0.092, -0.028)),
        beak_root + Vector((0.0, -0.112, -0.054)),
        beak_root + Vector((0.0, -0.114, -0.078)),
        beak_root + Vector((0.0, -0.102, -0.096)),
    ]
    hook_rads = [0.0155, 0.0115, 0.0068, 0.0018]
    tube_along_path(bm_beak_tip, hook_pts, hook_rads, segs=10, scale_xy=(0.62, 1.18))

    # Tucked lower mandible defining the gape line
    lower_pts = [
        beak_root + Vector((0.0, 0.006, -0.024)),
        beak_root + Vector((0.0, -0.036, -0.026)),
        beak_root + Vector((0.0, -0.072, -0.032)),
        beak_root + Vector((0.0, -0.092, -0.040)),
    ]
    lower_rads = [0.020, 0.016, 0.010, 0.0045]
    tube_along_path(bm_beak, lower_pts, lower_rads, segs=8, scale_xy=(0.68, 0.72))

    # --- 5. Feet & Crooked Talons Clasping the Crag ---
    bm_talon = bmesh.new()
    _build_eagle_foot(bm_skin, bm_talon, left_foot, side=-1.0)
    _build_eagle_foot(bm_skin, bm_talon, right_foot, side=1.0)

    # --- 6. Wings (Half-spread poised stance, multi-tier solid feathers) ---
    bm_feathers = bmesh.new()
    left_sh = torso_center + Vector((-0.105, -0.055, 0.105))
    right_sh = torso_center + Vector((0.105, -0.055, 0.105))
    _build_wing_feathers(bm_feathers, bm_body, left_sh, side=-1.0)
    _build_wing_feathers(bm_feathers, bm_body, right_sh, side=1.0)

    # --- 7. Tail Feathers (12 fanned solid blades + 7 upper coverts) ---
    tail_root = torso_center + Vector((0.0, 0.25, -0.14))
    for i in range(12):
        t = (i / 11.0) * 2.0 - 1.0  # -1..+1
        yaw = t * math.radians(26.0)
        pitch = math.radians(-30.0 - 3.0 * abs(t))
        dir_v = Vector((
            math.sin(yaw) * math.cos(pitch),
            math.cos(yaw) * math.cos(pitch),
            math.sin(pitch),
        )).normalized()
        nrm = Vector((math.sin(yaw) * 0.15, 0.45, 0.88)).normalized()
        origin = tail_root + Vector((t * 0.055, 0.0, -0.004 * abs(t)))
        m = _feather_matrix(origin, dir_v, nrm, roll=-t * math.radians(6.0))
        add_feather_blade(
            bm_feathers, m,
            length=0.31 - 0.03 * abs(t), width=0.054, camber=0.018, thickness=0.0052,
            segs_len=5, segs_w=2, asym=0.0, tip_droop=0.016,
            mat_index=0, tip_mat_index=1,
        )
    # Upper tail coverts
    for i in range(7):
        t = (i / 6.0) * 2.0 - 1.0
        yaw = t * math.radians(22.0)
        pitch = math.radians(-26.0)
        dir_v = Vector((
            math.sin(yaw) * math.cos(pitch),
            math.cos(yaw) * math.cos(pitch),
            math.sin(pitch),
        )).normalized()
        nrm = Vector((0.0, 0.42, 0.90)).normalized()
        origin = tail_root + Vector((t * 0.048, -0.02, 0.022))
        m = _feather_matrix(origin, dir_v, nrm)
        add_feather_blade(
            bm_feathers, m,
            length=0.145, width=0.048, camber=0.014, thickness=0.0050,
            segs_len=4, segs_w=2, asym=0.0, tip_droop=0.008,
            mat_index=0, tip_mat_index=2,
        )

    # Convert bmeshes into clean Blender objects
    obj_body = make_mesh_object("Eagle_Body", bm_body, material=mats["feather_dark"], smooth=True)
    obj_head = make_mesh_object("Eagle_Head_Nape", bm_head, material=mats["feather_gold"], smooth=True)
    obj_feathers = make_mesh_object("Eagle_Wings_Tail", bm_feathers, material=mats["feather_dark"], smooth=True)
    obj_feathers.data.materials.append(mats["feather_tip"])
    obj_feathers.data.materials.append(mats["feather_gold"])
    obj_beak = make_mesh_object("Eagle_Beak", bm_beak, material=mats["beak_horn"], smooth=True)
    obj_beak_tip = make_mesh_object("Eagle_Beak_Tip", bm_beak_tip, material=mats["beak_tip"], smooth=True)
    obj_skin = make_mesh_object("Eagle_Feet_Cere", bm_skin, material=mats["foot_skin"], smooth=True)
    obj_talons = make_mesh_object("Eagle_Talons", bm_talon, material=mats["talon_horn"], smooth=True)
    obj_eye_a = make_mesh_object("Eagle_Eyes_Amber", bm_eye_amber, material=mats["eye_amber"], smooth=True)
    obj_eye_p = make_mesh_object("Eagle_Eyes_Pupil", bm_eye_pupil, material=mats["eye_pupil"], smooth=True)

    objs.extend([obj_body, obj_head, obj_feathers, obj_beak, obj_beak_tip, obj_skin, obj_talons, obj_eye_a, obj_eye_p])
    return objs


# ---------------------------------------------------------------------------
# Optional Preview Render (only invoked when `-- --preview` is passed)
# ---------------------------------------------------------------------------

def render_preview(out_path):
    scene = bpy.context.scene
    scene.render.resolution_x = 800
    scene.render.resolution_y = 800
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.filepath = out_path

    # Use Cycles CPU in headless environments (avoids Vulkan/EEVEE driver shader issues)
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = 16
    scene.cycles.use_denoising = False

    world = bpy.data.worlds.new("PreviewWorld")
    scene.world = world
    if world.use_nodes:
        bg = world.node_tree.nodes.get("Background")
        if bg:
            bg.inputs[0].default_value = (0.28, 0.38, 0.54, 1.0)
            bg.inputs[1].default_value = 0.9

    # Key rim sun + warm front fill
    sun_data = bpy.data.lights.new("SunKey", type="SUN")
    sun_data.energy = 3.2
    sun_data.color = (1.0, 0.88, 0.68)
    sun = bpy.data.objects.new("SunKey", sun_data)
    sun.rotation_euler = Euler((math.radians(52), math.radians(-18), math.radians(145)), "XYZ")
    link_obj(sun)

    fill_data = bpy.data.lights.new("Fill", type="AREA")
    fill_data.energy = 110.0
    fill_data.size = 2.6
    fill_data.color = (0.85, 0.90, 1.0)
    fill = bpy.data.objects.new("Fill", fill_data)
    fill.location = Vector((-2.4, -2.6, 2.8))
    direction = Vector((0.0, -0.2, 1.9)) - fill.location
    fill.rotation_euler = direction.to_track_quat("-Z", "Y").to_euler()
    link_obj(fill)

    cam_data = bpy.data.cameras.new("PreviewCam")
    cam_data.lens = 50.0
    cam = bpy.data.objects.new("PreviewCam", cam_data)
    cam.location = Vector((-1.45, -1.85, 2.38))
    cam_dir = Vector((0.0, -0.22, 1.88)) - cam.location
    cam.rotation_euler = cam_dir.to_track_quat("-Z", "Y").to_euler()
    link_obj(cam)
    scene.camera = cam

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    bpy.ops.render.render(write_still=True)
    print(f"[preview] Saved {out_path} via {scene.render.engine}")


# ---------------------------------------------------------------------------
# Self-Check Re-import
# ---------------------------------------------------------------------------

def verify_reimport(glb_path):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.ops.import_scene.gltf(filepath=glb_path)

    meshes = [o for o in bpy.context.scene.objects if o.type == "MESH"]
    total_polys = 0
    total_tris = 0
    mat_names = set()
    min_v = Vector((1e9, 1e9, 1e9))
    max_v = Vector((-1e9, -1e9, -1e9))

    for obj in meshes:
        total_polys += len(obj.data.polygons)
        obj.data.calc_loop_triangles()
        total_tris += len(obj.data.loop_triangles)
        for m in obj.data.materials:
            if m:
                mat_names.add(m.name)
        mw = obj.matrix_world
        for v in obj.data.vertices:
            wv = mw @ v.co
            min_v.x = min(min_v.x, wv.x)
            min_v.y = min(min_v.y, wv.y)
            min_v.z = min(min_v.z, wv.z)
            max_v.x = max(max_v.x, wv.x)
            max_v.y = max(max_v.y, wv.y)
            max_v.z = max(max_v.z, wv.z)

    size = max_v - min_v
    print(
        f"[verify] Re-import OK: {len(meshes)} meshes, {total_polys:,} polys, {total_tris:,} tris, "
        f"bbox=({size.x:.3f}, {size.y:.3f}, {size.z:.3f})m"
    )
    print(f"[verify] Materials ({len(mat_names)}): {sorted(mat_names)}")
    if total_polys > 35000 or total_tris > 35000:
        raise RuntimeError(f"Budget exceeded: polys={total_polys}, tris={total_tris} (> 35,000)")


# ---------------------------------------------------------------------------
# Entry Point
# ---------------------------------------------------------------------------

def main():
    argv = sys.argv
    do_preview = "--preview" in argv
    random.seed(7)
    print(f"[build_eagle] Blender {bpy.app.version_string} | Output dir: {MODELS_DIR}")

    # Sharp faceted crag uses subsurf_lvl=0 (no rounding)
    subsurf_lvl = 0
    clear_scene()
    mats = build_materials()
    crag_objs, perch_info = build_crag(mats, subsurf_level=subsurf_lvl)
    eagle_objs = build_eagle(mats, perch_info)
    all_objs = crag_objs + eagle_objs

    total_tris = finalize_and_check_objects(all_objs, "eagle_on_crag")
    total_polys = sum(len(o.data.polygons) for o in all_objs if o.type == "MESH")
    print(f"[stats] subsurf={subsurf_lvl}: polys={total_polys:,}, tris={total_tris:,}")
    if total_polys > 35000 or total_tris > 35000:
        raise RuntimeError(f"Unable to fit under 35k budget: polys={total_polys}, tris={total_tris}")

    out_path = os.path.join(MODELS_DIR, "eagle_on_crag.glb")
    export_glb(all_objs, out_path)

    if do_preview:
        preview_path = r"C:\Users\Administrator\.gemini\antigravity\brain\f05d93be-828b-4775-a5ca-0cf8075d1ef9\scratch\eagle_preview.png"
        render_preview(preview_path)

    verify_reimport(out_path)
    print("[build_eagle] DONE.")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        import traceback
        traceback.print_exc()
        sys.exit(1)
