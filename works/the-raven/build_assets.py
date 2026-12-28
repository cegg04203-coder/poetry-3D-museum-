"""
Headless Blender modeling & GLB export script for Edgar Allan Poe's "The Raven"
(D:\\Poetry3D_Museum\\works\\the-raven)

Run headlessly:
    blender --background --python works/the-raven/build_assets.py

Generates two self-contained, PBR-textured, lightweight (< 30k tris each) GLB assets:
    1. works/the-raven/models/pallas_bust_and_raven.glb
       - Classical Greek marble Bust of Pallas Athena (turned socle, draped shoulders,
         sculpted face, wavy hair, pushed-back Corinthian helmet & fluted crest)
       - Perched black Raven (streamlined body, shaggy throat hackles, hooked beak,
         glossy dark eyes, slightly spread layered wings, wedged tail feathers, talons)
    2. works/the-raven/models/victorian_chair.glb
       - Ornate Victorian dark-crimson tufted velvet high-back wing armchair
         (curved cabriole walnut legs, bevelled scrolled armrests, arched carved crest,
         diamond-tufted cushioned backrest, softly creased seat pillow, brass studs)

Orientation convention:
    Modeled in Blender (+Z up, front facing -Y) and exported with export_yup=True so
    Three.js receives +Y up, base resting on y = 0, front facing +Z.
"""

import math
import os
import sys

import bpy
import bmesh
from mathutils import Vector, Matrix, Euler
import numpy as np


# ---------------------------------------------------------------------------
# Paths & Scene Helpers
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
    if smooth:
        mesh.polygons.foreach_set("use_smooth", [True] * len(mesh.polygons))
    mesh.update()
    obj = bpy.data.objects.new(name, mesh)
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

        # Ensure outward normals and smooth shading
        bm = bmesh.new()
        bm.from_mesh(obj.data)
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        bm.to_mesh(obj.data)
        bm.free()
        obj.data.polygons.foreach_set("use_smooth", [True] * len(obj.data.polygons))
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
# Procedural NumPy PBR Texture Generators (Packed into Blender Images -> GLB)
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


def create_marble_material():
    """Matte aged Carrara/Pentelic marble (roughness ~0.68-0.78) with delicate veining."""
    res = 256
    y, x = np.mgrid[0:res, 0:res] / float(res)
    f1 = _periodic_fbm(res, [(2, 1.0), (4, 0.55), (8, 0.28), (16, 0.14)], seed=101)
    f2 = _periodic_fbm(res, [(3, 0.9), (7, 0.45), (14, 0.22)], seed=202)
    grain = _periodic_fbm(res, [(18, 0.6), (34, 0.4)], seed=303)

    # Diagonal soft marble veins
    vein_wave = np.sin((x * 2.5 + y * 1.8 + f1 * 1.45) * 2.0 * math.pi)
    vein = np.power(1.0 - np.abs(vein_wave), 5.0)
    vein2 = np.power(1.0 - np.abs(np.sin((x * 4.0 - y * 2.2 + f2 * 1.2) * 2.0 * math.pi)), 7.0)
    vein_mask = np.clip(vein * 0.52 + vein2 * 0.34, 0.0, 1.0)

    # Warm parchment-ivory stone with cool slate-grey veins (never stark pure white)
    rgba = np.empty((res, res, 4), dtype=np.float32)
    base_r = 0.855 - f2 * 0.055 - vein_mask * 0.21 + (grain - 0.5) * 0.03
    base_g = 0.832 - f2 * 0.055 - vein_mask * 0.19 + (grain - 0.5) * 0.03
    base_b = 0.790 - f2 * 0.045 - vein_mask * 0.14 + (grain - 0.5) * 0.03
    rgba[..., 0] = base_r
    rgba[..., 1] = base_g
    rgba[..., 2] = base_b
    rgba[..., 3] = 1.0
    base_img = _image_from_rgba("MarbleBase", rgba, "sRGB")

    # Matte roughness strictly in 0.66 - 0.80 range
    rough_val = np.clip(0.71 + vein_mask * 0.07 + (grain - 0.5) * 0.08, 0.65, 0.81)
    r_rgba = np.stack([rough_val, rough_val, rough_val, np.ones_like(rough_val)], axis=-1)
    rough_img = _image_from_rgba("MarbleRough", r_rgba, "Non-Color")

    height = grain * 0.35 + f2 * 0.35 - vein_mask * 0.28
    norm_img = _height_to_normal_image("MarbleNormal", height, strength=1.2)

    return make_pbr_material(
        "PallasMarble",
        base_img=base_img,
        rough_img=rough_img,
        normal_img=norm_img,
        metallic=0.0,
        roughness=0.74,
        normal_strength=0.35,
        specular=0.35,
    )


def create_raven_feather_material():
    """Deep desaturated blue-black plumage with fine feather barb lines & cool sheen."""
    res = 256
    y, x = np.mgrid[0:res, 0:res] / float(res)
    f1 = _periodic_fbm(res, [(3, 0.8), (8, 0.4), (18, 0.2)], seed=404)

    # Fine diagonal feather barbs + overlapping shingle ridges
    barbs = 0.5 + 0.5 * np.sin((x * 46.0 + np.sin(y * 12.0 * math.pi) * 1.2) * 2.0 * math.pi)
    shingles = 0.5 + 0.5 * np.sin((y * 14.0 + f1 * 0.9) * 2.0 * math.pi)
    irid = np.clip(f1 * 0.65 + shingles * 0.35, 0.0, 1.0)

    # Lifted crow blue-black (never dead #000000!) so form reads under moonlight & firelight
    rgba = np.empty((res, res, 4), dtype=np.float32)
    rgba[..., 0] = 0.072 + irid * 0.032 + barbs * 0.012
    rgba[..., 1] = 0.082 + irid * 0.042 + barbs * 0.015
    rgba[..., 2] = 0.118 + irid * 0.068 + barbs * 0.022
    rgba[..., 3] = 1.0
    base_img = _image_from_rgba("RavenBase", rgba, "sRGB")

    # Subtle satin feather gloss (0.34 - 0.52)
    rough_val = np.clip(0.45 - irid * 0.09 + (1.0 - barbs) * 0.06, 0.33, 0.54)
    r_rgba = np.stack([rough_val, rough_val, rough_val, np.ones_like(rough_val)], axis=-1)
    rough_img = _image_from_rgba("RavenRough", r_rgba, "Non-Color")

    height = barbs * 0.55 + shingles * 0.45
    norm_img = _height_to_normal_image("RavenNormal", height, strength=2.2)

    return make_pbr_material(
        "RavenPlumage",
        base_img=base_img,
        rough_img=rough_img,
        normal_img=norm_img,
        metallic=0.16,
        roughness=0.42,
        normal_strength=0.48,
        specular=0.58,
        sheen_weight=0.45,
        sheen_roughness=0.38,
        sheen_tint=(0.35, 0.44, 0.72, 1.0),
    )


def create_raven_beak_material():
    return make_pbr_material(
        "RavenBeak",
        base_color=(0.085, 0.088, 0.105, 1.0),
        metallic=0.12,
        roughness=0.34,
        specular=0.62,
    )


def create_raven_eye_material():
    return make_pbr_material(
        "RavenEye",
        base_color=(0.03, 0.025, 0.03, 1.0),
        metallic=0.1,
        roughness=0.06,
        specular=0.95,
    )


def create_crimson_velvet_material():
    """Victorian deep crimson velvet with rich weave micro-texture and ruby grazing sheen."""
    res = 256
    y, x = np.mgrid[0:res, 0:res] / float(res)
    f1 = _periodic_fbm(res, [(3, 0.9), (7, 0.5), (15, 0.25)], seed=707)
    pile = _periodic_fbm(res, [(24, 0.6), (48, 0.4)], seed=808)
    weave = 0.5 + 0.25 * np.sin(x * 64.0 * math.pi) + 0.25 * np.sin(y * 64.0 * math.pi)

    rgba = np.empty((res, res, 4), dtype=np.float32)
    rgba[..., 0] = 0.36 + f1 * 0.11 + (pile - 0.5) * 0.05
    rgba[..., 1] = 0.055 + f1 * 0.024 + (pile - 0.5) * 0.015
    rgba[..., 2] = 0.088 + f1 * 0.032 + (pile - 0.5) * 0.02
    rgba[..., 3] = 1.0
    base_img = _image_from_rgba("VelvetBase", rgba, "sRGB")

    rough_val = np.clip(0.84 - f1 * 0.08 + (1.0 - pile) * 0.06, 0.74, 0.92)
    r_rgba = np.stack([rough_val, rough_val, rough_val, np.ones_like(rough_val)], axis=-1)
    rough_img = _image_from_rgba("VelvetRough", r_rgba, "Non-Color")

    height = pile * 0.55 + weave * 0.25 + f1 * 0.20
    norm_img = _height_to_normal_image("VelvetNormal", height, strength=1.5)

    return make_pbr_material(
        "VictorianVelvet",
        base_img=base_img,
        rough_img=rough_img,
        normal_img=norm_img,
        metallic=0.0,
        roughness=0.84,
        normal_strength=0.38,
        specular=0.22,
        sheen_weight=0.88,
        sheen_roughness=0.42,
        sheen_tint=(0.82, 0.24, 0.32, 1.0),
    )


def create_dark_walnut_material():
    """Carved Victorian mahogany/walnut wood with longitudinal grain & satin polish."""
    res = 256
    y, x = np.mgrid[0:res, 0:res] / float(res)
    f1 = _periodic_fbm(res, [(2, 1.0), (5, 0.45), (12, 0.2)], seed=505)
    rings = 0.5 + 0.5 * np.sin((x * 10.0 + f1 * 1.9 + np.sin(y * 2.0 * math.pi) * 0.25) * 2.0 * math.pi)
    pores = _periodic_fbm(res, [(16, 0.5), (32, 0.5)], seed=606)

    rgba = np.empty((res, res, 4), dtype=np.float32)
    rgba[..., 0] = 0.165 + rings * 0.095 + (pores - 0.5) * 0.025
    rgba[..., 1] = 0.090 + rings * 0.052 + (pores - 0.5) * 0.015
    rgba[..., 2] = 0.056 + rings * 0.032 + (pores - 0.5) * 0.010
    rgba[..., 3] = 1.0
    base_img = _image_from_rgba("WalnutBase", rgba, "sRGB")

    rough_val = np.clip(0.38 + (1.0 - rings) * 0.12 + pores * 0.06, 0.30, 0.54)
    r_rgba = np.stack([rough_val, rough_val, rough_val, np.ones_like(rough_val)], axis=-1)
    rough_img = _image_from_rgba("WalnutRough", r_rgba, "Non-Color")

    height = rings * 0.65 + pores * 0.35
    norm_img = _height_to_normal_image("WalnutNormal", height, strength=1.4)

    return make_pbr_material(
        "CarvedWalnut",
        base_img=base_img,
        rough_img=rough_img,
        normal_img=norm_img,
        metallic=0.04,
        roughness=0.40,
        normal_strength=0.35,
        specular=0.52,
    )


def create_brass_material():
    return make_pbr_material(
        "AntiqueBrass",
        base_color=(0.72, 0.55, 0.28, 1.0),
        metallic=0.86,
        roughness=0.32,
        specular=0.65,
    )


# ---------------------------------------------------------------------------
# Parametric BMesh Geometry Primitives (with clean UVs!)
# ---------------------------------------------------------------------------

def bm_add_lathe(bm, profile_rz, segs=32, cap_bottom=True, cap_top=True, uv_scale=(1.0, 1.0)):
    """Revolve a list of (radius, z) pairs around Z axis with parametric UVs."""
    uv_layer = bm.loops.layers.uv.verify()
    rings = []
    n_prof = len(profile_rz)
    for j, (r, z) in enumerate(profile_rz):
        ring = []
        for i in range(segs):
            ang = 2.0 * math.pi * i / segs
            v = bm.verts.new((r * math.cos(ang), r * math.sin(ang), z))
            ring.append(v)
        rings.append(ring)

    for j in range(n_prof - 1):
        v0 = j / max(n_prof - 1, 1) * uv_scale[1]
        v1 = (j + 1) / max(n_prof - 1, 1) * uv_scale[1]
        for i in range(segs):
            ni = (i + 1) % segs
            u0 = i / segs * uv_scale[0]
            u1 = (i + 1) / segs * uv_scale[0]
            try:
                f = bm.faces.new((rings[j][i], rings[j][ni], rings[j + 1][ni], rings[j + 1][i]))
                uvs = [(u0, v0), (u1, v0), (u1, v1), (u0, v1)]
                for loop, uv in zip(f.loops, uvs):
                    loop[uv_layer].uv = uv
            except ValueError:
                pass

    if cap_bottom and profile_rz[0][0] > 1e-4:
        c = bm.verts.new((0.0, 0.0, profile_rz[0][1]))
        for i in range(segs):
            ni = (i + 1) % segs
            try:
                f = bm.faces.new((c, rings[0][ni], rings[0][i]))
                for loop in f.loops:
                    loop[uv_layer].uv = (0.5, 0.0)
            except ValueError:
                pass

    if cap_top and profile_rz[-1][0] > 1e-4:
        c = bm.verts.new((0.0, 0.0, profile_rz[-1][1]))
        for i in range(segs):
            ni = (i + 1) % segs
            try:
                f = bm.faces.new((c, rings[-1][i], rings[-1][ni]))
                for loop in f.loops:
                    loop[uv_layer].uv = (0.5, 1.0)
            except ValueError:
                pass


def bm_add_loft(bm, rings_pts, closed_u=True, cap_start=True, cap_end=True, uv_scale=(1.0, 1.0)):
    """Connect a sequence of 3D point rings into a smooth quad skin with parametric UVs."""
    uv_layer = bm.loops.layers.uv.verify()
    rings = [[bm.verts.new(p) for p in ring] for ring in rings_pts]
    n_v = len(rings)
    n_u = len(rings[0])
    u_lim = n_u if closed_u else (n_u - 1)

    for j in range(n_v - 1):
        v0 = j / max(n_v - 1, 1) * uv_scale[1]
        v1 = (j + 1) / max(n_v - 1, 1) * uv_scale[1]
        for i in range(u_lim):
            ni = (i + 1) % n_u
            u0 = i / max(u_lim, 1) * uv_scale[0]
            u1 = (i + 1) / max(u_lim, 1) * uv_scale[0]
            try:
                f = bm.faces.new((rings[j][i], rings[j][ni], rings[j + 1][ni], rings[j + 1][i]))
                for loop, uv in zip(f.loops, [(u0, v0), (u1, v0), (u1, v1), (u0, v1)]):
                    loop[uv_layer].uv = uv
            except ValueError:
                pass

    if cap_start and closed_u:
        center = sum((Vector(p) for p in rings_pts[0]), Vector()) / n_u
        c = bm.verts.new(center)
        for i in range(n_u):
            ni = (i + 1) % n_u
            try:
                f = bm.faces.new((c, rings[0][ni], rings[0][i]))
                for loop in f.loops:
                    loop[uv_layer].uv = (0.5, 0.0)
            except ValueError:
                pass

    if cap_end and closed_u:
        center = sum((Vector(p) for p in rings_pts[-1]), Vector()) / n_u
        c = bm.verts.new(center)
        for i in range(n_u):
            ni = (i + 1) % n_u
            try:
                f = bm.faces.new((c, rings[-1][i], rings[-1][ni]))
                for loop in f.loops:
                    loop[uv_layer].uv = (0.5, 1.0)
            except ValueError:
                pass


def bm_add_swept_tube(
    bm,
    path_pts,
    radii,
    segs=12,
    shape_fn=None,
    cap_start=True,
    cap_end=True,
    uv_scale=(1.0, 2.0),
):
    """Sweep an elliptical or custom cross-section smoothly along a 3D polyline."""
    pts = [Vector(p) for p in path_pts]
    n = len(pts)
    rings_pts = []

    # Parallel-transport frames to prevent twisting
    t0 = (pts[1] - pts[0]).normalized()
    ref = Vector((0.0, 0.0, 1.0)) if abs(t0.z) < 0.92 else Vector((1.0, 0.0, 0.0))
    n_vec = (ref - t0 * ref.dot(t0)).normalized()
    b_vec = t0.cross(n_vec).normalized()
    prev_t = t0

    for idx in range(n):
        if idx == 0:
            t = (pts[1] - pts[0]).normalized()
        elif idx == n - 1:
            t = (pts[-1] - pts[-2]).normalized()
        else:
            t = (pts[idx + 1] - pts[idx - 1]).normalized()

        if idx > 0:
            axis = prev_t.cross(t)
            if axis.length > 1e-6:
                ang = prev_t.angle(t)
                rot = Matrix.Rotation(ang, 3, axis.normalized())
                n_vec = (rot @ n_vec).normalized()
                b_vec = t.cross(n_vec).normalized()
            prev_t = t

        r_item = radii[idx]
        if isinstance(r_item, (tuple, list)):
            rx, ry = r_item
        else:
            rx = ry = r_item

        ring = []
        for s in range(segs):
            ang = 2.0 * math.pi * s / segs
            if shape_fn is not None:
                cx, cy = shape_fn(ang, rx, ry)
            else:
                cx = rx * math.cos(ang)
                cy = ry * math.sin(ang)
            p = pts[idx] + n_vec * cx + b_vec * cy
            ring.append(p)
        rings_pts.append(ring)

    bm_add_loft(
        bm,
        rings_pts,
        closed_u=True,
        cap_start=cap_start,
        cap_end=cap_end,
        uv_scale=uv_scale,
    )


def rounded_rect_cross(ang, rx, ry, power=0.62):
    """Superellipse cross-section for bevelled wooden rails & armrests."""
    ca = math.cos(ang)
    sa = math.sin(ang)
    cx = rx * math.copysign(abs(ca) ** power, ca)
    cy = ry * math.copysign(abs(sa) ** power, sa)
    return cx, cy


def catmull_rom_samples(ctrl_pts, steps_per_seg=6):
    pts = [Vector(p) for p in ctrl_pts]
    ext = [pts[0]] + pts + [pts[-1]]
    out = []
    for i in range(len(pts) - 1):
        p0, p1, p2, p3 = ext[i], ext[i + 1], ext[i + 2], ext[i + 3]
        for s in range(steps_per_seg):
            t = s / float(steps_per_seg)
            t2 = t * t
            t3 = t2 * t
            p = 0.5 * (
                (2.0 * p1)
                + (-p0 + p2) * t
                + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * t2
                + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * t3
            )
            out.append(p)
    out.append(pts[-1])
    return out


# ---------------------------------------------------------------------------
# ASSET 1: Bust of Pallas Athena + Perched Raven
# ---------------------------------------------------------------------------

def build_pallas_bust(marble_mat):
    objs = []

    # 1. Classical Pedestal (Square bevelled plinth + turned Greco-Roman socle)
    bm_plinth = bmesh.new()
    bmesh.ops.create_cube(bm_plinth, size=1.0)
    bmesh.ops.scale(bm_plinth, vec=(0.25, 0.25, 0.036), verts=bm_plinth.verts)
    bmesh.ops.translate(bm_plinth, vec=(0.0, 0.0, 0.018), verts=bm_plinth.verts)
    # Assign simple box UVs
    uv_layer = bm_plinth.loops.layers.uv.verify()
    for f in bm_plinth.faces:
        for l in f.loops:
            co = l.vert.co
            l[uv_layer].uv = (co.x * 3.0 + 0.5, (co.y + co.z) * 3.0 + 0.5)
    plinth = make_mesh_object("Pallas_Plinth", bm_plinth, marble_mat)
    add_bevel(plinth, width=0.006, segments=2)
    objs.append(plinth)

    bm_socle = bmesh.new()
    socle_profile = [
        (0.118, 0.034),
        (0.122, 0.044),
        (0.112, 0.056),
        (0.095, 0.068),
        (0.072, 0.088),
        (0.063, 0.112),
        (0.068, 0.132),
        (0.088, 0.150),
        (0.104, 0.164),
        (0.096, 0.175),
        (0.074, 0.184),
    ]
    bm_add_lathe(bm_socle, socle_profile, segs=28, cap_bottom=True, cap_top=True, uv_scale=(2.0, 1.0))
    socle = make_mesh_object("Pallas_Socle", bm_socle, marble_mat)
    objs.append(socle)

    # 2. Sculpted Draped Shoulders, Chest & Neck
    bm_torso = bmesh.new()
    n_u = 28
    n_v = 16
    rings = []
    for j in range(n_v):
        t = j / float(n_v - 1)  # 0 at lower chest cutoff (z=0.172), 1 at upper neck (z=0.415)
        z = 0.172 + t * 0.243
        ring = []

        # Base cross-section widths along vertical profile
        if t < 0.55:
            # Classical arched bust chest flaring out to broad shoulders at t=0.52
            s = t / 0.55
            rx = 0.072 + 0.158 * math.sin(s * math.pi * 0.54) ** 0.85
            ry = 0.068 + 0.068 * math.sin(s * math.pi * 0.58)
            y_shift = -0.012 * math.sin(s * math.pi)
        elif t < 0.76:
            # Sloping trapezius / shoulders narrowing into collarbones & base of neck
            s = (t - 0.55) / 0.21
            ease = 0.5 - 0.5 * math.cos(s * math.pi)
            rx = 0.230 * (1.0 - ease) + 0.056 * ease
            ry = 0.134 * (1.0 - ease) + 0.060 * ease
            y_shift = -0.008 * (1.0 - ease) + 0.006 * ease
        else:
            # Graceful classical neck column
            s = (t - 0.76) / 0.24
            rx = 0.056 - 0.005 * math.sin(s * math.pi) + 0.003 * s
            ry = 0.060 - 0.004 * math.sin(s * math.pi) + 0.004 * s
            y_shift = 0.006 + 0.004 * s

        for i in range(n_u):
            ang = 2.0 * math.pi * i / n_u  # ang = -pi/2 is front (-Y), +pi/2 is back (+Y)
            ca = math.cos(ang)
            sa = math.sin(ang)

            x = rx * ca
            y = ry * sa + y_shift

            # Classical curved chest/bust scoop at back & sides
            frontness = max(0.0, -sa)
            backness = max(0.0, sa)

            # Draped chiton / aegis diagonal pleats across torso (t in 0.05..0.64)
            if 0.04 < t < 0.68:
                drape_env = math.sin(min(1.0, (t - 0.04) / 0.64) * math.pi)
                # Diagonal pleated folds sweeping from left shoulder to right chest
                fold_phase = (ca * 3.4 + t * 5.2) * math.pi
                pleat = (0.0075 * math.sin(fold_phase) + 0.0035 * math.sin(fold_phase * 2.1 + 0.7)) * drape_env
                # Subtle bust contour on front chest
                chest_swell = 0.018 * (frontness ** 1.8) * math.exp(-((t - 0.34) / 0.18) ** 2)
                # Slight hollowing on rear classical bust shell
                back_flatten = -0.016 * (backness ** 1.5) * drape_env
                x += ca * pleat
                y += sa * pleat - chest_swell + back_flatten

            # Clavicle ridge & throat hollow near t=0.66
            if 0.56 < t < 0.78:
                clav_env = math.exp(-((t - 0.66) / 0.055) ** 2)
                clav_ridge = 0.006 * math.sin(abs(ca) * math.pi) * (frontness ** 1.4) * clav_env
                throat_pit = -0.007 * math.exp(-(ca / 0.25) ** 2) * (frontness ** 2.0) * clav_env
                y -= clav_ridge + throat_pit

            # Subtle sternocleidomastoid neck tendons
            if t >= 0.72:
                neck_env = math.sin(min(1.0, (t - 0.72) / 0.28) * math.pi)
                scm = 0.0035 * math.exp(-((abs(ca) - 0.42) / 0.22) ** 2) * frontness * neck_env
                y -= scm

            # Gentle arched lower-edge rise on the shoulders/sides
            z_mod = z
            if t < 0.25:
                side_lift = (1.0 - t / 0.25) * 0.024 * (ca * ca)
                z_mod += side_lift

            ring.append((x, y, z_mod))
        rings.append(ring)

    bm_add_loft(bm_torso, rings, closed_u=True, cap_start=True, cap_end=True, uv_scale=(2.0, 1.5))
    torso = make_mesh_object("Pallas_Torso", bm_torso, marble_mat)
    add_subsurf(torso, levels=1)
    objs.append(torso)

    # Decorative carved Aegis clasp medallion on upper chest
    bm_brooch = bmesh.new()
    bmesh.ops.create_uvsphere(bm_brooch, u_segments=20, v_segments=12, radius=0.026)
    bmesh.ops.scale(bm_brooch, vec=(1.0, 0.42, 1.12), verts=bm_brooch.verts)
    bmesh.ops.translate(bm_brooch, vec=(0.0, -0.126, 0.308), verts=bm_brooch.verts)
    uv_l = bm_brooch.loops.layers.uv.verify()
    for f in bm_brooch.faces:
        for l in f.loops:
            l[uv_l].uv = (l.vert.co.x * 8.0 + 0.5, l.vert.co.z * 8.0 + 0.5)
    objs.append(make_mesh_object("Pallas_AegisBrooch", bm_brooch, marble_mat))

    # 3. Sculpted Classical Greek Head & Face (facing -Y, Z = 0.395 to 0.625)
    bm_head = bmesh.new()
    hu, hv = 32, 22
    head_rings = []
    # Center of head at (0, 0.0, 0.508), slightly tilted downward 4 deg for noble serenity
    tilt = math.radians(-4.0)
    rot_tilt = Matrix.Rotation(tilt, 3, "X")
    head_center = Vector((0.0, 0.002, 0.506))

    for j in range(1, hv):
        phi = math.pi * j / float(hv)  # 0 at crown (+Z), pi at chin/base (-Z)
        sp = math.sin(phi)
        cp = math.cos(phi)
        ring = []
        for i in range(hu):
            theta = 2.0 * math.pi * i / float(hu)  # -pi/2 is straight front (-Y)
            ct = math.cos(theta)
            st = math.sin(theta)
            # Signed angular distance from dead-front (-pi/2)
            # Note: front has st = -1, ct = 0
            ang_front = math.atan2(ct, -st)  # 0 at front (-Y), +/-pi at back

            # Base classical cranium proportions
            rx = 0.082
            ry = 0.098
            rz = 0.114

            # Narrow gracefully toward jaw & chin (phi > 0.52*pi)
            if phi > 0.50 * math.pi:
                jaw_t = (phi - 0.50 * math.pi) / (0.50 * math.pi)
                rx *= 1.0 - 0.36 * (jaw_t ** 1.35)
                ry *= 1.0 - 0.20 * (jaw_t ** 1.5)
                # Slight forward chin projection
                if abs(ang_front) < 0.55 and 0.72 * math.pi < phi < 0.90 * math.pi:
                    chin = math.exp(-((phi - 0.82 * math.pi) / 0.14) ** 2) * math.exp(-(ang_front / 0.28) ** 2)
                    ry += 0.014 * chin

            # Slightly fuller cranium at rear occiput
            if st > 0.1 and phi < 0.58 * math.pi:
                ry += 0.012 * (st ** 1.4) * math.sin(phi)

            # Facial plane flattening in front
            if st < -0.2:
                front_w = max(0.0, (-st - 0.2) / 0.8)
                ry -= 0.006 * front_w * sp

            # --- Classical Greek Facial Relief ---
            disp_fwd = 0.0  # pushes toward -Y

            # 1) Brow ridge & glabella (phi ~ 0.44*pi)
            brow = (
                0.0145
                * math.exp(-((phi - 0.43 * math.pi) / 0.058) ** 2)
                * math.exp(-(ang_front / 0.60) ** 2)
            )
            disp_fwd += brow

            # 2) Eye sockets (orbital hollows) at ang_front ~ +/-0.34, phi ~ 0.50*pi
            eye_l = math.exp(-((ang_front - 0.33) / 0.145) ** 2) * math.exp(-((phi - 0.505 * math.pi) / 0.056) ** 2)
            eye_r = math.exp(-((ang_front + 0.33) / 0.145) ** 2) * math.exp(-((phi - 0.505 * math.pi) / 0.056) ** 2)
            disp_fwd -= 0.0165 * (eye_l + eye_r)

            # Sculpted almond eyeball & upper eyelid ridge inside socket
            lid_l = math.exp(-((ang_front - 0.33) / 0.095) ** 2) * math.exp(-((phi - 0.508 * math.pi) / 0.026) ** 2)
            lid_r = math.exp(-((ang_front + 0.33) / 0.095) ** 2) * math.exp(-((phi - 0.508 * math.pi) / 0.026) ** 2)
            disp_fwd += 0.0085 * (lid_l + lid_r)

            # 3) Straight classical Greek nose bridge + tip + nostrils (phi 0.43..0.64)
            if abs(ang_front) < 0.28 and 0.40 * math.pi < phi < 0.67 * math.pi:
                nose_len = max(0.0, min(1.0, (phi - 0.42 * math.pi) / (0.19 * math.pi)))
                nose_drop = math.exp(-max(0.0, (phi - 0.61 * math.pi) / 0.028) ** 2)
                nose_w = 0.062 + 0.046 * (nose_len ** 1.5)
                nose_profile = (0.012 + 0.0245 * nose_len) * nose_drop * math.exp(-(ang_front / nose_w) ** 2)
                disp_fwd += nose_profile
                # Nostrils / alar wings
                wing = (
                    0.0075
                    * math.exp(-((abs(ang_front) - 0.115) / 0.052) ** 2)
                    * math.exp(-((phi - 0.605 * math.pi) / 0.030) ** 2)
                )
                disp_fwd += wing

            # 4) Cheekbones (zygomatic arches)
            cheek = (
                0.0105
                * math.exp(-((abs(ang_front) - 0.48) / 0.19) ** 2)
                * math.exp(-((phi - 0.58 * math.pi) / 0.072) ** 2)
            )
            disp_fwd += cheek

            # 5) Upper & lower lips (phi ~ 0.692 and 0.734)
            mouth_w = math.exp(-(ang_front / 0.21) ** 2)
            upper_lip = 0.0115 * mouth_w * math.exp(-((phi - 0.692 * math.pi) / 0.019) ** 2)
            lip_part = -0.0075 * mouth_w * math.exp(-((phi - 0.713 * math.pi) / 0.011) ** 2)
            lower_lip = 0.0105 * mouth_w * math.exp(-((phi - 0.734 * math.pi) / 0.021) ** 2)
            mentolabial = -0.0072 * mouth_w * math.exp(-((phi - 0.770 * math.pi) / 0.024) ** 2)
            disp_fwd += upper_lip + lip_part + lower_lip + mentolabial

            x = rx * sp * ct
            y = ry * sp * st - disp_fwd
            z = rz * cp

            p = head_center + (rot_tilt @ Vector((x, y, z)))
            ring.append(p)
        head_rings.append(ring)

    bm_add_loft(bm_head, head_rings, closed_u=True, cap_start=True, cap_end=True, uv_scale=(2.0, 1.5))
    head = make_mesh_object("Pallas_Head", bm_head, marble_mat)
    add_subsurf(head, levels=1)
    objs.append(head)

    # 4. Classical Wavy Hair Locks & Low Chignon Bun
    bm_hair = bmesh.new()
    # Left & right sculpted hair waves framing temples down to nape
    for side in (-1.0, 1.0):
        for strand in range(3):
            z_off = -strand * 0.016
            pts = catmull_rom_samples(
                [
                    (side * 0.036, -0.072, 0.562 + z_off * 0.4),
                    (side * 0.080, -0.042, 0.542 + z_off * 0.7),
                    (side * 0.090, 0.010, 0.502 + z_off),
                    (side * 0.076, 0.068, 0.456 + z_off * 0.8),
                    (side * 0.032, 0.098, 0.440 + z_off * 0.4),
                ],
                steps_per_seg=3,
            )
            radii = [(0.014, 0.018) if 2 <= k <= len(pts) - 3 else (0.010, 0.013) for k in range(len(pts))]
            bm_add_swept_tube(bm_hair, pts, radii, segs=8, uv_scale=(1.0, 2.0))

    # Classical low chignon bun at nape
    bm_bun = bmesh.new()
    bmesh.ops.create_uvsphere(bm_bun, u_segments=18, v_segments=12, radius=0.050)
    for v in bm_bun.verts:
        ang = math.atan2(v.co.y, v.co.x)
        v.co.x *= 1.15
        v.co.y *= 0.85 + 0.08 * math.sin(ang * 6.0)
        v.co.z *= 0.92
        v.co += Vector((0.0, 0.102, 0.445))
    uv_l = bm_bun.loops.layers.uv.verify()
    for f in bm_bun.faces:
        for l in f.loops:
            l[uv_l].uv = (l.vert.co.x * 5.0 + 0.5, l.vert.co.z * 5.0 + 0.5)
    objs.append(make_mesh_object("Pallas_HairWaves", bm_hair, marble_mat))
    objs.append(make_mesh_object("Pallas_Chignon", bm_bun, marble_mat))

    # 5. Pushed-Back Corinthian Helmet of Pallas Athena (iconic silhouette!)
    bm_helm = bmesh.new()
    # Helmet sits tilted backward ~30 deg on the upper forehead, leaving face fully exposed
    helm_rot = Matrix.Rotation(math.radians(-30.0), 3, "X")
    helm_origin = Vector((0.0, 0.012, 0.556))
    cu, cv = 26, 15
    helm_rings = []

    for j in range(cv):
        # phi from 0.04*pi (dome top) to 0.72*pi (lower rim / pushed-up visor edge)
        t = j / float(cv - 1)
        phi = 0.04 * math.pi + t * 0.68 * math.pi
        sp = math.sin(phi)
        cp = math.cos(phi)
        ring = []

        for i in range(cu):
            theta = 2.0 * math.pi * i / float(cu)
            ct = math.cos(theta)
            st = math.sin(theta)
            ang_front = math.atan2(ct, -st)

            # Slightly elongated classical Corinthian dome
            rx = 0.094
            ry = 0.118
            rz = 0.116

            # Flared Corinthian neck guard at back (st > 0.25) near rim
            flare = 0.0
            if t > 0.60 and st > 0.15:
                ft = (t - 0.60) / 0.40
                flare = 0.022 * (ft ** 1.5) * max(0.0, st)

            # Iconic upturned Corinthian brow visor & sculpted eye-cutout ridge at front
            visor_bump = 0.0
            if st < -0.20 and t > 0.36:
                vt = (t - 0.36) / 0.64
                # Raised brow arch & central nasal piece on pushed-back helmet front
                arch = math.exp(-((abs(ang_front) - 0.38) / 0.22) ** 2) * 0.008 * vt
                nasal = math.exp(-(ang_front / 0.11) ** 2) * 0.012 * vt
                rim_roll = 0.007 * (vt ** 2.4)
                visor_bump = arch + nasal + rim_roll

            # Sculpted Corinthian helmet recessed eye-ports on the forehead plate
            port_l = math.exp(-((ang_front - 0.38) / 0.16) ** 2) * math.exp(-((t - 0.76) / 0.11) ** 2)
            port_r = math.exp(-((ang_front + 0.38) / 0.16) ** 2) * math.exp(-((t - 0.76) / 0.11) ** 2)
            visor_bump -= 0.0075 * (port_l + port_r)

            x = (rx + flare * 0.6) * sp * ct
            y = (ry + flare) * sp * st - visor_bump
            z = rz * cp

            # Lower edge undulates: higher over temples, dipping down at rear neck guard
            if t > 0.70:
                edge_t = (t - 0.70) / 0.30
                z -= 0.022 * edge_t * max(0.0, st)
                z += 0.014 * edge_t * max(0.0, -st)

            p = helm_origin + (helm_rot @ Vector((x, y, z)))
            ring.append(p)
        helm_rings.append(ring)

    bm_add_loft(bm_helm, helm_rings, closed_u=True, cap_start=True, cap_end=False, uv_scale=(2.0, 1.5))
    helmet = make_mesh_object("Pallas_Helmet", bm_helm, marble_mat)
    # Give helmet physical marble thickness via Solidify before Subsurf
    sol = helmet.modifiers.new(name="Solidify", type="SOLIDIFY")
    sol.thickness = 0.010
    sol.offset = -1.0
    add_subsurf(helmet, levels=1)
    objs.append(helmet)

    # 6. Sweeping Corinthian Helmet Crest (Lophos) & Fluted Marble Plume
    bm_crest = bmesh.new()
    crest_path = catmull_rom_samples(
        [
            (0.0, -0.070, 0.665),
            (0.0, -0.025, 0.718),
            (0.0, 0.045, 0.722),
            (0.0, 0.122, 0.678),
            (0.0, 0.165, 0.595),
            (0.0, 0.162, 0.505),
        ],
        steps_per_seg=3,
    )
    n_cp = len(crest_path)
    crest_radii = []
    for k in range(n_cp):
        s = k / float(n_cp - 1)
        # Tall sculpted horsehair plume arch: narrow laterally, tall radially
        w = 0.024 * math.sin(max(0.08, min(0.95, s)) * math.pi) + 0.008
        h = 0.036 * math.sin(max(0.10, min(0.92, s)) * math.pi) + 0.012
        crest_radii.append((h, w))
    bm_add_swept_tube(bm_crest, crest_path, crest_radii, segs=10, uv_scale=(1.5, 3.0))
    crest = make_mesh_object("Pallas_HelmetCrest", bm_crest, marble_mat)
    add_subsurf(crest, levels=1)
    objs.append(crest)

    return objs


def build_raven_perched(feather_mat, beak_mat, eye_mat):
    """Build the solemn black Raven perched atop Pallas Athena's helmet crest."""
    objs = []

    # Raven local coordinate system:
    # Perched cleanly atop Pallas Athena's marble helmet crest (~Z=0.750),
    # rotated ~20 deg toward right-front for dramatic three-quarter silhouette.
    perch_origin = Vector((0.0, 0.012, 0.748))
    perch_rot = Matrix.Rotation(math.radians(-20.0), 3, "Z")

    def to_world(p):
        return perch_origin + (perch_rot @ Vector(p))

    # 1. Streamlined Raven Body + Puffed Shaggy Throat/Chest + Neck + Head
    # Spine runs from rump (+Y, lower Z) through chest to head (-Y, upper Z)
    spine_spec = [
        # (y, z, rx_width, rz_height, belly_drop)
        (0.175, 0.032, 0.016, 0.012, 0.000),   # tail root
        (0.140, 0.056, 0.036, 0.028, 0.004),   # rump
        (0.095, 0.088, 0.058, 0.048, 0.010),   # lower back
        (0.042, 0.124, 0.072, 0.066, 0.016),   # mid torso
        (-0.010, 0.158, 0.076, 0.072, 0.022),  # puffed breast
        (-0.052, 0.194, 0.064, 0.062, 0.016),  # upper chest / shoulder
        (-0.076, 0.230, 0.048, 0.048, 0.010),  # shaggy throat hackles
        (-0.088, 0.262, 0.040, 0.040, 0.004),  # upper neck
        (-0.104, 0.290, 0.042, 0.040, 0.000),  # skull / crown
        (-0.130, 0.296, 0.034, 0.030, -0.002), # forehead / lores
        (-0.148, 0.292, 0.020, 0.018, -0.002), # beak base
    ]

    # Slight solemn downward/sideways head turn starting at neck (idx >= 6)
    head_pivot = Vector((0.0, -0.076, 0.230))
    head_turn = (
        Matrix.Rotation(math.radians(16.0), 3, "Z")
        @ Matrix.Rotation(math.radians(-10.0), 3, "X")
        @ Matrix.Rotation(math.radians(5.0), 3, "Y")
    )

    bm_body = bmesh.new()
    n_u = 20
    body_rings = []
    for j, (sy, sz, rx, rz, drop) in enumerate(spine_spec):
        # Compute local spine tangent in YZ plane
        if j == 0:
            dy = spine_spec[1][0] - sy
            dz = spine_spec[1][1] - sz
        elif j == len(spine_spec) - 1:
            dy = sy - spine_spec[j - 1][0]
            dz = sz - spine_spec[j - 1][1]
        else:
            dy = spine_spec[j + 1][0] - spine_spec[j - 1][0]
            dz = spine_spec[j + 1][1] - spine_spec[j - 1][1]
        t_vec = Vector((0.0, dy, dz)).normalized()
        up_vec = Vector((0.0, -t_vec.z, t_vec.y)).normalized()
        if up_vec.z < 0:
            up_vec = -up_vec

        center = Vector((0.0, sy, sz))
        ring = []
        for i in range(n_u):
            ang = 2.0 * math.pi * i / float(n_u)
            ca = math.cos(ang)
            sa = math.sin(ang)

            # Subtle shaggy throat feather silhouette at indices 5..7
            shag = 0.0
            if 5 <= j <= 7 and sa < -0.1:
                shag = 0.0055 * abs(sa) * (0.5 + 0.5 * math.sin(ang * 7.0 + j * 1.3))

            local_p = center + Vector((rx * ca, 0.0, 0.0)) + up_vec * ((rz + shag) * sa - drop * max(0.0, -sa))

            # Apply smooth head turn blend
            if j >= 6:
                w = min(1.0, (j - 5) / 3.0)
                turned = head_pivot + (head_turn @ (local_p - head_pivot))
                local_p = local_p.lerp(turned, w)

            ring.append(to_world(local_p))
        body_rings.append(ring)

    bm_add_loft(bm_body, body_rings, closed_u=True, cap_start=True, cap_end=True, uv_scale=(2.0, 3.0))
    body_obj = make_mesh_object("Raven_Body", bm_body, feather_mat)
    add_subsurf(body_obj, levels=1)
    objs.append(body_obj)

    def head_to_world(local_p):
        p = head_pivot + (head_turn @ (Vector(local_p) - head_pivot))
        return to_world(p)

    # 2. Heavy Curved Hooked Corvid Beak (upper culmen + lower mandible)
    bm_beak = bmesh.new()
    # Upper mandible curving strongly down at the tip
    upper_pts = [
        head_to_world((0.0, -0.142, 0.296)),
        head_to_world((0.0, -0.172, 0.297)),
        head_to_world((0.0, -0.204, 0.293)),
        head_to_world((0.0, -0.228, 0.283)),
        head_to_world((0.0, -0.240, 0.271)),
    ]
    upper_radii = [(0.015, 0.014), (0.013, 0.012), (0.010, 0.009), (0.006, 0.0055), (0.0018, 0.0018)]
    bm_add_swept_tube(bm_beak, upper_pts, upper_radii, segs=8, uv_scale=(1.0, 1.5))

    # Lower mandible tucked beneath
    lower_pts = [
        head_to_world((0.0, -0.142, 0.282)),
        head_to_world((0.0, -0.174, 0.281)),
        head_to_world((0.0, -0.206, 0.279)),
        head_to_world((0.0, -0.228, 0.275)),
    ]
    lower_radii = [(0.011, 0.012), (0.009, 0.010), (0.0065, 0.007), (0.0022, 0.0024)]
    bm_add_swept_tube(bm_beak, lower_pts, lower_radii, segs=8, uv_scale=(1.0, 1.2))
    beak_obj = make_mesh_object("Raven_Beak", bm_beak, beak_mat)
    add_subsurf(beak_obj, levels=1)
    objs.append(beak_obj)

    # 3. Glossy Obsidian Eyes ("And his eyes have all the seeming of a demon's that is dreaming")
    bm_eyes = bmesh.new()
    for side in (-1.0, 1.0):
        bm_e = bmesh.new()
        bmesh.ops.create_uvsphere(bm_e, u_segments=14, v_segments=10, radius=0.0095)
        eye_pos = head_to_world((side * 0.028, -0.125, 0.298))
        bmesh.ops.translate(bm_e, vec=eye_pos, verts=bm_e.verts)
        for v in bm_e.verts:
            pass
        # Merge into bm_eyes via temp mesh or add directly
        uv_l = bm_e.loops.layers.uv.verify()
        for f in bm_e.faces:
            for l in f.loops:
                l[uv_l].uv = (0.5, 0.5)
        objs.append(make_mesh_object(f"Raven_Eye_{'L' if side < 0 else 'R'}", bm_e, eye_mat))
    bm_eyes.free()

    # 4. Slightly Lifted / Mantled Sculpted Wings + Individual Layered Flight Feathers
    def build_wing(side):
        bm_w = bmesh.new()

        # Wing covert / shoulder shell curving gracefully outward & back
        # Subtle asymmetry: left wing slightly more lifted, overlapping seamlessly with primaries
        lift = 0.028 if side < 0 else 0.020
        spread = 0.046 if side < 0 else 0.038

        # Build airfoil-section wing mantle loft from shoulder to secondary edge
        wing_stations = [
            # (x_out, y, z, chord_len, thickness, twist_deg)
            (0.052, -0.024, 0.174, 0.092, 0.024, 12.0),
            (0.082 + spread * 0.35, 0.016, 0.186 + lift * 0.55, 0.114, 0.022, 17.0),
            (0.106 + spread * 0.68, 0.068, 0.176 + lift * 0.88, 0.122, 0.018, 24.0),
            (0.116 + spread * 0.86, 0.130, 0.138 + lift * 0.68, 0.106, 0.014, 30.0),
            (0.104 + spread * 0.72, 0.190, 0.086 + lift * 0.32, 0.074, 0.010, 36.0),
            (0.082 + spread * 0.44, 0.236, 0.044 + lift * 0.10, 0.036, 0.006, 40.0),
        ]

        airfoil_rings = []
        n_af = 12
        for x_out, wy, wz, chord, thick, tw in wing_stations:
            ring = []
            tw_rad = math.radians(tw)
            for k in range(n_af):
                ang = 2.0 * math.pi * k / float(n_af)
                # Cambered airfoil section
                u_c = math.cos(ang) * chord * 0.5
                v_t = math.sin(ang) * thick * 0.5 + 0.008 * (1.0 - math.cos(ang) ** 2)
                # Rotate camber outward/downward
                lx = x_out + v_t * math.cos(tw_rad)
                ly = wy + u_c
                lz = wz + v_t * math.sin(tw_rad) - u_c * 0.32
                ring.append(to_world((side * lx, ly, lz)))
            airfoil_rings.append(ring)

        bm_add_loft(bm_w, airfoil_rings, closed_u=True, cap_start=True, cap_end=True, uv_scale=(2.0, 2.5))

        # Tightly overlapping Primary & Secondary Flight Feathers (cohesive silhouette, no spiky gaps)
        n_feathers = 8
        for f_idx in range(n_feathers):
            ft = f_idx / float(n_feathers - 1)  # 0 = inner secondary, 1 = outer primary tip
            root_x = side * (0.068 + ft * (0.044 + spread * 0.62))
            root_y = 0.044 + ft * 0.078
            root_z = 0.152 + math.sin(ft * math.pi) * (0.032 + lift * 0.55)

            length = 0.140 + ft * 0.095
            tip_x = side * (0.056 + ft * (0.074 + spread * 0.72))
            tip_y = root_y + length * (0.88 - 0.04 * ft)
            tip_z = root_z - length * (0.48 - 0.08 * ft) + (0.010 if ft > 0.72 else 0.0)

            mid_x = (root_x + tip_x) * 0.5 + side * 0.008
            mid_y = (root_y + tip_y) * 0.5
            mid_z = (root_z + tip_z) * 0.5 + 0.012

            # Create wider overlapping curved feather blade
            f_path = catmull_rom_samples([(root_x, root_y, root_z), (mid_x, mid_y, mid_z), (tip_x, tip_y, tip_z)], 2)
            f_path_w = [to_world(p) for p in f_path]
            f_radii = []
            for s_idx in range(len(f_path_w)):
                st = s_idx / float(len(f_path_w) - 1)
                blade_w = 0.025 * math.sin(max(0.16, st) * math.pi * 0.86) + 0.0035
                blade_t = 0.0038 * (1.0 - 0.48 * st)
                f_radii.append((blade_t, blade_w))
            bm_add_swept_tube(bm_w, f_path_w, f_radii, segs=5, uv_scale=(0.8, 2.0))

        wing_obj = make_mesh_object(f"Raven_Wing_{'L' if side < 0 else 'R'}", bm_w, feather_mat)
        add_subsurf(wing_obj, levels=1)
        return wing_obj

    objs.append(build_wing(-1.0))
    objs.append(build_wing(1.0))

    # 5. Wedge-Shaped Layered Tail Feathers (7 rectrices, middle longest)
    bm_tail = bmesh.new()
    n_tail = 7
    for k in range(n_tail):
        u = (k / float(n_tail - 1)) * 2.0 - 1.0  # -1 .. +1
        center_w = 1.0 - abs(u)
        length = 0.175 + 0.055 * center_w
        spread_x = u * 0.072
        z_layer = 0.004 * (1.0 - abs(u))

        p0 = to_world((u * 0.014, 0.156, 0.044 + z_layer))
        p1 = to_world((spread_x * 0.55, 0.156 + length * 0.52, 0.012 - length * 0.24 + z_layer))
        p2 = to_world((spread_x, 0.156 + length, -0.022 - length * 0.50 + z_layer))
        t_path = catmull_rom_samples([p0, p1, p2], 2)
        t_radii = []
        for s_idx in range(len(t_path)):
            st = s_idx / float(len(t_path) - 1)
            w = 0.017 * (0.65 + 0.45 * math.sin(st * math.pi * 0.85)) * (1.0 - 0.30 * (st ** 3))
            thick = 0.0028 * (1.0 - 0.45 * st)
            t_radii.append((thick, w))
        bm_add_swept_tube(bm_tail, t_path, t_radii, segs=5, uv_scale=(0.8, 2.0))

    tail_obj = make_mesh_object("Raven_Tail", bm_tail, feather_mat)
    add_subsurf(tail_obj, levels=1)
    objs.append(tail_obj)

    # 6. Feathered Thighs, Scaled Legs & Gripping Talons Clasping the Marble Crest
    bm_legs = bmesh.new()
    for side in (-1.0, 1.0):
        # Upper feathered leg / thigh
        hip = to_world((side * 0.036, 0.016, 0.095))
        knee = to_world((side * 0.030, 0.028, 0.046))
        ankle = to_world((side * 0.025, 0.006, 0.005))

        bm_add_swept_tube(
            bm_legs,
            [hip, hip.lerp(knee, 0.5), knee, ankle],
            [0.018, 0.015, 0.0085, 0.0062],
            segs=8,
            uv_scale=(1.0, 1.5),
        )

        # 3 forward toes gripping down around helmet crest + 1 rear hallux
        toe_angles = [(-0.42, 0.044), (0.0, 0.052), (0.42, 0.044), (math.pi, 0.034)]
        for ang, tlen in toe_angles:
            dx = math.sin(ang) * tlen
            dy = -math.cos(ang) * tlen
            p0 = to_world((side * 0.025, 0.006, 0.006))
            p1 = to_world((side * 0.025 + dx * 0.55, 0.006 + dy * 0.55, -0.002))
            p2 = to_world((side * 0.025 + dx * 0.92, 0.006 + dy * 0.92, -0.016))
            p3 = to_world((side * 0.025 + dx * 1.02, 0.006 + dy * 1.02, -0.028))  # curved claw tip
            bm_add_swept_tube(
                bm_legs,
                [p0, p1, p2, p3],
                [0.0046, 0.0038, 0.0028, 0.0010],
                segs=6,
                uv_scale=(0.5, 1.0),
            )

    legs_obj = make_mesh_object("Raven_LegsAndTalons", bm_legs, beak_mat)
    objs.append(legs_obj)

    return objs


def create_asset_pallas_and_raven():
    clear_scene()
    marble_mat = create_marble_material()
    feather_mat = create_raven_feather_material()
    beak_mat = create_raven_beak_material()
    eye_mat = create_raven_eye_material()

    objs = []
    objs.extend(build_pallas_bust(marble_mat))
    objs.extend(build_raven_perched(feather_mat, beak_mat, eye_mat))

    finalize_and_check_objects(objs, "pallas_bust_and_raven")
    out_path = os.path.join(MODELS_DIR, "pallas_bust_and_raven.glb")
    export_glb(objs, out_path)


# ---------------------------------------------------------------------------
# ASSET 2: Victorian Dark-Crimson Velvet High-Back Armchair
# ---------------------------------------------------------------------------

def build_pillow_mesh(
    name,
    width,
    depth,
    thickness,
    nx=28,
    ny=28,
    crown=0.055,
    seat_dent=0.018,
    tuft_grid=None,
    bend_fn=None,
    material=None,
):
    """Create a plush, softly rounded upholstered cushion with welt rim & optional diamond tufting."""
    bm = bmesh.new()
    uv_layer = bm.loops.layers.uv.verify()

    # Build top and bottom grids and stitch perimeter with a plump rounded pillow side
    top_verts = []
    bot_verts = []

    for j in range(ny + 1):
        v = j / float(ny)  # 0..1
        vy = (v - 0.5) * 2.0  # -1..1
        row_t = []
        row_b = []
        for i in range(nx + 1):
            u = i / float(nx)
            ux = (u - 0.5) * 2.0

            # Softly rounded cushion planform (superellipse)
            r_sq = ux * ux + vy * vy
            # Map square [-1,1]^2 smoothly onto a rounded cushion silhouette
            edge_dist = max(abs(ux), abs(vy))
            corner_pull = 1.0 - 0.08 * (ux * ux * vy * vy)
            px = ux * (width * 0.5) * corner_pull
            py = vy * (depth * 0.5) * corner_pull

            # Smooth dome profile vanishing softly at borders
            wx = max(0.0, 1.0 - ux * ux)
            wy = max(0.0, 1.0 - vy * vy)
            dome = (wx * wy) ** 0.42

            # Subtle organic seated depression & gentle fabric ripple folds
            dent = -seat_dent * math.exp(-((ux * 1.15) ** 2 + ((vy + 0.08) * 1.25) ** 2))
            folds = (
                0.0045 * math.sin(ux * 5.2 + vy * 2.3) * dome
                + 0.0030 * math.cos(vy * 6.5 - ux * 3.1) * dome
            )

            # Optional 3D Victorian diamond button tufting
            tuft = 0.0
            if tuft_grid is not None:
                tuft_x, tuft_y, tuft_depth = tuft_grid
                # Diamond rotated lattice coordinates
                du = u * tuft_x
                dv = v * tuft_y
                # Distance to nearest staggered button centers
                inner_mask = max(0.0, min(1.0, (1.0 - abs(ux)) * 3.2)) * max(0.0, min(1.0, (1.0 - abs(vy)) * 3.2))
                # Periodic diamond puffs via cos(pi*(du+dv))*cos(pi*(du-dv))
                a = (du + dv) * math.pi
                b = (du - dv) * math.pi
                diamond = abs(math.sin(a)) * abs(math.sin(b))
                # Deepen dimple pinches at button nodes
                tuft = (diamond - 0.42) * tuft_depth * inner_mask
                # Soft diagonal crease grooves connecting buttons
                crease = -0.004 * (math.exp(-((math.sin(a)) / 0.14) ** 2) + math.exp(-((math.sin(b)) / 0.14) ** 2)) * inner_mask
                tuft += crease

            z_top = (thickness * 0.5 + crown * dome) + dent + folds + tuft
            z_bot = -(thickness * 0.5 + crown * 0.25 * dome)

            # Pinch slightly at outermost seam so top & bottom meet cleanly with soft bevel
            if i == 0 or i == nx or j == 0 or j == ny:
                z_top = 0.012
                z_bot = -0.012

            pt = Vector((px, py, z_top))
            pb = Vector((px, py, z_bot))
            if bend_fn is not None:
                pt = bend_fn(pt, ux, vy)
                pb = bend_fn(pb, ux, vy)

            row_t.append(bm.verts.new(pt))
            row_b.append(bm.verts.new(pb))
        top_verts.append(row_t)
        bot_verts.append(row_b)

    # Top faces
    for j in range(ny):
        for i in range(nx):
            f = bm.faces.new((top_verts[j][i], top_verts[j][i + 1], top_verts[j + 1][i + 1], top_verts[j + 1][i]))
            uvs = [
                (i / nx * 2.0, j / ny * 2.0),
                ((i + 1) / nx * 2.0, j / ny * 2.0),
                ((i + 1) / nx * 2.0, (j + 1) / ny * 2.0),
                (i / nx * 2.0, (j + 1) / ny * 2.0),
            ]
            for loop, uv in zip(f.loops, uvs):
                loop[uv_layer].uv = uv

    # Bottom faces (reversed winding)
    for j in range(ny):
        for i in range(nx):
            f = bm.faces.new((bot_verts[j][i], bot_verts[j + 1][i], bot_verts[j + 1][i + 1], bot_verts[j][i + 1]))
            for loop in f.loops:
                loop[uv_layer].uv = (0.5, 0.5)

    # Stitch perimeter welt edge
    for i in range(nx):
        for (a, b, c, d) in [
            (bot_verts[0][i], bot_verts[0][i + 1], top_verts[0][i + 1], top_verts[0][i]),
            (top_verts[ny][i], top_verts[ny][i + 1], bot_verts[ny][i + 1], bot_verts[ny][i]),
        ]:
            f = bm.faces.new((a, b, c, d))
            for loop in f.loops:
                loop[uv_layer].uv = (i / nx * 2.0, 0.05)

    for j in range(ny):
        for (a, b, c, d) in [
            (top_verts[j][0], top_verts[j + 1][0], bot_verts[j + 1][0], bot_verts[j][0]),
            (bot_verts[j][nx], bot_verts[j + 1][nx], top_verts[j + 1][nx], top_verts[j][nx]),
        ]:
            f = bm.faces.new((a, b, c, d))
            for loop in f.loops:
                loop[uv_layer].uv = (0.05, j / ny * 2.0)

    obj = make_mesh_object(name, bm, material)
    return obj


def create_asset_victorian_chair():
    clear_scene()
    velvet_mat = create_crimson_velvet_material()
    walnut_mat = create_dark_walnut_material()
    brass_mat = create_brass_material()
    objs = []

    # Key chair dimensions (front faces -Y, seat surface ~0.46m, high back top ~1.28m)
    seat_z = 0.375
    front_y = -0.32
    back_y = 0.28
    half_w_front = 0.34
    half_w_back = 0.30

    # 1. Carved Cabriole Front Legs & Swept Rear Legs (all curved + smooth bevelled profiles)
    bm_legs = bmesh.new()
    for side in (-1.0, 1.0):
        # Front cabriole S-curve leg (top knee flares out, graceful ankle narrows, scrolled pad foot)
        f_pts = catmull_rom_samples(
            [
                (side * (half_w_front - 0.03), front_y + 0.03, seat_z + 0.01),
                (side * (half_w_front + 0.025), front_y - 0.025, 0.295),
                (side * (half_w_front - 0.005), front_y + 0.015, 0.165),
                (side * (half_w_front - 0.015), front_y + 0.010, 0.055),
                (side * (half_w_front + 0.015), front_y - 0.022, 0.016),
                (side * (half_w_front + 0.018), front_y - 0.025, 0.000),
            ],
            steps_per_seg=3,
        )
        nf = len(f_pts)
        f_rad = []
        for k in range(nf):
            t = k / float(nf - 1)
            # Thick carved knee -> slender tapered ankle -> rounded claw/pad foot
            r = 0.033 * (1.0 - 0.52 * t) + 0.012 * math.exp(-((t - 0.18) / 0.14) ** 2) + 0.011 * math.exp(-((t - 0.94) / 0.08) ** 2)
            f_rad.append((r, r * 1.04))
        bm_add_swept_tube(bm_legs, f_pts, f_rad, segs=8, shape_fn=rounded_rect_cross, uv_scale=(1.0, 2.5))

        # Rear gracefully swept sabre leg
        r_pts = catmull_rom_samples(
            [
                (side * (half_w_back - 0.02), back_y - 0.01, seat_z + 0.02),
                (side * (half_w_back - 0.01), back_y + 0.03, 0.250),
                (side * (half_w_back + 0.01), back_y + 0.09, 0.115),
                (side * (half_w_back + 0.025), back_y + 0.14, 0.000),
            ],
            steps_per_seg=3,
        )
        nr = len(r_pts)
        r_rad = [(0.028 * (1.0 - 0.42 * (k / float(nr - 1))), 0.030 * (1.0 - 0.42 * (k / float(nr - 1)))) for k in range(nr)]
        bm_add_swept_tube(bm_legs, r_pts, r_rad, segs=8, shape_fn=rounded_rect_cross, uv_scale=(1.0, 2.5))

    legs_obj = make_mesh_object("Chair_CabrioleLegs", bm_legs, walnut_mat)
    add_subsurf(legs_obj, levels=1)
    objs.append(legs_obj)

    # 2. Serpentine Carved Wooden Seat Apron Rail + Front Scroll Drop
    bm_apron = bmesh.new()
    apron_loop = catmull_rom_samples(
        [
            (-half_w_front + 0.02, front_y + 0.02, seat_z),
            (-0.16, front_y - 0.038, seat_z - 0.008),
            (0.0, front_y - 0.052, seat_z - 0.020),
            (0.16, front_y - 0.038, seat_z - 0.008),
            (half_w_front - 0.02, front_y + 0.02, seat_z),
            (half_w_front - 0.01, 0.0, seat_z + 0.004),
            (half_w_back - 0.01, back_y - 0.01, seat_z + 0.008),
            (0.0, back_y + 0.018, seat_z + 0.008),
            (-half_w_back + 0.01, back_y - 0.01, seat_z + 0.008),
            (-half_w_front + 0.01, 0.0, seat_z + 0.004),
            (-half_w_front + 0.02, front_y + 0.02, seat_z),
        ],
        steps_per_seg=3,
    )
    apron_rad = [(0.044, 0.024) for _ in apron_loop]
    bm_add_swept_tube(bm_apron, apron_loop, apron_rad, segs=8, shape_fn=rounded_rect_cross, cap_start=False, cap_end=False, uv_scale=(1.0, 4.0))
    apron_obj = make_mesh_object("Chair_CarvedApron", bm_apron, walnut_mat)
    add_subsurf(apron_obj, levels=1)
    objs.append(apron_obj)

    # Carved Victorian medallion shell motif at front apron center
    bm_med = bmesh.new()
    bmesh.ops.create_uvsphere(bm_med, u_segments=18, v_segments=10, radius=0.042)
    bmesh.ops.scale(bm_med, vec=(1.45, 0.36, 0.78), verts=bm_med.verts)
    bmesh.ops.translate(bm_med, vec=(0.0, front_y - 0.068, seat_z - 0.025), verts=bm_med.verts)
    uv_l = bm_med.loops.layers.uv.verify()
    for f in bm_med.faces:
        for l in f.loops:
            l[uv_l].uv = (l.vert.co.x * 6.0 + 0.5, l.vert.co.z * 6.0 + 0.5)
    objs.append(make_mesh_object("Chair_ApronMedallion", bm_med, walnut_mat))

    # 3. High Arched Carved Walnut Backrest Frame + Victorian Crown Finial
    bm_frame = bmesh.new()
    frame_pts = catmull_rom_samples(
        [
            (-half_w_back + 0.01, back_y - 0.01, seat_z + 0.02),
            (-0.315, back_y + 0.028, 0.62),
            (-0.335, back_y + 0.065, 0.88),
            (-0.270, back_y + 0.088, 1.12),
            (-0.130, back_y + 0.102, 1.235),
            (0.0, back_y + 0.108, 1.275),
            (0.130, back_y + 0.102, 1.235),
            (0.270, back_y + 0.088, 1.12),
            (0.335, back_y + 0.065, 0.88),
            (0.315, back_y + 0.028, 0.62),
            (half_w_back - 0.01, back_y - 0.01, seat_z + 0.02),
        ],
        steps_per_seg=3,
    )
    nf_b = len(frame_pts)
    frame_rad = []
    for k in range(nf_b):
        s = k / float(nf_b - 1)
        # Richer carved arch thickness near top crown
        crown_boost = 1.0 + 0.45 * math.exp(-((s - 0.5) / 0.14) ** 2)
        frame_rad.append((0.028 * crown_boost, 0.025 * crown_boost))
    bm_add_swept_tube(bm_frame, frame_pts, frame_rad, segs=8, shape_fn=rounded_rect_cross, uv_scale=(1.0, 5.0))

    # Carved gothic crown crest scroll atop backrest
    bm_crown = bmesh.new()
    bmesh.ops.create_uvsphere(bm_crown, u_segments=20, v_segments=12, radius=0.052)
    bmesh.ops.scale(bm_crown, vec=(1.65, 0.48, 0.92), verts=bm_crown.verts)
    bmesh.ops.translate(bm_crown, vec=(0.0, back_y + 0.106, 1.292), verts=bm_crown.verts)
    uv_l = bm_crown.loops.layers.uv.verify()
    for f in bm_crown.faces:
        for l in f.loops:
            l[uv_l].uv = (l.vert.co.x * 5.0 + 0.5, l.vert.co.z * 5.0 + 0.5)
    objs.append(make_mesh_object("Chair_CrownCrest", bm_crown, walnut_mat))

    # Side curved wing scroll rails
    for side in (-1.0, 1.0):
        wing_rail = catmull_rom_samples(
            [
                (side * 0.305, back_y + 0.075, 1.06),
                (side * 0.358, back_y - 0.025, 0.97),
                (side * 0.372, back_y - 0.115, 0.84),
                (side * 0.356, back_y - 0.120, 0.67),
            ],
            steps_per_seg=3,
        )
        bm_add_swept_tube(bm_frame, wing_rail, [(0.021, 0.024)] * len(wing_rail), segs=8, shape_fn=rounded_rect_cross, uv_scale=(1.0, 2.0))

    frame_obj = make_mesh_object("Chair_BackFrame", bm_frame, walnut_mat)
    add_subsurf(frame_obj, levels=1)
    objs.append(frame_obj)

    # 4. Curved Sweeping Wooden Armrests & Gooseneck Supports (bevelled & organic)
    bm_arms = bmesh.new()
    bm_armpads = bmesh.new()
    for side in (-1.0, 1.0):
        # Sweeping armrest rail from backrest stile forward to scrolled hand-grip then curving down to front rail
        arm_pts = catmull_rom_samples(
            [
                (side * 0.315, back_y + 0.015, 0.665),
                (side * 0.365, 0.10, 0.652),
                (side * 0.392, -0.09, 0.642),
                (side * 0.388, -0.255, 0.648),  # scrolled hand rest
                (side * 0.368, -0.295, 0.618),
                (side * 0.354, -0.275, 0.535),
                (side * 0.346, -0.285, 0.445),
                (side * 0.335, -0.295, seat_z + 0.01),
            ],
            steps_per_seg=3,
        )
        na = len(arm_pts)
        arm_rad = []
        for k in range(na):
            t = k / float(na - 1)
            # Wider comfortable armrest top tapering elegantly on the gooseneck support
            if t < 0.52:
                arm_rad.append((0.022, 0.032))
            else:
                arm_rad.append((0.021, 0.023))
        bm_add_swept_tube(bm_arms, arm_pts, arm_rad, segs=8, shape_fn=rounded_rect_cross, uv_scale=(1.0, 3.0))

        # Plush miniature crimson velvet arm pad resting on top of curved wooden arm
        pad_pts = catmull_rom_samples(
            [
                (side * 0.342, 0.16, 0.678),
                (side * 0.376, 0.03, 0.674),
                (side * 0.392, -0.10, 0.669),
                (side * 0.390, -0.20, 0.670),
            ],
            steps_per_seg=3,
        )
        npad = len(pad_pts)
        pad_rad = []
        for k in range(npad):
            s = k / float(npad - 1)
            bulge = 0.55 + 0.55 * math.sin(s * math.pi)
            pad_rad.append((0.017 * bulge, 0.032 * bulge))
        bm_add_swept_tube(bm_armpads, pad_pts, pad_rad, segs=8, uv_scale=(1.0, 2.0))

    arms_obj = make_mesh_object("Chair_CurvedArmrests", bm_arms, walnut_mat)
    add_subsurf(arms_obj, levels=1)
    objs.append(arms_obj)

    armpads_obj = make_mesh_object("Chair_VelvetArmPads", bm_armpads, velvet_mat)
    add_subsurf(armpads_obj, levels=1)
    objs.append(armpads_obj)

    # 5. Deep Plush Rounded Velvet Seat Cushion (soft creases, zero boxy edges)
    def seat_bend(p, ux, vy):
        # Gently bow the front edge outward to follow serpentine apron
        front_bow = -0.042 * (1.0 - ux * ux) * max(0.0, -vy)
        # Slightly narrow toward the rear between back stiles
        taper = 1.0 - 0.09 * max(0.0, vy)
        return Vector((p.x * taper, p.y + front_bow - 0.02, p.z + seat_z + 0.056))

    seat_obj = build_pillow_mesh(
        "Chair_SeatCushion",
        width=0.67,
        depth=0.61,
        thickness=0.115,
        nx=22,
        ny=20,
        crown=0.052,
        seat_dent=0.022,
        tuft_grid=None,
        bend_fn=seat_bend,
        material=velvet_mat,
    )
    objs.append(seat_obj)

    # 6. High Arched Diamond-Tufted Velvet Backrest Cushion (curves gently to embrace sitter)
    back_h = 0.84
    back_w = 0.62

    def back_bend(p, ux, vy):
        # p.x in [-back_w/2, back_w/2], p.y in [-back_h/2, back_h/2] -> map to (X, Z) upright
        # p.z is cushion thickness (+Z protrudes forward toward -Y!)
        v01 = (vy + 1.0) * 0.5  # 0 at seat base, 1 at arched crest

        # Arched Gothic/Victorian crown top contour
        arch_top = 1.0 - 0.24 * (ux * ux)
        z = seat_z + 0.05 + v01 * back_h * arch_top

        # Gentle width flare at upper shoulders, neatly tucked inside carved walnut frame
        w_scale = 0.88 + 0.12 * math.sin(v01 * math.pi * 0.82) - 0.16 * (v01 ** 3)
        x = p.x * w_scale

        # Ergonomic recline + soft embracing concave curve
        recline_y = back_y + 0.005 + v01 * 0.102
        embrace_y = -0.048 * (ux * ux) * (0.4 + 0.6 * math.sin(v01 * math.pi))
        # Lumbar support curve
        lumbar = -0.025 * math.exp(-((v01 - 0.28) / 0.24) ** 2)
        y = recline_y + embrace_y + lumbar - p.z

        return Vector((x, y, z))

    back_obj = build_pillow_mesh(
        "Chair_TuftedBackrest",
        width=back_w,
        depth=back_h,
        thickness=0.095,
        nx=24,
        ny=28,
        crown=0.044,
        seat_dent=0.0,
        tuft_grid=(3.0, 4.0, 0.032),
        bend_fn=back_bend,
        material=velvet_mat,
    )
    objs.append(back_obj)

    # 7. Upholstered Velvet Side Wings (enveloping wingback cheeks)
    for side in (-1.0, 1.0):
        def wing_bend(p, ux, vy, s=side):
            v01 = (vy + 1.0) * 0.5
            u01 = (ux + 1.0) * 0.5  # 0 at backrest edge, 1 at forward wing tip
            x = s * (0.312 + 0.058 * u01 - 0.025 * (v01 ** 2)) + s * p.z * 0.55
            y = back_y + 0.068 - u01 * 0.175 + 0.025 * v01
            z = 0.66 + v01 * 0.42 * (1.0 - 0.18 * u01)
            return Vector((x, y, z))

        w_obj = build_pillow_mesh(
            f"Chair_VelvetWing_{'L' if side < 0 else 'R'}",
            width=0.17,
            depth=0.40,
            thickness=0.052,
            nx=10,
            ny=14,
            crown=0.018,
            seat_dent=0.0,
            tuft_grid=None,
            bend_fn=wing_bend,
            material=velvet_mat,
        )
        objs.append(w_obj)

    # 8. Covered Velvet Tufting Buttons + Antique Brass Upholstery Nailheads
    bm_btns = bmesh.new()
    # Exact mathematical dimple intersections of the 3x4 diamond tuft lattice
    button_uvs = [
        (1.0 / 3.0, 0.25), (2.0 / 3.0, 0.25),
        (0.50, 0.375),
        (1.0 / 3.0, 0.50), (2.0 / 3.0, 0.50),
        (0.50, 0.625),
        (1.0 / 3.0, 0.75), (2.0 / 3.0, 0.75),
    ]

    for u, v in button_uvs:
        ux = (u - 0.5) * 2.0
        vy = (v - 0.5) * 2.0
        pos = back_bend(Vector((ux * back_w * 0.5, vy * back_h * 0.5, 0.068)), ux, vy)
        ret = bmesh.ops.create_icosphere(bm_btns, subdivisions=2, radius=0.0115)
        bmesh.ops.scale(bm_btns, vec=(1.0, 0.52, 1.0), verts=ret["verts"])
        bmesh.ops.translate(bm_btns, vec=pos, verts=ret["verts"])

    uv_l = bm_btns.loops.layers.uv.verify()
    for f in bm_btns.faces:
        for l in f.loops:
            l[uv_l].uv = (0.5, 0.5)
    objs.append(make_mesh_object("Chair_TuftButtons", bm_btns, velvet_mat))

    # Antique brass nailhead trim along the arched front frame edge & front apron
    bm_studs = bmesh.new()
    for k in range(3, len(frame_pts) - 3, 2):
        pt = frame_pts[k] + Vector((0.0, -0.022, 0.0))
        ret = bmesh.ops.create_icosphere(bm_studs, subdivisions=1, radius=0.0058)
        bmesh.ops.translate(bm_studs, vec=pt, verts=ret["verts"])

    # Studs along front serpentine apron
    for k in range(1, 16):
        pt = apron_loop[k] + Vector((0.0, -0.022, 0.016))
        ret = bmesh.ops.create_icosphere(bm_studs, subdivisions=1, radius=0.0055)
        bmesh.ops.translate(bm_studs, vec=pt, verts=ret["verts"])

    uv_l = bm_studs.loops.layers.uv.verify()
    for f in bm_studs.faces:
        for l in f.loops:
            l[uv_l].uv = (0.5, 0.5)
    objs.append(make_mesh_object("Chair_BrassNailheads", bm_studs, brass_mat))

    finalize_and_check_objects(objs, "victorian_chair")
    out_path = os.path.join(MODELS_DIR, "victorian_chair.glb")
    export_glb(objs, out_path)


# ---------------------------------------------------------------------------
# Entrypoint
# ---------------------------------------------------------------------------

def main():
    print(f"[build_assets] Blender {bpy.app.version_string} | Output dir: {MODELS_DIR}")
    create_asset_pallas_and_raven()
    create_asset_victorian_chair()
    print("[build_assets] All GLB assets built successfully.")


if __name__ == "__main__":
    main()
