"""
Blender headless asset builder for William Blake's "The Tyger" 3D Museum Hall.

Generates and exports:
  works/the-tyger/models/tyger_hero.glb

Usage:
  blender --background --python works/the-tyger/build_tyger.py

Architecture:
  1. Sculptural anatomical volumes (torso, raised feline scapulae, taut waist,
     muscular limbs, 4-toed paws, broad square-muzzle head with brow ridges &
     swept-back ears, plus a Bezier-curved tapering tail) are fused into ONE
     continuous, zero-seam manifold mesh via Voxel Remesh + Corrective Smooth +
     Laplacian Smooth, then decimated cleanly (< 35k triangles).
  2. Smart UV unwrap + NumPy 3D-space barycentric baking generates seamless
     1024x1024 PBR coat textures (base color with organic jagged tiger stripes
     & cream underbelly, matte fur roughness 0.78-0.88, and fur micro-normal).
  3. Separate high-precision eye spheres (amber-gold emissive material for
     Three.js bloom control), slit pupils, nose pad, claws, and whiskers.

Orientation convention:
  Modeled in Blender (+Z up, tiger facing -Y) and exported with export_yup=True
  so Three.js receives +Y up, paws resting cleanly on y = 0, facing +Z.
"""

import math
import os
import sys

import bpy
import bmesh
from mathutils import Vector, Matrix, Euler
import numpy as np


SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(SCRIPT_DIR, "models")
os.makedirs(MODELS_DIR, exist_ok=True)
OUT_GLB = os.path.join(MODELS_DIR, "tyger_hero.glb")


# ---------------------------------------------------------------------------
# Scene & Mesh Utilities
# ---------------------------------------------------------------------------

def clear_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    for col in (bpy.data.meshes, bpy.data.materials, bpy.data.images, bpy.data.curves):
        for item in list(col):
            col.remove(item)


def link_obj(obj):
    bpy.context.collection.objects.link(obj)
    return obj


def make_mesh_obj(name, bm, mat=None, smooth=True):
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    mesh = bpy.data.meshes.new(name)
    bm.to_mesh(mesh)
    bm.free()
    if smooth:
        mesh.polygons.foreach_set("use_smooth", [True] * len(mesh.polygons))
    mesh.update()
    obj = bpy.data.objects.new(name, mesh)
    link_obj(obj)
    if mat is not None:
        obj.data.materials.append(mat)
    return obj


def smoothstep(a, b, x):
    t = max(0.0, min(1.0, (x - a) / max(b - a, 1e-6)))
    return t * t * (3.0 - 2.0 * t)


def catmull_rom(pts, t):
    """Evaluate open Catmull-Rom spline at t in [0, 1]."""
    n = len(pts) - 1
    if n <= 0:
        return pts[0].copy()
    u = max(0.0, min(1.0, t)) * n
    i = min(int(u), n - 1)
    f = u - i
    p0 = pts[max(0, i - 1)]
    p1 = pts[i]
    p2 = pts[min(n, i + 1)]
    p3 = pts[min(n, i + 2)]
    f2 = f * f
    f3 = f2 * f
    return 0.5 * (
        (2.0 * p1)
        + (-p0 + p2) * f
        + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * f2
        + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * f3
    )


def add_loft_to_bm(bm, pts, profile_fn, segs=24, rad_segs=18, close_caps=True, xform=None):
    """
    Append a closed anatomical lofted tube along a 3D Catmull-Rom spline into `bm`.
    profile_fn(t) -> (rx, rz, pinch_top, flat_bot)
      where local right = cross(tangent, up) and local up = cross(right, tangent).
    """
    up_ref = Vector((0.0, 0.0, 1.0))
    rings = []
    centers = []
    for i in range(segs + 1):
        t = i / float(segs)
        c = catmull_rom(pts, t)
        t_prev = max(0.0, t - 0.01)
        t_next = min(1.0, t + 0.01)
        tan = (catmull_rom(pts, t_next) - catmull_rom(pts, t_prev))
        if tan.length < 1e-6:
            tan = Vector((0.0, -1.0, 0.0))
        else:
            tan.normalize()

        right = tan.cross(up_ref)
        if right.length < 1e-4:
            right = Vector((1.0, 0.0, 0.0))
        else:
            right.normalize()
        loc_up = right.cross(tan).normalized()

        rx, rz, pinch_top, flat_bot = profile_fn(t)
        ring = []
        for j in range(rad_segs):
            theta = (j / float(rad_segs)) * 2.0 * math.pi
            px = math.sin(theta) * rx
            pz = math.cos(theta) * rz
            if pz > 0.0 and pinch_top > 0.0:
                px *= 1.0 - pinch_top * ((pz / max(rz, 1e-5)) ** 1.5)
            if pz < 0.0 and flat_bot > 0.0:
                pz *= 1.0 - flat_bot * 0.42
            wp = c + right * px + loc_up * pz
            if xform is not None:
                wp = xform @ wp
            ring.append(bm.verts.new(wp))
        rings.append(ring)
        centers.append(xform @ c if xform is not None else c)

    for i in range(segs):
        r0 = rings[i]
        r1 = rings[i + 1]
        for j in range(rad_segs):
            jn = (j + 1) % rad_segs
            try:
                bm.faces.new((r0[j], r1[j], r1[jn], r0[jn]))
            except ValueError:
                pass

    if close_caps:
        v_start = bm.verts.new(centers[0])
        v_end = bm.verts.new(centers[-1])
        r0 = rings[0]
        r1 = rings[-1]
        for j in range(rad_segs):
            jn = (j + 1) % rad_segs
            try:
                bm.faces.new((v_start, r0[jn], r0[j]))
            except ValueError:
                pass
            try:
                bm.faces.new((v_end, r1[j], r1[jn]))
            except ValueError:
                pass


def add_ellipsoid_to_bm(bm, center, radii, rot_euler=(0.0, 0.0, 0.0), segs=18, rings=12, xform=None):
    """Append a smooth ellipsoid muscle mass into `bm`."""
    mat = (
        Matrix.Translation(Vector(center))
        @ Euler(rot_euler, "XYZ").to_matrix().to_4x4()
        @ Matrix.Diagonal((radii[0], radii[1], radii[2], 1.0))
    )
    if xform is not None:
        mat = xform @ mat
    bmesh.ops.create_uvsphere(bm, u_segments=segs, v_segments=rings, radius=1.0, matrix=mat)


# ---------------------------------------------------------------------------
# Head Transform (Shared between sculpted head & eyes/nose/whiskers)
# ---------------------------------------------------------------------------
# Blender coords: +Z up, -Y forward (becomes +Z in Three.js).
# Head is slightly lowered, thrust forward, and turned ~10 deg toward +X
# (viewer's right, meeting Camera 0 & Camera 1 gaze with "fearful symmetry").
HEAD_ORIGIN = Vector((0.06, -1.94, 1.32))
HEAD_ROT = Euler((math.radians(-6.5), math.radians(1.5), math.radians(10.5)), "XYZ")
HEAD_XFORM = Matrix.Translation(HEAD_ORIGIN) @ HEAD_ROT.to_matrix().to_4x4()


# ---------------------------------------------------------------------------
# 1. Build Unified Seamless Tiger Body + Head + Limbs + Paws + Tail
# ---------------------------------------------------------------------------

def build_tiger_body_mesh():
    """
    Assemble overlapping anatomical muscle/skeleton volumes into a single bmesh,
    fuse with Voxel Remesh so there are ZERO joints/seams, smooth organically,
    carve orbital eye hollows, flatten paw soles at Z=0, and decimate cleanly.
    """
    bm = bmesh.new()

    # 1) Main Torso & Spine (stalking crouch: high arched scapulae, taut waist, coiled haunches)
    spine_pts = [
        Vector((0.0,  1.56, 1.34)),  # tail root / sacrum
        Vector((0.0,  1.12, 1.48)),  # muscular coiled croup / pelvis
        Vector((0.0,  0.34, 1.30)),  # taut, tucked feline waist
        Vector((0.0, -0.42, 1.42)),  # deep ribcage / chest
        Vector((0.0, -0.92, 1.54)),  # raised shoulder crest (withers)
        Vector((0.0, -1.42, 1.42)),  # thick muscular neck base
        Vector((0.04, -1.86, 1.34)), # neck-to-skull junction (follows head yaw)
    ]

    def torso_profile(t):
        pelvis = math.exp(-((t - 0.16) / 0.17) ** 2)
        waist  = math.exp(-((t - 0.40) / 0.15) ** 2)
        chest  = math.exp(-((t - 0.65) / 0.20) ** 2)
        withers = math.exp(-((t - 0.76) / 0.14) ** 2)
        neck   = math.exp(-((t - 0.90) / 0.14) ** 2)
        end_taper = smoothstep(0.0, 0.06, t) * (1.0 - 0.30 * smoothstep(0.94, 1.0, t))
        rx = (0.30 + 0.15 * pelvis - 0.055 * waist + 0.17 * chest + 0.04 * withers + 0.08 * neck) * end_taper
        rz = (0.28 + 0.13 * pelvis - 0.050 * waist + 0.21 * chest + 0.06 * withers + 0.07 * neck) * end_taper
        return (rx, rz, 0.22, 0.16)

    add_loft_to_bm(bm, spine_pts, torso_profile, segs=36, rad_segs=24)

    # Deep chest / sternum mass & sleek muscular neck
    add_ellipsoid_to_bm(bm, (0.0, -0.78, 1.12), (0.38, 0.58, 0.36), (math.radians(8), 0, 0))
    # Thick nape & trapezius ridge bridging shoulders to skull
    add_ellipsoid_to_bm(bm, (0.02, -1.36, 1.44), (0.30, 0.54, 0.27), (math.radians(-8), 0, math.radians(5)))
    add_ellipsoid_to_bm(bm, (0.04, -1.56, 1.18), (0.28, 0.42, 0.25), (math.radians(10), 0, math.radians(7)))

    # 2) Prominent Feline Shoulder Blades (Scapulae) & Deltoids (iconic crouching silhouette)
    for s in (-1.0, 1.0):
        # High arched scapula ridge (left/right slightly asymmetric for stalking realism)
        fwd_shift = -0.10 if s < 0 else 0.05
        scap_pts = [
            Vector((s * 0.20, -0.72 + fwd_shift, 1.66)),  # high dorsal scapular crest
            Vector((s * 0.42, -0.84 + fwd_shift, 1.38)),  # shoulder joint / deltoid
            Vector((s * 0.48, -0.96 + fwd_shift, 1.02)),  # upper arm / triceps
        ]
        add_loft_to_bm(
            bm,
            scap_pts,
            lambda t: (
                0.17 + 0.13 * math.sin(t * math.pi),
                0.24 + 0.10 * math.sin(t * math.pi),
                0.22,
                0.0,
            ),
            segs=14,
            rad_segs=16,
        )
        # Latissimus / rib transition pad
        add_ellipsoid_to_bm(bm, (s * 0.38, -0.58 + fwd_shift, 1.30), (0.20, 0.36, 0.28), (0, s * 0.18, 0))

    # 3) Powerful Coiled Hindquarters (Glutes + Quads + Hamstrings)
    for s in (-1.0, 1.0):
        hip_pts = [
            Vector((s * 0.22, 1.24, 1.46)),
            Vector((s * 0.44, 1.08, 1.14)),
            Vector((s * 0.48, 0.86, 0.78)),
        ]
        add_loft_to_bm(
            bm,
            hip_pts,
            lambda t: (
                0.18 + 0.14 * math.sin(t * math.pi),
                0.26 + 0.12 * math.sin(t * math.pi),
                0.10,
                0.0,
            ),
            segs=14,
            rad_segs=16,
        )
        add_ellipsoid_to_bm(bm, (s * 0.36, 1.18, 1.24), (0.22, 0.36, 0.30), (math.radians(-14), 0, 0))

    # 4) Four Muscular Limbs + Splayed 4-Toed Paws (grounded at Z = 0.0)
    def add_limb_and_paw(pts, r_top, r_mid, r_bot, paw_center, paw_yaw, is_front=True):
        def limb_prof(t):
            if t < 0.5:
                r = r_top + (r_mid - r_top) * (t * 2.0)
            else:
                r = r_mid + (r_bot - r_mid) * ((t - 0.5) * 2.0)
            return (r * 0.90, r * 1.06, 0.0, 0.0)

        add_loft_to_bm(bm, pts, limb_prof, segs=18, rad_segs=16)

        # Paw palm pad + 4 sculpted arched toes
        pm = Matrix.Translation(Vector(paw_center)) @ Euler((0.0, 0.0, paw_yaw), "XYZ").to_matrix().to_4x4()
        paw_scale = 1.12 if is_front else 1.00
        add_ellipsoid_to_bm(bm, (0.0, 0.02, 0.11), (0.21 * paw_scale, 0.24 * paw_scale, 0.115 * paw_scale), xform=pm)
        # Wrist/ankle bridge into paw
        add_ellipsoid_to_bm(bm, (0.0, 0.14, 0.19), (0.14 * paw_scale, 0.15 * paw_scale, 0.13 * paw_scale), xform=pm)

        toe_x = (-0.145, -0.050, 0.050, 0.145)
        toe_y = (-0.23, -0.29, -0.29, -0.23)
        for tx, ty in zip(toe_x, toe_y):
            t_pts = [
                Vector((tx * 0.78 * paw_scale, -0.02 * paw_scale, 0.115 * paw_scale)),
                Vector((tx * 0.96 * paw_scale, ty * 0.65 * paw_scale, 0.11 * paw_scale)),
                Vector((tx * 1.02 * paw_scale, ty * paw_scale, 0.068 * paw_scale)),
            ]
            add_loft_to_bm(
                bm,
                t_pts,
                lambda u: (
                    0.062 * paw_scale * (1.0 - 0.22 * u),
                    0.066 * paw_scale * (1.0 - 0.22 * u),
                    0.0,
                    0.35,
                ),
                segs=6,
                rad_segs=10,
                xform=pm,
            )

    # Right front limb (-X, reaching forward low on the altar)
    add_limb_and_paw(
        [
            Vector((-0.44, -0.96, 1.14)),
            Vector((-0.49, -1.04, 0.68)),
            Vector((-0.47, -1.48, 0.34)),
            Vector((-0.46, -1.80, 0.14)),
        ],
        0.24, 0.175, 0.135,
        (-0.46, -1.86, 0.0),
        math.radians(6.0),
        is_front=True,
    )
    # Left front limb (+X, planted solidly slightly back for dynamic tension)
    add_limb_and_paw(
        [
            Vector((0.44, -0.82, 1.14)),
            Vector((0.50, -0.74, 0.64)),
            Vector((0.49, -1.16, 0.34)),
            Vector((0.47, -1.46, 0.14)),
        ],
        0.24, 0.175, 0.135,
        (0.47, -1.52, 0.0),
        math.radians(-7.0),
        is_front=True,
    )
    # Left hind limb (+X, deeply crouched, hock thrust back)
    add_limb_and_paw(
        [
            Vector((0.45, 1.12, 1.06)),
            Vector((0.48, 0.84, 0.68)),
            Vector((0.50, 1.40, 0.42)),
            Vector((0.49, 1.18, 0.14)),
        ],
        0.25, 0.165, 0.125,
        (0.49, 1.10, 0.0),
        math.radians(-5.0),
        is_front=False,
    )
    # Right hind limb (-X, deeply crouched, slightly offset)
    add_limb_and_paw(
        [
            Vector((-0.45, 1.18, 1.06)),
            Vector((-0.48, 0.90, 0.68)),
            Vector((-0.50, 1.46, 0.42)),
            Vector((-0.49, 1.24, 0.14)),
        ],
        0.25, 0.165, 0.125,
        (-0.49, 1.16, 0.0),
        math.radians(5.0),
        is_front=False,
    )

    # 5) Sculpted Feline Head (Broad square muzzle, sharp brow ridges, cheekbones, crisp ears)
    # Local head space: -Y = forward (nose), +Z = up, +X = tiger's left
    skull_pts = [
        Vector((0.0,  0.24,  0.04)),  # occiput / neck blend
        Vector((0.0, -0.02,  0.10)),  # broad flat-topped cranium
        Vector((0.0, -0.28,  0.05)),  # orbital transition
        Vector((0.0, -0.52, -0.02)),  # long broad feline nasal bridge
        Vector((0.0, -0.72, -0.07)),  # strong square muzzle front
    ]

    def skull_prof(t):
        brow = math.exp(-((t - 0.34) / 0.20) ** 2)
        muzzle = smoothstep(0.50, 0.94, t)
        rx = (0.31 + 0.07 * brow) * (1.0 - muzzle) + 0.185 * muzzle
        rz = (0.25 + 0.04 * brow) * (1.0 - muzzle) + 0.155 * muzzle
        return (rx, rz, 0.12, 0.48)

    add_loft_to_bm(bm, skull_pts, skull_prof, segs=22, rad_segs=20, xform=HEAD_XFORM)

    # Prominent flat-topped nasal bridge (strong blocky feline muzzle ridge)
    bridge_pts = [
        Vector((0.0, -0.10,  0.22)),
        Vector((0.0, -0.40,  0.14)),
        Vector((0.0, -0.68,  0.03)),
    ]
    add_loft_to_bm(
        bm,
        bridge_pts,
        lambda t: (0.125 * (1.0 - 0.12 * t), 0.072 * (1.0 - 0.16 * t), 0.06, 0.0),
        segs=10,
        rad_segs=12,
        xform=HEAD_XFORM,
    )

    # Broad square muzzle pads (whisker cushions) + strong lower jaw & chin
    for s in (-1.0, 1.0):
        # Blocky square upper lip / whisker pad
        add_ellipsoid_to_bm(
            bm,
            (s * 0.115, -0.60, -0.095),
            (0.105, 0.155, 0.088),
            (0.0, 0.0, s * 0.08),
            xform=HEAD_XFORM,
        )
        # Sharp, fierce overhanging brow ridge
        brow_pts = [
            Vector((s * 0.055, -0.38, 0.205)),
            Vector((s * 0.175, -0.35, 0.228)),
            Vector((s * 0.305, -0.20, 0.175)),
        ]
        add_loft_to_bm(
            bm,
            brow_pts,
            lambda t: (0.074 * (1.0 - 0.20 * t), 0.058 * (1.0 - 0.20 * t), 0.28, 0.0),
            segs=10,
            rad_segs=10,
            xform=HEAD_XFORM,
        )
        # Angular zygomatic cheekbone ridge under eye
        add_ellipsoid_to_bm(
            bm,
            (s * 0.26, -0.20, -0.02),
            (0.11, 0.19, 0.095),
            (math.radians(-6), 0, s * 0.22),
            xform=HEAD_XFORM,
        )
        # Sleeker, angular swept-back feline cheek ruff (frames face without pillowy bulge)
        ruff_pts = [
            Vector((s * 0.24,  0.10,  0.08)),
            Vector((s * 0.36,  0.02, -0.03)),
            Vector((s * 0.32, -0.08, -0.14)),
            Vector((s * 0.16, -0.18, -0.21)),
        ]
        add_loft_to_bm(
            bm,
            ruff_pts,
            lambda t: (
                0.085 * math.sin(t * math.pi * 0.85 + 0.15),
                0.105 * math.sin(t * math.pi * 0.85 + 0.15),
                0.32,
                0.0,
            ),
            segs=12,
            rad_segs=12,
            xform=HEAD_XFORM,
        )
        # Prominent, alert swept-back tiger ears clearly breaking the skull silhouette
        ear_pts = [
            Vector((s * 0.20,  0.02, 0.22)),
            Vector((s * 0.30,  0.08, 0.39)),
            Vector((s * 0.34,  0.12, 0.50)),
        ]
        add_loft_to_bm(
            bm,
            ear_pts,
            lambda t: (
                0.135 * (1.0 - 0.42 * t),
                0.068 * (1.0 - 0.45 * t),
                0.28,
                0.0,
            ),
            segs=8,
            rad_segs=12,
            xform=HEAD_XFORM,
        )

    # Strong squared lower jaw & chin (tense feline power)
    jaw_pts = [
        Vector((0.0, -0.08, -0.16)),
        Vector((0.0, -0.38, -0.21)),
        Vector((0.0, -0.66, -0.19)),
    ]
    add_loft_to_bm(
        bm,
        jaw_pts,
        lambda t: (0.185 * (1.0 - 0.32 * t), 0.088 * (1.0 - 0.22 * t), 0.0, 0.55),
        segs=10,
        rad_segs=12,
        xform=HEAD_XFORM,
    )

    # 6) Smooth Tapering Bezier-Style Long Tail (curving dynamically upward behind rump)
    tail_pts = [
        Vector((0.00, 1.46, 1.36)),  # deeply embedded into sacrum for seamless fusion
        Vector((0.08, 1.88, 1.24)),
        Vector((0.28, 2.26, 0.96)),
        Vector((0.58, 2.58, 0.78)),
        Vector((0.88, 2.82, 0.88)),
        Vector((1.06, 2.94, 1.16)),
        Vector((1.02, 2.88, 1.42)),  # taut flicked tail tip
    ]

    def tail_prof(t):
        r = 0.135 * (1.0 - 0.62 * t) + 0.014 * math.exp(-((t - 0.94) / 0.08) ** 2)
        return (r, r, 0.0, 0.0)

    add_loft_to_bm(bm, tail_pts, tail_prof, segs=28, rad_segs=14)

    # Create raw unified object
    body_obj = make_mesh_obj("Tyger_Body", bm, smooth=True)

    # --- Voxel Remesh -> Corrective Smooth -> Laplacian Smooth ---
    bpy.context.view_layer.objects.active = body_obj
    body_obj.select_set(True)

    remesh = body_obj.modifiers.new("VoxelRemesh", "REMESH")
    remesh.mode = "VOXEL"
    remesh.voxel_size = 0.025
    remesh.adaptivity = 0.0
    remesh.use_smooth_shade = True

    csmooth = body_obj.modifiers.new("CorrectiveSmooth", "CORRECTIVE_SMOOTH")
    csmooth.factor = 0.65
    csmooth.iterations = 14
    csmooth.smooth_type = "LENGTH_WEIGHTED"

    lsmooth = body_obj.modifiers.new("LaplacianSmooth", "LAPLACIANSMOOTH")
    lsmooth.lambda_factor = 0.32
    lsmooth.iterations = 3
    lsmooth.use_volume_preserve = True

    for mod_name in ("VoxelRemesh", "CorrectiveSmooth", "LaplacianSmooth"):
        bpy.ops.object.modifier_apply(modifier=mod_name)

    # --- Sculptural Vertex Refinement: Eye Sockets, Ear Hollows & Flat Paw Grounding ---
    mesh = body_obj.data
    head_inv = HEAD_XFORM.inverted()

    eye_centers_local = [
        Vector((-0.158, -0.455, 0.102)),
        Vector(( 0.158, -0.455, 0.102)),
    ]
    ear_hollows_local = [
        Vector((-0.285,  0.005, 0.375)),
        Vector(( 0.285,  0.005, 0.375)),
    ]

    for v in mesh.vertices:
        p = v.co
        # 1) Flatten paw soles cleanly at Z = 0 so all 4 paws sit flush on rock altar
        if p.z < 0.032:
            p.z = max(0.0, p.z * 0.28)

        # 2) Carve subtle concave orbital sockets & front ear pinna hollows in head space
        if p.y < -1.35:
            lp = head_inv @ p
            changed = False
            for ec in eye_centers_local:
                dvec = lp - ec
                # Ellipsoidal distance (wider horizontally for feline almond socket)
                dist = math.sqrt((dvec.x / 0.105) ** 2 + (dvec.y / 0.105) ** 2 + (dvec.z / 0.075) ** 2)
                if dist < 1.0:
                    indent = (1.0 - dist * dist) ** 1.6 * 0.068
                    lp.y += indent  # push inward (+Y in local head space)
                    changed = True
            for eh in ear_hollows_local:
                dvec = lp - eh
                dist = math.sqrt((dvec.x / 0.085) ** 2 + (dvec.y / 0.075) ** 2 + (dvec.z / 0.105) ** 2)
                if dist < 1.0 and lp.y < eh.y + 0.04:
                    lp.y += (1.0 - dist * dist) * 0.042
                    changed = True
            if changed:
                v.co = HEAD_XFORM @ lp

    mesh.update()

    # --- Decimate to crisp lightweight target (~26,000 tris, safely < 35k total) ---
    mesh.calc_loop_triangles()
    cur_tris = len(mesh.loop_triangles)
    target_tris = 26500
    if cur_tris > target_tris:
        dec = body_obj.modifiers.new("Decimate", "DECIMATE")
        dec.decimate_type = "COLLAPSE"
        dec.ratio = max(0.05, min(1.0, target_tris / float(cur_tris)))
        dec.use_collapse_triangulate = True
        bpy.ops.object.modifier_apply(modifier="Decimate")

    # Recalc outward normals & smooth shading
    bm2 = bmesh.new()
    bm2.from_mesh(body_obj.data)
    bmesh.ops.recalc_face_normals(bm2, faces=bm2.faces)
    bm2.to_mesh(body_obj.data)
    bm2.free()
    body_obj.data.polygons.foreach_set("use_smooth", [True] * len(body_obj.data.polygons))
    body_obj.data.update()

    # Smart UV unwrap (fast, non-overlapping islands for 3D-space texture baking)
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.uv.smart_project(angle_limit=math.radians(62.0), island_margin=0.008)
    bpy.ops.object.mode_set(mode="OBJECT")

    body_obj.select_set(False)
    return body_obj


# ---------------------------------------------------------------------------
# 2. Separate High-Detail Parts: Glowing Amber Eyes, Pupils, Nose, Claws, Whiskers
# ---------------------------------------------------------------------------

def build_eye_and_face_details(mats):
    objs = []

    # 1) Glowing Amber-Gold Eyes (separate object + dedicated emissive material)
    bm_eyes = bmesh.new()
    bm_pupils = bmesh.new()
    for s in (-1.0, 1.0):
        # Nested cleanly in the carved orbital socket under overhanging brow ridge
        eye_pos = Vector((s * 0.158, -0.482, 0.100))
        eye_rot = Euler((math.radians(2.0), math.radians(-s * 10.0), math.radians(-s * 14.0)), "XYZ")
        em = HEAD_XFORM @ Matrix.Translation(eye_pos) @ eye_rot.to_matrix().to_4x4()
        add_ellipsoid_to_bm(bm_eyes, (0.0, 0.0, 0.0), (0.074, 0.052, 0.048), segs=20, rings=14, xform=em)

        # Sharp vertical feline slit pupil + subtle dark upper eyelid rim
        add_ellipsoid_to_bm(bm_pupils, (0.0, -0.047, 0.0), (0.013, 0.012, 0.036), segs=12, rings=8, xform=em)
        add_ellipsoid_to_bm(bm_pupils, (0.0, -0.010, 0.040), (0.080, 0.056, 0.018), (math.radians(12.0), 0.0, 0.0), segs=14, rings=8, xform=em)

    eyes_obj = make_mesh_obj("Tyger_Eyes", bm_eyes, mat=mats["eye_emissive"], smooth=True)
    pupils_obj = make_mesh_obj("Tyger_Pupils", bm_pupils, mat=mats["dark_feature"], smooth=True)
    objs.extend([eyes_obj, pupils_obj])

    # 2) Sculpted Feline Nose Pad (rhinarium)
    bm_nose = bmesh.new()
    add_ellipsoid_to_bm(
        bm_nose,
        (0.0, -0.735, -0.042),
        (0.088, 0.055, 0.056),
        (math.radians(-12.0), 0.0, 0.0),
        segs=16,
        rings=12,
        xform=HEAD_XFORM,
    )
    nose_obj = make_mesh_obj("Tyger_Nose", bm_nose, mat=mats["nose"], smooth=True)
    objs.append(nose_obj)

    # 3) Curved Horn Claws on all 4 paws
    bm_claws = bmesh.new()
    paw_specs = [
        ((-0.46, -1.86, 0.0), math.radians(6.0),  1.12),
        (( 0.47, -1.52, 0.0), math.radians(-7.0), 1.12),
        (( 0.49,  1.10, 0.0), math.radians(-5.0), 1.00),
        ((-0.49,  1.16, 0.0), math.radians(5.0),  1.00),
    ]
    toe_x = (-0.145, -0.050, 0.050, 0.145)
    toe_y = (-0.23, -0.29, -0.29, -0.23)
    for center, yaw, sc in paw_specs:
        pm = Matrix.Translation(Vector(center)) @ Euler((0.0, 0.0, yaw), "XYZ").to_matrix().to_4x4()
        for tx, ty in zip(toe_x, toe_y):
            c_pts = [
                Vector((tx * 1.02 * sc, ty * sc, 0.068 * sc)),
                Vector((tx * 1.05 * sc, (ty - 0.055) * sc, 0.052 * sc)),
                Vector((tx * 1.07 * sc, (ty - 0.088) * sc, 0.012 * sc)),
            ]
            add_loft_to_bm(
                bm_claws,
                c_pts,
                lambda u: (0.022 * sc * (1.0 - 0.78 * u), 0.026 * sc * (1.0 - 0.78 * u), 0.15, 0.0),
                segs=5,
                rad_segs=7,
                xform=pm,
            )
    claws_obj = make_mesh_obj("Tyger_Claws", bm_claws, mat=mats["claw"], smooth=True)
    objs.append(claws_obj)

    # 4) Subtle Sculpted Whiskers (3 per side)
    bm_whisk = bmesh.new()
    for s in (-1.0, 1.0):
        for w in range(3):
            w_pts = [
                Vector((s * 0.175, -0.60, -0.090 - w * 0.022)),
                Vector((s * 0.370, -0.54 + w * 0.018, -0.110 - w * 0.030)),
                Vector((s * 0.560, -0.43 + w * 0.028, -0.155 - w * 0.040)),
            ]
            add_loft_to_bm(
                bm_whisk,
                w_pts,
                lambda u: (0.0065 * (1.0 - 0.65 * u), 0.0065 * (1.0 - 0.65 * u), 0.0, 0.0),
                segs=6,
                rad_segs=5,
                xform=HEAD_XFORM,
            )
    whisk_obj = make_mesh_obj("Tyger_Whiskers", bm_whisk, mat=mats["whisker"], smooth=True)
    objs.append(whisk_obj)

    return objs


# ---------------------------------------------------------------------------
# 3. 3D-Space Barycentric Procedural Tiger Coat Texture Baker (1024x1024)
# ---------------------------------------------------------------------------

def _hash3(ix, iy, iz):
    h = np.sin(ix * 127.1 + iy * 311.7 + iz * 74.7) * 43758.5453
    return h - np.floor(h)


def _vnoise3(x, y, z):
    ix = np.floor(x)
    iy = np.floor(y)
    iz = np.floor(z)
    fx = x - ix
    fy = y - iy
    fz = z - iz
    fx = fx * fx * (3.0 - 2.0 * fx)
    fy = fy * fy * (3.0 - 2.0 * fy)
    fz = fz * fz * (3.0 - 2.0 * fz)

    n000 = _hash3(ix,     iy,     iz)
    n100 = _hash3(ix + 1, iy,     iz)
    n010 = _hash3(ix,     iy + 1, iz)
    n110 = _hash3(ix + 1, iy + 1, iz)
    n001 = _hash3(ix,     iy,     iz + 1)
    n101 = _hash3(ix + 1, iy,     iz + 1)
    n011 = _hash3(ix,     iy + 1, iz + 1)
    n111 = _hash3(ix + 1, iy + 1, iz + 1)

    nx00 = n000 + (n100 - n000) * fx
    nx10 = n010 + (n110 - n010) * fx
    nx01 = n001 + (n101 - n001) * fx
    nx11 = n011 + (n111 - n011) * fx

    nxy0 = nx00 + (nx10 - nx00) * fy
    nxy1 = nx01 + (nx11 - nx01) * fy
    return nxy0 + (nxy1 - nxy0) * fz


def _fbm3(x, y, z, octaves=4):
    val = np.zeros_like(x, dtype=np.float32)
    amp = 0.5
    freq = 1.0
    norm = 0.0
    for _ in range(octaves):
        val += amp * _vnoise3(x * freq, y * freq, z * freq)
        norm += amp
        freq *= 2.07
        amp *= 0.48
    return val / norm


def _rasterize_mesh_to_uv(obj, res=1024):
    """
    Rasterize every triangle of `obj` into a (res, res) UV buffer storing
    interpolated 3D object-space position (pos_map) and normal (nrm_map).
    """
    mesh = obj.data
    mesh.calc_loop_triangles()
    uv_layer = mesh.uv_layers.active.data

    pos_map = np.zeros((res, res, 3), dtype=np.float32)
    nrm_map = np.zeros((res, res, 3), dtype=np.float32)
    mask = np.zeros((res, res), dtype=bool)

    verts = mesh.vertices
    loops = mesh.loops

    for tri in mesh.loop_triangles:
        li0, li1, li2 = tri.loops[0], tri.loops[1], tri.loops[2]
        uv0 = uv_layer[li0].uv
        uv1 = uv_layer[li1].uv
        uv2 = uv_layer[li2].uv

        x0, y0 = uv0.x * (res - 1), uv0.y * (res - 1)
        x1, y1 = uv1.x * (res - 1), uv1.y * (res - 1)
        x2, y2 = uv2.x * (res - 1), uv2.y * (res - 1)

        min_x = max(0, int(math.floor(min(x0, x1, x2))))
        max_x = min(res - 1, int(math.ceil(max(x0, x1, x2))))
        min_y = max(0, int(math.floor(min(y0, y1, y2))))
        max_y = min(res - 1, int(math.ceil(max(y0, y1, y2))))
        if min_x > max_x or min_y > max_y:
            continue

        denom = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
        if abs(denom) < 1e-7:
            continue
        inv_d = 1.0 / denom

        v0 = verts[loops[li0].vertex_index]
        v1 = verts[loops[li1].vertex_index]
        v2 = verts[loops[li2].vertex_index]

        p0 = np.array((v0.co.x, v0.co.y, v0.co.z), dtype=np.float32)
        p1 = np.array((v1.co.x, v1.co.y, v1.co.z), dtype=np.float32)
        p2 = np.array((v2.co.x, v2.co.y, v2.co.z), dtype=np.float32)

        n0 = np.array((v0.normal.x, v0.normal.y, v0.normal.z), dtype=np.float32)
        n1 = np.array((v1.normal.x, v1.normal.y, v1.normal.z), dtype=np.float32)
        n2 = np.array((v2.normal.x, v2.normal.y, v2.normal.z), dtype=np.float32)

        xs = np.arange(min_x, max_x + 1, dtype=np.float32)
        ys = np.arange(min_y, max_y + 1, dtype=np.float32)
        gx, gy = np.meshgrid(xs, ys)

        w0 = ((y1 - y2) * (gx - x2) + (x2 - x1) * (gy - y2)) * inv_d
        w1 = ((y2 - y0) * (gx - x2) + (x0 - x2) * (gy - y2)) * inv_d
        w2 = 1.0 - w0 - w1

        inside = (w0 >= -1e-4) & (w1 >= -1e-4) & (w2 >= -1e-4)
        if not np.any(inside):
            continue

        iw0 = w0[inside][..., None]
        iw1 = w1[inside][..., None]
        iw2 = w2[inside][..., None]

        sub_p = pos_map[min_y:max_y + 1, min_x:max_x + 1]
        sub_n = nrm_map[min_y:max_y + 1, min_x:max_x + 1]
        sub_m = mask[min_y:max_y + 1, min_x:max_x + 1]

        sub_p[inside] = iw0 * p0 + iw1 * p1 + iw2 * p2
        sub_n[inside] = iw0 * n0 + iw1 * n1 + iw2 * n2
        sub_m[inside] = True

    return pos_map, nrm_map, mask


def _dilate_uv_islands(img_arr, mask, iterations=4):
    """Bleed valid texels outward into empty gutter pixels to eliminate UV seam lines."""
    out = img_arr.copy()
    valid = mask.copy()
    for _ in range(iterations):
        invalid = ~valid
        if not np.any(invalid):
            break
        acc = np.zeros_like(out)
        cnt = np.zeros(valid.shape, dtype=np.float32)
        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            sv = np.roll(np.roll(valid, dy, axis=0), dx, axis=1)
            si = np.roll(np.roll(out, dy, axis=0), dx, axis=1)
            acc += si * sv[..., None]
            cnt += sv.astype(np.float32)
        fill = invalid & (cnt > 0.5)
        out[fill] = acc[fill] / cnt[fill][..., None]
        valid[fill] = True
    return out


def _image_from_rgba(name, rgba_float, colorspace="sRGB"):
    h, w, _ = rgba_float.shape
    img = bpy.data.images.new(name, width=w, height=h, alpha=True, float_buffer=False)
    img.colorspace_settings.name = colorspace
    img.pixels.foreach_set(np.clip(rgba_float, 0.0, 1.0).astype(np.float32).ravel())
    img.pack()
    return img


def _height_to_normal_image(name, height_2d, strength=1.5):
    dx = (np.roll(height_2d, -1, axis=1) - np.roll(height_2d, 1, axis=1)) * strength
    dy = (np.roll(height_2d, -1, axis=0) - np.roll(height_2d, 1, axis=0)) * strength
    nz = np.ones_like(height_2d, dtype=np.float32)
    nx = -dx
    ny = -dy
    inv = 1.0 / np.sqrt(nx * nx + ny * ny + nz * nz + 1e-8)
    rgba = np.empty((height_2d.shape[0], height_2d.shape[1], 4), dtype=np.float32)
    rgba[..., 0] = nx * inv * 0.5 + 0.5
    rgba[..., 1] = ny * inv * 0.5 + 0.5
    rgba[..., 2] = nz * inv * 0.5 + 0.5
    rgba[..., 3] = 1.0
    return _image_from_rgba(name, rgba, colorspace="Non-Color")


def bake_tiger_coat_textures(body_obj, res=1024):
    """
    Evaluate an organic 3D anatomical tiger coat shader on the rasterized UV map:
      - Low-saturation deep amber / burnt-russet tawny base coat
      - Organic jagged, broken, domain-warped charcoal-black tiger stripes
      - Smooth warm off-white / ash-ivory transition on belly, chest, throat, chin, inner limbs
      - Distinct head/brow markings, dark ear backs with pale ear spots, ringed tail
      - High matte fur roughness (0.78 - 0.88) & subtle fur micro-normal
    """
    print(f"[bake] Rasterizing {res}x{res} 3D surface map for tiger coat...")
    pos_map, nrm_map, mask = _rasterize_mesh_to_uv(body_obj, res=res)

    px = pos_map[..., 0]
    py = pos_map[..., 1]
    pz = pos_map[..., 2]

    n_len = np.sqrt(np.sum(nrm_map * nrm_map, axis=-1, keepdims=True)) + 1e-6
    nrm = nrm_map / n_len
    nz = nrm[..., 2]

    # Multi-scale 3D noise for organic stripe warping, serrated edges & fur grain
    warp1 = _fbm3(px * 2.1 + 1.3, py * 2.1 - 0.7, pz * 2.1 + 2.4, octaves=4)
    warp2 = _fbm3(px * 5.8 - 2.1, py * 5.8 + 1.9, pz * 5.8 - 1.1, octaves=3)
    jag   = _fbm3(px * 13.5 + 4.0, py * 13.5 - 3.2, pz * 13.5 + 0.8, octaves=2)
    fur_g = _fbm3(px * 32.0, py * 14.0, pz * 32.0, octaves=2)  # directional fur grain

    # --- 1) Base coat color: low-saturation deep amber / tawny russet-brown ---
    # Darker richer burnt-amber along spine/dorsal ridge, warmer tawny on flanks
    dorsal = np.clip((pz - 0.65) / 0.95, 0.0, 1.0)
    coat_var = 0.86 + 0.26 * warp1 + 0.08 * (fur_g - 0.5)

    base_r = (0.48 + 0.14 * dorsal) * coat_var
    base_g = (0.24 + 0.04 * dorsal) * coat_var
    base_b = (0.095 + 0.015 * dorsal) * coat_var

    # --- 2) Lighter warm ash-ivory belly, chest, throat, chin & inner limbs ---
    # Downward-facing belly & chest (y in [-1.5, 1.3])
    belly_norm = np.clip((-nz - 0.08) / 0.58, 0.0, 1.0)
    belly_height = np.clip((1.12 - pz) / 0.52, 0.0, 1.0)
    chest_mask = np.clip((-py - 0.85) / 0.75, 0.0, 1.0) * np.clip((1.28 - pz) / 0.45, 0.0, 1.0) * np.clip((0.46 - np.abs(px)) / 0.28, 0.0, 1.0)
    inner_leg = np.clip((0.28 - np.abs(px)) / 0.22, 0.0, 1.0) * np.clip((0.88 - pz) / 0.55, 0.0, 1.0) * (py < 1.35)
    # Soft organic noise-feathered boundary for pale fur
    pale_raw = np.maximum(belly_norm * belly_height * 0.95, np.maximum(chest_mask * 0.88, inner_leg * 0.72))
    pale_mask = np.clip((pale_raw + (warp2 - 0.5) * 0.24 - 0.14) / 0.52, 0.0, 1.0)
    # Keep tail mostly amber/dark, not white
    tail_region = np.clip((py - 1.62) / 0.35, 0.0, 1.0)
    pale_mask *= (1.0 - tail_region * 0.85)

    # Head-local coordinates for facial markings, chin, muzzle pads & ears
    head_inv = HEAD_XFORM.inverted()
    m_inv = np.array(head_inv, dtype=np.float32)  # 4x4
    lpx = m_inv[0, 0] * px + m_inv[0, 1] * py + m_inv[0, 2] * pz + m_inv[0, 3]
    lpy = m_inv[1, 0] * px + m_inv[1, 1] * py + m_inv[1, 2] * pz + m_inv[1, 3]
    lpz = m_inv[2, 0] * px + m_inv[2, 1] * py + m_inv[2, 2] * pz + m_inv[2, 3]
    head_mask = np.clip((-py - 1.50) / 0.30, 0.0, 1.0)

    # Chin, lower jaw, muzzle whisker pads, and cheek-ruff undersides -> warm off-white
    chin_pale = np.clip((-lpz - 0.11) / 0.12, 0.0, 1.0) * np.clip((-lpy - 0.02) / 0.30, 0.0, 1.0)
    muzzle_pale = np.exp(-((np.abs(lpx) - 0.12) / 0.10) ** 2 - ((lpy + 0.52) / 0.14) ** 2 - ((lpz + 0.11) / 0.09) ** 2)
    brow_spot = np.exp(-((np.abs(lpx) - 0.15) / 0.075) ** 2 - ((lpy + 0.34) / 0.08) ** 2 - ((lpz - 0.185) / 0.055) ** 2)
    cheek_pale = np.clip((np.abs(lpx) - 0.24) / 0.16, 0.0, 1.0) * np.clip((-lpz + 0.04) / 0.18, 0.0, 1.0) * np.clip((0.14 - np.abs(lpy + 0.05)) / 0.16, 0.0, 1.0)

    face_pale = np.clip(chin_pale * 0.92 + muzzle_pale * 0.85 + brow_spot * 0.65 + cheek_pale * 0.65, 0.0, 1.0) * head_mask
    pale_mask = np.clip(np.maximum(pale_mask, face_pale), 0.0, 1.0)

    # Warm ash-ivory fur color
    cream_r = 0.72 * (0.90 + 0.16 * warp1)
    cream_g = 0.64 * (0.90 + 0.16 * warp1)
    cream_b = 0.52 * (0.90 + 0.16 * warp1)

    r = base_r * (1.0 - pale_mask) + cream_r * pale_mask
    g = base_g * (1.0 - pale_mask) + cream_g * pale_mask
    b = base_b * (1.0 - pale_mask) + cream_b * pale_mask

    # --- 3) Organic Jagged Charcoal-Black Tiger Stripes ---
    # Domain-warped anatomical coordinate along body + curvature down flanks (not parallel bars!)
    flank_curve = np.abs(px) * 0.42 + (1.45 - pz) * 0.28
    # Frequency varies slightly along body; warped by 3D FBM for bifurcations & organic jagged sway
    stripe_coord = (
        py * 3.85
        + flank_curve * 1.35
        + (warp1 - 0.5) * 2.05
        + (warp2 - 0.5) * 0.92
        + (jag - 0.5) * 0.44
    )
    # Asymmetric organic wave + secondary harmonic for forked/double tiger stripes
    s1 = np.sin(stripe_coord * math.pi)
    s2 = np.sin(stripe_coord * math.pi * 2.0 + warp1 * 3.8)
    stripe_field = s1 * 0.72 + s2 * 0.28

    # Break stripes naturally so they aren't endless uniform ribbons
    break_mask = _fbm3(px * 1.6 - 3.1, py * 1.4 + 2.2, pz * 1.9 - 0.5, octaves=3)
    # Crisp serrated charcoal stripes over spine & flanks, tapering cleanly toward pale belly
    height_fade = np.clip((pz - 0.20) / 0.52, 0.0, 1.0)
    stripe_thresh = 0.34 + 0.24 * (1.0 - height_fade) + 0.20 * (break_mask - 0.5) + 0.32 * pale_mask
    body_stripe = np.clip((stripe_field - stripe_thresh) / 0.085, 0.0, 1.0)

    # Limb horizontal/diagonal banding on upper & mid legs
    leg_region = np.clip((0.92 - pz) / 0.32, 0.0, 1.0) * np.clip((np.abs(px) - 0.26) / 0.16, 0.0, 1.0) * (py < 1.55)
    leg_coord = pz * 5.8 + py * 0.9 + (warp1 - 0.5) * 1.6 + (jag - 0.5) * 0.42
    leg_stripe = np.clip((np.sin(leg_coord * math.pi) - 0.42 - 0.25 * pale_mask) / 0.095, 0.0, 1.0) * leg_region * np.clip((pz - 0.14) / 0.20, 0.0, 1.0)

    # Tail rings + dark charcoal tail tip
    tail_coord = (py - 1.50) * 5.2 + np.abs(px) * 2.2 + (warp2 - 0.5) * 0.9
    tail_rings = np.clip((np.sin(tail_coord * math.pi) - 0.25) / 0.20, 0.0, 1.0) * tail_region
    tail_tip = np.clip((pz - 1.15) / 0.22, 0.0, 1.0) * tail_region
    tail_stripe = np.maximum(tail_rings, tail_tip)

    # Facial stripes (symmetric brow/forehead "王" bars, cheek arcs, dark ear backs + white ocelli)
    sym_x = np.abs(lpx)
    # Forehead horizontal bars + central spine line
    fh_region = np.clip((lpz - 0.14) / 0.10, 0.0, 1.0) * np.clip((0.26 - sym_x) / 0.08, 0.0, 1.0) * np.clip((-lpy + 0.12) / 0.22, 0.0, 1.0)
    fh_bars = np.clip((np.sin((lpy * 16.5 + (warp2 - 0.5) * 1.2)) - 0.38) / 0.22, 0.0, 1.0) * fh_region
    fh_spine = np.exp(-((sym_x) / 0.028) ** 2) * fh_region * np.clip((0.08 - lpy) / 0.25, 0.0, 1.0)
    # Sweeping cheek stripes radiating behind eyes
    cheek_arc = np.clip((np.sin((lpz * 21.0 + lpy * 5.5 + (warp2 - 0.5) * 1.4)) - 0.48) / 0.22, 0.0, 1.0)
    cheek_zone = np.clip((sym_x - 0.18) / 0.14, 0.0, 1.0) * np.clip((0.16 - np.abs(lpz - 0.02)) / 0.16, 0.0, 1.0) * np.clip((0.20 - np.abs(lpy + 0.10)) / 0.22, 0.0, 1.0)
    # Dark eyeliner / socket rim
    eye_rim = np.exp(-((sym_x - 0.162) / 0.095) ** 2 - ((lpy + 0.42) / 0.10) ** 2 - ((lpz - 0.095) / 0.068) ** 2)
    # Dark outer ear backs with classic pale tiger ear spot
    ear_zone = np.clip((lpz - 0.25) / 0.08, 0.0, 1.0) * np.clip((sym_x - 0.20) / 0.08, 0.0, 1.0)
    ear_back = ear_zone * np.clip((lpy - 0.03) / 0.06, 0.0, 1.0)
    ear_spot = np.exp(-((sym_x - 0.31) / 0.048) ** 2 - ((lpy - 0.11) / 0.055) ** 2 - ((lpz - 0.36) / 0.055) ** 2) * ear_back

    face_stripe = np.clip(fh_bars * 0.90 + fh_spine * 0.85 + cheek_arc * cheek_zone * 0.82 + eye_rim * 0.88 + ear_back * 0.95, 0.0, 1.0) * head_mask

    # Combine all stripe masks (suppress raw body stripes on face so facial markings stay crisp)
    stripe_mask = np.maximum(
        body_stripe * (1.0 - head_mask * 0.82) * (1.0 - tail_region),
        np.maximum(leg_stripe, np.maximum(tail_stripe, face_stripe)),
    )
    stripe_mask = np.clip(stripe_mask * (1.0 - ear_spot * 0.92), 0.0, 1.0)

    # Dark charcoal-sepia stripe pigment (not pure pitch black #000 so moonlight still reads form)
    dark_r = 0.055 + 0.018 * warp1
    dark_g = 0.042 + 0.014 * warp1
    dark_b = 0.036 + 0.012 * warp1

    r = r * (1.0 - stripe_mask) + dark_r * stripe_mask
    g = g * (1.0 - stripe_mask) + dark_g * stripe_mask
    b = b * (1.0 - stripe_mask) + dark_b * stripe_mask

    # Pale ear spots pop cleanly on dark ear backs
    r = r * (1.0 - ear_spot * 0.85) + 0.78 * (ear_spot * 0.85)
    g = g * (1.0 - ear_spot * 0.85) + 0.72 * (ear_spot * 0.85)
    b = b * (1.0 - ear_spot * 0.85) + 0.62 * (ear_spot * 0.85)

    # Subtle ambient occlusion darkening in deep underside creases & paw undersides
    ao = 0.78 + 0.22 * np.clip((pz + 0.15) / 0.85, 0.0, 1.0)
    r *= ao
    g *= ao
    b *= ao

    # Assemble & dilate base color
    rgb = np.stack([r, g, b], axis=-1).astype(np.float32)
    rgb = _dilate_uv_islands(rgb, mask, iterations=5)
    base_rgba = np.ones((res, res, 4), dtype=np.float32)
    base_rgba[..., :3] = np.clip(rgb, 0.0, 1.0)

    # Roughness map: matte fur in [0.78, 0.88] (zero plastic shine!)
    rough_val = 0.82 + 0.045 * (fur_g - 0.5) + 0.03 * stripe_mask - 0.02 * pale_mask
    rough_rgb = np.repeat(np.clip(rough_val, 0.78, 0.88)[..., None], 3, axis=-1).astype(np.float32)
    rough_rgb = _dilate_uv_islands(rough_rgb, mask, iterations=5)
    rough_rgba = np.ones((res, res, 4), dtype=np.float32)
    rough_rgba[..., :3] = rough_rgb

    # Micro fur height -> normal map
    fur_h = (fur_g * 0.72 + warp2 * 0.28 - stripe_mask * 0.12).astype(np.float32)
    fur_h_3 = _dilate_uv_islands(np.repeat(fur_h[..., None], 3, axis=-1), mask, iterations=5)[..., 0]

    base_img = _image_from_rgba("tyger_coat_base", base_rgba, colorspace="sRGB")
    rough_img = _image_from_rgba("tyger_coat_rough", rough_rgba, colorspace="Non-Color")
    norm_img = _height_to_normal_image("tyger_coat_normal", fur_h_3, strength=1.15)
    return base_img, rough_img, norm_img


# ---------------------------------------------------------------------------
# 4. PBR Material Builders (Blender 5.3 Compatible)
# ---------------------------------------------------------------------------

def _set_bsdf(bsdf, names, val):
    for n in names:
        if n in bsdf.inputs:
            inp = bsdf.inputs[n]
            try:
                if inp.type == "RGBA" and isinstance(val, (int, float)):
                    inp.default_value = (val, val, val, 1.0)
                else:
                    inp.default_value = val
            except Exception:
                pass
            return inp
    return None


def make_pbr_mat(
    name,
    base_color=(0.5, 0.5, 0.5, 1.0),
    base_img=None,
    rough_img=None,
    norm_img=None,
    metallic=0.0,
    roughness=0.82,
    normal_strength=0.35,
    specular=0.28,
    sheen_weight=0.0,
    sheen_roughness=0.65,
    sheen_tint=(1.0, 0.85, 0.65, 1.0),
    emissive_color=None,
    emissive_strength=0.0,
):
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nt = mat.node_tree
    nt.nodes.clear()

    out = nt.nodes.new("ShaderNodeOutputMaterial")
    out.location = (420, 0)
    bsdf = nt.nodes.new("ShaderNodeBsdfPrincipled")
    bsdf.location = (120, 0)
    nt.links.new(bsdf.outputs["BSDF"], out.inputs["Surface"])

    _set_bsdf(bsdf, ["Base Color"], base_color)
    _set_bsdf(bsdf, ["Metallic"], metallic)
    _set_bsdf(bsdf, ["Roughness"], roughness)
    _set_bsdf(bsdf, ["Specular IOR Level", "Specular"], specular)

    if sheen_weight > 0.0:
        _set_bsdf(bsdf, ["Sheen Weight", "Sheen"], sheen_weight)
        _set_bsdf(bsdf, ["Sheen Roughness"], sheen_roughness)
        _set_bsdf(bsdf, ["Sheen Tint"], sheen_tint)

    if emissive_color is not None and emissive_strength > 0.0:
        _set_bsdf(bsdf, ["Emission Color", "Emission"], emissive_color)
        _set_bsdf(bsdf, ["Emission Strength"], emissive_strength)

    if base_img is not None:
        tex = nt.nodes.new("ShaderNodeTexImage")
        tex.image = base_img
        tex.location = (-260, 220)
        nt.links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])

    if rough_img is not None:
        rtex = nt.nodes.new("ShaderNodeTexImage")
        rtex.image = rough_img
        rtex.location = (-260, -20)
        nt.links.new(rtex.outputs["Color"], bsdf.inputs["Roughness"])

    if norm_img is not None:
        ntex = nt.nodes.new("ShaderNodeTexImage")
        ntex.image = norm_img
        ntex.location = (-440, -260)
        nmap = nt.nodes.new("ShaderNodeNormalMap")
        nmap.location = (-160, -260)
        nmap.inputs["Strength"].default_value = normal_strength
        nt.links.new(ntex.outputs["Color"], nmap.inputs["Color"])
        nt.links.new(nmap.outputs["Normal"], bsdf.inputs["Normal"])

    return mat


# ---------------------------------------------------------------------------
# 5. Finalize Transforms, Normals, Grounding & GLB Export
# ---------------------------------------------------------------------------

def finalize_and_export(objects, filepath):
    bpy.ops.object.select_all(action="DESELECT")
    total_tris = 0
    min_v = Vector((1e9, 1e9, 1e9))
    max_v = Vector((-1e9, -1e9, -1e9))

    for obj in objects:
        if obj.type != "MESH":
            continue
        bpy.context.view_layer.objects.active = obj
        obj.select_set(True)
        bpy.ops.object.transform_apply(location=False, rotation=True, scale=True)

        bm = bmesh.new()
        bm.from_mesh(obj.data)
        bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
        bm.to_mesh(obj.data)
        bm.free()
        obj.data.polygons.foreach_set("use_smooth", [True] * len(obj.data.polygons))
        obj.data.update()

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

    # Shift cleanly so lowest vertex sits at exact Z = 0.0
    if abs(min_v.z) > 1e-4:
        for obj in objects:
            obj.location.z -= min_v.z
        max_v.z -= min_v.z
        min_v.z = 0.0

    bpy.ops.object.select_all(action="DESELECT")
    for obj in objects:
        obj.select_set(True)
    bpy.context.view_layer.objects.active = objects[0]
    bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)

    # Report eye center in Three.js (+Y up, +Z front) coordinates for camera calibration
    eyes_obj = bpy.data.objects.get("Tyger_Eyes")
    if eyes_obj is not None:
        ec = Vector((0.0, 0.0, 0.0))
        for v in eyes_obj.data.vertices:
            ec += eyes_obj.matrix_world @ v.co
        ec /= max(1, len(eyes_obj.data.vertices))
        # Blender (x, y, z) -> Three.js (x, z, -y)
        print(f"[eye_center_threejs] x={ec.x:.3f}, y={ec.z:.3f}, z={-ec.y:.3f}")

    size = max_v - min_v
    print(
        f"[asset] tyger_hero: {len(objects)} meshes, {total_tris:,} tris, "
        f"bbox=({size.x:.3f}, {size.y:.3f}, {size.z:.3f})m, z=[{min_v.z:.3f}, {max_v.z:.3f}]"
    )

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


def main():
    clear_scene()

    # 1. Build unified seamless tiger body mesh
    body_obj = build_tiger_body_mesh()

    # 2. Bake 1024x1024 seamless 3D-space tiger coat PBR textures
    base_img, rough_img, norm_img = bake_tiger_coat_textures(body_obj, res=1024)

    mats = {
        "coat": make_pbr_mat(
            "Tyger_Coat",
            base_color=(0.52, 0.27, 0.11, 1.0),
            base_img=base_img,
            rough_img=rough_img,
            norm_img=norm_img,
            metallic=0.0,
            roughness=0.83,
            normal_strength=0.38,
            specular=0.22,
            sheen_weight=0.35,
            sheen_roughness=0.72,
            sheen_tint=(0.95, 0.72, 0.42, 1.0),
        ),
        "eye_emissive": make_pbr_mat(
            "Tyger_Eye_Emissive",
            base_color=(1.0, 0.82, 0.28, 1.0),
            metallic=0.05,
            roughness=0.14,
            specular=0.75,
            emissive_color=(1.0, 0.68, 0.12, 1.0),
            emissive_strength=2.8,
        ),
        "dark_feature": make_pbr_mat(
            "Tyger_DarkFeature",
            base_color=(0.025, 0.020, 0.018, 1.0),
            metallic=0.0,
            roughness=0.25,
            specular=0.55,
        ),
        "nose": make_pbr_mat(
            "Tyger_Nose",
            base_color=(0.14, 0.075, 0.065, 1.0),
            metallic=0.0,
            roughness=0.52,
            specular=0.40,
        ),
        "claw": make_pbr_mat(
            "Tyger_Claws",
            base_color=(0.48, 0.39, 0.28, 1.0),
            metallic=0.05,
            roughness=0.45,
            specular=0.48,
        ),
        "whisker": make_pbr_mat(
            "Tyger_Whiskers",
            base_color=(0.76, 0.68, 0.54, 1.0),
            metallic=0.0,
            roughness=0.65,
            specular=0.25,
        ),
    }
    body_obj.data.materials.append(mats["coat"])

    # 3. Build separate eyes, pupils, nose, claws, whiskers
    detail_objs = build_eye_and_face_details(mats)
    all_objs = [body_obj] + detail_objs

    # 4. Finalize & export GLB
    finalize_and_export(all_objs, OUT_GLB)


if __name__ == "__main__":
    main()
