#!/usr/bin/env python3
"""
Headless Blender 3D cinematic scene renderer (Cycles CPU) used on GitHub Actions
for procedural 3D futuristic architecture and industrial scenes.
Usage:
    blender --background --python scripts/blender_scene_fallback.py -- <shot_id> <out_path>
"""

import math
import random
import sys

import bpy


def clear_scene():
    bpy.ops.wm.read_factory_settings(use_empty=True)


def setup_render(out_path: str, samples: int = 24):
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = samples
    scene.cycles.use_denoising = True
    scene.cycles.max_bounces = 4
    scene.cycles.diffuse_bounces = 2
    scene.cycles.glossy_bounces = 2
    scene.cycles.transmission_bounces = 2
    scene.render.resolution_x = 720
    scene.render.resolution_y = 1280
    scene.render.resolution_percentage = 100
    scene.render.image_settings.file_format = "PNG"
    scene.render.filepath = out_path
    scene.view_settings.view_transform = "AgX" if "AgX" in [i.identifier for i in scene.view_settings.bl_rna.properties["view_transform"].enum_items] else "Filmic"
    scene.view_settings.look = "None"
    scene.view_settings.exposure = 0.25


def make_mat(name: str, base_color, metallic=0.2, roughness=0.25, emission=None, emission_strength=0.0):
    mat = bpy.data.materials.new(name=name)
    mat.use_nodes = True
    nodes = mat.node_tree.nodes
    bsdf = nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = (*base_color, 1.0)
    bsdf.inputs["Metallic"].default_value = metallic
    bsdf.inputs["Roughness"].default_value = roughness
    if emission is not None and emission_strength > 0:
        if "Emission Color" in bsdf.inputs:
            bsdf.inputs["Emission Color"].default_value = (*emission, 1.0)
            bsdf.inputs["Emission Strength"].default_value = emission_strength
        elif "Emission" in bsdf.inputs:
            bsdf.inputs["Emission"].default_value = (*emission, 1.0)
            bsdf.inputs["Emission Strength"].default_value = emission_strength
    return mat


def setup_world(horizon_col, zenith_col, sun_strength=0.35):
    world = bpy.data.worlds.new("World")
    bpy.context.scene.world = world
    world.use_nodes = True
    nt = world.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputWorld")
    bg = nt.nodes.new("ShaderNodeBackground")
    bg.inputs["Strength"].default_value = sun_strength

    tex = nt.nodes.new("ShaderNodeTexCoord")
    sep = nt.nodes.new("ShaderNodeSeparateXYZ")
    ramp = nt.nodes.new("ShaderNodeValToRGB")
    ramp.color_ramp.elements[0].position = 0.0
    ramp.color_ramp.elements[0].color = (*horizon_col, 1.0)
    ramp.color_ramp.elements[1].position = 0.45
    ramp.color_ramp.elements[1].color = (*zenith_col, 1.0)

    nt.links.new(tex.outputs["Generated"], sep.inputs["Vector"])
    nt.links.new(sep.outputs["Z"], ramp.inputs["Fac"])
    nt.links.new(ramp.outputs["Color"], bg.inputs["Color"])
    nt.links.new(bg.outputs["Background"], out.inputs["Surface"])


def add_camera(loc, rot_deg, lens=32.0):
    cam_data = bpy.data.cameras.new("Camera")
    cam_data.lens = lens
    cam_data.clip_end = 1000.0
    cam_obj = bpy.data.objects.new("Camera", cam_data)
    bpy.context.collection.objects.link(cam_obj)
    cam_obj.location = loc
    cam_obj.rotation_euler = tuple(math.radians(a) for a in rot_deg)
    bpy.context.scene.camera = cam_obj
    return cam_obj


def add_light(name, ltype, loc, rot_deg, color, energy, size=5.0):
    ldata = bpy.data.lights.new(name=name, type=ltype)
    ldata.color = color
    ldata.energy = energy
    if ltype == "AREA":
        ldata.size = size
    lobj = bpy.data.objects.new(name=name, object_data=ldata)
    bpy.context.collection.objects.link(lobj)
    lobj.location = loc
    lobj.rotation_euler = tuple(math.radians(a) for a in rot_deg)
    return lobj


def build_futuristic_city(low_angle: bool = False):
    rng = random.Random(2035 if not low_angle else 2036)
    setup_world((0.45, 0.22, 0.12), (0.02, 0.05, 0.12), sun_strength=0.65)

    # Reflective water / plaza ground
    water_mat = make_mat("Water", (0.02, 0.05, 0.09), metallic=0.85, roughness=0.08)
    bpy.ops.mesh.primitive_plane_add(size=400, location=(0, 0, 0))
    bpy.context.active_object.data.materials.append(water_mat)

    glass_dark = make_mat("GlassDark", (0.04, 0.09, 0.15), metallic=0.75, roughness=0.12)
    glass_warm = make_mat("GlassWarm", (0.08, 0.10, 0.14), metallic=0.65, roughness=0.16)
    cyan_glow = make_mat("CyanGlow", (0.2, 0.85, 1.0), emission=(0.15, 0.8, 1.0), emission_strength=9.0)
    amber_glow = make_mat("AmberGlow", (1.0, 0.65, 0.25), emission=(1.0, 0.55, 0.15), emission_strength=8.0)

    # Populate procedural supertall skyline
    for gx in range(-9, 10):
        for gy in range(-4, 18):
            # Leave central river/avenue corridor clear
            if abs(gx) <= 1 and gy < 11:
                continue
            x = gx * 7.5 + rng.uniform(-1.5, 1.5)
            y = gy * 8.5 + rng.uniform(-1.5, 1.5)
            dist = math.hypot(x, y - 40)
            h = rng.uniform(14.0, 56.0) * (1.25 if dist < 35 else 0.75)
            w = rng.uniform(2.2, 4.8)
            d = rng.uniform(2.2, 4.8)

            bpy.ops.mesh.primitive_cube_add(size=1.0, location=(x, y, h * 0.5))
            b = bpy.context.active_object
            b.scale = (w, d, h)
            b.data.materials.append(glass_dark if rng.random() < 0.6 else glass_warm)

            # Illuminated architectural edge/crown accent
            if rng.random() < 0.65:
                bpy.ops.mesh.primitive_cube_add(size=1.0, location=(x, y, h + 0.25))
                cap = bpy.context.active_object
                cap.scale = (w * 0.92, d * 0.92, 0.35)
                cap.data.materials.append(cyan_glow if rng.random() < 0.55 else amber_glow)

            # Vertical glowing window strips
            if rng.random() < 0.5:
                bpy.ops.mesh.primitive_cube_add(size=1.0, location=(x, y - d * 0.51, h * 0.55))
                strip = bpy.context.active_object
                strip.scale = (0.18, 0.08, h * 0.78)
                strip.data.materials.append(amber_glow if rng.random() < 0.5 else cyan_glow)

    # Glowing aerial transit light trails along central corridor
    for k in range(6):
        bpy.ops.mesh.primitive_cube_add(size=1.0, location=((-3.2 + k * 1.3), 45, 6.0 + k * 2.5))
        tr = bpy.context.active_object
        tr.scale = (0.09, 130.0, 0.09)
        tr.data.materials.append(cyan_glow if k % 2 == 0 else amber_glow)

    # Dramatic warm sunset rim sun + cool cyan fill
    add_light("SunRim", "SUN", (0, 80, 40), (72, 0, 165), (1.0, 0.68, 0.38), energy=4.5)
    add_light("CyanFill", "AREA", (-25, -10, 45), (55, 0, -25), (0.3, 0.75, 1.0), energy=12000, size=30)

    if low_angle:
        add_camera((0.0, -18.0, 5.5), (104.0, 0.0, 0.0), lens=26.0)
    else:
        add_camera((0.0, -34.0, 32.0), (76.0, 0.0, 0.0), lens=30.0)


def build_smart_factory():
    setup_world((0.04, 0.08, 0.13), (0.01, 0.02, 0.05), sun_strength=0.45)

    floor_mat = make_mat("PolishedFloor", (0.06, 0.07, 0.09), metallic=0.6, roughness=0.14)
    white_robot = make_mat("WhiteRobot", (0.82, 0.85, 0.88), metallic=0.35, roughness=0.22)
    carbon = make_mat("Carbon", (0.07, 0.08, 0.10), metallic=0.75, roughness=0.28)
    cyan_led = make_mat("CyanLED", (0.15, 0.85, 1.0), emission=(0.15, 0.85, 1.0), emission_strength=10.0)
    amber_led = make_mat("AmberLED", (1.0, 0.55, 0.15), emission=(1.0, 0.55, 0.15), emission_strength=9.0)

    # Factory bay floor & ceiling
    bpy.ops.mesh.primitive_plane_add(size=120, location=(0, 20, 0))
    bpy.context.active_object.data.materials.append(floor_mat)

    # Central conveyor platform with glowing guide rails
    bpy.ops.mesh.primitive_cube_add(size=1.0, location=(0, 18, 0.55))
    conv = bpy.context.active_object
    conv.scale = (3.4, 52.0, 1.1)
    conv.data.materials.append(carbon)

    for sx in (-1.75, 1.75):
        bpy.ops.mesh.primitive_cube_add(size=1.0, location=(sx, 18, 1.12))
        rail = bpy.context.active_object
        rail.scale = (0.08, 52.0, 0.08)
        rail.data.materials.append(cyan_led)

    # Row of precision articulated robotic arms along both sides
    for i in range(6):
        y = 3.0 + i * 6.5
        for side in (-1, 1):
            x = side * 3.8
            # Pedestal
            bpy.ops.mesh.primitive_cylinder_add(radius=0.65, depth=1.2, location=(x, y, 0.6))
            bpy.context.active_object.data.materials.append(carbon)
            # Glowing collar
            bpy.ops.mesh.primitive_torus_add(major_radius=0.62, minor_radius=0.06, location=(x, y, 1.22))
            bpy.context.active_object.data.materials.append(cyan_led if i % 2 == 0 else amber_led)
            # Lower arm
            bpy.ops.mesh.primitive_cube_add(size=1.0, location=(x - side * 0.6, y, 2.4))
            arm1 = bpy.context.active_object
            arm1.scale = (0.45, 0.45, 2.6)
            arm1.rotation_euler = (0.0, math.radians(side * 24), 0.0)
            arm1.data.materials.append(white_robot)
            # Upper arm reaching toward conveyor
            bpy.ops.mesh.primitive_cube_add(size=1.0, location=(x - side * 2.1, y, 3.2))
            arm2 = bpy.context.active_object
            arm2.scale = (2.4, 0.34, 0.34)
            arm2.rotation_euler = (0.0, math.radians(-side * 18), 0.0)
            arm2.data.materials.append(white_robot)

    # Overhead industrial light bays
    for i in range(5):
        y = 2.0 + i * 8.5
        add_light(f"BayLight_{i}", "AREA", (0, y, 10.5), (0, 0, 0), (0.65, 0.88, 1.0) if i % 2 == 0 else (1.0, 0.72, 0.42), energy=2200, size=4.5)

    add_camera((0.0, -5.5, 2.8), (84.0, 0.0, 0.0), lens=28.0)


def main():
    argv = sys.argv
    if "--" not in argv:
        raise SystemExit("Expected -- <shot_id> <out_path>")
    args = argv[argv.index("--") + 1 :]
    shot_id, out_path = args[0], args[1]

    clear_scene()
    setup_render(out_path, samples=24)

    if shot_id == "scene1_shot1":
        build_futuristic_city(low_angle=False)
    elif shot_id == "scene1_shot2":
        build_futuristic_city(low_angle=True)
    else:
        build_smart_factory()

    bpy.ops.render.render(write_still=True)
    print(f"Blender 3D rendered {shot_id} -> {out_path}")


if __name__ == "__main__":
    main()
