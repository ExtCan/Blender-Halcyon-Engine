"""Run everything without Blender:

    python3 -m halcyon.tests.run_all            # tests only
    python3 -m halcyon.tests.run_all --images   # tests, then write demo PNGs

The image pass needs Pillow, which Blender does not ship; it is only used to
write the demo files, never by the engine itself.
"""

import sys
import time

import numpy as np


def run_tests():
    from . import test_legacy, test_render, test_shaders, utf8_console
    # R251 (1.90.0): the eleven wave-1 modules (pass 1) and the four
    # wave-2 modules (pass 2), after the legacy import
    from . import (test_r251_shadow, test_r251_lighting_fog, test_r251_lighting_lamps, test_r251_lighting_models,
                   test_r251_raster, test_r251_raster_wire, test_r251_texture, test_r251_transparency,
                   test_r251_sky_camera, test_r251_post_palette, test_r251_post_signal)
    from . import (test_r251_material, test_r251_material_nodes, test_r251_post_tape,
                   test_r251_post_codec)
    # R252 (1.91.0): the Console Emulation Shader
    from . import test_r252_console
    # R253 (1.92.0): the Convert to Anime / Cartoon / Game buttons
    from . import test_r253_convert_buttons
    # R253 (1.92.0): Generated coordinates in the object's own box
    from . import test_r253_generated_coords
    # R253 (1.92.0): the cube map world
    from . import test_r253_cubemap
    # R253: the render region (camera box / Ctrl+B border)
    from . import test_r253_region
    # R253: the Halo node
    from . import test_r253_halo_node
    # R253 (1.92.0): the compositing passes
    from . import test_r253_compositing
    # R253 (1.92.0): more mapping types (Tri-Planar, cube atlas, object
    # projection, hex grid, the Projector's appended modes)
    from . import test_r253_mapping
    # R253 (1.92.0): the eight period lamp options
    from . import test_r253_light_options
    # R253 (1.92.0): the review fixes
    from . import test_r253_review
    # R253 (1.92.0): the expanded Terrain tool (pictures, erosion, live
    # dials, Export Heightmap)
    from . import test_r253_terrain_tool
    # R253 (1.92.0): render presets for the consoles that got shaders
    from . import test_r253_console_presets
    # R253 (field): a uniform the driver stripped never fails a pass
    from . import test_r253_uniforms
    # R253 (field): the sky ray on any BLAS kernel, the jitter pair on
    # NumPy 2.4 and later
    from . import test_r253_kernels
    # R254: the world's own luminary as a scene light
    from . import test_r254_world_light
    # R254: the light falloff family and the Light Limit
    from . import test_r254_falloff
    # R254: traced soft shadows, the shadow panels, Area lamp scale
    from . import test_r254_ray_road
    # R254: Hotspot, the visible beam, shafts, caustics, cookies
    from . import test_r254_spot_beam
    # R254: under Shadow Maps a lamp's size shapes its shadow
    from . import test_r254_map_soft
    # R254: the rendered viewport follows what was changed
    from . import test_r254_viewport
    # R254: Blender's own light options (Exposure, Temperature, ...)
    from . import test_r254_native
    # R254: Ambient Only, light linking, flags in volumes and beams
    from . import test_r254_flags
    # R254: Softness on a size-0 lamp, the atlas key, lamp edits as plan hits
    from . import test_r254_map_gpu
    # R254: where the light packages meet (beam unit, scaled Area lamps)
    from . import test_r254_integration
    # R254: the shadow-map bake (which maps, when, how fast, on the device)
    from . import test_r254_bake_speed
    # R254: the mapped soft shadow's blocker search on large and small scenes
    from . import test_r254_soft_search
    # R254: no row of the lamp panels is drawn live while it is dead
    from . import test_r254_panels
    # R254: Ground Plane flags, the Light Limit's cost and report
    from . import test_r254_lights_core
    # R254: a small or distant Area lamp on the GPU road (driver asin)
    from . import test_r254_area_contour
    # R254: the size of a sized mapped lamp's emitted shadow lookup
    from . import test_r254_shader_size
    # R254: an older file keeps its beams and shafts through every door
    from . import test_r254_old_files
    # R254: a small or distant Area lamp on the CPU road (the exact edge)
    from . import test_r254_area_cpu
    # R255 (1.93.0): the rendered viewport navigates in real time
    from . import test_r255_realtime
    # R255: the Principled BSDF on the driver; blends of shader nodes
    from . import test_r255_principled
    # R256: a blend of master shaders with an empty side, on the driver
    from . import test_r256_empty_side
    # R256 (1.94.0): a Principled BSDF's maps on the driver
    from . import test_r256_principled
    # R257 (1.95.0): the real-time road on a real driver, and what it arms
    from . import test_r257_realtime
    # R257: the framebuffer formats' pack of an opaque frame on the GPU
    from . import test_r257_framebuffer
    # R257: the post chain's interlace on the GPU
    from . import test_r257_interlace
    # R257: the frame left on the GPU at render()'s exit is the CPU's
    from . import test_r257_resident
    # R257: uniform location 0 -- the driver's sampler binds, guarded
    from . import test_r257_loc0
    # R257: Blender's GL texture-unit cache, refreshed at the bind door
    from . import test_r257_bindcache
    # R258 (1.96.0): the CPU's ray queries split their rays across threads
    from . import test_r258_bvh_threads
    # R258: moving frames leave out the traced reflections and refractions
    from . import test_r258_realtime_bounces
    # R259 (1.97.0): moving frames draw a CPU sky from a baked map
    from . import test_r259_realtime_sky
    # R260 (1.98.0): moving frames leave out a bump the CPU evaluates
    from . import test_r260_realtime_bump
    utf8_console()
    rc = 0
    print('=' * 66)
    print('SHADER COMPILER')
    print('=' * 66)
    rc |= test_shaders.main()
    print()
    print('=' * 66)
    print('RENDERER')
    print('=' * 66)
    rc |= test_render.main()
    print()
    print('=' * 66)
    print('LEGACY IMPORT')
    print('=' * 66)
    rc |= test_legacy.main()
    print()
    print('=' * 66)
    print('R251 SHADOW')
    print('=' * 66)
    rc |= test_r251_shadow.main()
    print()
    print('=' * 66)
    print('R251 LIGHTING -- FOG (LIGHT-A1 + LIGHT-A2)')
    print('=' * 66)
    rc |= test_r251_lighting_fog.main()
    print()
    print('=' * 66)
    print('R251 LIGHTING -- LAMPS (LIGHT-B1)')
    print('=' * 66)
    rc |= test_r251_lighting_lamps.main()
    print()
    print('=' * 66)
    print('R251 LIGHTING -- MODELS (LIGHT-B2)')
    print('=' * 66)
    rc |= test_r251_lighting_models.main()
    print()
    print('=' * 66)
    print('R251 RASTER (RAST-A1 + RAST-A2)')
    print('=' * 66)
    rc |= test_r251_raster.main()
    print()
    print('=' * 66)
    print('R251 RASTER -- AA RESOLVE / WIRE (RAST-B)')
    print('=' * 66)
    rc |= test_r251_raster_wire.main()
    print()
    print('=' * 66)
    print('R251 TEXTURE (TEX-1 + TEX-2)')
    print('=' * 66)
    rc |= test_r251_texture.main()
    print()
    print('=' * 66)
    print('R251 TRANSPARENCY (TRANS-1 + TRANS-2)')
    print('=' * 66)
    rc |= test_r251_transparency.main()
    print()
    print('=' * 66)
    print('R251 SKY-CAMERA (SKY + CAM)')
    print('=' * 66)
    rc |= test_r251_sky_camera.main()
    print()
    print('=' * 66)
    print('R251 POST-PALETTE (PAL-1 + PAL-2)')
    print('=' * 66)
    rc |= test_r251_post_palette.main()
    print()
    print('=' * 66)
    print('R251 POST-SIGNAL (SIG-1)')
    print('=' * 66)
    rc |= test_r251_post_signal.main()
    print()
    print('=' * 66)
    print('R251 MATERIAL (MAT-A)')
    print('=' * 66)
    rc |= test_r251_material.main()
    print()
    print('=' * 66)
    print('R251 MATERIAL -- NODES / REYES (MAT-B)')
    print('=' * 66)
    rc |= test_r251_material_nodes.main()
    print()
    print('=' * 66)
    print('R251 POST-SIGNAL -- TAPE / CABLE / PAL / CHROMA (SIG-2)')
    print('=' * 66)
    rc |= test_r251_post_tape.main()
    print()
    print('=' * 66)
    print('R251 POST-CODEC (SIG-3)')
    print('=' * 66)
    rc |= test_r251_post_codec.main()
    print()
    print('=' * 66)
    print('R252 CONSOLE EMULATION SHADER')
    print('=' * 66)
    rc |= test_r252_console.main()
    print()
    print('=' * 66)
    print('R253 CONVERT TO ANIME / CARTOON / GAME')
    print('=' * 66)
    rc |= test_r253_convert_buttons.main()
    print()
    print('=' * 66)
    print('R253 GENERATED COORDINATES (OBJECT BOX)')
    print('=' * 66)
    rc |= test_r253_generated_coords.main()
    print()
    print('=' * 66)
    print('R253 CUBE MAP WORLD')
    print('=' * 66)
    rc |= test_r253_cubemap.main()
    print()
    print('=' * 66)
    print('R253 RENDER REGION (CAMERA BOX / CTRL+B BORDER)')
    print('=' * 66)
    rc |= test_r253_region.main()
    print()
    print('=' * 66)
    print('R253 HALO NODE')
    print('=' * 66)
    rc |= test_r253_halo_node.main()
    print()
    print('=' * 66)
    print('R253 COMPOSITING PASSES')
    print('=' * 66)
    rc |= test_r253_compositing.main()
    print()
    print('=' * 66)
    print('R253 MORE MAPPING TYPES')
    print('=' * 66)
    rc |= test_r253_mapping.main()
    print()
    print('=' * 66)
    print('R253 LIGHT OPTIONS (SQUARE SPOT, SPECULAR COLOUR, HEMI GROUND, '
          'NOMINAL DECAY, NEAR ATTENUATION, SHADOW CLIP, COOKIE TRANSFORM, '
          'LIGHT STYLES)')
    print('=' * 66)
    rc |= test_r253_light_options.main()
    print()
    print('=' * 66)
    print('R253 REVIEW FIXES')
    print('=' * 66)
    rc |= test_r253_review.main()
    print()
    print('=' * 66)
    print('R253 TERRAIN (MAPS, EROSION, LIVE DIALS)')
    print('=' * 66)
    rc |= test_r253_terrain_tool.main()
    print()
    print('=' * 66)
    print('R253 CONSOLE RENDER PRESETS')
    print('=' * 66)
    rc |= test_r253_console_presets.main()
    print()
    print('=' * 66)
    print('R253 STRIPPED UNIFORMS (A GL DRIVER DROPS WHAT A PASS NEVER READS)')
    print('=' * 66)
    rc |= test_r253_uniforms.main()
    print()
    print('=' * 66)
    print('R253 ANOTHER MACHINE\'S NUMPY (THE SKY RAY ON ANY BLAS KERNEL, THE '
          'JITTER PAIR ON 2.4 AND LATER)')
    print('=' * 66)
    rc |= test_r253_kernels.main()
    print()
    print('=' * 66)
    print("R254 WORLD LIGHT (THE SKY'S OWN SUN OR MOON AS A SCENE LIGHT)")
    print('=' * 66)
    rc |= test_r254_world_light.main()
    print()
    print('=' * 66)
    print('R254 FALLOFF (THE LIGHT FALLOFF FAMILY AND THE LIGHT LIMIT)')
    print('=' * 66)
    rc |= test_r254_falloff.main()
    print()
    print('=' * 66)
    print('R254 RAY ROAD (TRACED SOFT SHADOWS, DENSITY, AREA LAMP SCALE, PANELS)')
    print('=' * 66)
    rc |= test_r254_ray_road.main()
    print()
    print('=' * 66)
    print('R254 SPOT AND BEAM (HOTSPOT, THE VISIBLE BEAM, SHAFTS, CAUSTICS, COOKIES)')
    print('=' * 66)
    rc |= test_r254_spot_beam.main()
    print()
    print('=' * 66)
    print("R254 MAP SOFT (A LAMP'S SIZE SHAPES ITS MAPPED SHADOW)")
    print('=' * 66)
    rc |= test_r254_map_soft.main()
    print()
    print('=' * 66)
    print('R254 VIEWPORT (THE RENDERED VIEWPORT FOLLOWS WHAT WAS CHANGED)')
    print('=' * 66)
    rc |= test_r254_viewport.main()
    print()
    print('=' * 66)
    print("R254 NATIVE (BLENDER'S OWN LIGHT OPTIONS, AREA WATTS, THE LIGHT PANEL)")
    print('=' * 66)
    rc |= test_r254_native.main()
    print()
    print('=' * 66)
    print('R254 FLAGS (AMBIENT ONLY, LIGHT LINKING, FLAGS IN VOLUMES AND BEAMS)')
    print('=' * 66)
    rc |= test_r254_flags.main()
    print()
    print('=' * 66)
    print('R254 MAP GPU (SOFTNESS AT SIZE 0, THE ATLAS KEY, EDITS AS PLAN HITS)')
    print('=' * 66)
    rc |= test_r254_map_gpu.main()
    print()
    print('=' * 66)
    print('R254 INTEGRATION (WHERE THE LIGHT PACKAGES MEET)')
    print('=' * 66)
    rc |= test_r254_integration.main()
    print()
    print('=' * 66)
    print('R254 BAKE SPEED (WHICH SHADOW MAPS ARE BAKED, WHEN, AND HOW FAST)')
    print('=' * 66)
    rc |= test_r254_bake_speed.main()
    print()
    print('=' * 66)
    print("R254 SOFT SEARCH (THE MAPPED PENUMBRA ON LARGE GROUNDS, STRIPS, SMALL SCENES)")
    print('=' * 66)
    rc |= test_r254_soft_search.main()
    print()
    print('=' * 66)
    print('R254 PANELS (NO ROW OF THE LAMP PANELS IS LIVE WHILE IT IS DEAD)')
    print('=' * 66)
    rc |= test_r254_panels.main()
    print()
    print('=' * 66)
    print("R254 LIGHTS CORE (GROUND PLANE FLAGS, THE LIGHT LIMIT'S COST AND REPORT)")
    print('=' * 66)
    rc |= test_r254_lights_core.main()
    print()
    print('=' * 66)
    print('R254 AREA CONTOUR (A SMALL OR DISTANT AREA LAMP ON THE GPU ROAD)')
    print('=' * 66)
    rc |= test_r254_area_contour.main()
    print()
    print('=' * 66)
    print("R254 SHADER SIZE (A SIZED MAPPED LAMP'S LOOKUP AS LOOPS, SHARED BY LIKE LAMPS)")
    print('=' * 66)
    rc |= test_r254_shader_size.main()
    print()
    print('=' * 66)
    print('R254 OLD FILES (AN OLDER FILE KEEPS ITS BEAMS AND SHAFTS THROUGH EVERY DOOR)')
    print('=' * 66)
    rc |= test_r254_old_files.main()
    print()
    print('=' * 66)
    print('R254 AREA CPU (A SMALL OR DISTANT AREA LAMP ON THE CPU ROAD)')
    print('=' * 66)
    rc |= test_r254_area_cpu.main()
    print()
    print('=' * 66)
    print('R255 REAL-TIME (THE RENDERED VIEWPORT NAVIGATES IN REAL TIME)')
    print('=' * 66)
    rc |= test_r255_realtime.main()
    print()
    print('=' * 66)
    print('R255 PRINCIPLED (BLENDER\'S DEFAULT MATERIAL ON THE DRIVER)')
    print('=' * 66)
    rc |= test_r255_principled.main()
    print()
    print('=' * 66)
    print('R256 EMPTY SIDE (A BLEND OF MASTER SHADERS WITH AN EMPTY SIDE)')
    print('=' * 66)
    rc |= test_r256_empty_side.main()
    print()
    print('=' * 66)
    print('R256 PRINCIPLED (A PRINCIPLED BSDF\'S MAPS ON THE DRIVER)')
    print('=' * 66)
    rc |= test_r256_principled.main()
    print()
    print('=' * 66)
    print('R257 REAL-TIME (THE REAL-TIME ROAD ON A REAL DRIVER)')
    print('=' * 66)
    rc |= test_r257_realtime.main()
    print()
    print('=' * 66)
    print('R257 FRAMEBUFFER (A 16-BIT BUFFER PACKS ON THE GPU)')
    print('=' * 66)
    rc |= test_r257_framebuffer.main()
    print()
    print('=' * 66)
    print('R257 INTERLACE (THE INTERLACE IS A GPU STAGE)')
    print('=' * 66)
    rc |= test_r257_interlace.main()
    print()
    print('=' * 66)
    print('R257 RESIDENT (THE FRAME LEFT ON THE GPU IS THE CPU\'S)')
    print('=' * 66)
    rc |= test_r257_resident.main()
    print()
    print('=' * 66)
    print('R257 LOCATION 0 (THE DRIVER\'S SAMPLER BINDS, GUARDED)')
    print('=' * 66)
    rc |= test_r257_loc0.main()
    print()
    print('=' * 66)
    print('R257 BIND CACHE (BLENDER\'S GL TEXTURE-UNIT CACHE, REFRESHED)')
    print('=' * 66)
    rc |= test_r257_bindcache.main()
    print()
    print('=' * 66)
    print('R258 RAY THREADS (THE CPU\'S RAY QUERIES SPLIT ACROSS THREADS)')
    print('=' * 66)
    rc |= test_r258_bvh_threads.main()
    print()
    print('=' * 66)
    print('R258 REAL-TIME BOUNCES (MOVING FRAMES LEAVE OUT TRACED BOUNCES)')
    print('=' * 66)
    rc |= test_r258_realtime_bounces.main()
    print()
    print('=' * 66)
    print('R259 REAL-TIME SKY (MOVING FRAMES DRAW A CPU SKY FROM A BAKED MAP)')
    print('=' * 66)
    rc |= test_r259_realtime_sky.main()
    print()
    print('=' * 66)
    print('R260 REAL-TIME BUMP (MOVING FRAMES LEAVE OUT A BUMP THE CPU '
          'EVALUATES)')
    print('=' * 66)
    rc |= test_r260_realtime_bump.main()
    return rc


def write_images(outdir='.'):
    """Render the demo scene through several presets and save PNGs."""
    try:
        from PIL import Image
    except ImportError:
        print('\nPillow not installed; skipping the image pass.')
        return 0
    import os

    from ..core import post
    from ..core import render as R
    from ..core.settings import RenderSettings
    from ..presets.library import PRESETS, apply_preset
    from .scenebuild import demo_scene

    picks = ['INFINID_4', 'STUDIO_R4', 'PSX', 'N64', 'VOODOO', 'EGA',
             'IMAGINE_3', 'QUAKE_SW', 'TOASTER',
             # R253 (console presets): the plot, the Trails, the LCD
             'SUPERFX', 'GTA_PS2', 'PSP']
    os.makedirs(outdir, exist_ok=True)
    tiles = []
    print()
    print('=' * 66)
    print('DEMO IMAGES')
    print('=' * 66)
    for key in picks:
        st = RenderSettings()
        apply_preset(st, key)
        st.resolution_x, st.resolution_y = 240, 180
        st.output_scale = 'NONE'
        st.pixel_aspect_x = st.pixel_aspect_y = 1.0
        st.aa_samples = min(st.aa_samples, 4)
        t0 = time.time()
        img = post.process(R.render(demo_scene(st), st), st)[..., :3]
        # our row 0 is the bottom of the picture; PIL wants the top first
        arr = (np.clip(img[::-1], 0, 1) * 255).astype(np.uint8)
        im = Image.fromarray(arr).resize((240, 180), Image.NEAREST)
        path = os.path.join(outdir, f'halcyon_{key.lower()}.png')
        im.save(path)
        tiles.append(np.asarray(im, np.float32) / 255.0)
        print(f'  {PRESETS[key]["label"]:28s} -> {path}   {time.time() - t0:5.2f}s')

    W, H, gap = 240, 180, 4
    rows = (len(tiles) + 2) // 3      # R253: three per row, as many rows as the picks need
    sheet = np.zeros((H * rows + gap * (rows - 1), W * 3 + gap * 2, 3),
                     np.float32)
    for i, t in enumerate(tiles):
        r, c = divmod(i, 3)
        sheet[r * (H + gap):r * (H + gap) + H,
              c * (W + gap):c * (W + gap) + W] = t
    contact = f'{outdir}/halcyon_contact_sheet.png'
    Image.fromarray((sheet * 255).astype(np.uint8)).save(contact)
    print(f'  contact sheet               -> {contact}')
    return 0


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    started = time.time()
    rc = run_tests()
    if '--images' in argv:
        idx = argv.index('--images')
        outdir = argv[idx + 1] if len(argv) > idx + 1 else '.'
        write_images(outdir)
    print()
    print(f'total {time.time() - started:.1f}s')
    print('FAILURES ABOVE' if rc else 'everything passed')
    return rc


if __name__ == '__main__':
    sys.exit(main())
