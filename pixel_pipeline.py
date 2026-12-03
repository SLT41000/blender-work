
import bpy, math, os, numpy as np

BASE = "/Users/phanuphong/blender project/blender-work"
OUT = os.path.join(BASE, "pixel_runner")
FRAMES = os.path.join(OUT, "frames")
DIR_NAMES = ["front","front-left","left","back-left","back","back-right","right","front-right"]
N_FRAMES = 8
Z_NEAR, Z_FAR = 8.0, 20.0     # depth range used by the depth pass
EDGE_UNITS = 0.09             # depth jump that becomes an inner outline
INK = 0.30                    # outline colour = neighbouring colour * INK (tinted outline)

def _sc(): return bpy.context.scene
def _res(): return _sc().render.resolution_x

def load_arr(path, noncolor=False):
    res = _res()
    img = bpy.data.images.load(path, check_existing=False)
    if noncolor: img.colorspace_settings.name = 'Non-Color'
    a = np.array(img.pixels[:], dtype=np.float32).reshape(res, res, 4)
    bpy.data.images.remove(img)
    return a

def save_png(arr, path, scale=1):
    if scale > 1:
        arr = np.repeat(np.repeat(arr, scale, axis=0), scale, axis=1)
    h, w = arr.shape[:2]
    im = bpy.data.images.new("tmp", w, h, alpha=True)
    im.pixels = arr.ravel().tolist()
    im.filepath_raw = path; im.file_format = 'PNG'
    im.save(); bpy.data.images.remove(im)

def _depth_material():
    dm = bpy.data.materials.get("DepthOverride") or bpy.data.materials.new("DepthOverride")
    dm.use_nodes = True
    nt = dm.node_tree; nt.nodes.clear()
    camd = nt.nodes.new("ShaderNodeCameraData"); mr = nt.nodes.new("ShaderNodeMapRange")
    mr.inputs["From Min"].default_value = Z_NEAR; mr.inputs["From Max"].default_value = Z_FAR
    em = nt.nodes.new("ShaderNodeEmission"); out = nt.nodes.new("ShaderNodeOutputMaterial")
    nt.links.new(camd.outputs["View Z Depth"], mr.inputs["Value"])
    nt.links.new(mr.outputs["Result"], em.inputs["Color"])
    nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
    return dm

def _pose(yaw_deg, frame):
    sc = _sc()
    sc.frame_set(frame)
    bpy.data.objects["Runner"].rotation_euler.z = math.radians(yaw_deg)
    bpy.context.view_layer.update()

def render_color(yaw_deg, frame):
    sc = _sc(); sc.render.use_compositing = False; _pose(yaw_deg, frame)
    sc.render.filepath = os.path.join(OUT, "_c.png")
    bpy.ops.render.render(write_still=True)
    return load_arr(sc.render.filepath)

def render_depth(yaw_deg, frame):
    sc = _sc(); sc.render.use_compositing = False; vl = bpy.context.view_layer; _pose(yaw_deg, frame)
    vl.material_override = _depth_material()
    sc.view_settings.view_transform = 'Raw'; sc.render.image_settings.color_depth = '16'
    sc.render.filepath = os.path.join(OUT, "_d.png")
    bpy.ops.render.render(write_still=True)
    vl.material_override = None
    sc.view_settings.view_transform = 'Standard'; sc.render.image_settings.color_depth = '8'
    return load_arr(sc.render.filepath, noncolor=True)

def _q8(x):  return np.clip(np.round(x*255/8)*8, 0, 255)/255

def pixelize(col, dep):
    solid = col[..., 3] > 0.5
    rgb = _q8(col[..., :3]); rgb[~solid] = 0
    D = Z_NEAR + dep[..., 0]*(Z_FAR - Z_NEAR)
    inner = np.zeros(solid.shape, bool); outer = np.zeros(solid.shape, bool)
    for dy, dx in ((1,0),(-1,0),(0,1),(0,-1)):
        s2 = np.roll(solid, (dy,dx), (0,1)); d2 = np.roll(D, (dy,dx), (0,1))
        inner |= solid & s2 & (d2 < D - EDGE_UNITS)     # line sits on the farther surface
        outer |= (~solid) & s2                           # 1px silhouette line
    ink = lambda c: _q8(np.clip(c*INK + np.array([0.025, 0.012, 0.03]), 0, 1))
    res = rgb.copy()
    res[inner] = ink(rgb[inner])
    src = np.zeros_like(rgb); have = np.zeros(solid.shape, bool)
    for dy, dx in ((0,1),(0,-1),(1,0),(-1,0)):
        s2 = np.roll(solid, (dy,dx), (0,1)); c2 = np.roll(rgb, (dy,dx), (0,1))
        take = outer & s2 & ~have
        src[take] = c2[take]; have |= take
    res[outer] = ink(src[outer])
    a = np.zeros(col.shape, np.float32)
    a[..., :3] = res; a[..., 3] = (solid | outer).astype(np.float32)
    a[a[..., 3] == 0] = 0
    return a

def fit_ortho(margin_px=2):
    """Pick one camera scale that fits every frame from every angle."""
    sc = _sc(); cam = sc.camera; res = _res(); runner = bpy.data.objects["Runner"]
    meshes = [o for o in bpy.data.objects if o.type == 'MESH']
    best = 0.0
    for yaw in range(0, 360, 45):
        for f in range(sc.frame_start, sc.frame_end + 1):
            _pose(yaw, f)
            inv = np.array(cam.matrix_world.inverted())
            for o in meshes:
                n = len(o.data.vertices); co = np.empty(n*3, np.float32)
                o.data.vertices.foreach_get("co", co); co = co.reshape(-1, 3)
                M = inv @ np.array(o.matrix_world)
                p = co @ M[:3, :3].T + M[:3, 3]
                best = max(best, float(np.abs(p[:, :2]).max()))
    cam.data.ortho_scale = 2*best*res/(res - 2*(margin_px + 1))
    runner.rotation_euler.z = 0; sc.frame_set(1)
    return cam.data.ortho_scale

def render_dirs(dir_ids):
    out = {}
    for di in dir_ids:
        for fi in range(N_FRAMES):
            a = pixelize(render_color(di*45, fi+1), render_depth(di*45, fi+1))
            save_png(a, os.path.join(FRAMES, f"run_{di}_{DIR_NAMES[di]}_{fi}.png"))
            out[(di, fi)] = a
    bpy.data.objects["Runner"].rotation_euler.z = 0
    for fn in ("_c.png", "_d.png"):
        p = os.path.join(OUT, fn)
        if os.path.exists(p): os.remove(p)
    return out

def rle(arr):
    h, w = arr.shape[:2]
    q = np.round(arr*255).astype(int).reshape(-1, 4)
    q[q[:, 3] == 0] = 0
    pal, inv = np.unique(q, axis=0, return_inverse=True)
    inv = inv.reshape(h, w); rows = []
    for y in range(h-1, -1, -1):
        row = inv[y]; runs = []; c = row[0]; n = 1
        for x in range(1, w):
            if row[x] == c: n += 1
            else: runs.append(f"{c}:{n}"); c = row[x]; n = 1
        runs.append(f"{c}:{n}"); rows.append(" ".join(runs))
    return {"pal": ["%02x%02x%02x%02x" % tuple(p) for p in pal], "rows": rows}
