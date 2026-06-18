import bpy
import numpy as np
from pathlib import Path

# ==========================================================
# PATHS
# ==========================================================

Dir = Path(__file__).parent
SimDir = Dir / "Simulations"
RenderDir = Dir / "Renders"
RenderDir.mkdir(exist_ok=True)

# ==========================================================
# CLEAN SCENE
# ==========================================================

bpy.ops.object.select_all(action="SELECT")
bpy.ops.object.delete(use_global=False)

# ==========================================================
# METADATA
# ==========================================================

MetaData = np.load(SimDir / "Metadata.npz", allow_pickle=True)
StressMin = float(MetaData["StressMin"])
StressMax = float(MetaData["StressMax"])

# ==========================================================
# LOAD LUT (256 x 3)
# ==========================================================

LUT = np.load(SimDir / "ColorScale.npy").astype(np.float32)
LUT = np.clip(LUT, 0.0, 1.0)

LUT_N = LUT.shape[0]  # 256

# ==========================================================
# LOAD MESH
# ==========================================================

MeshData = np.load(SimDir / "Mesh.npz", allow_pickle=True)

Vertices = MeshData["Vertices"]
Faces = MeshData["Faces"]

Mesh = bpy.data.meshes.new("FEM")

Mesh.from_pydata(
    Vertices.tolist(),
    [],
    Faces.tolist()
)

Mesh.update()

Object = bpy.data.objects.new("FEM", Mesh)
bpy.context.collection.objects.link(Object)

# ==========================================================
# COLOR ATTRIBUTE (CORNER-BASED)
# ==========================================================

StressColor = Mesh.color_attributes.new(
    name="StressColor",
    type="FLOAT_COLOR",
    domain="CORNER"
)

# ==========================================================
# MATERIAL (simple passthrough)
# ==========================================================

Material = bpy.data.materials.new("StressMaterial")
Material.use_nodes = True

Nodes = Material.node_tree.nodes
Links = Material.node_tree.links

Nodes.clear()

Output = Nodes.new("ShaderNodeOutputMaterial")
BSDF = Nodes.new("ShaderNodeBsdfPrincipled")

ColorNode = Nodes.new("ShaderNodeVertexColor")
ColorNode.layer_name = "StressColor"

Links.new(
    ColorNode.outputs["Color"],
    BSDF.inputs["Base Color"]
)

Links.new(
    BSDF.outputs["BSDF"],
    Output.inputs["Surface"]
)

Object.data.materials.append(Material)

# ==========================================================
# CAMERA
# ==========================================================

CamData = bpy.data.cameras.new("Camera")
Camera = bpy.data.objects.new("Camera", CamData)
bpy.context.collection.objects.link(Camera)

Camera.location = (5, -4, 4)
Camera.rotation_euler = (
    np.radians(63),
    0.0,
    np.radians(45)
)

bpy.context.scene.camera = Camera

# ==========================================================
# LIGHT
# ==========================================================

LightData = bpy.data.lights.new("Sun", type="SUN")
Light = bpy.data.objects.new("Sun", LightData)
bpy.context.collection.objects.link(Light)

Light.location = (5, -5, 5)
Light.rotation_euler = (
    np.radians(60),
    0.0,
    np.radians(45)
)

Light.data.energy = 2.0

# ==========================================================
# RENDER SETTINGS
# ==========================================================

Scene = bpy.context.scene
Scene.render.engine = "CYCLES"
Scene.cycles.samples = 16

Scene.render.resolution_x = 720
Scene.render.resolution_y = 480
Scene.render.film_transparent = True

# ==========================================================
# FACE -> LOOP MAPPING (vectorized)
# ==========================================================

LoopsPerFace = Mesh.polygons[0].loop_total  # usually 4 for quads
N_faces = len(Faces)
N_loops = len(Mesh.loops)

print("Faces :", N_faces)
print("Loops :", N_loops)
print("Loops per face :", LoopsPerFace)

# ==========================================================
# RENDER LOOP
# ==========================================================

Files = sorted((SimDir).glob("Step_*.npz"))

print(f"Found {len(Files)} steps")

for File in Files:

    print("Rendering", File.name)

    Data = np.load(File, allow_pickle=True)

    Displacement = Data["Displacement"]
    Stress = Data["Stress"]

    # ------------------------------------------------------
    # UPDATE GEOMETRY
    # ------------------------------------------------------

    Deformed = Vertices + Displacement

    Mesh.vertices.foreach_set(
        "co",
        Deformed.astype(np.float32).ravel()
    )

    Mesh.update()

    # ------------------------------------------------------
    # NORMALISE STRESS
    # ------------------------------------------------------

    s = (Stress - StressMin) / (StressMax - StressMin)
    s = np.clip(s, 0.0, 1.0)

    # ------------------------------------------------------
    # LUT INDEXING (VECTORISED)
    # ------------------------------------------------------

    idx = (s * (LUT_N - 1)).astype(np.int32)
    RGB = LUT[idx]  # (N_faces, 3)

    # ------------------------------------------------------
    # EXPAND TO CORNERS (VECTORISED)
    # ------------------------------------------------------

    RGBA = np.repeat(
        RGB,
        LoopsPerFace,
        axis=0
    )

    alpha = np.ones((RGBA.shape[0], 1), dtype=np.float32)
    RGBA = np.concatenate([RGBA, alpha], axis=1)

    # ------------------------------------------------------
    # SEND TO BLENDER
    # ------------------------------------------------------

    StressColor.data.foreach_set(
        "color",
        RGBA.ravel()
    )

    # ------------------------------------------------------
    # RENDER
    # ------------------------------------------------------

    Scene.render.filepath = str(
        RenderDir / f"{File.stem}.png"
    )

    bpy.ops.render.render(write_still=True)

print("Done.")