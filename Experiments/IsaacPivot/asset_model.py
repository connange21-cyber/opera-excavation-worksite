"""Collision-only ZX120 articulation for the 2-2 surrogate. Isaac axes: forward X, left Y, up Z."""

from math import atan2, degrees, hypot

from .unity_machine import DRIVEN_LINKS, read_machine

# Assets/Prefab/zx120.prefab. Axis +Y presses the boom down; +Z slews the upper body left.
JOINT_NAMES = ("boom_joint", "arm_joint", "bucket_joint", "swing_joint")
MASSES, _drives = read_machine()
LIMITS_DEG = tuple((_drives[n]["lowerLimit"], _drives[n]["upperLimit"]) for n in DRIVEN_LINKS[:3])
SPRINGS = tuple(_drives[n]["stiffness"] for n in DRIVEN_LINKS)
DAMPERS = tuple(_drives[n]["damping"] for n in DRIVEN_LINKS)
FORCE_LIMITS = tuple(_drives[n]["forceLimit"] for n in DRIVEN_LINKS)
WHEELS = tuple(f"wheel_{axle}_{side}" for axle in ("rear", "middle", "front") for side in ("L", "R"))
WHEEL_RADIUS = 0.25
TRACK_HALF_WIDTH_M = 1.0
WHEEL_MASS, CARRIER_MASS, WHEEL_HEIGHT = 50.0, 3.0, 0.30
TOOTH_LATERAL_M = (-0.28, -0.14, 0.0, 0.14, 0.28)
TOOTH_TILT_DEG = 30.0  # Rotation of the tooth working face about the bucket link's +Y.
# BucketRocks.RearProfile (Unity local y,z). At zero hinge angle these map to Isaac +x,-z.
REAR = (
    (-0.145, -0.417),
    (0.232, -0.710),
    (0.387, -0.776),
    (0.535, -0.766),
    (0.668, -0.703),
    (0.715, -0.650),
    (0.960, -0.350),
)


def write_asset(path, *, viewer=False):
    """Author a self-contained USD, with no downloads, external meshes or fixed world joint."""
    from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics

    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    root = "/Excavator"
    asset = UsdGeom.Xform.Define(stage, root)
    stage.SetDefaultPrim(asset.GetPrim())
    body_locations = {}

    # Constant displayColor is a rendering primvar. It leaves the PhysX materials untouched.
    colors = {
        "base": (0.12, 0.16, 0.20),
        "upper": (0.77, 0.30, 0.055),
        "boom": (0.94, 0.37, 0.055),
        "arm": (0.94, 0.37, 0.055),
        "rear_shell": (0.09, 0.45, 0.47),
        "side_shell": (0.24, 0.28, 0.32),
        "teeth": (0.74, 0.78, 0.82),
    }

    def set_display_color(shape, body_name):
        if viewer:
            color = colors.get(body_name, (0.055, 0.065, 0.075))
            shape.CreateDisplayColorAttr([Gf.Vec3f(*color)])

    def box_inertia(mass, dimensions):
        x, y, z = dimensions
        return tuple(mass * v / 12 for v in (y*y + z*z, x*x + z*z, x*x + y*y))

    def body(name, origin, mass, com, dimensions, *, diagonal=None):
        link = UsdGeom.Xform.Define(stage, f"{root}/{name}")
        link.AddTranslateOp().Set(Gf.Vec3d(*origin))
        rigid = link.GetPrim()
        UsdPhysics.RigidBodyAPI.Apply(rigid)
        inertia = UsdPhysics.MassAPI.Apply(rigid)
        inertia.CreateMassAttr(mass)
        inertia.CreateCenterOfMassAttr(Gf.Vec3f(*com))
        # The Isaac link shapes approximate the Unity cooked meshes.
        inertia.CreateDiagonalInertiaAttr(Gf.Vec3f(*(diagonal or box_inertia(mass, dimensions))))
        body_locations[name] = origin
        return rigid

    def box(name, label, center, size, tilt=0):
        shape = UsdGeom.Cube.Define(stage, f"{root}/{name}/{label}")
        shape.CreateSizeAttr(1)
        shape.AddTranslateOp().Set(Gf.Vec3d(*center))
        if tilt:
            shape.AddRotateYOp().Set(tilt)
        shape.AddScaleOp().Set(Gf.Vec3f(*size))
        set_display_color(shape, name)
        UsdPhysics.CollisionAPI.Apply(shape.GetPrim())

    def joint(schema, name, parent, child, axis=None, limits=None):
        j = schema.Define(stage, f"{root}/{name}")
        j.CreateBody0Rel().SetTargets([Sdf.Path(f"{root}/{parent}")])
        j.CreateBody1Rel().SetTargets([Sdf.Path(f"{root}/{child}")])
        offset = [c - p for c, p in zip(body_locations[child], body_locations[parent])]
        j.CreateLocalPos0Attr(Gf.Vec3f(*offset))
        j.CreateLocalPos1Attr(Gf.Vec3f(0))
        if axis:
            j.CreateAxisAttr(axis)
            # Author the drive on the USD joint so the PhysX tensor API can set gains/targets.
            drive_type = "linear" if schema == UsdPhysics.PrismaticJoint else "angular"
            UsdPhysics.DriveAPI.Apply(j.GetPrim(), drive_type).CreateTypeAttr("force")
        if limits:
            j.CreateLowerLimitAttr(limits[0])
            j.CreateUpperLimitAttr(limits[1])

    # Unity has a fixed joint between the root box (COM z=1) and base_link
    # (COM at the origin). Its six WheelColliders add no separate rigid bodies.
    # In Isaac the rotating wheels and sprung carriers are physical links, so
    # allocate their mass from the lower chassis and preserve its first moment.
    root_mass = MASSES["zx120"]
    supports = len(WHEELS) * (WHEEL_MASS + CARRIER_MASS)
    frame_mass = MASSES["base_link"] - supports
    if frame_mass <= 0:
        raise ValueError("Unity base_link must exceed the mass allocated to Isaac wheel supports.")
    frame_com_z = -supports * WHEEL_HEIGHT / frame_mass
    base_mass = root_mass + frame_mass
    base_com_z = (root_mass + frame_mass * frame_com_z) / base_mass
    root_inertia = box_inertia(root_mass, (5, 5, 1))
    frame_inertia = box_inertia(frame_mass, (3.6, 2.25, .78))
    offset = root_mass * (1 - base_com_z)**2 + frame_mass * (frame_com_z - base_com_z)**2
    base_inertia = tuple(a + b + shift for a, b, shift in zip(root_inertia, frame_inertia, (offset, offset, 0)))
    base = body("base", (0, 0, 0), base_mass, (0, 0, base_com_z), None, diagonal=base_inertia)
    UsdPhysics.ArticulationRootAPI.Apply(base)
    # Match the existing Unity belly collider, with separately modelled physical wheel supports.
    box("base", "belly", (0, 0, 1), (5, 5, 1))
    body("upper", (0, 0, 0.643), MASSES["body_link"], (-0.5, 0, 0.57), (2.8, 2.35, 1.35))
    box("upper", "counterweight", (-0.48, 0, 0.55), (2.55, 2.2, 1.05))
    boom = (0.14, -0.16, 1.424)
    arm = (boom[0] + 4.60, boom[1], boom[2])
    bucket = (arm[0] + 2.519, arm[1], arm[2])
    body("boom", boom, MASSES["boom_link"], (2.09, 0, 0.45), (4.60, 0.48, 0.9))
    body("arm", arm, MASSES["arm_link"], (1.15, 0, 0), (2.519, 0.38, 0.48))
    shell_masses = (("rear_shell", 1), ("teeth", 0.5), ("side_shell", 0.5))
    bucket_mass = MASSES["bucket_link"] + MASSES["bucket_inner"] + MASSES["bucket_end_link"]
    body("bucket", bucket, bucket_mass - sum(m for _, m in shell_masses),
         (0.55, 0, 0.31), (1.22, 0.74, 0.84))
    box("boom", "shaft", (2.30, 0, 0.24), (4.36, 0.40, 0.36))
    box("arm", "shaft", (1.25, 0, 0), (2.36, 0.32, 0.30))
    joint(UsdPhysics.RevoluteJoint, "swing_joint", "base", "upper", "Z")
    for i, (parent, child) in enumerate((("upper", "boom"), ("boom", "arm"), ("arm", "bucket"))):
        joint(UsdPhysics.RevoluteJoint, JOINT_NAMES[i], parent, child, "Y", LIMITS_DEG[i])

    # Separate rigid links retain contact forces for rear-only, teeth and other surfaces.
    for name, mass in shell_masses:
        body(name, bucket, mass, (0.55, 0, 0.31), (1, 0.7, 0.5))
        joint(UsdPhysics.FixedJoint, f"attach_{name}", "bucket", name)
    outline = [(y, -z) for y, z in REAR]
    for i, ((ax, az), (bx, bz)) in enumerate(zip(outline, outline[1:])):
        center = ((ax + bx) / 2, 0, (az + bz) / 2)
        angle = -degrees(atan2(bz - az, bx - ax))
        box("rear_shell", f"plate_{i}", center, (hypot(bx - ax, bz - az) + 0.006, 0.68, 0.035), angle)
    for i, y in enumerate(TOOTH_LATERAL_M):
        box("teeth", f"tooth_{i}", (1.10, y, 0.09), (0.25, 0.075, 0.12), TOOTH_TILT_DEG)
    # Side plates close the profile, so landing on the side never counts as clean rear support.
    for sign, label in ((1, "l"), (-1, "r")):
        hull = UsdGeom.Mesh.Define(stage, f"{root}/side_shell/cheek_{label}")
        # Cheeks lie inside the rear wear plate. Coplanar surrogate colliders would register a
        # spurious side impact on every flat rear landing, preventing rear-only support.
        inner_outline = [(x + (0.47 - x) * 0.19, z + (0.18 - z) * 0.19) for x, z in outline]
        profile = [*inner_outline, (1.14, 0.03), (0.95, -0.12), (-0.12, -0.16)]
        k = len(profile)
        vertices = [(x, sign * 0.355 + dy, z) for dy in (-0.013, 0.013) for x, z in profile]
        faces = [list(reversed(range(k))), list(range(k, 2 * k))]
        faces.extend([[j, (j + 1) % k, (j + 1) % k + k, j + k] for j in range(k)])
        hull.CreatePointsAttr(vertices)
        hull.CreateFaceVertexCountsAttr([len(f) for f in faces])
        hull.CreateFaceVertexIndicesAttr([v for f in faces for v in f])
        hull.CreateSubdivisionSchemeAttr("none")
        set_display_color(hull, "side_shell")
        UsdPhysics.CollisionAPI.Apply(hull.GetPrim())
        UsdPhysics.MeshCollisionAPI.Apply(hull.GetPrim()).CreateApproximationAttr("convexHull")
    for i, name in enumerate(WHEELS):
        origin = ((-1.5, 0, 1.5)[i // 2], TRACK_HALF_WIDTH_M if i % 2 == 0 else -TRACK_HALF_WIDTH_M, WHEEL_HEIGHT)
        carrier = "carrier_" + name
        body(carrier, origin, CARRIER_MASS, (0, 0, 0), (0.17, 0.17, 0.15))
        body(name, origin, WHEEL_MASS, (0, 0, 0), (0.50, 0.26, 0.50))
        cylinder = UsdGeom.Cylinder.Define(stage, f"{root}/{name}/rim")
        cylinder.CreateAxisAttr("Y")
        cylinder.CreateHeightAttr(0.26)
        cylinder.CreateRadiusAttr(WHEEL_RADIUS)
        set_display_color(cylinder, name)
        UsdPhysics.CollisionAPI.Apply(cylinder.GetPrim())
        joint(UsdPhysics.PrismaticJoint, "spring_" + name, "base", carrier, "Z", (-0.05, 0.05))
        joint(UsdPhysics.RevoluteJoint, "spin_" + name, carrier, name, "Y")
    if not stage.GetRootLayer().Save():
        raise OSError(f"Could not save excavator articulation to {path}")
