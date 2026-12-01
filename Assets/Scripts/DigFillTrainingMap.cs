using System;
using System.Collections.Generic;
using UnityEngine;

[DefaultExecutionOrder(-1000)]
public sealed class DigFillTrainingMap : MonoBehaviour
{
    [SerializeField] GameObject excavatorPrefab;
    [SerializeField] TerrainLayer groundLayer;
    [SerializeField] Material digMarker, fillMarker, particleMaterial;
    static readonly Vector3 MoundCenter = new Vector3(.16f, .35f, 3.65f);
    static readonly Vector3 PitCenter = new Vector3(3.24f, -.05f, 1.69f);
    [SerializeField, Tooltip("Area A. Center and size in metres relative to the training area origin. Random layouts sample X/Z and keep this Y and size.")]
    Bounds cutBox = new Bounds(MoundCenter, new Vector3(2.4f, 2f, 2.4f));
    [SerializeField, Tooltip("Area B. Center and size in metres relative to the training area origin. Random layouts sample X/Z and keep this Y and size.")]
    Bounds fillBox = new Bounds(PitCenter, new Vector3(2.4f, 2f, 2.4f));
    [SerializeField, Tooltip("Sample both centers from the same excavator workspace each trial. The mound follows A and the pit follows B.")]
    bool randomizeBoxLayout;
    [SerializeField, Tooltip("Minimum and maximum radius from the swing pivot, in metres (3.1 to 4.2). Used for both A and B.")]
    Vector2 radiusRange = new Vector2(MinRadius, MaxRadius);
    [SerializeField, Tooltip("Bearing from chassis forward (+Z) toward +X in degrees. Use 0 to 360 for a full circle. Used for both A and B.")]
    Vector2 bearingRange = new Vector2(MinBearing, MaxBearing);

    const int Resolution = 257;
    const float GroundWidth = 32f, GroundHeight = 4f, GridSpacing = GroundWidth / (Resolution - 1);
    const float MoundRadius = 1.60f, PitRadius = 1.20f;
    // The reference scoop works at r=3.65 m. Keep trial centers in that part of the ZX120 starter workspace.
    const float MinRadius = 3.1f, MaxRadius = 4.2f, MinBearing = 0f, MaxBearing = 360f;

    public SoilParticleSettings Soil { get; private set; }
    public Transform Machine { get; private set; }
    public Transform Tip { get; private set; }
    public Transform Bucket => Joints[2].transform;
    public ArticulationBody[] Joints { get; } = new ArticulationBody[4];
    public Bounds DigZone { get; private set; }
    public Bounds FillZone { get; private set; }
    public bool LockChassisAndSwing { get; set; }
    public bool RandomizeBoxLayout => randomizeBoxLayout;
    public bool VirtualGoal { get; private set; }
    internal static bool WithinDiggingReach(float horizontalRadius) =>
        horizontalRadius >= MinRadius && horizontalRadius <= MaxRadius;
    [SerializeField] bool enableLocalTravel;
    public Terrain Surface { get; private set; }
    public DiffDriveController Tracks { get; private set; }
    public BucketPivotArea Rig { get; private set; }

    public float SurfaceY(Vector3 worldPoint)
    {
        Vector3 local = worldPoint - Surface.transform.position;
        return Surface.transform.position.y + ground.GetInterpolatedHeight(
            Mathf.Clamp01(local.x / ground.size.x), Mathf.Clamp01(local.z / ground.size.z));
    }

    Transform inactiveTemplates;
    TerrainData ground;
    Vector3 moundCenter, pitCenter;
    float moundRadius = MoundRadius, pitRadius = PitRadius, moundHeight = 1f, pitDepth = 1f;
    float zoneLengthScale = 1f;
    float zoneMinGapM;
    int mapScale = 1;
    int ActiveResolution => (Resolution - 1) * mapScale + 1;
    internal float PlayableHalfWidth => 14f * mapScale;
    float chassisYaw, driveParkOffset;
    Vector3 initialJointOffset;
    float[,] initialHeights;
    LineRenderer cutOutline, fillOutline;
    Collider[] bucketShell;
    bool isSibling;

    public DigFillTrainingMap CreateSibling(Vector3 worldOrigin)
    {
        var area = new GameObject("Dig-fill training area");
        area.SetActive(false);
        area.transform.position = worldOrigin;
        var sibling = area.AddComponent<DigFillTrainingMap>();
        sibling.excavatorPrefab = excavatorPrefab;
        sibling.groundLayer = groundLayer;
        sibling.digMarker = digMarker;
        sibling.fillMarker = fillMarker;
        sibling.particleMaterial = particleMaterial;
        sibling.cutBox = cutBox;
        sibling.fillBox = fillBox;
        sibling.randomizeBoxLayout = randomizeBoxLayout;
        sibling.radiusRange = radiusRange;
        sibling.bearingRange = bearingRange;
        sibling.isSibling = true;
        area.AddComponent<DigFillTrainingAgent>();
        area.SetActive(true);
        return sibling;
    }

    // Broad-phase estimate of the bucket payload for observations.
    public Bounds BucketLoadBounds
    {
        get
        {
            Bounds bounds = bucketShell[0].bounds;
            for (int i = 1; i < bucketShell.Length; ++i) bounds.Encapsulate(bucketShell[i].bounds);
            return bounds;
        }
    }

    void Awake()
    {
        var origin = transform.position;
        DigZone = WorldBox(cutBox);
        FillZone = WorldBox(fillBox);
        if (!ValidBox(DigZone) || !ValidBox(FillZone))
            throw new ArgumentException("Cut Box and Fill Box must have finite bounds and positive size on every axis.");
        moundCenter = MoundCenter;
        pitCenter = PitCenter;
        if (randomizeBoxLayout)
            SampleLayout(new System.Random(1)); // The runtime map also needs valid geometry before the first episode starts.
        inactiveTemplates = new GameObject("Inactive training templates").transform;
        inactiveTemplates.SetParent(transform, false);
        inactiveTemplates.gameObject.SetActive(false);
        BuildGround();
        ResetMachine();
        var camera = isSibling ? null : Camera.main;
        if (camera)
        {
            camera.transform.position = origin + new Vector3(10, 8.5f, 11);
            camera.transform.LookAt(origin + (randomizeBoxLayout ? Vector3.up : new Vector3(.6f, 1.55f, 2)));
            camera.orthographicSize = randomizeBoxLayout ? Mathf.Max(5f, 6.2f / camera.aspect) : 5f;
        }
    }

    Bounds WorldBox(Bounds localBox) => new Bounds(transform.position + localBox.center, localBox.size);

    public void ResetTrialLayout(int layoutSeed)
    {
        SetMapScale(1);
        zoneLengthScale = 1f;
        zoneMinGapM = 0f;
        SetTerrainProfile(false);
        chassisYaw = 0;
        initialJointOffset = Vector3.zero;
        if (!randomizeBoxLayout)
        {
            Soil.ResetTrainingEpisode();
            return;
        }
        SampleLayout(new System.Random(layoutSeed));
        ApplyLayout();
    }

    internal void ResetStageLayout(int seed, string stage, int phase, WorksiteFeeSoil fee = null)
    {
        var rng = new System.Random(seed);
        float Draw(float min, float max) => Mathf.Lerp(min, max, (float)rng.NextDouble());
        Vector2 Point(float radius, float yaw)
        {
            float theta = yaw * Mathf.Deg2Rad;
            return new Vector2(Mathf.Sin(theta), Mathf.Cos(theta)) * radius;
        }
        bool navigation = stage == "drive" || stage == "pivot" || stage == "move";
        bool final = stage == "final";
        SetMapScale(final ? 2 : 1);
        zoneLengthScale = navigation ? 1f : fee?.ZoneLengthScale ?? 1f;
        zoneMinGapM = final ? 5f : navigation ? 0f : fee?.ZoneMinGapM ?? 0f;
        SetTerrainProfile(navigation);
        chassisYaw = Draw(0f, 360f);
        initialJointOffset = Vector3.zero;
        if (navigation)
        {
            bool straight = stage == "drive" || stage == "move" && rng.Next(4) == 0;
            float bearing = straight ? rng.Next(2) * 180f : Draw(-180f, 180f);
            if (stage == "pivot" && (fee != null || phase >= 2))
                bearing = (rng.Next(2) == 0 ? -1f : 1f) * Draw(12f, 180f);
            float radius = stage == "move" ? Draw(4f, 9f) : Draw(5f, 8f);
            if (stage == "drive" && phase == 2) driveParkOffset = bearing == 0f ? radius : -radius;
            var cut = Point(radius, chassisYaw + bearing);
            // The terrain volume tracker requires two separate footprints. B is inactive in these phases.
            if (!TryLayout(cut, -cut)) throw new InvalidOperationException("Navigation goal is outside the worksite.");
            if (stage == "pivot" || stage == "move")
                initialJointOffset = new Vector3(Draw(10f, 18f), Draw(-18f, -10f), Draw(8f, 15f));
        }
        else if (stage == "scoop" && phase == 1)
        {
            // Start the ZX120 with its teeth above level ground on the mound's swing circle.
            // The tracks stay live, but upper swing alone can bring the teeth into A soil.
            // About -43 degrees at the boom: the teeth graze the crest during a level sweep.
            initialJointOffset.x = Draw(2.85f, 3.15f);
            float side = rng.Next(2) == 0 ? -1f : 1f;
            float cutBearing = chassisYaw + side * Draw(32f, 65f);
            float cutRadius = Draw(3.60f, 3.75f);
            var cut = Point(cutRadius, cutBearing);
            float fillSide = rng.Next(2) == 0 ? -1f : 1f;
            var fill = Point(Draw(MinRadius, MaxRadius), cutBearing + fillSide * Draw(110f, 160f));
            if (!TryLayout(cut, fill) && !TryLayout(cut, -cut) && !TryLayout(cut, -cut.normalized * MaxRadius))
                throw new InvalidOperationException("Stage 4 swing layout does not fit the worksite.");

            // Leave room to stop the empty bucket facing A; continuing the same swing meets real A soil.
            var crest = Point(cutRadius, cutBearing + side * 16f * zoneLengthScale);
            moundCenter.x = crest.x;
            moundCenter.z = crest.y;
            moundRadius = Draw(.75f, .85f);
            moundHeight = Draw(.94f, 1f);
            pitRadius = Draw(.85f, 1.15f);
            pitDepth = Draw(.55f, 1f);
        }
        else
        {
            if (stage == "combined")
            {
                float yaw = Draw(0f, 360f);
                var cut = Point(Draw(6f, 8f), yaw);
                var fill = Point(Draw(6f, 8f), yaw + Draw(110f, 250f));
                if (!TryLayout(cut, fill)) throw new InvalidOperationException("Combined zones are outside the worksite.");
            }
            else
                SampleLayout(rng); // Both real zones are initially reachable from the same working stance.

            initialJointOffset = final ? new Vector3(Draw(10f, 18f), Draw(-18f, -10f), Draw(8f, 15f)) :
                new Vector3(Draw(-2f, 3f), Draw(-4f, 2f), Draw(-3f, 3f));
            // In later phases vary the spatial distribution inside A as well as A/B locations.
            if (stage != "scoop" || phase >= 2)
            {
                moundRadius = Draw(.9f, 1.25f);
                bool usesFeeMoundHeight = final || stage == "scoop" && phase == WorksiteJob.ScoopDeliverPhase;
                moundHeight = usesFeeMoundHeight && fee?.MoundHeightRange is Vector2 range
                    ? Draw(range.x, range.y) : Draw(.55f, 1f);
                moundCenter += mapScale * new Vector3(Draw(-.28f, .28f), 0f, Draw(-.28f, .28f));
                pitRadius = Draw(.85f, 1.15f);
                pitDepth = Draw(.55f, 1f);
            }
        }
        if (!navigation)
        {
            moundRadius *= zoneLengthScale;
            pitRadius *= zoneLengthScale;
            pitDepth *= fee?.PitDepthScale ?? 1f;
            // The 4A-1 swing alignment fixture needs an empty approach to A.
            if (fee != null && fee.MoundRadiusScale != 1f && (stage != "scoop" || phase >= 2))
            {
                Vector3 half = DigZone.extents;
                moundRadius = Mathf.Min(moundRadius * fee.MoundRadiusScale, Mathf.Min(half.x, half.z));
                // Keep the enlarged pile inside A by moving its crest inward only as needed.
                Vector3 center = DigZone.center - transform.position;
                float roomX = half.x - moundRadius, roomZ = half.z - moundRadius;
                moundCenter.x = center.x + Mathf.Clamp(moundCenter.x - center.x, -roomX, roomX);
                moundCenter.z = center.z + Mathf.Clamp(moundCenter.z - center.z, -roomZ, roomZ);
            }
        }
        ApplyLayout();
    }

    // The free chassis can shift while its suspension settles. Fix A on its actual travel axis
    // before the first policy action, keeping the sampled forward/reverse distance.
    internal void AlignDriveParkGoal()
    {
        Vector3 local = Rig.Chassis.position - transform.position;
        Vector3 forward = Rig.Chassis.transform.forward;
        var center = new Vector2(local.x, local.z);
        var offset = new Vector2(forward.x, forward.z).normalized * driveParkOffset;
        if (!TryLayout(center + offset, center - offset))
            throw new InvalidOperationException("Settled drive parking goal is outside the worksite.");
        Soil.RepositionTrainingBoxes(DigZone, FillZone);
        PositionOutline(cutOutline, DigZone);
        PositionOutline(fillOutline, FillZone);
    }

    void SetTerrainProfile(bool virtualGoal)
    {
        VirtualGoal = virtualGoal;
        // A virtual destination changes the starting heightmap and job markers only.
        // The ZX120 cutting teeth can excavate level ground just as on the cut/fill map.
        Soil.enable = true;
        moundRadius = MoundRadius;
        pitRadius = PitRadius;
        moundHeight = pitDepth = 1f;
    }

    void ApplyLayout()
    {
        Soil.ResetTrainingEpisode(DigZone, FillZone, BuildHeights());
        PositionOutline(cutOutline, DigZone);
        PositionOutline(fillOutline, FillZone);
        fillOutline.enabled = !VirtualGoal;
    }

    void SampleLayout(System.Random random)
    {
        if (!(MinRadius <= radiusRange.x && radiusRange.x <= radiusRange.y && radiusRange.y <= MaxRadius &&
              MinBearing <= bearingRange.x && bearingRange.x <= bearingRange.y && bearingRange.y <= MaxBearing))
            throw new ArgumentException("Use ordered radius and bearing ranges within 3.1–4.2 m and 0–360 degrees.");
        Vector2 SamplePoint() => SectorPoint((float)random.NextDouble(), (float)random.NextDouble());
        for (int attempt = 0; attempt < 128; attempt++)
        {
            if (TryLayout(SamplePoint(), SamplePoint())) return;
        }
        if (mapScale > 1)
        {
            var cut = SamplePoint();
            float span = zoneLengthScale * Mathf.Max(cutBox.size.x + fillBox.size.x, cutBox.size.z + fillBox.size.z) / Mathf.Sqrt(2f);
            float radius = Mathf.Max(MaxRadius * mapScale, zoneMinGapM + span + .001f - cut.magnitude);
            if (TryLayout(cut, -cut.normalized * radius)) return;
        }
        // Check the limiting radii at the sector edges and around the ring (0 and 360 coincide).
        int segments = Mathf.Max(1, Mathf.CeilToInt((bearingRange.y - bearingRange.x) / 45f));
        int count = 2 * (segments + 1);
        Vector2 BoundaryPoint(int i) => SectorPoint(i % 2, (i / 2) / (float)segments);
        int firstCut = random.Next(count), firstFill = random.Next(count);
        for (int i = 0; i < count; i++)
            for (int j = 0; j < count; j++)
                if (TryLayout(BoundaryPoint((firstCut + i) % count), BoundaryPoint((firstFill + j) % count))) return;
        throw new ArgumentException("The A/B footprints and minimum gap do not fit inside the sampling ranges.");
    }

    Vector2 SectorPoint(float radialFraction, float angularFraction)
    {
        // Sample r squared so equal-area patches are equally likely before footprint rejection.
        float r = mapScale * Mathf.Sqrt(Mathf.Lerp(radiusRange.x * radiusRange.x, radiusRange.y * radiusRange.y, radialFraction));
        float theta = Mathf.Deg2Rad * Mathf.Lerp(bearingRange.x, bearingRange.y, angularFraction);
        return new Vector2(r * Mathf.Sin(theta), r * Mathf.Cos(theta));
    }

    bool TryLayout(Vector2 a, Vector2 b)
    {
        Bounds cut = cutBox, fill = fillBox;
        var scale = new Vector3(zoneLengthScale, mapScale, zoneLengthScale);
        cut.size = Vector3.Scale(cut.size, scale);
        fill.size = Vector3.Scale(fill.size, scale);
        cut.center = new Vector3(a.x, VirtualGoal ? 0f : cut.center.y, a.y);
        fill.center = new Vector3(b.x, fill.center.y, b.y);
        // The soil tracker works on an XZ heightmap. Keep one grid cell between full footprints.
        float dx = Mathf.Abs(a.x - b.x), dz = Mathf.Abs(a.y - b.y);
        float halfWidth = cut.extents.x + fill.extents.x, halfDepth = cut.extents.z + fill.extents.z;
        if (dx < halfWidth + GridSpacing && dz < halfDepth + GridSpacing)
            return false;
        if (zoneMinGapM > 0f)
        {
            float gapX = Mathf.Max(0f, dx - halfWidth), gapZ = Mathf.Max(0f, dz - halfDepth);
            if (gapX * gapX + gapZ * gapZ < zoneMinGapM * zoneMinGapM) return false;
        }
        if (!InsideTerrain(cut) || !InsideTerrain(fill)) return false;
        moundCenter = cut.center;
        pitCenter = fill.center;
        DigZone = WorldBox(cut);
        FillZone = WorldBox(fill);
        return true;
    }

    bool InsideTerrain(Bounds box)
    {
        float limit = GroundWidth * mapScale * 0.5f - GridSpacing;
        return box.min.x >= -limit && box.max.x <= limit && box.min.z >= -limit && box.max.z <= limit;
    }

    static bool ValidBox(Bounds box)
    {
        Vector3 min = box.min, max = box.max;
        for (int axis = 0; axis < 3; axis++)
            if (!float.IsFinite(min[axis]) || !float.IsFinite(max[axis]) || min[axis] >= max[axis])
                return false;
        return true;
    }

    void OnDrawGizmosSelected()
    {
        if (randomizeBoxLayout && !Application.isPlaying)
        {
            // Show the shared sampling sector while neither episode box has been placed.
            Vector3 Point(float r, float a)
            {
                Vector2 xz = SectorPoint(r, a);
                return transform.position + new Vector3(xz.x, 0, xz.y);
            }
            for (int ring = 0; ring < 2; ring++)
                for (int i = 1; i <= 24; i++)
                    Gizmos.DrawLine(Point(ring, (i-1)/24f), Point(ring, i/24f));
            if (bearingRange.y - bearingRange.x < 360f)
            {
                Gizmos.DrawLine(Point(0, 0), Point(1, 0));
                Gizmos.DrawLine(Point(0, 1), Point(1, 1));
            }
            return;
        }
        Bounds a = Application.isPlaying ? DigZone : WorldBox(cutBox);
        Bounds b = Application.isPlaying ? FillZone : WorldBox(fillBox);
        Color previousColor = Gizmos.color;
        Gizmos.color = new Color(1f, .45f, .1f);
        Gizmos.DrawWireCube(a.center, a.size);
        Gizmos.color = Color.cyan;
        if (!VirtualGoal) Gizmos.DrawWireCube(b.center, b.size);
        Gizmos.color = previousColor;
    }

    void BuildGround()
    {
        Vector3 origin = transform.position + new Vector3(-GroundWidth / 2, -GroundHeight / 2, -GroundWidth / 2);
        ground = new TerrainData { heightmapResolution = Resolution, size = new Vector3(GroundWidth, GroundHeight, GroundWidth) };
        ground.terrainLayers = new[] { groundLayer };
        ground.SetHeights(0, 0, BuildHeights());
        if (!randomizeBoxLayout) initialHeights = null;
        var terrain = Terrain.CreateTerrainGameObject(ground);
        terrain.name = "Terrain";
        Surface = terrain.GetComponent<Terrain>();
        terrain.transform.SetParent(transform, true);
        terrain.transform.position = origin;
        // Configure the simulation's particle radius before SoilParticleSettings.Awake uses it.
        terrain.SetActive(false);
        Soil = terrain.AddComponent<SoilParticleSettings>();
        Soil.particleVisualRadius = .1f;
        Soil.partileStickDistance = .3;
        Soil.rockPrefab = CreateParticleTemplate();
        if (enableLocalTravel) Soil.ConfigureTraining(DigZone, FillZone, transform.position.y);
        else Soil.ConfigureTraining(DigZone, FillZone);
        terrain.SetActive(true);
        cutOutline = Outline("A - excavation", DigZone, digMarker);
        fillOutline = Outline("B - deposited soil", FillZone, fillMarker);
    }

    void SetMapScale(int scale)
    {
        if (mapScale == scale) return;
        mapScale = scale;
        ground.heightmapResolution = ActiveResolution;
        ground.size = new Vector3(GroundWidth, GroundHeight, GroundWidth) * mapScale;
        Surface.transform.position = transform.position - ground.size * .5f;
        initialHeights = null;
    }

    float[,] BuildHeights()
    {
        int resolution = ActiveResolution;
        initialHeights ??= new float[resolution, resolution];
        // Reset even when this trial moves the two features away from their previous positions.
        for (int z = 0; z < resolution; z++)
            for (int x = 0; x < resolution; x++)
                initialHeights[z, x] = .5f;
        if (!VirtualGoal)
        {
            AddProfile(moundCenter, moundRadius, moundHeight);
            AddProfile(pitCenter, pitRadius, -pitDepth);
        }
        return initialHeights;
    }

    void AddProfile(Vector3 center, float radius, float height)
    {
        float half = GroundWidth * mapScale / 2;
        int SampleIndex(float coordinate) => Mathf.Clamp(Mathf.RoundToInt((coordinate + half) / GridSpacing), 0, ActiveResolution - 1);
        int firstX = SampleIndex(center.x - radius), lastX = SampleIndex(center.x + radius);
        int firstZ = SampleIndex(center.z - radius), lastZ = SampleIndex(center.z + radius);
        for (int z = firstZ; z <= lastZ; z++)
            for (int x = firstX; x <= lastX; x++)
                initialHeights[z, x] += height / (GroundHeight * mapScale) * Profile(x * GridSpacing - half, z * GridSpacing - half, center, radius);
    }

    static float Profile(float x, float z, Vector3 center, float radius)
    {
        float dx = (x - center.x) / radius, dz = (z - center.z) / radius;
        float t = Mathf.Clamp01(1 - dx * dx - dz * dz);
        return t * t;
    }

    GameObject CreateParticleTemplate()
    {
        // The original demo's RockPrefab gets its collider and rigidbody as scene overrides.
        var rock = new GameObject("Training soil particle");
        rock.transform.SetParent(inactiveTemplates, false);
        rock.layer = LayerMask.NameToLayer("SoilParticle");
        rock.AddComponent<MeshFilter>();
        rock.AddComponent<MeshRenderer>().sharedMaterial = particleMaterial;
        rock.AddComponent<SphereCollider>().radius = Soil.particleVisualRadius;
        var body = rock.AddComponent<Rigidbody>();
        body.mass = 1f;
        body.linearDamping = .3f;
        body.angularDamping = .1f;
        return rock;
    }

    LineRenderer Outline(string label, Bounds bounds, Material material)
    {
        var line = new GameObject(label).AddComponent<LineRenderer>();
        line.transform.SetParent(transform, false);
        line.loop = true;
        line.positionCount = 4;
        line.widthMultiplier = .055f;
        line.sharedMaterial = material;
        PositionOutline(line, bounds);
        return line;
    }

    void PositionOutline(LineRenderer line, Bounds bounds)
    {
        for (int i = 0; i < 4; i++)
        {
            float x = i == 0 || i == 3 ? bounds.min.x : bounds.max.x;
            float z = i < 2 ? bounds.min.z : bounds.max.z;
            line.SetPosition(i, new Vector3(x, SurfaceY(new Vector3(x, 0f, z)) + .15f, z));
        }
    }

    public void ResetMachine()
    {
        if (Machine)
        {
            Machine.gameObject.SetActive(false);
            Destroy(Machine.gameObject);
        }
        var machine = Instantiate(excavatorPrefab, inactiveTemplates);
        machine.name = "zx120";
        Machine = machine.transform;
        Tracks = machine.GetComponent<DiffDriveController>();
        if (enableLocalTravel)
        {
            if (LockChassisAndSwing || !Tracks)
                throw new InvalidOperationException("The mobile worksite requires an unlocked chassis and track drive.");
            Tracks.LocalControl = true;
            Tracks.enabled = true;
            Tracks.SetDriveTarget(0, 0);
        }
        // Keep soil contacts, self-collision exclusions, wheel grip and visible linkages.
        // ROS subscribers, manual joint writers and publishers cannot control the training rig.
        foreach (var script in machine.GetComponentsInChildren<MonoBehaviour>(true))
        {
            if (!script) continue;
            if (script is BucketRocks cuttingBucket) cuttingBucket.BindSoil(Soil);
            bool keep = (enableLocalTravel && script == Tracks) ||
                        script is BucketRocks || script is TrackGroundGrip || script is CustomCollisionZX120 ||
                        script is IKFix || script.GetType().Namespace == "UnityEngine.Animations.Rigging";
            if (!keep) script.enabled = false;
        }
        Transform swing = Machine.Find("base_link/body_link");
        Transform boom = swing.Find("boom_link"), arm = boom.Find("arm_link"), bucket = arm.Find("bucket_link");
        Joints[0] = boom.GetComponent<ArticulationBody>();
        Joints[1] = arm.GetComponent<ArticulationBody>();
        Joints[2] = bucket.GetComponent<ArticulationBody>();
        Joints[3] = swing.GetComponent<ArticulationBody>();
        Tip = bucket.Find("bucket_end_link");
        bucketShell = bucket.Find("bucket_inner").GetComponentsInChildren<MeshCollider>(true);
        if (!Tip || bucketShell.Length == 0) throw new InvalidOperationException("Missing ZX120 bucket tip or shell.");
        if (enableLocalTravel) Soil.BindTrainingPayloadBucket(Bucket, bucketShell);
        float[] start = { -46f + initialJointOffset.x, 114f + initialJointOffset.y, 46f + initialJointOffset.z, 0f };
        for (int i = 0; i < Joints.Length; ++i)
        {
            var drive = Joints[i].xDrive;
            if (Joints[i].twistLock == ArticulationDofLock.LimitedMotion)
                start[i] = Mathf.Clamp(start[i], drive.lowerLimit, drive.upperLimit);
            drive.target = start[i];
            drive.targetVelocity = 0;
            Joints[i].xDrive = drive;
        }
        Machine.SetPositionAndRotation(transform.position + new Vector3(0, .08f, 0), Quaternion.Euler(0f, chassisYaw, 0f));
        var root = Machine.Find("base_link").GetComponent<ArticulationBody>();
        if (LockChassisAndSwing) root.immovable = true;
        if (enableLocalTravel)
        {
            root.immovable = false;
            machine.GetComponent<Rigidbody>().isKinematic = false;
        }
        Machine.SetParent(transform, true);
        if (randomizeBoxLayout && LockChassisAndSwing)
        {
            // Fix both physics bodies after the machine has left the inactive template.
            machine.GetComponent<Rigidbody>().isKinematic = true;
            root.immovable = true;
        }
        var offsets = new List<int>();
        var positions = new List<float>();
        root.GetDofStartIndices(offsets);
        root.GetJointPositions(positions);
        int movableJoints = Joints.Length;
        for (int i = 0; i < movableJoints; ++i)
            positions[offsets[Joints[i].index]] = start[i] * Mathf.Deg2Rad;
        root.SetJointPositions(positions);
        if (enableLocalTravel) Rig = BucketPivotArea.BindSoilMap(this);
    }

    void OnDestroy()
    {
        if (ground) Destroy(ground);
    }
}
