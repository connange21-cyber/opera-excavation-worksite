using UnityEngine;
using System.Collections.Generic;
using System;
using GK;
using Unity.Jobs;
using Unity.Collections;
using Unity.Mathematics;
using Unity.Burst;

/// <summary>
/// 各粒子にアタッチしてTerrainとの衝突イベントを通知するユーティリティスクリプト
/// </summary>
public class RockObjectDetector : MonoBehaviour
{

    [Tooltip("衝突イベントを通知する先のマネージャクラス")]
    public SoilParticleSettings manager;
    [Tooltip("Terrainとして扱うGameObject名")]
    public string terrainObjectName = "Terrain";

    public double timecreated { get; private set; } = 0.0;
    public Vector3 pos_last_terrain_collision { get; private set; } = Vector3.zero;  // 最後にTerrainと衝突した位置
    public double last_terrain_collision_time { get; private set; } = double.NegativeInfinity;  // 最後にTerrainと衝突した時刻
    private bool touchingTerrain;
    internal Vector3 trainingSpawn;
    internal Transform trainingBucket;
    internal bool exteriorSpawn;
    internal bool TrainingCarried { get; private set; }
    internal bool WasInTrainingPayload { get; set; }
    public double VolumeM3 { get; internal set; }
    // Material originally removed from the A footprint, including re-excavated deposits.
    internal double CutZoneSourceM3 { get; set; }


    private void Start()
    {
        timecreated = Time.timeAsDouble;

        pos_last_terrain_collision = transform.position;
        last_terrain_collision_time = timecreated;
    }

    private void OnCollisionEnter(Collision collision) => ObserveContact(collision);
    private void OnCollisionStay(Collision collision) => ObserveContact(collision);

    private void ObserveContact(Collision collision)
    {
        if (IsTerrain(collision.gameObject))
        {
            touchingTerrain = true;
            pos_last_terrain_collision = transform.position;
            last_terrain_collision_time = Time.timeAsDouble;
        }
        else if (manager.TrainingActive && !exteriorSpawn && !TrainingCarried)
        {
            var displacement = transform.position - trainingSpawn;
            float r = manager.particleVisualRadius;
            if (displacement.y >= r && displacement.x * displacement.x + displacement.z * displacement.z >= r * r &&
                trainingBucket && collision.collider.transform.IsChildOf(trainingBucket))
                TrainingCarried = true;
        }
    }

    private void OnCollisionExit(Collision collision)
    {
        if (IsTerrain(collision.gameObject)) touchingTerrain = false;
    }

    private bool IsTerrain(GameObject other) =>
        manager.TrainingActive ? other == manager.gameObject : other.name == terrainObjectName;

    private void FixedUpdate()
    {
        var now = Time.timeAsDouble;
        if (manager.TrainingActive)
        {
            // Remember physical entry even when neither a policy nor the HUD reads payload this tick.
            if (!exteriorSpawn && !WasInTrainingPayload && manager.InsideTrainingPayload(transform.position))
                WasInTrainingPayload = true;
            if (touchingTerrain && now - timecreated > 1.5 &&
                GetComponent<Rigidbody>().linearVelocity.sqrMagnitude < 0.0225f)
                manager.OnRockTerrainCollision(gameObject);
            else if (manager.OutsideTrainingTerrain(transform.position))
                manager.DiscardTrainingRock(gameObject);
            return;
        }
        if (now - timecreated > 1.5)
        {
            var rigidbody = GetComponent<Rigidbody>();

            var velocity = rigidbody.linearVelocity.sqrMagnitude;
            if (velocity < 0.2 && Vector3.Distance(transform.position, pos_last_terrain_collision) < 0.1)
            {
                manager.OnRockTerrainCollision(this.gameObject);
            }
        }
        if (this.transform.position.y - pos_last_terrain_collision.y < -1.0)
        {
            manager.OnRockTerrainCollision(this.gameObject);
        }
    }
}

/// <summary>
/// 掘削時の地形変形パラメータの設定
/// </summary>
public partial class SoilParticleSettings : MonoBehaviour
{
    public static SoilParticleSettings instance = null;

    [Tooltip("Terrainとして扱うGameObject名")]
    public string terrainObjectName = "Terrain";

    [Tooltip("バケットとして扱うGameObject名")]
    public string bucketObjectName = "Bucket";

    [Tooltip("掘削時の地形変形を有効にする")]
    public bool enable = true;

    [Tooltip("粒子の見た目の大きさ(m)")]
    public float particleVisualRadius = 0.2f;

    [Tooltip("粒子間力を有効化する粒子間距離(m)")]
    public double partileStickDistance = 0.25;

    [Tooltip("粒子反発力を有効化する粒子間距離(m)")]
    public double partileRepulseDistance = 0.05;

    [Tooltip("粒子間力の強さ")]
    public float stickForce = 30.0f;

    [Tooltip("粒子反発力の強さ")]
    public float repulseForce = 0.0f;

    [Tooltip("バケット内側に粒子を出現させる際の接触点からのオフセット(m)")]
    public float bucketSpawnInset = 0.2f;

    [SerializeField]
    [Tooltip("地面の自然崩壊をシミュレートする際に用いる安息角の大きさ(x,y比)")]
    public Vector2 m_AngleOfRepose = new Vector2(30.0f, 45.0f);

    [SerializeField]
    [Tooltip("地面の自然崩壊をシミュレートする際に用いるノイズの大きさ")]
    public int m_ReposeJitter = 0;

    [Tooltip("heightmapを同期する間隔(秒)")]
    public float syncPeriod = 1.0f;

    [Tooltip("生成する粒子のPefabを設定してください")]
    public GameObject rockPrefab;

    private readonly List<GameObject> rocks = new List<GameObject>();
    private readonly List<GameObject> buckets = new List<GameObject>();
    private float particle_volume;
    private List<Mesh> mesh_patterns;
    private double last_created_time = 0.0;

    private ParticleForceJob job;
    private JobHandle job_handle;
    private bool job_started = false;
    private NativeArray<float3> job_positions;
    private NativeArray<float3> job_stickForces;
    private NativeArray<float3> job_repulseForces;

    private float timeElapsed = 0.0f;

    ComputeShader cs = null;
    int thermalKernelIdx = -1;
    int xRes = -1;
    int yRes = -1;
    RenderTexture heightmapRT0 = null;
    RenderTexture heightmapRT1 = null;
    RenderTexture sedimentRT = null;

    ComputeShader cs2 = null;
    int digKernelIdx = -1;

    private float[,] originalHeights;

    private TerrainTiler tiler = null;
    private TerrainData trainingTerrain;
    private Bounds trainingDig, trainingFill;
    private float trainingGradeY;
    private TerrainBoxVolume cutBox, fillBox;
    private Collider[] payloadShell;
    private readonly float[,] nextTrainingPatch = new float[3, 3];
    // Remember material origin even when a deposit is cut a second time or was dropped outside B.
    private readonly Dictionary<Vector2Int, List<(double bottom, double top, double source, bool carried)>> depositedLayers = new();
    private bool trainingTerrainDirty;
    private double depositedM3;
    private double feeDepositRoundingM3;
    public bool TrainingActive => trainingTerrain != null;
    internal WorksiteFeeSoil Fee { get; set; }
    // Signed m³ relative to the initial heightmap. Positive means progress in that box.
    public double TerrainCutVolume => TrainingActive ? -cutBox.ChangeFromInitial(trainingTerrain, originalHeights) : 0;
    public double TerrainFillVolume => TrainingActive ? fillBox.ChangeFromInitial(trainingTerrain, originalHeights) : 0;
    // Volume above the original flat site grade in A, and the void below that grade in B.
    public double TrainingCutRemainingM3 => TrainingActive ? cutBox.RemainingToGrade(trainingTerrain, originalHeights) : 0;
    public double TrainingFillRemainingM3 => TrainingActive ? fillBox.RemainingToGrade(trainingTerrain, originalHeights) : 0;

    // Write world-axis cells from the zone's minimum X/Z corner, with X varying fastest.
    public void WriteRemainingGridM3(bool cut, int side, float[] values, int offset)
    {
        if (!TrainingActive) throw new InvalidOperationException("Configure the worksite terrain first.");
        if (side < 1 || values == null || offset < 0 || offset + (long)side * side > values.Length)
            throw new ArgumentException("The destination must fit the complete soil grid.");
        (cut ? cutBox : fillBox).WriteGrid(trainingTerrain, originalHeights, side, values, offset);
    }
    public float TrainingDepositedVolume => (float)depositedM3;
    public int TrainingNetDugCount => Mathf.Max(0, TrainingDugCount - returnedToDigCount);
    private int returnedToDigCount;
    public float TrainingParticleVolume => particle_volume;
    public int TrainingDugCount { get; private set; }
    public double TrainingEmittedM3 { get; private set; }
    public double TrainingInsideCutM3 { get; private set; }
    public double TrainingOutsideCutM3 { get; private set; }
    public double TrainingRetainedDumpM3 { get; private set; }
    public double TrainingRetainedCutSourceM3 { get; private set; }

    // Give each height sample its surrounding half-cell on each side. At a box or
    // tile boundary only the overlapping footprint contributes to the volume.
    private sealed class TerrainBoxVolume
    {
        private readonly double[] widthsX, widthsZ;
        private readonly RectInt samples;
        private readonly double bottom, top, heightScale, grade;
        private readonly double minX, maxX, minZ, maxZ;
        private TerrainBoxVolume[] gridCells;
        private readonly bool cut;
        private bool dirty = true;
        private double change, remaining;

        public TerrainBoxVolume(TerrainData terrain, Vector3 origin, Bounds box, float gradeY, bool cut)
            : this(terrain, (double)box.min.x - origin.x, (double)box.max.x - origin.x,
                   (double)box.min.z - origin.z, (double)box.max.z - origin.z,
                   (double)box.min.y - origin.y, (double)box.max.y - origin.y, (double)gradeY - origin.y, cut)
        {
        }

        private TerrainBoxVolume(TerrainData terrain, double minX, double maxX, double minZ, double maxZ,
                                 double bottom, double top, double grade, bool cut)
        {
            if (!double.IsFinite(minX) || !double.IsFinite(maxX) || !double.IsFinite(minZ) ||
                !double.IsFinite(maxZ) || !double.IsFinite(bottom) || !double.IsFinite(top) ||
                maxX <= minX || maxZ <= minZ || top <= bottom)
                throw new ArgumentException("Each training box needs a finite position and positive dimensions.");
            int res = terrain.heightmapResolution;
            Vector3 scale = terrain.heightmapScale;
            this.minX = minX;
            this.maxX = maxX;
            this.minZ = minZ;
            this.maxZ = maxZ;
            widthsX = SampleWidths(minX, maxX, scale.x, res, out int x);
            widthsZ = SampleWidths(minZ, maxZ, scale.z, res, out int z);
            samples = new RectInt(x, z, widthsX.Length, widthsZ.Length);
            this.bottom = bottom;
            this.top = top;
            heightScale = scale.y;
            this.grade = ClipHeight(grade);
            this.cut = cut;
        }

        private static double[] SampleWidths(double min, double max, double spacing, int count, out int first)
        {
            min = Math.Max(0, min);
            max = Math.Min((count - 1) * spacing, max);
            first = 0;
            if (max <= min) return Array.Empty<double>();
            first = Math.Max(0, (int)Math.Floor(min / spacing + 0.5));
            int last = Math.Min(count - 1, (int)Math.Ceiling(max / spacing + 0.5) - 1);
            var widths = new double[last - first + 1];
            for (int i = 0; i < widths.Length; i++)
            {
                double center = (first + i) * spacing;
                widths[i] = Math.Min(max, center + spacing / 2) - Math.Max(min, center - spacing / 2);
            }
            return widths;
        }

        public void MarkChanged(RectInt patch)
        {
            if (!samples.Overlaps(patch)) return;
            dirty = true;
            if (gridCells != null)
                foreach (var cell in gridCells) cell.MarkChanged(patch);
        }

        public double SampleArea(int x, int z) =>
            samples.Contains(new Vector2Int(x, z)) ? widthsX[x - samples.x] * widthsZ[z - samples.y] : 0;

        public double ClipHeight(double height) => Math.Min(top, Math.Max(bottom, height));

        public void Reset()
        {
            change = remaining = 0;
            dirty = true;
            if (gridCells != null)
                foreach (var cell in gridCells) cell.Reset();
        }

        public double ChangeFromInitial(TerrainData terrain, float[,] initial)
        {
            Refresh(terrain, initial);
            return change;
        }

        public double RemainingToGrade(TerrainData terrain, float[,] initial)
        {
            Refresh(terrain, initial);
            return remaining;
        }

        public void WriteGrid(TerrainData terrain, float[,] initial, int side, float[] values, int offset)
        {
            if (gridCells == null || gridCells.Length != side * side)
            {
                gridCells = new TerrainBoxVolume[side * side];
                for (int z = 0; z < side; z++)
                for (int x = 0; x < side; x++)
                {
                    double x0 = minX + (maxX - minX) * x / side;
                    double x1 = minX + (maxX - minX) * (x + 1) / side;
                    double z0 = minZ + (maxZ - minZ) * z / side;
                    double z1 = minZ + (maxZ - minZ) * (z + 1) / side;
                    gridCells[z * side + x] = new TerrainBoxVolume(terrain, x0, x1, z0, z1, bottom, top, grade, cut);
                }
            }
            for (int i = 0; i < gridCells.Length; i++)
                values[offset + i] = (float)gridCells[i].RemainingToGrade(terrain, initial);
        }

        private void Refresh(TerrainData terrain, float[,] initial)
        {
            if (!dirty) return;
            dirty = false;
            if (samples.width == 0 || samples.height == 0) return;
            // Read back the applied (quantized) heightmap. Repeated cuts/deposits
            // at one spot must agree with the current terrain, even after a reversal.
            float[,] current = terrain.GetHeights(samples.x, samples.y, samples.width, samples.height);
            double sum = 0, work = 0;
            for (int z = 0; z < samples.height; z++)
            for (int x = 0; x < samples.width; x++)
            {
                double before = initial[samples.y + z, samples.x + x] * heightScale;
                double after = current[z, x] * heightScale;
                double surface = ClipHeight(after);
                double area = widthsX[x] * widthsZ[z];
                sum += area * (surface - ClipHeight(before));
                work += area * Math.Max(0, cut ? surface - grade : grade - surface);
            }
            change = sum;
            remaining = work;
        }
    }

    internal bool OutsideTrainingTerrain(Vector3 position)
    {
        var local = position - transform.position;
        var size = trainingTerrain.size;
        return local.y < -2f || local.x < 0f || local.x > size.x || local.z < 0f || local.z > size.z;
    }

    // Configure against a runtime terrain after shaping its mound and pit.
    public void ConfigureTraining(Bounds digZone, Bounds fillZone, float? gradeY = null)
    {
        if (GetComponent<TerrainTiler>()) throw new ArgumentException("Use one untiled training terrain.");
        if (TrainingActive) throw new InvalidOperationException("Training terrain already configured.");
        var terrain = GetComponent<Terrain>();
        if (!terrain || !terrain.terrainData) throw new InvalidOperationException("Training requires terrain data.");
        trainingGradeY = gradeY ?? transform.position.y + terrain.terrainData.size.y * .5f;
        if (!float.IsFinite(trainingGradeY)) throw new ArgumentOutOfRangeException(nameof(gradeY));
        SetTrainingBoxes(terrain.terrainData, digZone, fillZone);
        trainingTerrain = terrain.terrainData;
        int res = trainingTerrain.heightmapResolution;
        originalHeights = trainingTerrain.GetHeights(0, 0, res, res);
    }

    private void SetTrainingBoxes(TerrainData data, Bounds digZone, Bounds fillZone)
    {
        if (digZone.Intersects(fillZone)) throw new ArgumentException("Dig and fill zones must be separate.");
        var newCut = new TerrainBoxVolume(data, transform.position, digZone, trainingGradeY, cut: true);
        var newFill = new TerrainBoxVolume(data, transform.position, fillZone, trainingGradeY, cut: false);
        cutBox = newCut;
        fillBox = newFill;
        trainingDig = digZone;
        trainingFill = fillZone;
    }

    internal void RepositionTrainingBoxes(Bounds digZone, Bounds fillZone) =>
        SetTrainingBoxes(trainingTerrain, digZone, fillZone);

    public void ResetTrainingEpisode() => ResetTrainingEpisode(trainingDig, trainingFill);

    public void ResetTrainingEpisode(Bounds digZone, Bounds fillZone, float[,] initialHeights = null)
    {
        if (!TrainingActive) throw new InvalidOperationException("Configure the training terrain before resetting.");
        int res = trainingTerrain.heightmapResolution;
        if (initialHeights != null && (initialHeights.GetLength(0) != res || initialHeights.GetLength(1) != res))
            throw new ArgumentException("The starting heightmap must match the training terrain resolution.", nameof(initialHeights));
        if (!trainingDig.Equals(digZone) || !trainingFill.Equals(fillZone))
            SetTrainingBoxes(trainingTerrain, digZone, fillZone);
        CompleteParticleJob();
        foreach (var rock in rocks)
        {
            rock.SetActive(false);
            Destroy(rock);
        }
        rocks.Clear();
        trainingTerrain.SetHeights(0, 0, initialHeights ?? originalHeights);
        trainingTerrain.SyncHeightmap();
        // Score against the surface Unity actually stored after height quantization.
        if (initialHeights != null) originalHeights = trainingTerrain.GetHeights(0, 0, res, res);
        cutBox.Reset();
        fillBox.Reset();
        BeginTrainingRewardMeasurement();
        trainingTerrainDirty = false;
        TrainingDugCount = returnedToDigCount = 0;
        depositedM3 = 0;
        feeDepositRoundingM3 = 0;
        wedgeColumns.Clear();
        lastFeeGrain = null;
        timeElapsed = 0f;
        last_created_time = Time.timeAsDouble;
    }

    public float TrainingBucketLoad(Bounds worldBucketBounds)
    {
        double volume = 0;
        foreach (var rock in rocks)
            if (worldBucketBounds.Contains(rock.transform.position)) volume += rock.GetComponent<RockObjectDetector>().VolumeM3;
        return (float)volume;
    }

    public void BeginTrainingRewardMeasurement()
    {
        depositedLayers.Clear();
        TrainingEmittedM3 = TrainingInsideCutM3 = TrainingOutsideCutM3 = TrainingRetainedDumpM3 = TrainingRetainedCutSourceM3 = 0;
        foreach (var rock in rocks)
        {
            var detector = rock.GetComponent<RockObjectDetector>();
            detector.WasInTrainingPayload = false;
            detector.CutZoneSourceM3 = 0;
        }
    }

    public void BindTrainingPayloadBucket(Transform bucket, Collider[] shell)
    {
        if (!bucket || shell == null || shell.Length == 0)
            throw new ArgumentException("The training bucket requires its payload hull.");
        foreach (var collider in shell)
            if (!collider || !collider.transform.IsChildOf(bucket) || (collider is MeshCollider mesh && !mesh.convex))
                throw new ArgumentException("The payload hull must consist of convex colliders on the bucket.");
        payloadShell = shell;
    }

    internal bool InsideTrainingPayload(Vector3 position)
    {
        if (payloadShell == null) return false;
        foreach (var collider in payloadShell)
            if (collider.bounds.Contains(position) && (collider.ClosestPoint(position) - position).sqrMagnitude <= 1e-10f)
                return true;
        return false;
    }

    // Snapshot of particles currently inside the oriented hull, including their cut-zone share.
    public float TrainingPayloadM3() => TrainingPayloadM3(out _);

    public float TrainingPayloadM3(out double cutZoneLoadM3)
    {
        double volume = 0;
        cutZoneLoadM3 = 0;
        foreach (var rock in rocks)
        {
            if (!InsideTrainingPayload(rock.transform.position)) continue;
            var detector = rock.GetComponent<RockObjectDetector>();
            if (detector.exteriorSpawn) continue;
            cutZoneLoadM3 += detector.CutZoneSourceM3;
            volume += detector.VolumeM3;
        }
        return (float)volume;
    }

    private void Awake()
    {
        // The interactive demo has one global soil manager. Each training area owns its manager.
        if (!TrainingActive)
        {
            if (instance != null)
            {
                Destroy(gameObject);
                return;
            }
            instance = this;
            DontDestroyOnLoad(gameObject);
        }

        tiler = GetComponent<TerrainTiler>();

        particle_volume = (float)(4.0 / 3.0 * Math.PI * Math.Pow(particleVisualRadius, 3));
        mesh_patterns = CreateParticleMeshes(particleVisualRadius);
        last_created_time = Time.timeAsDouble;
    }

    private void LoadTerrainShaders()
    {
        cs = Instantiate(Resources.Load<ComputeShader>("Thermal"));
        if (cs == null)
        {
            throw new MissingReferenceException("Could not find compute shader for thermal erosion");
        }
        thermalKernelIdx = cs.FindKernel("ThermalErosion");

        cs2 = Instantiate(Resources.Load<ComputeShader>("Dig"));
        if (cs2 == null)
        {
            throw new MissingReferenceException("Could not find compute shader for digging");
        }
        digKernelIdx = cs2.FindKernel("Dig");

    }

    internal static List<Mesh> CreateParticleMeshes(float visualRadius)
    {
        var calc = new ConvexHullCalculator();
        var meshes = new List<Mesh>();
        for (int i = 0; i < 10; i++)
        {
            var verts = new List<Vector3>();
            var tris = new List<int>();
            var normals = new List<Vector3>();
            var points = new List<Vector3>();

            for (int j = 0; j < 100; j++)
            {
                points.Add(UnityEngine.Random.insideUnitSphere * visualRadius);
            }

            calc.GenerateHull(points, true, ref verts, ref tris, ref normals);

            var mesh = new Mesh();
            mesh.SetVertices(verts);
            mesh.SetTriangles(tris, 0);
            mesh.SetNormals(normals);

            meshes.Add(mesh);
        }

        return meshes;
    }

    public void RegisterBucket(GameObject bucket)
    {
        buckets.Add(bucket);
    }

    public void UnregisterBucket(GameObject bucket)
    {
        buckets.Remove(bucket);
    }

    private RockObjectDetector CreateRock(Vector3 point, BucketRocks bucket, Collider exteriorBucket, double volume)
    {
        var rock = Instantiate(rockPrefab, TrainingActive ? transform : null);
        rock.transform.position = point;
        var detector = rock.AddComponent<RockObjectDetector>();
        detector.VolumeM3 = volume;
        if (Fee != null) SetFeeGrainVolume(detector, volume);
        detector.manager = this;
        detector.terrainObjectName = terrainObjectName;
        detector.trainingSpawn = point;
        detector.trainingBucket = bucket.cuttingFrame ? bucket.cuttingFrame : bucket.transform;
        detector.exteriorSpawn = exteriorBucket != null;
        if (exteriorBucket && rock.TryGetComponent<SphereCollider>(out var grain))
        {
            // The bucket hull is convex. Let only exterior grains collide with it.
            grain.includeLayers |= 1 << exteriorBucket.gameObject.layer;
            rock.GetComponent<Rigidbody>().collisionDetectionMode = CollisionDetectionMode.ContinuousSpeculative;
        }
        if (TrainingActive) rock.SetActive(true);
        rock.GetComponent<MeshFilter>().sharedMesh = mesh_patterns[UnityEngine.Random.Range(0, mesh_patterns.Count)];

        rocks.Add(rock);
        return detector;
    }

    public void OnBucketCollision(Collision other, BucketRocks bucket)
    {
        if (!enable || bucket == null)
            return;

        if (Fee != null)
        {
            Fee.ReadContact(other, bucket);
            return;
        }

        if (TrainingActive ? other.gameObject != gameObject : other.gameObject.name != terrainObjectName)
            return;

        var now = Time.timeAsDouble;
        if (now - last_created_time > 0.01)
        {
            for (int i = 0; i < other.contactCount; i++)
            {
                var contact = other.GetContact(i);
                if (!bucket.IsCuttingPoint(contact.point)) continue;
                var terrainPoint = contact.point;
                Collider exteriorBucket = null;
                Vector3 rockSpawnPoint;
                if (bucket.cuttingFrame && !bucket.IsLoadingPoint(terrainPoint))
                {
                    exteriorBucket = contact.thisCollider;
                    if (!TryGetExteriorSpawnPoint(contact, bucket.cuttingFrame, out rockSpawnPoint)) continue;
                }
                else rockSpawnPoint = GetBucketInteriorSpawnPoint(terrainPoint, bucket.transform.position, contact.normal);
                if (!TryExcavate(terrainPoint, rockSpawnPoint, bucket, exteriorBucket)) continue;
                last_created_time = now;
                break;
            }
        }
    }

    private bool TryGetExteriorSpawnPoint(ContactPoint contact, Transform bucketFrame, out Vector3 point)
    {
        point = contact.point;
        var shell = contact.thisCollider;
        if (!shell || contact.otherCollider is not TerrainCollider terrain) return false;

        var away = Vector3.ProjectOnPlane(point - shell.bounds.center, Vector3.up);
        if (away.sqrMagnitude < 1e-5f) away = Vector3.ProjectOnPlane(-bucketFrame.forward, Vector3.up);
        if (away.sqrMagnitude < 1e-5f) away = Vector3.ProjectOnPlane(bucketFrame.right, Vector3.up);
        away.Normalize();

        var data = terrain.terrainData;
        var origin = terrain.transform.position;
        float clearance = particleVisualRadius + .015f;
        for (int step = 1; step <= 8; step++)
        {
            point = contact.point + away * (step * clearance);
            float x = (point.x - origin.x) / data.size.x;
            float z = (point.z - origin.z) / data.size.z;
            if (x < 0f || x > 1f || z < 0f || z > 1f) return false;
            point.y = origin.y + data.GetInterpolatedHeight(x, z) + clearance;
            if ((shell.ClosestPoint(point) - point).sqrMagnitude >= clearance * clearance) return true;
        }
        // Keep the soil in the heightmap if the grain has nowhere to spawn safely.
        return false;
    }

    private Vector3 GetBucketInteriorSpawnPoint(Vector3 contactPoint, Vector3 bucketPosition, Vector3 contactNormal)
    {
        var direction = bucketPosition - contactPoint;
        if (direction.sqrMagnitude < 1e-5f)
        {
            direction = -contactNormal;
        }
        direction.Normalize();
        var inset = Mathf.Max(bucketSpawnInset, 0.0f);
        return contactPoint + direction * inset;
    }

    public void OnBucketTrigger(Collider other, BucketRocks bucket)
    {
        // Triggers have no solved impulse and cannot establish failure of intact FEE soil.
        if (Fee != null) return;
        if (!enable || bucket == null)
            return;

        if (TrainingActive ? other.gameObject != gameObject : other.gameObject.name != terrainObjectName)
            return;

        var now = Time.timeAsDouble;
        if (now - last_created_time > 0.01)
        {
            var point = other.ClosestPointOnBounds(bucket.transform.position);
            if (!bucket.IsCuttingPoint(point)) return;
            if (!TryExcavate(point, point, bucket)) return;
            last_created_time = now;
        }
    }

    private bool TryExcavate(Vector3 terrainPoint, Vector3 spawnPoint, BucketRocks bucket, Collider exteriorBucket = null)
    {
        double cutZoneFraction = 0;
        if (TrainingActive)
        {
            if (!ChangeTrainingPatch(terrainPoint, -particle_volume, false, out _, out cutZoneFraction))
                return false;
            TrainingDugCount++;
            TrainingEmittedM3 += particle_volume;
        }
        else ModifyTerrain(terrainPoint, -particle_volume);
        CreateRock(spawnPoint, bucket, exteriorBucket, particle_volume).CutZoneSourceM3 = particle_volume * cutZoneFraction;
        return true;
    }

    // Each interior heightmap sample represents dx * dz m². Spread each tracked
    // particle over nine samples, preserving volume independently of map scale.
    private bool TryChangeTrainingHeight(Vector3 point, float volume, out bool inFill)
        => ChangeTrainingPatch(point, volume, false, out inFill, out _);

    private bool ChangeTrainingPatch(Vector3 point, float volume, bool dischargedPayload, out bool inFill,
                                     out double cutZoneFraction, double depositedSource = 0)
    {
        inFill = false;
        cutZoneFraction = 0;
        Vector3 spacing = trainingTerrain.heightmapScale;
        Vector3 local = point - transform.position;
        int x = Mathf.RoundToInt(local.x / spacing.x);
        int z = Mathf.RoundToInt(local.z / spacing.z);
        int res = trainingTerrain.heightmapResolution;
        if (x < 2 || x >= res - 2 || z < 2 || z >= res - 2) return false;

        // Include the half-cell footprint of the outermost samples.
        bool InsideXZ(Bounds zone) =>
            transform.position.x + (x - 1.5f) * spacing.x >= zone.min.x &&
            transform.position.x + (x + 1.5f) * spacing.x <= zone.max.x &&
            transform.position.z + (z - 1.5f) * spacing.z >= zone.min.z &&
            transform.position.z + (z + 1.5f) * spacing.z <= zone.max.z;
        inFill = InsideXZ(trainingFill);

        float[,] before = trainingTerrain.GetHeights(x - 1, z - 1, 3, 3);
        double volumePerNormalizedHeight = (double)spacing.x * spacing.z * spacing.y;
        bool feeDeposit = Fee != null && volume > 0;
        double requested = feeDeposit ? volume + feeDepositRoundingM3 : volume;
        if (feeDeposit && requested <= 0) return false;
        float delta = (float)(requested / (9 * volumePerNormalizedHeight));
        for (int row = 0; row < 3; row++)
        for (int col = 0; col < 3; col++)
        {
            float h = before[row, col] + delta;
            if (h > 1f || h < 0f) return false;
            nextTrainingPatch[row, col] = h;
        }
        trainingTerrain.SetHeightsDelayLOD(x - 1, z - 1, nextTrainingPatch);
        var changedSamples = new RectInt(x - 1, z - 1, 3, 3);
        {
            // Read Unity's stored heights. This counts fractional cells at the A/B edges and
            // actual removed material, even when a particle's spawn point is offset from the cut.
            float[,] after = trainingTerrain.GetHeights(x - 1, z - 1, 3, 3);
            if (feeDeposit)
            {
                // Rounding nine identical increments independently can erase a small
                // fragment (or add several height units). Correct the center from actual
                // readback and carry at most the remaining quantization into the next deposit.
                double StoredGain()
                {
                    double gain = 0;
                    for (int r = 0; r < 3; r++)
                    for (int c = 0; c < 3; c++)
                        gain += ((double)after[r,c] - before[r,c]) * volumePerNormalizedHeight;
                    return gain;
                }
                double gain = StoredGain();
                float center = Mathf.Clamp(after[1,1] + (float)((requested-gain) / volumePerNormalizedHeight), before[1,1], 1f);
                if (center != after[1,1])
                {
                    nextTrainingPatch[1,1] = center;
                    trainingTerrain.SetHeightsDelayLOD(x-1, z-1, nextTrainingPatch);
                    after = trainingTerrain.GetHeights(x-1, z-1, 3, 3);
                    gain = StoredGain();
                }
                if (gain <= 0) return false; // Retain the physical fragment until it can be represented.
                feeDepositRoundingM3 = requested - gain;
            }
            double sampleArea = (double)spacing.x * spacing.z;
            double insideCut = 0, outsideCut = 0, originalSource = 0;
            for (int row = 0; row < 3; row++)
            for (int col = 0; col < 3; col++)
            {
                int sx = changedSamples.x + col, sz = changedSamples.y + row;
                double oldHeight = (double)before[row, col] * spacing.y, newHeight = (double)after[row, col] * spacing.y;
                originalSource += AccountColumn(sx, sz, sampleArea, oldHeight, newHeight, depositedSource,
                    dischargedPayload, ref insideCut, ref outsideCut);
            }
            TrainingInsideCutM3 += insideCut;
            TrainingOutsideCutM3 += outsideCut;
            // Normalize by the actual removed volume: stored terrain heights are quantized,
            // while each simulated particle carries exactly particle_volume cubic metres.
            double removed = insideCut + outsideCut;
            if (removed > 0) cutZoneFraction = Math.Clamp(originalSource / removed, 0, 1);
        }
        cutBox.MarkChanged(changedSamples);
        fillBox.MarkChanged(changedSamples);
        trainingTerrainDirty = true;
        return true;
    }

    private double AccountColumn(int x, int z, double area, double before, double after, double source, bool carried,
                                 ref double insideCut, ref double outsideCut)
    {
        if (after == before) return 0;
        double insideArea = cutBox.SampleArea(x, z);
        if (after < before)
        {
            insideCut += (before - after) * insideArea;
            outsideCut += (before - after) * Math.Max(0, area - insideArea);
        }
        return area * TrackDepositedLayer(new Vector2Int(x, z), fillBox.SampleArea(x, z),
            before, after, insideArea / area, source, carried);
    }

    // Return the thickness of A-origin soil removed from this column. Fractions preserve mixed edge cells.
    private double TrackDepositedLayer(Vector2Int cell, double fillArea, double before, double after,
                                      double nativeFraction, double source, bool carried)
    {
        depositedLayers.TryGetValue(cell, out var layers);
        if (after > before)
        {
            if (layers == null)
                depositedLayers[cell] = layers = new List<(double, double, double, bool)>();
            if (layers.Count > 0 && layers[^1].top == before && layers[^1].source == source && layers[^1].carried == carried)
                layers[^1] = (layers[^1].bottom, after, source, carried);
            else
                layers.Add((before, after, source, carried));
            if (carried)
            {
                double gain = (fillBox.ClipHeight(after) - fillBox.ClipHeight(before)) * fillArea;
                TrainingRetainedDumpM3 += gain;
                TrainingRetainedCutSourceM3 += gain * source;
            }
            return 0;
        }
        double originThickness = (before - after) * nativeFraction;
        if (after < before && layers != null)
        {
            while (layers.Count > 0)
            {
                var layer = layers[^1];
                if (layer.top <= after) break;
                double bottom = Math.Max(layer.bottom, after);
                double top = Math.Min(before, layer.top);
                if (top > bottom)
                {
                    originThickness += (top - bottom) * (layer.source - nativeFraction);
                    if (layer.carried)
                    {
                        double loss = (fillBox.ClipHeight(top) - fillBox.ClipHeight(bottom)) * fillArea;
                        TrainingRetainedDumpM3 -= loss;
                        TrainingRetainedCutSourceM3 -= loss * layer.source;
                    }
                }
                if (layer.bottom < after)
                {
                    layers[^1] = (layer.bottom, after, layer.source, layer.carried);
                    break;
                }
                layers.RemoveAt(layers.Count - 1);
            }
            if (layers.Count == 0) depositedLayers.Remove(cell);
            TrainingRetainedDumpM3 = Math.Max(0, TrainingRetainedDumpM3);
            TrainingRetainedCutSourceM3 = Math.Max(0, TrainingRetainedCutSourceM3);
        }
        return originThickness;
    }

    internal void DiscardTrainingRock(GameObject rock)
    {
        if (!rocks.Remove(rock)) return;
        rock.SetActive(false);
        Destroy(rock);
    }

    public void OnRockTerrainCollision(GameObject rock)
    {
        if (TrainingActive && !rocks.Contains(rock)) return;
        // bucketとの距離が2m以上離れている場合のみ地形に粒子を回収する
        foreach(var bucket in buckets)
        {
            var dist = Vector3.Distance(bucket.transform.position, rock.transform.position);
            if (dist < 2.0) {
                return;
            }
        }
        if (TrainingActive)
        {
            Vector3 point = rock.transform.position;
            var detector = rock.GetComponent<RockObjectDetector>();
            bool dischargedPayload = detector.WasInTrainingPayload && !InsideTrainingPayload(point);
            double source = Math.Clamp(detector.CutZoneSourceM3 / detector.VolumeM3, 0, 1);
            if (ChangeTrainingPatch(point, (float)detector.VolumeM3, dischargedPayload, out bool inFill, out _, source))
            {
                if (trainingDig.Contains(point)) returnedToDigCount++;
                if (inFill && detector.TrainingCarried) depositedM3 += detector.VolumeM3;
                DiscardTrainingRock(rock);
            }
            else if (Fee == null) DiscardTrainingRock(rock);
            return;
        }
        ModifyTerrain(rock.transform.position, particle_volume);
        Destroy(rock);
        rocks.Remove(rock);
    }

    [BurstCompile]
    internal struct ParticleForceJob : IJobParallelFor
    {
        [ReadOnly]
        public float particleStickDistance;
        [ReadOnly]
        public float particleRepulseDistance;
        [ReadOnly]
        public NativeArray<float3> positions;
        [WriteOnly]
        public NativeArray<float3> stickForces;
        [WriteOnly]
        public NativeArray<float3> repulseForces;

        public void Execute(int index)
        {
            var rock1 = positions[index];
            var stickvector = new float3(0, 0, 0);
            var repulvector = new float3(0, 0, 0);
            for (var j = 0; j < positions.Length; j++)
            {
                var rock2 = positions[j];
                float dist = math.distance(rock1, rock2);
                if (dist < particleRepulseDistance)
                {
                    repulvector += rock1 - rock2;
                }
                else if (dist < particleStickDistance)
                {
                    stickvector += rock1 - rock2;
                }
            }
            stickForces[index] = math.normalize(stickvector);
            repulseForces[index] = math.normalize(repulvector);
        }
    }

    internal static void ApplyParticleForce(Rigidbody body, float3 stick, float3 repulse, float stickStrength, float repulseStrength)
    {
        if (!float.IsNaN(repulse.x))
        {
            body.AddForce(repulse * repulseStrength);
        }
        else if (!float.IsNaN(stick.x))
        {
            body.AddForce(-stick * stickStrength);
        }
    }

    private void CompleteParticleJob()
    {
        if (job_started)
        {
            job_handle.Complete();
            job_positions.Dispose();
            job_stickForces.Dispose();
            job_repulseForces.Dispose();
            job_started = false;
        }
    }

    private void OnDestroy()
    {
        CompleteParticleJob();
        if (mesh_patterns != null)
            foreach (var mesh in mesh_patterns) Destroy(mesh);
        if (instance == this) instance = null;
    }

    // Update is called once per frame
    void UpdateStickForce()
    {
        if (job_started)
        {
            job_handle.Complete();
            if (rocks.Count == job.stickForces.Length && rocks.Count == job.repulseForces.Length)
            {
                for (var i = 0; i < rocks.Count; i++)
                {
                    var rock1 = rocks[i];
                    float fraction = Fee == null ? 1f : Mathf.Min(1f, (float)(rock1.GetComponent<RockObjectDetector>().VolumeM3 / particle_volume));
                    ApplyParticleForce(rock1.GetComponent<Rigidbody>(), job.stickForces[i], job.repulseForces[i],
                        stickForce * fraction, repulseForce * fraction);
                }
            }
            job_positions.Dispose();
            job_stickForces.Dispose();
            job_repulseForces.Dispose();
        }

        job_positions = new NativeArray<float3>(rocks.Count, Allocator.Persistent);
        job_stickForces = new NativeArray<float3>(rocks.Count, Allocator.Persistent);
        job_repulseForces = new NativeArray<float3>(rocks.Count, Allocator.Persistent);

        for (var i = 0; i < rocks.Count; i++)
        {
            var rock1 = rocks[i];
            job_positions[i] = rock1.transform.position;
        }

        job = new ParticleForceJob();
        job.particleStickDistance = (float)partileStickDistance;
        job.particleRepulseDistance = (float)partileRepulseDistance;
        job.positions = job_positions;
        job.stickForces = job_stickForces;
        job.repulseForces = job_repulseForces;

        job_handle = job.Schedule(job_positions.Length, 1);
        job_started = true;
    }

    private void Start()
    {
        if (instance != this || TrainingActive) return;
        LoadTerrainShaders();
        var terrainData = gameObject.GetComponent<Terrain>().terrainData;

        originalHeights = terrainData.GetHeights(0, 0, terrainData.heightmapResolution, terrainData.heightmapResolution);

        var terrainTexture = terrainData.heightmapTexture;
        var terrainScale = terrainData.size;

        xRes = terrainTexture.width;
        yRes = terrainTexture.height;

        var texelSize = new Vector2(terrainScale.x / xRes,
                                    terrainScale.z / yRes);

        heightmapRT0 = new RenderTexture(xRes, yRes, 0, RenderTextureFormat.RFloat, RenderTextureReadWrite.Linear);
        heightmapRT0.enableRandomWrite = true;
        heightmapRT0.filterMode = FilterMode.Point;
        heightmapRT1 = new RenderTexture(xRes, yRes, 0, RenderTextureFormat.RFloat, RenderTextureReadWrite.Linear);
        heightmapRT1.enableRandomWrite = true;
        heightmapRT1.filterMode = FilterMode.Point;
        sedimentRT = new RenderTexture(xRes, yRes, 0, RenderTextureFormat.RFloat, RenderTextureReadWrite.Linear);
        sedimentRT.enableRandomWrite = true;
        sedimentRT.filterMode = FilterMode.Point;

        UnityEngine.Graphics.Blit(terrainTexture, heightmapRT0);
        UnityEngine.Graphics.Blit(terrainTexture, heightmapRT1);
        UnityEngine.Graphics.Blit(Texture2D.blackTexture, sedimentRT);

        float dx = (float)texelSize.x;
        float dy = (float)texelSize.y;
        float dxdy = Mathf.Sqrt(dx * dx + dy * dy);

        cs.SetFloat("dt", Time.fixedDeltaTime);
        cs.SetFloat("InvDiagMag", 1.0f / dxdy);
        cs.SetVector("dxdy", new Vector4(dx, dy, 1.0f / dx, 1.0f / dy));
        cs.SetVector("terrainDim", new Vector4(terrainScale.x, terrainScale.y, terrainScale.z));
        cs.SetVector("texDim", new Vector4((float)xRes, (float)yRes, 0.0f, 0.0f));
        cs.SetTexture(thermalKernelIdx, "Sediment", sedimentRT);

        timeElapsed = 0.0f;
    }

    void OnApplicationQuit()
    {
        if (heightmapRT0 != null) heightmapRT0.Release();
        if (heightmapRT1 != null) heightmapRT1.Release();
        if (sedimentRT != null) sedimentRT.Release();
        if (originalHeights != null)
            gameObject.GetComponent<Terrain>().terrainData.SetHeights(0, 0, originalHeights);
    }

    public void ModifyTerrain(Vector3 point, float diff)
    {
        if (!enable)
            return;

        RenderTexture prevRT = RenderTexture.active;

        var terrainData = GetComponent<Terrain>().terrainData;
        Vector3 relpos = (point - transform.position);
        var posXInTerrain = Mathf.Clamp(Mathf.RoundToInt(relpos.x / terrainData.size.x * (xRes - 1)), 0, xRes - 1);
        var posYInTerrain = Mathf.Clamp(Mathf.RoundToInt(relpos.z / terrainData.size.z * (yRes - 1)), 0, yRes - 1);

        cs2.SetTexture(digKernelIdx, "heightmap", heightmapRT0);
        cs2.SetFloat("diff", diff);
        cs2.SetVector("pos", new Vector2(posXInTerrain, posYInTerrain));

        cs2.Dispatch(digKernelIdx, 1, 1, 1);

        RenderTexture.active = heightmapRT0;

        RectInt rect = new RectInt(posXInTerrain - 10, posYInTerrain - 10, 20, 20);
        rect = ClampRectToBounds(rect, xRes, yRes);
        if (rect.width <= 0 || rect.height <= 0)
        {
            RenderTexture.active = prevRT;
            return;
        }
        if (!tiler) {
            terrainData.CopyActiveRenderTextureToHeightmap(rect, rect.min, TerrainHeightmapSyncControl.None);
        } else {
            CopyActiveRenderTextureToHeightmapTiled(rect, point);
        }

        RenderTexture.active = prevRT;
    }

    void DrawDebugRect(RectInt rect, Transform t, Vector3 terrainDatasize, Color color, float duration) {
        var x = rect.x * terrainDatasize.x / xRes + t.position.x;
        var y = rect.y * terrainDatasize.z / yRes + t.position.z;
        var width = rect.width * terrainDatasize.x / xRes;
        var height = rect.height * terrainDatasize.z / yRes;
        var pt1 = new Vector3(x, 0, y);
        var pt2 = new Vector3(x + width, 0, y);
        var pt3 = new Vector3(x + width, 0, y + height);
        var pt4 = new Vector3(x, 0, y + height);
        Debug.DrawLine(pt1, pt2, color, duration, false);
        Debug.DrawLine(pt2, pt3, color, duration, false);
        Debug.DrawLine(pt3, pt4, color, duration, false);
        Debug.DrawLine(pt4, pt1, color, duration, false);
    }

    void CopyActiveRenderTextureToHeightmapTiled(RectInt rect, Vector3 point) {
        var terrainData = gameObject.GetComponent<Terrain>().terrainData;
        foreach (var t in tiler.terrains) {
            var terrainData2 = t.GetComponent<Terrain>().terrainData;
            Vector3 tileRel = t.transform.position - transform.position;
            var tileStartX = Mathf.RoundToInt(tileRel.x / terrainData.size.x * (xRes - 1));
            var tileStartY = Mathf.RoundToInt(tileRel.z / terrainData.size.z * (yRes - 1));
            RectInt rect2 = new RectInt(rect.x - tileStartX, rect.y - tileStartY, rect.width, rect.height);
            //DrawDebugRect(rect2, t.transform, terrainData.size, UnityEngine.Color.green, syncPeriod);
            try {
                var tileBounds = new RectInt(0, 0, terrainData2.heightmapResolution, terrainData2.heightmapResolution);
                var rect2Clamped = IntersectRect(rect2, tileBounds);
                if (rect2Clamped.width <= 0 || rect2Clamped.height <= 0)
                    continue;
                int dx = rect2Clamped.x - rect2.x;
                int dy = rect2Clamped.y - rect2.y;
                var rect1 = new RectInt(rect.x + dx, rect.y + dy, rect2Clamped.width, rect2Clamped.height);
                terrainData2.CopyActiveRenderTextureToHeightmap(rect1, rect2Clamped.min, TerrainHeightmapSyncControl.None);
                //var rect3 = new RectInt();
                //rect3.x = rect2.x;
                //rect3.y = rect2.y;
                //rect3.width = rect1.width;
                //rect3.height = rect1.height;
                //DrawDebugRect(rect3, t.transform, terrainData.size, UnityEngine.Color.red, syncPeriod);
            } catch (Exception e) {
                //Debug.LogException(e);
                //Debug.Log(rect2 + " " + rect);
            }
        }
    }

    private static RectInt ClampRectToBounds(RectInt rect, int width, int height)
    {
        int xMin = Mathf.Max(rect.x, 0);
        int yMin = Mathf.Max(rect.y, 0);
        int xMax = Mathf.Min(rect.x + rect.width, width);
        int yMax = Mathf.Min(rect.y + rect.height, height);
        int w = xMax - xMin;
        int h = yMax - yMin;
        if (w <= 0 || h <= 0)
            return new RectInt(0, 0, 0, 0);
        return new RectInt(xMin, yMin, w, h);
    }

    private static RectInt IntersectRect(RectInt a, RectInt b)
    {
        int xMin = Mathf.Max(a.x, b.x);
        int yMin = Mathf.Max(a.y, b.y);
        int xMax = Mathf.Min(a.x + a.width, b.x + b.width);
        int yMax = Mathf.Min(a.y + a.height, b.y + b.height);
        int w = xMax - xMin;
        int h = yMax - yMin;
        if (w <= 0 || h <= 0)
            return new RectInt(0, 0, 0, 0);
        return new RectInt(xMin, yMin, w, h);
    }

    // Part of this code is from:
    //  com.unity.terrain-tools/Editor/TerrainTools/Erosion/ThermalEroder.cs
    void FixedUpdate()
    {
        timeElapsed += Time.fixedDeltaTime;

        if (!enable)
            return;

        if (!TrainingActive || rocks.Count > 0) UpdateStickForce();
        else if (job_started) CompleteParticleJob();

        if (TrainingActive)
        {
            if (trainingTerrainDirty)
            {
                trainingTerrain.SyncHeightmap();
                trainingTerrainDirty = false;
            }
            return;
        }

        var terrainData = gameObject.GetComponent<Terrain>().terrainData;

        RenderTexture prevRT = RenderTexture.active;

        cs.SetTexture(thermalKernelIdx, "TerrainHeightPrev", heightmapRT0);
        cs.SetTexture(thermalKernelIdx, "TerrainHeight", heightmapRT1);

        Vector2 jitteredTau = m_AngleOfRepose + new Vector2(0.9f * (float)m_ReposeJitter * (UnityEngine.Random.value - 0.5f), 0.9f * (float)m_ReposeJitter * (UnityEngine.Random.value - 0.5f));
        jitteredTau.x = Mathf.Clamp(jitteredTau.x, 0.0f, 89.9f);
        jitteredTau.y = Mathf.Clamp(jitteredTau.y, 0.0f, 89.9f);
        Vector2 m = new Vector2(Mathf.Tan(jitteredTau.x * Mathf.Deg2Rad), Mathf.Tan(jitteredTau.y * Mathf.Deg2Rad));
        cs.SetVector("angleOfRepose", new Vector4(m.x, m.y, 0.0f, 0.0f));

        cs.Dispatch(thermalKernelIdx, xRes / 32, yRes / 32, 1);

        if (timeElapsed >= syncPeriod)
        {
            //Debug.Log("SoilParticle sync.");

            RenderTexture.active = heightmapRT1;

            foreach (var robot in GameObject.FindGameObjectsWithTag("robot"))
            {
                if (robot.activeInHierarchy)
                {
                    Component base_link = null;
                    try
                    {
                        var childs = new List<Component>(robot.GetComponentsInChildren(typeof(Component)));
                        base_link = childs.Find(c => c.name == "base_link");
                    }
                    catch (ArgumentNullException e)
                    {
                        base_link = robot.GetComponent(typeof(Component));
                    }

                    Vector3 relpos = base_link.transform.position - gameObject.transform.position;
                    var posXInTerrain = (int)(relpos.x / terrainData.size.x * xRes);
                    var posYInTerrain = (int)(relpos.z / terrainData.size.z * yRes);
                    RectInt rect = new RectInt(posXInTerrain - 30, posYInTerrain - 30, 60, 60);
                    if (!tiler) {
                        terrainData.CopyActiveRenderTextureToHeightmap(rect, rect.min, TerrainHeightmapSyncControl.None);
                    } else {
                        // in case if the terrain is tiled
                        CopyActiveRenderTextureToHeightmapTiled(rect, base_link.transform.position);
                    }
                }
            }

            timeElapsed = 0.0f;
        }

        if (!tiler) {
            terrainData.SyncHeightmap();
        } else {
            foreach (var t in tiler.terrains) {
                t.GetComponent<Terrain>().terrainData.SyncHeightmap();
            }
        }

        // swap
        var temp = heightmapRT0;
        heightmapRT0 = heightmapRT1;
        heightmapRT1 = temp;

        RenderTexture.active = prevRT;
    }
}
