using System;
using System.Collections.Generic;
using Unity.Collections;
using Unity.Jobs;
using Unity.Mathematics;
using UnityEngine;
using Random = UnityEngine.Random;

public enum ZX120GrainColliderMode { SameAsParticle, FixedRadius }

/// <summary>Excavation grains in a confined specimen, without terrain deposition.</summary>
public sealed class ZX120ShearSpecimen : MonoBehaviour
{
    [Tooltip("Inactive copy of the configured RockPrefab instance from SimpleScene.")]
    public GameObject rockTemplate;
    [Min(0.001f)] public float minParticleRadiusM = 0.01f;
    [Min(0.001f)] public float maxParticleRadiusM = 0.1f;
    public ZX120GrainColliderMode colliderMode;
    public bool compactPacking = true;
    [Min(0.001f)] public float fixedColliderRadiusM = 0.1f;
    [Min(0)] public float stickDistance = 0.3f;
    [Min(0)] public float repulseDistance = 0.05f;
    [Min(0)] public float repulseForce;

    public int Count => grains.Count;
    public float TopY { get; private set; }
    public float MinParticleRadiusM { get; private set; }
    public float MaxParticleRadiusM { get; private set; }
    public float MinColliderRadiusM { get; private set; }
    public float MaxColliderRadiusM { get; private set; }
    public float MinGrainMassKg { get; private set; }
    public float TotalMassKg { get; private set; }
    public float ColliderSolidVolumeM3 { get; private set; }
    public float InteractionFraction { get; set; } = 1f;
    public IReadOnlyList<GrainSize> Sizes => sizes;

    public readonly struct GrainSize
    {
        public readonly float ParticleRadiusM, ColliderRadiusM, MassKg;
        internal GrainSize(float particleRadius, float colliderRadius, float mass)
        {
            ParticleRadiusM = particleRadius; ColliderRadiusM = colliderRadius; MassKg = mass;
        }
    }

    readonly List<Rigidbody> grains = new List<Rigidbody>();
    readonly List<GrainSize> sizes = new List<GrainSize>();
    const int MaxGrains = 2000;
    List<Mesh> meshes;
    NativeArray<float3> positions;
    NativeArray<float3> stick;
    NativeArray<float3> repulse;
    JobHandle handle;
    bool pending;
    float stickForce;

    public bool Contains(Rigidbody body) => body && body.transform.parent == transform;

    public bool AllGrainsInside(float upperDisplacementM, float widthX, float depthZ, float topLimitM)
    {
        const float tolerance = 0.005f;
        float minX = -widthX / 2 + Mathf.Min(0, upperDisplacementM) - tolerance;
        float maxX = widthX / 2 + Mathf.Max(0, upperDisplacementM) + tolerance;
        float maxZ = depthZ / 2 + tolerance;
        foreach (var grain in grains)
        {
            if (!grain) return false;
            Vector3 p = grain.position;
            if (!(p.x >= minX && p.x <= maxX && Mathf.Abs(p.z) <= maxZ &&
                  p.y >= -tolerance && p.y <= topLimitM + tolerance)) return false;
        }
        return Count > 0;
    }

    public void Fill(Vector3 floorCenter, float widthX, float depthZ, int layers, int seed, float stickForceN)
    {
        if (!rockTemplate || !rockTemplate.GetComponent<Rigidbody>() || !rockTemplate.GetComponent<SphereCollider>() ||
            !rockTemplate.GetComponent<MeshFilter>())
            throw new InvalidOperationException("Assign the configured RockPrefab scene instance to the direct shear specimen.");
        var templateCollider = rockTemplate.GetComponent<SphereCollider>();
        float referenceRadius = templateCollider.radius * Mathf.Max(Mathf.Abs(rockTemplate.transform.lossyScale.x),
            Mathf.Abs(rockTemplate.transform.lossyScale.y), Mathf.Abs(rockTemplate.transform.lossyScale.z));
        float referenceMass = rockTemplate.GetComponent<Rigidbody>().mass;
        bool fixedSize = colliderMode == ZX120GrainColliderMode.FixedRadius;
        float small = fixedSize ? fixedColliderRadiusM : minParticleRadiusM;
        float large = fixedSize ? fixedColliderRadiusM : maxParticleRadiusM;
        if (!(minParticleRadiusM > 0 && maxParticleRadiusM >= minParticleRadiusM &&
            float.IsFinite(maxParticleRadiusM) && small > 0 && large > 0 && float.IsFinite(large) &&
            referenceMass > 0 && referenceRadius > 0 && layers > 0))
            throw new ArgumentException("Check particle and collider radii: all radii must be positive and min must not exceed max.");
        if (!(Mathf.Min(widthX, depthZ) > 2.06f * large))
            throw new ArgumentException("The largest collision sphere does not fit inside the shear box.");
        if (!float.IsFinite(stickForceN) || stickForceN < 0) throw new ArgumentOutOfRangeException(nameof(stickForceN));

        Clear();
        stickForce = stickForceN;
        var previousRandom = Random.state;
        try
        {
            Random.InitState(seed);
            meshes = SoilParticleSettings.CreateParticleMeshes(1f);
            var rng = new System.Random(seed);
            // Leave headroom for platen rise as the boxes shear past each other.
            float height = compactPacking ? 0.78f * ZX120DirectShearApparatus.WallTopM
                : referenceRadius * (2.03f + (layers - 1) * 2.06f * Mathf.Sqrt(2f / 3f));
            if (compactPacking && 2.01f * large > height)
                throw new ArgumentException("The largest collision sphere is taller than the compact specimen.");
            List<Vector3> centers;
            float[] visible;
            if (small == large)
            {
                centers = EqualSphereCenters(large, widthX, depthZ, height, compactPacking);
                visible = SampleRadii(centers.Count, rng);
            }
            else
            {
                // The cube moment of a count-uniform radius law determines the
                // number of grains for a comparable volume of solids.
                double meanR3 = ((double)small + large) * ((double)small * small + (double)large * large) / 4;
                double desired = (compactPacking ? 0.57 : 0.45) * widthX * depthZ * height / (4 * Math.PI / 3 * meanR3);
                CheckCount(desired);
                int count = Math.Max(1, (int)Math.Round(desired));
                do
                {
                    visible = SampleRadii(count, rng);
                    centers = compactPacking ? TryDenseSphereCenters(visible, widthX, depthZ, height, large, rng)
                        : MixedSphereCenters(visible, widthX, depthZ, large, rng);
                    // Fewer large, nearly equal spheres fit against the flat boundaries.
                    // Resample the full specified size distribution on each retry.
                    count = (int)(count * 0.96);
                } while (centers == null && count >= Math.Max(1, 0.75 * desired));
                if (centers == null && small >= 0.75f * large)
                {
                    // A shallow box of similarly sized large spheres can jam. Sites
                    // spaced for the largest sphere give every sampled grain room.
                    centers = EqualSphereCenters(large, widthX, depthZ, height, true);
                    visible = SampleRadii(centers.Count, rng);
                }
                if (centers == null)
                    throw new ArgumentException("This size distribution could not be compacted without overlapping grains. Choose Original packing or a different radius range.");
            }
            for (int i = 0; i < visible.Length; ++i)
            {
                float r = visible[i];
                float collisionRadius = fixedSize ? fixedColliderRadiusM : r;
                float ratio = r / referenceRadius;
                float mass = referenceMass * ratio * ratio * ratio;
                if (!(mass > 0) || !float.IsFinite(mass))
                    throw new ArgumentException("The selected particle radius gives a mass outside the physics engine range.");
                var grain = Instantiate(rockTemplate, floorCenter + centers[i], rockTemplate.transform.rotation, transform);
                var body = grain.GetComponent<Rigidbody>();
                grains.Add(body);
                // World-space hull radius equals r; the physics sphere is sized independently.
                grain.transform.localScale = Vector3.one * r;
                grain.GetComponent<MeshFilter>().sharedMesh = meshes[rng.Next(meshes.Count)];
                var collider = grain.GetComponent<SphereCollider>();
                collider.radius = collisionRadius / r;
                collider.contactOffset = templateCollider.contactOffset * Mathf.Min(1f, collisionRadius / referenceRadius);
                body.mass = mass;
                body.collisionDetectionMode = CollisionDetectionMode.ContinuousDynamic;
                grain.SetActive(true);
                sizes.Add(new GrainSize(r, collisionRadius, body.mass));
                ColliderSolidVolumeM3 += (4f * Mathf.PI / 3f) * collisionRadius * collisionRadius * collisionRadius;
                TotalMassKg += body.mass;
                MinGrainMassKg = i == 0 ? body.mass : Mathf.Min(MinGrainMassKg, body.mass);
                MinParticleRadiusM = i == 0 ? r : Mathf.Min(MinParticleRadiusM, r);
                MaxParticleRadiusM = Mathf.Max(MaxParticleRadiusM, r);
                MinColliderRadiusM = i == 0 ? collisionRadius : Mathf.Min(MinColliderRadiusM, collisionRadius);
                MaxColliderRadiusM = Mathf.Max(MaxColliderRadiusM, collisionRadius);
                TopY = Mathf.Max(TopY, grain.transform.position.y + collisionRadius);
            }
            positions = new NativeArray<float3>(Count, Allocator.Persistent);
            stick = new NativeArray<float3>(Count, Allocator.Persistent);
            repulse = new NativeArray<float3>(Count, Allocator.Persistent);
        }
        catch
        {
            Clear();
            throw;
        }
        finally
        {
            Random.state = previousRandom;
        }
    }

    static void CheckCount(double count)
    {
        if (count > MaxGrains)
            throw new ArgumentException($"These collision radii require more than {MaxGrains} grains to fill the box. Increase the collision radius or the particle-size range.");
    }

    float[] SampleRadii(int count, System.Random rng)
    {
        // One uniform draw per equal-width interval, then shuffle the sizes so
        // every depth receives a mixture and the count distribution is reproducible.
        var radii = new float[count];
        for (int i = 0; i < count; ++i)
            radii[i] = Mathf.Lerp(minParticleRadiusM, maxParticleRadiusM, (float)((i + rng.NextDouble()) / count));
        for (int i = count - 1; i > 0; --i)
        {
            int j = rng.Next(i + 1);
            (radii[i], radii[j]) = (radii[j], radii[i]);
        }
        return radii;
    }

    static List<Vector3> EqualSphereCenters(float r, float width, float depth, float height, bool compact)
    {
        var centers = new List<Vector3>();
        float pitch = (compact ? 2.01f : 2.06f) * r;
        float rowPitch = Mathf.Sqrt(3f) / 2 * pitch;
        float layerPitch = Mathf.Sqrt(2f / 3f) * pitch;
        float margin = pitch * 0.5f;
        float edgeX = width / 2 - margin, edgeZ = depth / 2 - margin;
        int layers = compact ? 1 + Mathf.FloorToInt((height - pitch) / layerPitch)
            : Mathf.Max(1, 1 + Mathf.RoundToInt((height - 2.03f * r) / layerPitch));
        for (int layer = 0; layer < layers; ++layer)
        {
            float y = margin + layer * layerPitch;
            float z0 = -edgeZ + (layer % 2) * rowPitch / 3;
            for (int row = 0; z0 + row * rowPitch <= edgeZ; ++row)
                for (float x = -edgeX + ((row + layer) % 2) * pitch / 2; x <= edgeX; x += pitch)
                {
                    CheckCount(centers.Count + 1);
                    centers.Add(new Vector3(x, y, z0 + row * rowPitch) + Random.insideUnitSphere * (r * (compact ? 0.002f : 0.01f)));
                }
        }
        return centers;
    }

    // Place the sampled sizes throughout the bed. Project pairs apart inside a bounded
    // volume until the true spheres have no intersections; no forces act on the live trial here.
    static List<Vector3> TryDenseSphereCenters(float[] radii, float width, float depth, float height, float largest, System.Random rng)
    {
        var points = new Vector3[radii.Length];
        var box = new Vector3(width, height, depth);
        for (int i = 0; i < points.Length; ++i)
        {
            float r = radii[i];
            points[i] = new Vector3(r + (float)rng.NextDouble() * (width - 2 * r),
                r + (float)rng.NextDouble() * (height - 2 * r), r + (float)rng.NextDouble() * (depth - 2 * r));
        }
        float cell = largest * 2.02f;
        int nx = Mathf.CeilToInt(width / cell) + 2, ny = Mathf.CeilToInt(height / cell) + 2;
        int nz = Mathf.CeilToInt(depth / cell) + 2;
        var heads = new int[nx * ny * nz];
        var next = new int[points.Length];
        for (int pass = 0; pass < 900; ++pass)
        {
            Array.Fill(heads, -1);
            float penetration = 0;
            for (int i = 0; i < points.Length; ++i)
            {
                float r = radii[i];
                Vector3 p = points[i];
                int ix = 1 + (int)(p.x / cell), iy = 1 + (int)(p.y / cell), iz = 1 + (int)(p.z / cell);
                int bucket = ix + nx * (iy + ny * iz);
                for (int dz = -1; dz <= 1; ++dz)
                    for (int dy = -1; dy <= 1; ++dy)
                        for (int dx = -1; dx <= 1; ++dx)
                            for (int j = heads[bucket + dx + nx * (dy + ny * dz)]; j >= 0; j = next[j])
                            {
                                Vector3 delta = p - points[j];
                                float span = r + radii[j], dist2 = delta.sqrMagnitude;
                                float outer = span * 1.004f;
                                if (dist2 >= outer * outer) continue;
                                float dist = Mathf.Sqrt(dist2);
                                penetration = Mathf.Max(penetration, span - dist);
                                Vector3 normal = dist > 0 ? delta / dist : Vector3.right;
                                Vector3 correction = (1.55f * (outer - dist)) * normal;
                                float share = radii[j] / span;
                                p += share * correction;
                                points[j] = InsideBox(points[j] - (1f - share) * correction, radii[j], box);
                            }
                points[i] = InsideBox(p, r, box);
                next[i] = heads[bucket];
                heads[bucket] = i;
            }
            // Validate actual positions after the last projection, including pairs
            // which moved to another grid cell during this sweep.
            if (penetration < 0.0002f && AllSeparated(points, radii))
            {
                Vector3 origin = new Vector3(width / 2f, 0, depth / 2f);
                for (int i = 0; i < points.Length; ++i) points[i] -= origin;
                return new List<Vector3>(points);
            }
        }
        return null;
    }

    static Vector3 InsideBox(Vector3 p, float r, Vector3 box) => new Vector3(
        Mathf.Clamp(p.x, r, box.x - r), Mathf.Clamp(p.y, r, box.y - r), Mathf.Clamp(p.z, r, box.z - r));

    static bool AllSeparated(Vector3[] points, float[] radii)
    {
        for (int i = 1; i < points.Length; ++i)
            for (int j = 0; j < i; ++j)
            {
                float span = radii[i] + radii[j];
                if ((points[i] - points[j]).sqrMagnitude < span * span) return false;
            }
        return true;
    }

    static List<Vector3> MixedSphereCenters(float[] radii, float width, float depth, float largest, System.Random rng)
    {
        var centers = new List<Vector3>(radii.Length);
        var columns = new Dictionary<Vector2Int, List<int>>();
        float gap = 0.003f * largest;
        float cell = 2 * largest + gap;
        Vector2Int Column(float x, float z) => new Vector2Int(Mathf.FloorToInt(x / cell), Mathf.FloorToInt(z / cell));
        for (int i = 0; i < radii.Length; ++i)
        {
            float r = radii[i];
            float halfX = width / 2 - r - gap, halfZ = depth / 2 - r - gap;
            var best = new Vector3(0, float.PositiveInfinity, 0);
            // Drop at candidate horizontal positions. The highest sphere
            // intersecting the vertical sweep is the first supporting grain.
            for (int attempt = 0; attempt < 48; ++attempt)
            {
                float x = (float)(2 * rng.NextDouble() - 1) * halfX;
                float z = (float)(2 * rng.NextDouble() - 1) * halfZ;
                float y = r + gap;
                var c = Column(x, z);
                for (int ix = c.x - 1; ix <= c.x + 1; ++ix)
                    for (int iz = c.y - 1; iz <= c.y + 1; ++iz)
                    {
                        if (!columns.TryGetValue(new Vector2Int(ix, iz), out var neighbors)) continue;
                        foreach (int j in neighbors)
                        {
                            var previous = centers[j];
                            float dx = x - previous.x, dz = z - previous.z, distance = r + radii[j] + gap;
                            float above = distance * distance - dx * dx - dz * dz;
                            if (above > 0) y = Mathf.Max(y, previous.y + Mathf.Sqrt(above));
                        }
                    }
                if (y < best.y) best = new Vector3(x, y, z);
                if (y == r + gap) break;
            }
            centers.Add(best);
            var key = Column(best.x, best.z);
            if (!columns.TryGetValue(key, out var bucket)) columns.Add(key, bucket = new List<int>());
            bucket.Add(i);
        }
        return centers;
    }

    void FixedUpdate()
    {
        if (Count == 0) return;
        float fraction = Mathf.Clamp01(InteractionFraction);
        bool active = fraction > 0 && (stickForce > 0 || repulseForce > 0);
        // Match the one-fixed-step delay of SoilParticleSettings.UpdateStickForce.
        if (pending)
        {
            handle.Complete();
            pending = false;
            if (active)
                for (int i = 0; i < Count; i++)
                    SoilParticleSettings.ApplyParticleForce(grains[i], stick[i], repulse[i], stickForce * fraction, repulseForce * fraction);
        }
        if (!active) return;
        for (int i = 0; i < Count; i++) positions[i] = grains[i].position;
        var job = new SoilParticleSettings.ParticleForceJob
        {
            particleStickDistance = stickDistance,
            particleRepulseDistance = repulseDistance,
            positions = positions,
            stickForces = stick,
            repulseForces = repulse
        };
        handle = job.Schedule(Count, 8);
        pending = true;
    }

    public void Clear()
    {
        if (pending) handle.Complete();
        pending = false;
        if (positions.IsCreated) positions.Dispose();
        if (stick.IsCreated) stick.Dispose();
        if (repulse.IsCreated) repulse.Dispose();
        foreach (var grain in grains)
        {
            if (!grain) continue;
            grain.gameObject.SetActive(false);
            Destroy(grain.gameObject);
        }
        grains.Clear();
        sizes.Clear();
        if (meshes != null) foreach (var mesh in meshes) Destroy(mesh);
        meshes = null;
        TopY = MinParticleRadiusM = MaxParticleRadiusM = MinColliderRadiusM = MaxColliderRadiusM = MinGrainMassKg = TotalMassKg = ColliderSolidVolumeM3 = 0;
    }

    void OnDestroy() => Clear();
}
