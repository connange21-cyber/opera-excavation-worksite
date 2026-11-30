using System;
using System.Collections.Generic;
using System.IO;
using UnityEngine;

// Retain native contact telemetry. The unresolved soil slice under a loaded tooth
// can mobilize shear in addition to the rigid heightfield's contact friction.
public sealed class WorksiteFeeSoil
{
    public const int Inputs = ExcavationWorksite.ObservationCount + 7;
    public const int Magic = 0x46574540;
    public const int PrimitiveActions = 29;
    static readonly float[] TorqueScales = { 100000f, 25000f, 50000f, 3200000f };
    [Serializable] public sealed class Profile
    {
        public string name;
        public float[] cohesion_pa, friction_deg;
    }
    [Serializable] public sealed class Settings
    {
        public float blade_width_m, rake_deg, interface_friction_deg, density_kg_m3, gravity_m_s2, surcharge_pa;
        public float normal_stiffness_n_m, tangential_stiffness_n_m;
        public float turn_rate_deg_s, turn_max_torque_nm, turn_gain_nm_s;
        public Profile[] profiles;
    }
    [Serializable] public struct ManualMaterial
    {
        // An empty profile samples the same catalog as training. Custom values use the editor's units.
        public string profile;
        public bool custom;
        public float cohesionKpa, frictionDeg;
    }

    readonly DigFillTrainingMap map;
    readonly Settings settings;
    float gravityFactor, cohesionFactor, projection, wedgeLengthPerDepth;
    Vector3 nativeImpulse, terrainImpulse;
    readonly float[] targetsBeforeDrive = new float[3];
    int step, shearStep = -2;
    BucketRocks shearBucket;
    Vector3 elasticTravel;
    // Keep fractional failed volume at the heightmap cell where the edge mobilized it.
    sealed class FailedSlice
    {
        public float largestWedge, inferredTravel, lowestToothY;
        public double volume;
    }
    readonly Dictionary<Vector2Int, FailedSlice> failed = new();
    FailedSlice activeSlice;
    Vector2Int activeCell;
    // A particle removes a 3 × 3 patch from the terrain. Only combine fractional
    // slices within that footprint, and only debit them after terrain removal succeeds.
    static readonly Vector2Int[] neighbours = {
        Vector2Int.left, Vector2Int.right, Vector2Int.up, Vector2Int.down,
        new(-1,-1), new(-1,1), new(1,-1), new(1,1)
    };
    public string ProfileName { get; private set; }
    public float CohesionPa { get; private set; }
    public float FrictionDeg { get; private set; }
    public float DensityKgM3 => settings.density_kg_m3;
    public float RequiredN { get; private set; }
    public float AvailableN { get; private set; }
    public float AddedShearN { get; private set; }
    public bool Yielded { get; private set; }
    public Vector3 CutSurfacePoint { get; private set; }
    public Vector3 MeasuredForce => nativeImpulse / Time.fixedDeltaTime;

    static uint Draw(int seed, int episode, int index)
    {
        unchecked
        {
            uint x = (uint)seed + (uint)episode * 0xD1B54A35u + (uint)index * 0x9E3779B9u;
            x = (x ^ (x >> 16)) * 0x85EBCA6Bu;
            x = (x ^ (x >> 13)) * 0xC2B2AE35u;
            return x ^ (x >> 16);
        }
    }

    public static string ReadPolicySettings(string policyPath)
    {
        if (string.IsNullOrEmpty(policyPath)) return null;
        var directory = new FileInfo(policyPath).Directory;
        if (directory == null) return null;
        string file = Path.Combine(directory.FullName, "fee-settings.json");
        if (!File.Exists(file) && directory.Name.Equals("checkpoints", StringComparison.OrdinalIgnoreCase) && directory.Parent != null)
            file = Path.Combine(directory.Parent.FullName, "fee-settings.json");
        if (!File.Exists(file) && directory.Parent?.Name.Equals("checkpoints", StringComparison.OrdinalIgnoreCase) == true && directory.Parent.Parent != null)
            file = Path.Combine(directory.Parent.Parent.FullName, "fee-settings.json");
        return File.Exists(file) ? File.ReadAllText(file) : null;
    }

    static Settings LoadSettings(string settingsJson)
    {
        if (settingsJson == null)
        {
            var file = Resources.Load<TextAsset>("WorksiteFEE/settings");
            if (!file) throw new InvalidOperationException("Missing Assets/Resources/WorksiteFEE/settings.json");
            settingsJson = file.text;
        }
        var settings = JsonUtility.FromJson<Settings>(settingsJson);
        if (settings?.profiles == null || settings.profiles.Length == 0 || !(settings.blade_width_m > 0) ||
            !(settings.density_kg_m3 > 0) || !(settings.gravity_m_s2 > 0))
            throw new InvalidOperationException("Invalid FEE blade or material settings.");
        // Older Unity-only material snapshots may omit the Isaac normal stiffness.
        if (settings.normal_stiffness_n_m == 0f) settings.normal_stiffness_n_m = 60000f;
        if (!float.IsFinite(settings.normal_stiffness_n_m) || settings.normal_stiffness_n_m <= 0)
            throw new InvalidOperationException("FEE normal_stiffness_n_m must be positive and finite.");
        if (settings.tangential_stiffness_n_m == 0f) settings.tangential_stiffness_n_m = 200000f;
        if (!float.IsFinite(settings.tangential_stiffness_n_m) || settings.tangential_stiffness_n_m <= 0)
            throw new InvalidOperationException("FEE tangential_stiffness_n_m must be positive and finite.");
        return settings;
    }

    public static string[] ManualProfileNames() =>
        Array.ConvertAll(LoadSettings(null).profiles, p => p.name);

    public WorksiteFeeSoil(DigFillTrainingMap map, int seed, int episode, string settingsJson = null,
        ManualMaterial material = default)
    {
        this.map = map;
        settings = LoadSettings(settingsJson);
        ApplyMaterial(seed, episode, material);
        BeginStep();
    }

    internal void ApplyMaterial(int seed, int episode, ManualMaterial material)
    {
        string name = "custom";
        float cohesion = material.cohesionKpa * 1000f, friction = material.frictionDeg;
        if (!material.custom)
        {
            var profile = string.IsNullOrEmpty(material.profile)
                ? settings.profiles[Draw(seed, episode, 1) % (uint)settings.profiles.Length]
                : Array.Find(settings.profiles, p => p.name == material.profile);
            if (profile == null) throw new ArgumentException($"지반 프리셋을 찾을 수 없습니다 ({material.profile}).");
            if (profile.cohesion_pa?.Length != 2 || profile.friction_deg?.Length != 2 ||
                !(profile.cohesion_pa[0] >= 0 && profile.cohesion_pa[1] >= profile.cohesion_pa[0]) ||
                !(profile.friction_deg[0] >= 0 && profile.friction_deg[1] >= profile.friction_deg[0] && profile.friction_deg[1] < 90))
                throw new InvalidOperationException("Invalid FEE material ranges.");
            name = profile.name;
            cohesion = Mathf.Lerp(profile.cohesion_pa[0], profile.cohesion_pa[1], (Draw(seed, episode, 2) >> 8) / 16777216f);
            friction = Mathf.Lerp(profile.friction_deg[0], profile.friction_deg[1], (Draw(seed, episode, 3) >> 8) / 16777216f);
        }
        if (!float.IsFinite(cohesion) || cohesion < 0 || !float.IsFinite(friction) || friction < 0 || friction >= 90)
            throw new ArgumentException("점착력은 0 이상의 유한한 값(kPa), 내부마찰각은 0° 이상 90° 미만이어야 합니다.");
        double rho = settings.rake_deg * Math.PI / 180, delta = settings.interface_friction_deg * Math.PI / 180;
        double bestNg = double.PositiveInfinity, nc = 0, wedgeWidth = 0;
        for (int deg = 1; deg < 90; ++deg)
        {
            double beta = deg * Math.PI / 180;
            double cotB = 1 / Math.Tan(beta), cotBP = 1 / Math.Tan(beta + friction * Math.PI / 180);
            double divisor = Math.Cos(rho + delta) + Math.Sin(rho + delta) * cotBP;
            double width = 1 / Math.Tan(rho) + cotB;
            if (divisor <= 1e-8 || width <= 0) continue;
            double ng = width / (2 * divisor);
            if (ng >= bestNg) continue;
            bestNg = ng;
            nc = (1 + cotB * cotBP) / divisor;
            wedgeWidth = width;
        }
        if (!double.IsFinite(bestNg)) throw new InvalidOperationException("No admissible FEE failure wedge.");
        bool rankineLimit = Math.Abs(settings.rake_deg - 90f) < 1e-8 &&
                            friction == 0 && settings.interface_friction_deg == 0;
        // Commit together after wedge validation. Detached grains and per-cell fracture history survive a live edit.
        ProfileName = name;
        CohesionPa = cohesion;
        FrictionDeg = friction;
        gravityFactor = rankineLimit ? .5f : (float)bestNg;
        cohesionFactor = rankineLimit ? 2f : (float)nc;
        projection = (float)Math.Sin(rho + delta);
        wedgeLengthPerDepth = rankineLimit ? 1f : (float)wedgeWidth;
        elasticTravel = Vector3.zero;
    }

    public float HorizontalLimitN(float depth) => depth <= 0 ? 0 : projection * settings.blade_width_m *
        (settings.density_kg_m3 * settings.gravity_m_s2 * depth * depth * gravityFactor +
         CohesionPa * depth * cohesionFactor + settings.surcharge_pa * depth * 2 * gravityFactor);

    public void ApplyTrackTurnAssist(BucketPivotArea rig, int track)
        => rig.ApplyTrackTurnAssist(track, settings.turn_rate_deg_s, settings.turn_max_torque_nm, settings.turn_gain_nm_s);

    // Called after policy observation, just before the next PhysX simulation.
    public void BeginStep()
    {
        Yielded = false;
        activeSlice = null;
        nativeImpulse = terrainImpulse = Vector3.zero;
        RequiredN = AvailableN = AddedShearN = 0;
        step++;
        for (int i = 0; i < targetsBeforeDrive.Length; i++)
            if (map.Joints[i]) targetsBeforeDrive[i] = map.Joints[i].xDrive.target;
    }

    // A terrain collider can stop the actual lip on the surface before a grain is released.
    // For an actively loaded drive only, approximate its attempted cut using the revolute
    // kinematic Jacobian and bound the equivalent tooth force by measured drive torque.
    void DrivenSweep(Vector3 point, Vector3 fore, float indentation, ref float travel, out float forceLimit)
    {
        forceLimit = float.PositiveInfinity;
        for (int i = 0; i < targetsBeforeDrive.Length; ++i)
        {
            var joint = map.Joints[i];
            if (!joint) continue;
            float delta = (joint.xDrive.target - targetsBeforeDrive[i]) * Mathf.Deg2Rad;
            if (Mathf.Abs(delta) < 1e-6f || joint.driveForce[0] * delta <= 0) continue;
            // Reversing the boom can realign its target in one tick. Use only its commanded slew.
            delta = Mathf.Clamp(delta, -32f * Mathf.Deg2Rad * Time.fixedDeltaTime, 32f * Mathf.Deg2Rad * Time.fixedDeltaTime);
            Vector3 axis = joint.transform.rotation * joint.anchorRotation * Vector3.right;
            Vector3 jacobian = Vector3.Cross(axis, point - joint.transform.TransformPoint(joint.anchorPosition));
            Vector3 advance = jacobian * delta;
            float sweep = Mathf.Clamp(Vector3.Dot(advance, fore), -indentation, indentation);
            if (advance.y > .01f * Time.fixedDeltaTime || Mathf.Abs(sweep) <= Mathf.Abs(travel) ||
                travel * sweep < 0 && Mathf.Abs(travel) >= .01f * Time.fixedDeltaTime) continue;
            forceLimit = Mathf.Abs(joint.driveForce[0] * Vector3.Dot(jacobian, fore)) /
                         Mathf.Max(.001f, jacobian.sqrMagnitude);
            travel = sweep;
            return;
        }
    }

    public void ReadContact(Collision collision, BucketRocks bucket)
    {
        activeSlice = null;
        bool ground = collision.gameObject == map.Soil.gameObject;
        if (!ground && !(collision.rigidbody && collision.rigidbody.TryGetComponent<RockObjectDetector>(out var rock) &&
                         rock.manager == map.Soil)) return;
        float penetration = 0;
        int edgeCount = 0;
        Collider edge = null;
        Vector3 edgeImpulse = Vector3.zero, normals = Vector3.zero, contactCenter = Vector3.zero;
        for (int i = 0; i < collision.contactCount; i++)
        {
            var c = collision.GetContact(i);
            if (!bucket.IsLoadingPoint(c.point)) continue;
            edge = c.thisCollider;
            // The pair order is internal to PhysX. Orient the measured impulse onto the bucket.
            Vector3 impulse = Vector3.Dot(c.impulse, c.normal) < 0 ? -c.impulse : c.impulse;
            edgeCount++;
            edgeImpulse += impulse;
            normals += c.normal;
            contactCenter += c.point;
            penetration = Mathf.Max(penetration, -c.separation);
        }
        if (edgeCount == 0) return;
        // The aggregate also carries tangential friction. It belongs wholly to the
        // cutting zone only when every point of this collider pair is on the edge.
        if (edgeCount == collision.contactCount)
            edgeImpulse = Vector3.Dot(collision.impulse, normals) < 0 ? -collision.impulse : collision.impulse;
        nativeImpulse += edgeImpulse;
        if (!ground || map.VirtualGoal) return; // Navigation reports contact on a rigid roadbed.
        terrainImpulse += edgeImpulse;
        // Use sagittal sweep only; vertical bearing load and sliding the teeth sideways cannot excavate.
        Vector3 crossBlade = (bucket.cuttingFrame ? bucket.cuttingFrame : bucket.transform).right;
        Vector3 fore = Vector3.Cross(Vector3.up, crossBlade).normalized;
        // The native rigid terrain solver stops the teeth at the face. Measure the
        // soil cover of the next grain-sized slice instead of relying on contact overlap alone.
        contactCenter /= edgeCount;
        float actualTravel = Vector3.Dot(bucket.ContactTravel(contactCenter), fore);
        float travel = actualTravel;
        // A rigid TerrainCollider holds a loaded cutting edge at the surface even on soft level ground.
        // Estimate the unresolved indentation from measured upward tooth load, capped at one grain radius.
        float normalLoadN = Mathf.Max(0, terrainImpulse.y / Time.fixedDeltaTime);
        float indentation = Mathf.Min(map.Soil.particleVisualRadius, normalLoadN / settings.normal_stiffness_n_m);
        float forceLimit = float.PositiveInfinity;
        if (shearStep == step) return;
        if (indentation > 0 && bucket.transform.IsChildOf(map.Bucket))
            DrivenSweep(contactCenter, fore, indentation, ref travel, out forceLimit);
        // Discard solver jitter when a resting bucket bears weight on its teeth.
        if (Mathf.Abs(travel) < .01f * Time.fixedDeltaTime) return;
        Vector3 ahead = contactCenter + fore * Mathf.Sign(travel) * (2f * map.Soil.particleVisualRadius);
        float geometricDepth = Mathf.Max(penetration, map.SurfaceY(ahead) - contactCenter.y);
        float depth = Mathf.Max(geometricDepth, indentation);
        if (depth <= 0) return;
        RequiredN = HorizontalLimitN(depth);
        AvailableN = Mathf.Max(0, -Mathf.Sign(travel) * Vector3.Dot(terrainImpulse, fore) / Time.fixedDeltaTime);
        float deflection = shearBucket == bucket && shearStep == step - 1 ? Vector3.Dot(elasticTravel, fore) : 0;
        shearBucket = bucket;
        shearStep = step;
        float trial = (deflection + travel) * settings.tangential_stiffness_n_m;
        float limit = Mathf.Min(RequiredN, forceLimit);
        float mobilized = Mathf.Clamp(trial, -limit, limit);
        elasticTravel = fore * (mobilized / settings.tangential_stiffness_n_m);
        if (indentation > 0 && mobilized * travel > 0)
        {
            float missing = Mathf.Max(0, Mathf.Abs(mobilized) - AvailableN);
            Vector3 extra = -Mathf.Sign(travel) * missing * fore;
            if (edge.attachedArticulationBody is ArticulationBody ab)
                ab.AddForceAtPosition(extra, contactCenter);
            else if (edge.attachedRigidbody is Rigidbody rb && !rb.isKinematic)
                rb.AddForceAtPosition(extra, contactCenter);
            else missing = 0;
            AddedShearN = missing;
            AvailableN = Mathf.Max(AvailableN, missing > 0 ? Mathf.Abs(mobilized) : 0);
        }
        Yielded = AvailableN >= RequiredN && RequiredN > 0;
        if (!Yielded) return;
        CutSurfacePoint = contactCenter;
        Vector3 local = contactCenter - map.Surface.transform.position;
        Vector3 spacing = map.Surface.terrainData.heightmapScale;
        activeCell = new Vector2Int(Mathf.RoundToInt(local.x / spacing.x), Mathf.RoundToInt(local.z / spacing.z));
        if (!failed.TryGetValue(activeCell, out activeSlice))
            failed.Add(activeCell, activeSlice = new FailedSlice { lowestToothY = contactCenter.y });
        // A blocked drive gets at most one indentation length of unseen advance at
        // this face. Another layer becomes accessible only as the real edge follows it down.
        if (activeSlice.lowestToothY - contactCenter.y >= map.Soil.particleVisualRadius)
        {
            activeSlice.inferredTravel = 0;
            activeSlice.lowestToothY = contactCenter.y;
        }
        float extraTravel = Mathf.Clamp(Mathf.Abs(travel) - Mathf.Abs(actualTravel), 0,
                                        Mathf.Max(0, indentation - activeSlice.inferredTravel));
        activeSlice.inferredTravel += extraTravel;
        // A rigid face first releases the finite wedge, then releases new material swept
        // by the lip. Revisiting the same intact face at the same depth cannot re-credit
        // its initial wedge. The heightmap is debited only when a whole grain is emitted.
        // Count a starting wedge only for a resolved face, within the patch actually sampled ahead.
        // The estimated flat-ground indentation contributes only as the edge travels.
        float wedgeLength = Mathf.Min(geometricDepth * wedgeLengthPerDepth, 2f * map.Soil.particleVisualRadius);
        float wedge = .5f * settings.blade_width_m * geometricDepth * wedgeLength;
        activeSlice.volume += Math.Max(0, wedge - activeSlice.largestWedge) +
                              settings.blade_width_m * depth * (Mathf.Abs(actualTravel) + extraTravel);
        activeSlice.largestWedge = Mathf.Max(activeSlice.largestWedge, wedge);
    }

    public bool CanEmit
    {
        get
        {
            if (!Yielded || activeSlice == null) return false;
            double total = activeSlice.volume;
            foreach (var offset in neighbours)
            {
                if (total >= map.Soil.TrainingParticleVolume) break;
                if (failed.TryGetValue(activeCell + offset, out var adjacent)) total += adjacent.volume;
            }
            return total >= map.Soil.TrainingParticleVolume;
        }
    }

    public void Emitted()
    {
        double remaining = map.Soil.TrainingParticleVolume;
        void Debit(FailedSlice slice)
        {
            double amount = Math.Min(remaining, slice.volume);
            slice.volume -= amount;
            remaining -= amount;
        }
        Debit(activeSlice);
        foreach (var offset in neighbours)
        {
            if (remaining <= 0) break;
            if (failed.TryGetValue(activeCell + offset, out var adjacent)) Debit(adjacent);
        }
    }

    public void WriteObservation(float[] values)
    {
        int k = ExcavationWorksite.ObservationCount;
        for (int i = 0; i < 4; i++)
            values[k++] = Mathf.Clamp(map.Joints[i].driveForce[0] / TorqueScales[i], -1, 1);
        Vector3 f = map.Rig.Chassis.transform.InverseTransformDirection(MeasuredForce) / 100000f;
        values[k++] = Mathf.Clamp(f.z, -1, 1);
        values[k++] = Mathf.Clamp(-f.x, -1, 1);
        values[k] = Mathf.Clamp(f.y, -1, 1);
    }
}
