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
        public float[] interface_friction_rad_range, unit_weight_kn_m3_range;
        public float[] mound_height_m;
        public int map_scale;
        public string failure_angle_model, failure_angle_reference;
        public float zone_area_scale = 1f, mound_radius_scale = 1f, pit_depth_scale = 1f;
        public float zone_min_gap_m;
        public float normal_stiffness_n_m, tangential_stiffness_n_m;
        public float swing_rate_deg_s = BucketPivotArea.SwingRate;
        public float turn_rate_deg_s, turn_max_torque_nm, turn_gain_nm_s;
        public bool match_track_turn_rate;
        public Profile[] profiles;
    }
    [Serializable] public struct ManualMaterial
    {
        public string profile;
        public bool custom;
        public float unitWeightKnM3, cohesionKpa, frictionDeg;
        public static ManualMaterial PreviewDefaults => new() {
            custom = true, unitWeightKnM3 = 19f, cohesionKpa = 30f, frictionDeg = 30f
        };
        public void ValidatePreview()
        {
            if (!custom || !float.IsFinite(unitWeightKnM3) || unitWeightKnM3 <= 0 ||
                !float.IsFinite(cohesionKpa) || cohesionKpa < 0 ||
                !float.IsFinite(frictionDeg) || frictionDeg < 0 || frictionDeg >= 90)
                throw new ArgumentException("단위중량은 양수(kN/m³), 점착력은 0 이상(kPa), 내부마찰각은 0° 이상 90° 미만으로 입력하세요.");
        }
    }

    readonly DigFillTrainingMap map;
    readonly Settings settings;
    const string ApproximateFailureAngle = "vt_6_11";
    // Centre tooth, working-face heel midpoint minus nose midpoint, in bucket_link
    // coordinates, measured on zx120-bucket.dae (Mesh_010 vertices 452/453 and 468/469).
    static readonly Vector3 Zx120FaceTangent = new(0, -.079434f, -.061993f);
    static readonly double[] CotBeta = SlipCotangents(0);
    static readonly double MaxForwardAngle = Math.Acos(1e-6) * 180 / Math.PI;
    double[] cotBetaPhi;
    double cosInterface, sinInterface;
    float projection;
    Vector3 nativeImpulse, terrainImpulse;
    Vector3 pendingBladeShear, appliedBladeShear;
    readonly float[] targetsBeforeDrive = new float[3];
    int step, shearStep = -2;
    BucketRocks shearBucket;
    Vector3 elasticTravel, lastSweepDirection;
    // A terrain collider can block a commanded sweep. Bound its unresolved advance
    // to one indentation per side of the cell until the physical tooth follows it down.
    sealed class DrivenFace
    {
        public Vector3 firstDirection, toothInBucket;
        public float forwardAdvance, reverseAdvance, lowestToothY;
    }
    readonly Dictionary<Vector2Int, DrivenFace> drivenFaces = new();
    public string ProfileName { get; private set; }
    public float CohesionPa { get; private set; }
    public float FrictionDeg { get; private set; }
    public double InterfaceFrictionRad { get; private set; }
    public float FailureAngleDeg { get; private set; }
    public bool HasContactAngles { get; private set; }
    public float ContactRakeDeg { get; private set; }
    public float SurfaceSlopeDeg { get; private set; }
    internal bool HorizontalFailureReference => settings.failure_angle_reference == "horizontal";
    internal float ZoneLengthScale => Mathf.Sqrt(settings.zone_area_scale);
    internal float ZoneMinGapM => settings.zone_min_gap_m;
    internal float MoundRadiusScale => settings.mound_radius_scale;
    internal float PitDepthScale => settings.pit_depth_scale;
    internal bool UsesFinalLayout => settings.map_scale == 2;
    internal Vector2? MoundHeightRange => settings.mound_height_m?.Length == 2
        ? new Vector2(settings.mound_height_m[0], settings.mound_height_m[1]) : null;
    internal float SwingRateDegS => settings.swing_rate_deg_s;
    internal float TrackTurnRateRadS => settings.match_track_turn_rate
        ? settings.turn_rate_deg_s * Mathf.Deg2Rad : BucketPivotArea.LegacyTrackTurnRateRadS;
    internal Vector2 FaceInSection { get; private set; }
    public float GravityFactor { get; private set; }
    public float CohesionFactor { get; private set; }
    public float SurchargeFactor => 2 * GravityFactor;
    public float DensityKgM3 { get; private set; }
    public float UnitWeightKnM3 => DensityKgM3 * settings.gravity_m_s2 / 1000f;
    public float RequiredN { get; private set; }
    public float AvailableN { get; private set; }
    public float AddedShearN { get; private set; }
    public bool Yielded { get; private set; }
    public bool HasBladeSoilContact { get; private set; }
    public Vector3 MeasuredForce => nativeImpulse / Time.fixedDeltaTime;
    public Vector3 BladeReaction => MeasuredForce + appliedBladeShear;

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
        if (!File.Exists(file))
            file = Path.Combine(PolicyRunFolder(directory).FullName, "fee-settings.json");
        return File.Exists(file) ? File.ReadAllText(file) : null;
    }

    internal static DirectoryInfo PolicyRunFolder(DirectoryInfo directory)
    {
        if (directory.Name.Equals("checkpoints", StringComparison.OrdinalIgnoreCase) && directory.Parent != null)
            return directory.Parent;
        if (directory.Parent?.Name.Equals("checkpoints", StringComparison.OrdinalIgnoreCase) == true && directory.Parent.Parent != null)
            return directory.Parent.Parent;
        return directory;
    }

    static Settings LoadSettings(string settingsJson)
    {
        if (settingsJson == null)
        {
            var file = Resources.Load<TextAsset>("WorksiteFEE/settings");
            if (!file) throw new InvalidOperationException("Missing Assets/Resources/WorksiteFEE/settings.json");
            settingsJson = file.text;
        }
        var settings = new Settings();
        JsonUtility.FromJsonOverwrite(settingsJson, settings);
        if (settings.profiles == null || settings.profiles.Length == 0 || !(settings.blade_width_m > 0) ||
            !(settings.density_kg_m3 > 0) || !(settings.gravity_m_s2 > 0))
            throw new InvalidOperationException("Invalid FEE blade or material settings.");
        if (!(settings.rake_deg > 0 && settings.rake_deg <= 90 &&
              settings.interface_friction_deg >= 0 && settings.interface_friction_deg < 90))
            throw new InvalidOperationException("Invalid FEE reference rake or interface friction angle.");
        var range = settings.interface_friction_rad_range;
        if (range != null && !(range.Length == 2 && range[0] >= 0 && range[0] <= range[1] && range[1] < Math.PI / 2))
            throw new InvalidOperationException("FEE interface_friction_rad_range must be two ordered angles in [0, π/2) radians.");
        // JsonUtility.ToJson writes an unset array as [] when a Unity material is saved.
        if (settings.unit_weight_kn_m3_range?.Length == 0) settings.unit_weight_kn_m3_range = null;
        var weights = settings.unit_weight_kn_m3_range;
        if (weights != null && !(weights.Length == 2 && weights[0] > 0 && weights[0] <= weights[1] && float.IsFinite(weights[1])))
            throw new InvalidOperationException("FEE unit_weight_kn_m3_range must be two ordered positive finite values in kN/m³.");
        if (!string.IsNullOrEmpty(settings.failure_angle_model) &&
            settings.failure_angle_model != "minimum_ng" && settings.failure_angle_model != ApproximateFailureAngle)
            throw new InvalidOperationException($"Unknown FEE failure angle model: {settings.failure_angle_model}.");
        if (!string.IsNullOrEmpty(settings.failure_angle_reference) &&
            settings.failure_angle_reference != "surface" && settings.failure_angle_reference != "horizontal")
            throw new InvalidOperationException($"Unknown FEE failure angle reference: {settings.failure_angle_reference}.");
        if (!float.IsFinite(settings.zone_area_scale) || settings.zone_area_scale <= 0 ||
            !float.IsFinite(settings.mound_radius_scale) || settings.mound_radius_scale <= 0 ||
            !float.IsFinite(settings.pit_depth_scale) || settings.pit_depth_scale <= 0)
            throw new InvalidOperationException("FEE zone_area_scale, mound_radius_scale and pit_depth_scale must be positive and finite.");
        if (!float.IsFinite(settings.zone_min_gap_m) || settings.zone_min_gap_m < 0)
            throw new InvalidOperationException("FEE zone_min_gap_m must be nonnegative and finite.");
        if (!float.IsFinite(settings.swing_rate_deg_s) || settings.swing_rate_deg_s <= 0 ||
            !float.IsFinite(settings.turn_rate_deg_s) || settings.turn_rate_deg_s < 0)
            throw new InvalidOperationException("FEE swing rate must be positive and the track turn rate nonnegative.");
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
        float density = settings.density_kg_m3;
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
            if (settings.unit_weight_kn_m3_range is { } weights)
            {
                float weight = Mathf.Lerp(weights[0], weights[1], (Draw(seed, episode, 6) >> 8) / 16777216f);
                density = weight * 1000f / settings.gravity_m_s2;
            }
        }
        else if (material.unitWeightKnM3 != 0)
            density = material.unitWeightKnM3 * 1000f / settings.gravity_m_s2;
        if (!(density > 0) || !float.IsFinite(density))
            throw new ArgumentException("흙 밀도는 양수인 유한한 값이어야 합니다.");
        if (!float.IsFinite(cohesion) || cohesion < 0 || !float.IsFinite(friction) || friction < 0 || friction >= 90)
            throw new ArgumentException("점착력은 0 이상의 유한한 값(kPa), 내부마찰각은 0° 이상 90° 미만이어야 합니다.");
        var range = settings.interface_friction_rad_range;
        InterfaceFrictionRad = range == null
            ? settings.interface_friction_deg * Math.PI / 180
            : range[0] + ((double)range[1] - range[0]) * ((Draw(seed, episode, 5) >> 8) / 16777216.0);
        cosInterface = Math.Cos(InterfaceFrictionRad);
        sinInterface = Math.Sin(InterfaceFrictionRad);
        double[] cotSlip = settings.failure_angle_model == ApproximateFailureAngle ? null : SlipCotangents(friction);
        // Preserve the archived tool/material reference for standalone material queries.
        // A live cut always solves again at the measured angle before testing the load.
        float reference = settings.rake_deg * Mathf.Deg2Rad;
        var referenceFace = new Vector2(-Mathf.Cos(reference), Mathf.Sin(reference));
        if (!SolveWedge(settings.rake_deg, 0f, referenceFace, friction, cotSlip))
        {
            FaceInSection = referenceFace;
            GravityFactor = CohesionFactor = FailureAngleDeg = projection = 0f;
        }
        ProfileName = name;
        DensityKgM3 = density;
        CohesionPa = cohesion;
        FrictionDeg = friction;
        cotBetaPhi = cotSlip;
        HasContactAngles = false;
        elasticTravel = Vector3.zero;
    }

    static double[] SlipCotangents(float frictionDeg)
    {
        var values = new double[90];
        for (int beta = 1; beta < 90; beta++)
            values[beta] = 1 / Math.Tan((beta + (double)frictionDeg) * Math.PI / 180);
        return values;
    }

    bool SolveWedge(float rakeDeg, float slopeDeg, Vector2 face, float frictionDeg, double[] cotSlip)
    {
        if (!(rakeDeg > 0 && rakeDeg <= 90)) return false;
        double rho = rakeDeg * Math.PI / 180, delta = InterfaceFrictionRad;
        // In the travel/up section t=(x,y) points from toe to heel. The normal
        // facing into the cut has horizontal component -abs(y). R=n*cosδ+t*sinδ
        // consequently gives the same world direction on any slope for a fixed blade.
        double horizontal = Math.Abs(face.y) * cosInterface - face.x * sinInterface;
        if (!(horizontal > 1e-6)) return false;
        double cos = Math.Cos(rho + delta), sin = Math.Sin(rho + delta), cotRho = 1 / Math.Tan(rho);
        double bestNg = double.PositiveInfinity, nc = 0, failureAngle = 0;
        // The wedge ahead of a horizontal cutting stroke must emerge in front of
        // the toe. A local beta that passes the world vertical points back into the tool.
        double forwardLimit = MaxForwardAngle - slopeDeg;
        if (settings.failure_angle_model == ApproximateFailureAngle)
        {
            // VT chapter 6, eq. 6-11. Our rake and beta are relative to the local soil tangent.
            double betaDeg = 90 - .5 * (rakeDeg + delta * 180 / Math.PI + frictionDeg);
            if (!(betaDeg > 0 && betaDeg < forwardLimit)) return false;
            double beta = betaDeg * Math.PI / 180;
            Consider(betaDeg, 1 / Math.Tan(beta), 1 / Math.Tan(beta + frictionDeg * Math.PI / 180));
        }
        else
        {
            // Preserve the minimum-Nγ solver for previously archived material settings.
            int lastBeta = Math.Min(89, (int)Math.Ceiling(forwardLimit) - 1);
            for (int deg = 1; deg <= lastBeta; ++deg)
                Consider(deg, CotBeta[deg], cotSlip[deg]);
            if (rakeDeg == 90f && frictionDeg == 0 && delta == 0 && lastBeta > 0)
            {
                // At the frictionless Rankine limit all planes tie for Nγ; choose minimum Nc.
                int deg = Math.Min(45, lastBeta);
                failureAngle = deg;
                bestNg = .5;
                nc = CotBeta[deg] + 1 / CotBeta[deg];
            }
        }
        if (!double.IsFinite(bestNg)) return false;
        GravityFactor = (float)bestNg;
        CohesionFactor = (float)nc;
        FaceInSection = face;
        projection = (float)horizontal;
        FailureAngleDeg = (float)failureAngle;
        return true;

        void Consider(double deg, double cotB, double cotBP)
        {
            double divisor = cos + sin * cotBP;
            double width = cotRho + cotB;
            if (divisor <= 1e-8 || width <= 0) return;
            double ng = width / (2 * divisor);
            if (ng >= bestNg) return;
            bestNg = ng;
            nc = (1 + cotB * cotBP) / divisor;
            failureAngle = deg;
        }
    }

    public float HorizontalLimitN(float depth) => depth <= 0 ? 0 : projection * settings.blade_width_m *
        (DensityKgM3 * settings.gravity_m_s2 * depth * depth * GravityFactor +
         CohesionPa * depth * CohesionFactor + settings.surcharge_pa * depth * SurchargeFactor);

    public void ApplyTrackTurnAssist(BucketPivotArea rig, int track)
        => rig.ApplyTrackTurnAssist(track, settings.turn_rate_deg_s, settings.turn_max_torque_nm, settings.turn_gain_nm_s);

    // Called after policy observation, just before the next PhysX simulation.
    public void BeginStep()
    {
        HasBladeSoilContact = false;
        HasContactAngles = false;
        Yielded = false;
        nativeImpulse = terrainImpulse = Vector3.zero;
        // Contact callbacks from the preceding solve queued this force for the upcoming solve.
        appliedBladeShear = pendingBladeShear;
        pendingBladeShear = Vector3.zero;
        RequiredN = AvailableN = AddedShearN = 0;
        step++;
        for (int i = 0; i < targetsBeforeDrive.Length; i++)
            if (map.Joints[i]) targetsBeforeDrive[i] = map.Joints[i].xDrive.target;
    }

    internal bool UpdateContactAngles(BucketRocks bucket, Vector3 point, Vector3 horizontalDirection)
    {
        HasContactAngles = false;
        horizontalDirection.y = 0;
        if (horizontalDirection.sqrMagnitude < 1e-10f) return false;
        horizontalDirection.Normalize();
        var frame = bucket.cuttingFrame ? bucket.cuttingFrame : bucket.transform;
        // Plain calibration blades have their working face along local up.
        Vector3 face = map.Joints[2] && frame == map.Bucket ? frame.TransformVector(Zx120FaceTangent) : frame.up;
        float x = Vector3.Dot(face, horizontalDirection), y = face.y;
        if (x*x + y*y < 1e-10f) return false;
        var terrain = map.Surface;
        var data = terrain.terrainData;
        Vector3 local = point - terrain.transform.position, spacing = data.heightmapScale;
        int last = data.heightmapResolution - 1;
        float gx = Mathf.Clamp(local.x / spacing.x, 0f, last), gz = Mathf.Clamp(local.z / spacing.z, 0f, last);
        int ix = Mathf.Min(Mathf.FloorToInt(gx), last - 1), iz = Mathf.Min(Mathf.FloorToInt(gz), last - 1);
        // Differentiate the live bilinear patch. At the outer boundary use its one-sided derivative.
        float h00 = data.GetHeight(ix, iz), h10 = data.GetHeight(ix + 1, iz);
        float h01 = data.GetHeight(ix, iz + 1), h11 = data.GetHeight(ix + 1, iz + 1);
        float dx = Mathf.Lerp(h10 - h00, h11 - h01, gz - iz) / spacing.x;
        float dz = Mathf.Lerp(h01 - h00, h11 - h10, gx - ix) / spacing.z;
        float grade = dx * horizontalDirection.x + dz * horizontalDirection.z;
        SurfaceSlopeDeg = Mathf.Atan(grade) * Mathf.Rad2Deg;
        // Retain the signed grade for the terrain footprint and archived surface-relative cuts.
        float referenceGrade = HorizontalFailureReference ? 0f : grade;
        ContactRakeDeg = Mathf.Atan2(Mathf.Abs(y - x*referenceGrade), Mathf.Abs(x + y*referenceGrade)) * Mathf.Rad2Deg;
        var faceInSection = new Vector2(x, y).normalized;
        float referenceSlope = HorizontalFailureReference ? 0f : SurfaceSlopeDeg;
        HasContactAngles = SolveWedge(Mathf.Clamp(ContactRakeDeg, 1f, 90f), referenceSlope, faceInSection, FrictionDeg, cotBetaPhi);
        return HasContactAngles;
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

    float SurfaceCover(Vector3 contact, Vector3 forward, out float localCover, out float probeLength)
    {
        var terrain = map.Surface;
        Vector3 local = contact - terrain.transform.position;
        Vector3 size = terrain.terrainData.size;
        float ToEdge(float position, float direction, float extent) =>
            direction == 0 ? float.PositiveInfinity : ((direction > 0 ? extent : 0f) - position) / direction;
        probeLength = Mathf.Max(0, Mathf.Min(2f * map.Soil.particleVisualRadius,
            Mathf.Min(ToEdge(local.x, forward.x, size.x), ToEdge(local.z, forward.z, size.z))));
        Vector3 ahead = contact + forward * probeLength;
        localCover = Mathf.Max(0, map.SurfaceY(contact) - contact.y);
        return Mathf.Max(localCover, map.SurfaceY(ahead) - contact.y);
    }

    float AdvanceBlockedEdge(Vector3 contact, Vector3 direction, float indentation, float requested, ref Vector3 toe)
    {
        Vector3 local = contact - map.Surface.transform.position;
        Vector3 spacing = map.Surface.terrainData.heightmapScale;
        var cell = new Vector2Int(Mathf.RoundToInt(local.x / spacing.x), Mathf.RoundToInt(local.z / spacing.z));
        if (!drivenFaces.TryGetValue(cell, out var face))
        {
            face = new DrivenFace { lowestToothY = contact.y, firstDirection = direction,
                                    toothInBucket = map.Bucket.InverseTransformPoint(contact) };
            drivenFaces.Add(cell, face);
        }
        // A new contact manifold on an eroded face can sit lower even with the bucket held still.
        float toothY = map.Bucket.TransformPoint(face.toothInBucket).y;
        if (face.lowestToothY - toothY >= map.Soil.particleVisualRadius)
        {
            face.forwardAdvance = face.reverseAdvance = 0;
            face.lowestToothY = toothY;
            face.firstDirection = direction;
        }
        bool reverse = Vector3.Dot(direction, face.firstDirection) < 0;
        float prior = reverse ? face.reverseAdvance : face.forwardAdvance;
        float extra = Mathf.Min(requested, Mathf.Max(0, indentation - prior));
        float advance = prior + extra;
        if (reverse) face.reverseAdvance = advance;
        else face.forwardAdvance = advance;
        toe += direction * advance;
        return extra;
    }

    public void ReadContact(Collision collision, BucketRocks bucket)
    {
        bool ground = collision.gameObject == map.Soil.gameObject;
        if (!ground && !(collision.rigidbody && collision.rigidbody.TryGetComponent<RockObjectDetector>(out var rock) &&
                         rock.manager == map.Soil)) return;
        float penetration = 0;
        int edgeCount = 0;
        bool touchingLip = false;
        Collider edge = null;
        Vector3 edgeImpulse = Vector3.zero, normals = Vector3.zero, contactCenter = Vector3.zero;
        for (int i = 0; i < collision.contactCount; i++)
        {
            var c = collision.GetContact(i);
            if (!bucket.IsLoadingPoint(c.point)) continue;
            edge = c.thisCollider;
            // The pair order is internal to PhysX. Orient the measured impulse onto the bucket.
            Vector3 impulse = Vector3.Dot(c.impulse, c.normal) < 0 ? -c.impulse : c.impulse;
            // PhysX may report a positive-gap speculative contact before it carries any load.
            touchingLip |= c.separation <= 0f || impulse.sqrMagnitude > 0f;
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
        if ((!ground || !map.VirtualGoal) && (touchingLip || edgeImpulse.sqrMagnitude > 0f))
            HasBladeSoilContact = true;
        nativeImpulse += edgeImpulse;
        if (!ground || map.VirtualGoal) return; // Navigation reports contact on a rigid roadbed.
        terrainImpulse += edgeImpulse;
        // Use sagittal sweep only; vertical bearing load and sliding the teeth sideways cannot excavate.
        Transform cuttingFrame = bucket.cuttingFrame ? bucket.cuttingFrame : bucket.transform;
        Vector3 crossBlade = cuttingFrame.right;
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
        float minimumTravel = .01f * Time.fixedDeltaTime;
        if (Mathf.Abs(travel) < minimumTravel)
        {
            // A stationary tooth still has a measurable rake. Resolve the sign
            // of the section from its last cut; no shear work is done at rest.
            if (!HasContactAngles)
            {
                Vector3 section = shearBucket == bucket && Vector3.Dot(lastSweepDirection, fore) < 0 ? -fore : fore;
                UpdateContactAngles(bucket, contactCenter, section);
            }
            return;
        }
        Vector3 direction = fore * Mathf.Sign(travel);
        float surfaceCover = SurfaceCover(contactCenter, direction, out float localCover, out float probeLength);
        // Indentation is measured at the loaded lip. A rising surface ahead adds cover
        // above that toe even when the slope is gentler than the failure plane.
        float unresolvedDepth = Mathf.Max(0, Mathf.Max(indentation, penetration) - localCover);
        float depth = surfaceCover + unresolvedDepth;
        if (depth <= 0 || !UpdateContactAngles(bucket, contactCenter, direction)) return;
        RequiredN = HorizontalLimitN(depth);
        AvailableN = Mathf.Max(0, -Mathf.Sign(travel) * Vector3.Dot(terrainImpulse, fore) / Time.fixedDeltaTime);
        float deflection = shearBucket == bucket && shearStep == step - 1 ? Vector3.Dot(elasticTravel, fore) : 0;
        shearBucket = bucket;
        shearStep = step;
        lastSweepDirection = direction;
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
            if (missing > 0) pendingBladeShear += extra;
            AddedShearN = missing;
            AvailableN = Mathf.Max(AvailableN, missing > 0 ? Mathf.Abs(mobilized) : 0);
        }
        Yielded = AvailableN >= RequiredN && RequiredN > 0;
        if (!Yielded) return;
        // A contact on one corner still belongs to the same finite-width physical lip.
        // Project it to the blade centreline before rasterizing the full width.
        Vector3 localEdge = cuttingFrame.InverseTransformPoint(contactCenter);
        localEdge.x = bucket.cuttingZone.center.x;
        Vector3 bladeCenter = cuttingFrame.TransformPoint(localEdge);
        Vector3 toe = bladeCenter - Vector3.up * unresolvedDepth;
        float actualAdvance = actualTravel * Mathf.Sign(travel);
        if (actualAdvance < minimumTravel) actualAdvance = 0;
        float sweptLength = actualAdvance;
        if (float.IsFinite(forceLimit))
            sweptLength += AdvanceBlockedEdge(bladeCenter, direction, indentation,
                Mathf.Max(0, Mathf.Abs(travel) - actualAdvance), ref toe);
        if (sweptLength > 0)
        {
            float horizontalWidth = settings.blade_width_m * Vector3.Cross(Vector3.up, crossBlade).magnitude;
            // At a shallow, nearly frictionless face the fitted beta may approach zero.
            // Limit indentation-dominated release to the soil actually probed ahead of the lip.
            float maxReach = unresolvedDepth > Mathf.Max(localCover, penetration)
                ? Mathf.Max(0, probeLength - Vector3.Dot(toe - bladeCenter, direction)) : float.PositiveInfinity;
            map.Soil.ExcavateFeeWedge(bucket, toe, direction, depth, horizontalWidth, FailureAngleDeg, sweptLength, maxReach);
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
