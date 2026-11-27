using System;
using System.Collections.Generic;
using System.Globalization;
using System.IO;
using UnityEngine;

public sealed partial class ZX120DirectShearBench : MonoBehaviour
{
    [Header("Excavation specimen (SimpleScene settings)")]
    public GameObject rockTemplate;
    [Min(0)] public float stickForceN = 30;
    [Min(0)] public float stickDistanceM = 0.3f;
    [Min(0)] public float repulseDistanceM = 0.05f;
    [Min(0)] public float repulseForceN;
    public int packingSeed = 120;

    [Header("Direct shear series")]
    public float[] normalStressKPa = { 1f, 2f, 4f };
    [Min(0.001f)] public float speedMps = 0.035f;
    [Min(0.01f)] public float travelM = 0.35f;

    enum Stage { Ready, Seating, Shearing, Complete, Stopped }
    Stage stage;
    public bool Finished => stage == Stage.Complete;
    public bool Running => stage == Stage.Seating || stage == Stage.Shearing;
    public string Phase => stage.ToString();
    public string Error { get; private set; } = "";

    readonly ZX120DirectShearResults results = new ZX120DirectShearResults();
    readonly List<Vector2> curve = new List<Vector2>();
    GameObject fixture;
    ZX120ShearSpecimen specimen;
    ZX120DirectShearApparatus apparatus;
    Camera viewCamera;
    sealed class SeriesSettings
    {
        public GameObject Template;
        public float Strength, StickDistance, RepulseDistance, RepulseForce, MinRadius, MaxRadius, FixedRadius, Speed, Travel;
        public ZX120GrainColliderMode ColliderMode;
        public bool CompactPacking;
        public ZX120NormalControl LoadMode;
        public int Seed;
        public float[] Loads, Strengths;
        public float StickAt(int index) => Strengths[index / Loads.Length];
    }
    SeriesSettings settings;
    float savedStep, savedMaxFrameTime, physicsStep;
    int run, selectedSeries, view;
    float stageTime, stableTime, blockTime, sumNormal, sumShear, sumArea, sumTravel, previousLid;
    float normal, shear, sigma, tau, peakForce, measuredTargetIntegral, observedTime, actualTravel;
    float seatedHeight;
    float SolidFraction(float height) => specimen.ColliderSolidVolumeM3 / (ZX120DirectShearApparatus.InitialAreaM2 * height);
    string exported = "", message = "";
    int Total => settings == null ? 0 : settings.Strengths.Length * settings.Loads.Length;
    float Load => settings.Loads[run % settings.Loads.Length];
    bool ForceControlled => settings.LoadMode == ZX120NormalControl.ConstantLoad;
    string TargetUnit => ForceControlled ? "kN" : "kPa";
    float MeasuredTarget => ForceControlled ? normal / 1000f : sigma;
    float Stick => settings.StickAt(run);
    static bool Finite(float v) => !float.IsNaN(v) && !float.IsInfinity(v);

    void Awake()
    {
        viewCamera = Camera.main;
        if (viewCamera)
        {
            viewCamera.transform.position = new Vector3(1.6f, 1.65f, -3.4f);
            viewCamera.transform.LookAt(new Vector3(0.10f, 0.42f, 0));
        }
        savedStep = Time.fixedDeltaTime;
        savedMaxFrameTime = Time.maximumDeltaTime;
    }

    void Start()
    {
        if (Running) return;
        try { BuildTrial(Snapshot(false), 0); FreezeFixture(); }
        catch (Exception e) { StopWithError(e.Message); }
    }

    SeriesSettings Snapshot(bool compare)
    {
        ApplyExperimentInputs();
        if (!rockTemplate || !Finite(stickForceN) || stickForceN < 0 ||
            !Finite(stickDistanceM) || stickDistanceM < 0 || !Finite(repulseDistanceM) || repulseDistanceM < 0 ||
            !Finite(repulseForceN) || repulseForceN < 0)
            throw new ArgumentException("Check the grain template, interaction distances and forces in the Inspector.");
        if (!(Finite(speedMps) && speedMps > 0 && Finite(travelM) && travelM > 0 &&
              travelM <= ZX120DirectShearApparatus.TravelLimitM && travelM / speedMps >= 1f))
            throw new ArgumentException("Choose a positive speed and a stroke of up to 0.36 m lasting at least 1 s.");
        return new SeriesSettings
        {
            Template = rockTemplate, Strength = stickForceN, StickDistance = stickDistanceM,
            RepulseDistance = repulseDistanceM, RepulseForce = repulseForceN, Speed = speedMps, Travel = travelM,
            Seed = packingSeed, MinRadius = minParticleRadiusM, MaxRadius = maxParticleRadiusM, FixedRadius = fixedContactRadiusM,
            ColliderMode = matchParticleRadius ? ZX120GrainColliderMode.SameAsParticle : ZX120GrainColliderMode.FixedRadius,
            CompactPacking = compactPacking,
            LoadMode = normalControl,
            Loads = (float[])(normalControl == ZX120NormalControl.ConstantLoad ? normalLoadKN : normalStressKPa).Clone(),
            Strengths = compare && stickForceN > 0 ? new[] { 0f, stickForceN } : new[] { stickForceN }
        };
    }

    void BuildTrial(SeriesSettings next, int nextRun)
    {
        var newFixture = new GameObject("Split shear box");
        ZX120ShearSpecimen newSpecimen;
        ZX120DirectShearApparatus newApparatus;
        float nextStep;
        try
        {
            newFixture.transform.SetParent(transform, false);
            var grains = new GameObject("Excavation specimen");
            grains.transform.SetParent(newFixture.transform, false);
            newSpecimen = grains.AddComponent<ZX120ShearSpecimen>();
            newSpecimen.rockTemplate = next.Template;
            newSpecimen.minParticleRadiusM = next.MinRadius;
            newSpecimen.maxParticleRadiusM = next.MaxRadius;
            newSpecimen.colliderMode = next.ColliderMode;
            newSpecimen.compactPacking = next.CompactPacking;
            newSpecimen.fixedColliderRadiusM = next.FixedRadius;
            newSpecimen.stickDistance = next.StickDistance;
            newSpecimen.repulseDistance = next.RepulseDistance;
            newSpecimen.repulseForce = next.RepulseForce;
            newSpecimen.InteractionFraction = 0;
            newSpecimen.Fill(Vector3.zero, ZX120DirectShearApparatus.InsideLengthM, ZX120DirectShearApparatus.InsideWidthM, 4, next.Seed, next.StickAt(nextRun));
            // Limit free displacement under a full interaction force to half the smallest contact radius in one step.
            // Use the same step throughout the comparison.
            float strongest = Mathf.Max(next.Strength, next.RepulseForce);
            const float referenceStep = 0.01f;
            float steps = strongest > 0
                ? referenceStep * Mathf.Sqrt(strongest / (newSpecimen.MinGrainMassKg * newSpecimen.MinColliderRadiusM)) : 1f;
            if (!Finite(steps) || steps >= int.MaxValue)
                throw new ArgumentException("Particle mass and force require a time step outside the supported range.");
            nextStep = referenceStep / Mathf.Max(1f, Mathf.Ceil(steps));
            newApparatus = newFixture.AddComponent<ZX120DirectShearApparatus>();
            newApparatus.Build(grains.transform, newSpecimen.TopY);
        }
        catch
        {
            newFixture.SetActive(false);
            Destroy(newFixture);
            throw;
        }
        if (fixture) { fixture.SetActive(false); Destroy(fixture); }
        fixture = newFixture;
        specimen = newSpecimen;
        apparatus = newApparatus;
        settings = next;
        run = nextRun;
        physicsStep = nextStep;
        Time.fixedDeltaTime = physicsStep;
        // Keep Run/Stop controls responsive when many fine physics steps would accumulate in one frame.
        if (!Application.isBatchMode)
            Time.maximumDeltaTime = Mathf.Min(savedMaxFrameTime, 12 * physicsStep);
        normal = shear = sigma = tau = peakForce = actualTravel = measuredTargetIntegral = observedTime = stableTime = stageTime = 0;
        previousLid = apparatus.PlatenBottomM;
        seatedHeight = 0f;
        ClearBlock();
        curve.Clear();
    }

    void FreezeFixture()
    {
        if (specimen) specimen.enabled = false;
        if (fixture)
            foreach (var body in fixture.GetComponentsInChildren<Rigidbody>())
                body.isKinematic = true;
        RestoreTiming();
    }

    public void StartSeries(bool compare)
    {
        if (Running) return;
        try
        {
            BuildTrial(Snapshot(compare), 0);
            results.Clear();
            view = 0;
            Error = message = exported = "";
            BeginTrial();
        }
        catch (Exception e)
        {
            Error = e.Message;
            if (!fixture) stage = Stage.Stopped;
            Debug.LogWarning("Direct shear: " + Error, this);
        }
    }

    void BeginTrial()
    {
        selectedSeries = run / settings.Loads.Length;
        stage = Stage.Seating;
        results.BeginRun(Stick, Load, settings.LoadMode);
    }

    void StopWithError(string reason)
    {
        Error = reason; stage = Stage.Stopped; results.EndRun(false);
        FreezeFixture();
        Debug.LogWarning("Direct shear: " + reason, this);
    }

    void ClearBlock() { blockTime = sumNormal = sumShear = sumTravel = sumArea = 0; }

    void FixedUpdate()
    {
        if (!apparatus || !Running) return;
        float dt = Time.fixedDeltaTime;
        stageTime += dt;
        // Establish contacts under gravity first. Finish ramping before collecting shear data.
        specimen.InteractionFraction = stage == Stage.Seating ? Mathf.Clamp01((stageTime - 0.35f) / 0.75f) : 1f;
        bool last = stage == Stage.Shearing && apparatus.CommandedDisplacementM >= settings.Travel - 0.00001f;
        blockTime += dt;
        sumNormal += apparatus.NormalReactionN * dt;
        sumShear += apparatus.HorizontalResistanceN * dt;
        sumArea += apparatus.OverlapAreaM2 * dt;
        sumTravel += apparatus.DisplacementM * dt;
        if (blockTime >= 0.19f || last)
        {
            bool completeWindow = blockTime >= 0.10f;
            if (completeWindow)
            {
                normal = sumNormal / blockTime; shear = sumShear / blockTime;
                float area = sumArea / blockTime;
                actualTravel = sumTravel / blockTime;
                sigma = normal / (1000 * area); tau = shear / (1000 * area);
                if (!Finite(sigma) || !Finite(tau) || !apparatus.IsConfined ||
                    !specimen.AllGrainsInside(apparatus.DisplacementM, ZX120DirectShearApparatus.InsideLengthM,
                        ZX120DirectShearApparatus.InsideWidthM, apparatus.PlatenBottomM))
                { StopWithError("Specimen lost confinement or produced an invalid reaction."); return; }
                if (stage == Stage.Seating)
                {
                    bool settled = stageTime >= 1.4f && Mathf.Abs(MeasuredTarget - Load) <= 0.12f * Load &&
                                   Mathf.Abs(previousLid - apparatus.PlatenBottomM) < 0.004f;
                    stableTime = settled ? stableTime + blockTime : 0;
                    previousLid = apparatus.PlatenBottomM;
                }
                else
                {
                    results.AddSample(stageTime - blockTime / 2, actualTravel, normal, shear, area);
                    peakForce = Mathf.Max(peakForce, shear);
                    measuredTargetIntegral += MeasuredTarget * blockTime; observedTime += blockTime;
                    curve.Add(new Vector2(actualTravel, shear));
                }
            }
            ClearBlock();
        }
        if (stage == Stage.Seating && stableTime >= 0.5f)
        {
            seatedHeight = apparatus.PlatenBottomM;
            results.RecordSeating(seatedHeight, SolidFraction(seatedHeight));
            stage = Stage.Shearing; stageTime = 0; peakForce = 0; ClearBlock();
        }
        if (stage == Stage.Seating && stageTime > 12)
        { StopWithError($"Normal loading did not settle at {Load:G3} {TargetUnit} (measured {MeasuredTarget:F2} {TargetUnit})."); return; }
        if (last)
        {
            if (Mathf.Abs(apparatus.DisplacementM - settings.Travel) > 0.01f || observedTime == 0 ||
                Mathf.Abs(measuredTargetIntegral / observedTime - Load) > 0.12f * Load || peakForce <= 0)
            { StopWithError("Stroke, measured normal loading or resisting force failed the trial check."); return; }
            results.EndRun();
            Debug.Log($"DIRECT_SHEAR_RUN {run + 1}/{Total} stick={Stick} target_{TargetUnit}={Load} mean_{TargetUnit}={measuredTargetIntegral / observedTime:F3} peak_N={peakForce:F1}");
            if (run + 1 < Total)
            {
                try { BuildTrial(settings, run + 1); BeginTrial(); }
                catch (Exception e) { StopWithError(e.Message); }
            }
            else { stage = Stage.Complete; view = 1; FreezeFixture(); }
            return;
        }
        float target = stage == Stage.Seating ? Load * Mathf.Clamp01(stageTime / 0.9f) : Load;
        apparatus.BeginStep(target, stage == Stage.Shearing ? settings.Speed : 0, settings.Travel, dt, settings.LoadMode);
    }

    public string ExportResults(string rootDirectory = null)
    {
        if (!specimen || specimen.Count == 0)
            throw new InvalidOperationException("Build a valid specimen before exporting its test data.");
        if (rootDirectory == null && Application.isEditor)
            rootDirectory = Path.GetFullPath(Path.Combine(Application.dataPath, "..", "ShearTestResults"));
        exported = results.Export(rootDirectory);
        var grain0 = specimen.Sizes[0];
        double grainDensity = grain0.MassKg / (4d * Math.PI / 3d * Math.Pow(grain0.ParticleRadiusM, 3));
        string protocol = string.Format(CultureInfo.InvariantCulture,
            "seed,grains,particle_radius_min_m,particle_radius_max_m,contact_mode,fixed_contact_radius_m," +
            "actual_particle_radius_min_m,actual_particle_radius_max_m,actual_contact_radius_min_m,actual_contact_radius_max_m," +
            "total_grain_mass_kg,loading_mode,stick_distance_m,repulse_distance_m,repulse_force_N,speed_m_s,travel_m," +
            "box_length_m,box_width_m,physics_dt_s,sample_window_s,grain_density_kg_m3,packing_mode,wall_height_m,prepared_height_m,prepared_collider_solid_fraction\n" +
            "{0},{1},{2},{3},{4},{5},{6},{7},{8},{9},{10},{11},{12},{13},{14},{15},{16},{17},{18},{19},0.19,{20},{21},{22},{23},{24}\n",
            settings.Seed, specimen.Count, settings.MinRadius, settings.MaxRadius, settings.ColliderMode,
            settings.ColliderMode == ZX120GrainColliderMode.FixedRadius ? settings.FixedRadius.ToString("R", CultureInfo.InvariantCulture) : "",
            specimen.MinParticleRadiusM, specimen.MaxParticleRadiusM, specimen.MinColliderRadiusM, specimen.MaxColliderRadiusM,
            specimen.TotalMassKg, settings.LoadMode, settings.StickDistance, settings.RepulseDistance, settings.RepulseForce, settings.Speed, settings.Travel,
            ZX120DirectShearApparatus.InsideLengthM, ZX120DirectShearApparatus.InsideWidthM, physicsStep, grainDensity,
            settings.CompactPacking ? "Compact" : "Original", ZX120DirectShearApparatus.WallTopM, specimen.TopY, SolidFraction(specimen.TopY));
        File.WriteAllText(Path.Combine(exported, "protocol.csv"), protocol);
        using (var output = File.CreateText(Path.Combine(exported, "grains.csv")))
        {
            output.WriteLine("grain_id,particle_radius_m,contact_radius_m,mass_kg");
            int id = 0;
            foreach (var grain in specimen.Sizes)
                output.WriteLine(FormattableString.Invariant($"{++id},{grain.ParticleRadiusM:R},{grain.ColliderRadiusM:R},{grain.MassKg:R}"));
        }
        return exported;
    }

    void RestoreTiming()
    {
        if (savedStep <= 0) return;
        Time.maximumDeltaTime = savedMaxFrameTime;
        Time.fixedDeltaTime = savedStep;
    }

    void OnDestroy() => RestoreTiming();

    void OnDrawGizmos()
    {
        if (Application.isPlaying) return;
        float split = ZX120DirectShearApparatus.SplitHeightM;
        float length = ZX120DirectShearApparatus.InsideLengthM, width = ZX120DirectShearApparatus.InsideWidthM;
        Gizmos.color = new Color(0.16f, 0.60f, 0.78f);
        Gizmos.DrawWireCube(Vector3.up * (split / 2), new Vector3(length, split, width));
        Gizmos.color = new Color(1f, 0.56f, 0.12f);
        Gizmos.DrawWireCube(Vector3.up * (split + 0.33f), new Vector3(length, 0.65f, width));
    }

    const float Panel = 295;
    float UiScale => Mathf.Max(0.45f, Mathf.Min(Screen.height / 650f, Screen.width / 840f, 1.55f));
    static readonly Color PanelColor = new Color(0.08f, 0.11f, 0.13f, 0.98f);
    static readonly Color Accent = new Color(0.37f, 0.85f, 0.84f);
    Vector2 scroll;
    void Update()
    {
        if (viewCamera)
        {
            float edge = Mathf.Clamp(Panel * UiScale / Mathf.Max(1, Screen.width), 0, 0.70f);
            viewCamera.rect = new Rect(edge, 0, 1 - edge, 1);
        }
    }

    static void FillRect(Rect rect, Color color)
    {
        var saved = GUI.color; GUI.color = color;
        GUI.DrawTexture(rect, Texture2D.whiteTexture); GUI.color = saved;
    }

    void OnGUI()
    {
        var matrix = GUI.matrix;
        float scale = UiScale, width = Screen.width / scale, height = Screen.height / scale;
        GUI.matrix = Matrix4x4.Scale(new Vector3(scale, scale, 1));
        FillRect(new Rect(0, 0, Panel, height), PanelColor);
        GUILayout.BeginArea(new Rect(14, 12, Panel - 28, height - 24));
        scroll = GUILayout.BeginScrollView(scroll, GUIStyle.none, GUI.skin.verticalScrollbar);
        GUILayout.Label("<b>DIRECT SHEAR TEST</b>");
        GUILayout.Label(specimen ? $"{specimen.Count} excavation grains   |   Seed {settings.Seed}" : "Preparing specimen");
        GUILayout.Space(7);
        view = GUILayout.Toolbar(view, new[] { "Shear box", "Mohr circles" });
        GUILayout.Space(7);
        string status = Running ? $"{Phase}   ·   Trial {run + 1} / {Total}" : Phase;
        GUILayout.Label("<b>" + status + "</b>");
        if (run < Total)
        {
            float heightM = seatedHeight > 0 ? seatedHeight : specimen.TopY;
            string bed = seatedHeight > 0 ? "Seated bed" : "Prepared bed";
            GUILayout.Label($"{bed}    {heightM:F2} / {ZX120DirectShearApparatus.WallTopM:F2} m\nSolid fraction (colliders)    {SolidFraction(heightM):P1}");
            GUILayout.Label($"Stick Force    {Stick:G4} N\nNormal target    {Load:G4} {TargetUnit}");
            GUILayout.Label($"Upper box travel    {actualTravel * 1000:F1} mm\nNormal reaction    {normal:F0} N  /  {sigma:F2} kPa\nShear resistance    {shear:F0} N  /  {tau:F2} kPa\nPeak resistance    {peakForce:F0} N");
        }
        GUILayout.Space(7);
        DrawExperimentInputs();
        GUI.enabled = !Running;
        if (GUILayout.Button($"Run at {stickForceN:G4} N")) StartSeries(false);
        if (GUILayout.Button($"Compare 0 and {stickForceN:G4} N")) StartSeries(true);
        GUI.enabled = Running;
        if (GUILayout.Button("Stop series")) { results.EndRun(false); stage = Stage.Stopped; FreezeFixture(); message = "Series stopped."; }
        GUI.enabled = !Running && (Finished || stage == Stage.Stopped) && specimen && specimen.Count > 0;
        if (GUILayout.Button("Export CSV and plots"))
        {
            try { ExportResults(); message = "Saved to " + exported; }
            catch (Exception ex) { message = ex.Message; }
        }
        GUI.enabled = true;
        if (settings != null && view == 1)
        {
            GUILayout.Space(8);
            if (settings.Strengths.Length > 1)
                selectedSeries = GUILayout.Toolbar(selectedSeries, new[] { "0 N", $"{settings.Strength:G4} N" });
            GUILayout.Label(results.Summary(settings.Strengths[selectedSeries]));
            GUILayout.Label(results.PeakReadings(settings.Strengths[selectedSeries]));
        }
        GUILayout.Space(5);
        if (Error.Length > 0) GUILayout.Label(Error);
        if (message.Length > 0) GUILayout.Label(message);
        GUILayout.EndScrollView(); GUILayout.EndArea();
        var chart = new Rect(Panel + 8, 8, width - Panel - 16, height - 16);
        if (view == 1 && settings != null)
        {
            FillRect(chart, PanelColor);
            results.DrawPlot(chart, settings.Strengths[selectedSeries]);
        }
        else if (curve.Count > 1)
        {
            DrawTrace(new Rect(Panel + 14, height - 130, Mathf.Min(430, width - Panel - 28), 115));
        }
        GUI.matrix = matrix;
    }

    void DrawTrace(Rect r)
    {
        FillRect(r, PanelColor);
        GUI.Label(new Rect(r.x + 8, r.y + 3, r.width - 16, 22), $"Shear resistance (N)    /    travel (mm)");
        var graph = new Rect(r.x + 45, r.y + 30, r.width - 62, r.height - 55);
        float hi = Mathf.Max(10, peakForce);
        GUI.Label(new Rect(r.x + 3, graph.y - 7, 44, 20), hi.ToString("F0"));
        GUI.Label(new Rect(r.x + 20, graph.yMax - 8, 24, 20), "0");
        GUI.Label(new Rect(graph.x, graph.yMax + 1, 30, 20), "0");
        GUI.Label(new Rect(graph.xMax - 40, graph.yMax + 1, 52, 20), $"{settings.Travel * 1000:F0}");
        FillRect(new Rect(graph.x, graph.y, 1, graph.height), Color.gray);
        FillRect(new Rect(graph.x, graph.yMax, graph.width, 1), Color.gray);
        if (Event.current.type != EventType.Repaint) return;
        Vector2 prev = default;
        foreach (var p in curve)
        {
            var pos = new Vector2(graph.x + Mathf.Clamp01(p.x / settings.Travel) * graph.width,
                graph.yMax - Mathf.Clamp01(p.y / hi) * graph.height);
            if (prev != default)
            {
                Vector2 d = pos - prev;
                var oldMatrix = GUI.matrix;
                GUIUtility.RotateAroundPivot(Mathf.Atan2(d.y, d.x) * Mathf.Rad2Deg, prev);
                FillRect(new Rect(prev.x, prev.y, d.magnitude, 1.7f), Accent);
                GUI.matrix = oldMatrix;
            }
            prev = pos;
        }
    }
}
