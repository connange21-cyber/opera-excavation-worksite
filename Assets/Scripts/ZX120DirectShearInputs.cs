using System;
using System.Globalization;
using System.Linq;
using UnityEngine;

public enum ZX120NormalControl { ConstantStress, ConstantLoad }

public sealed partial class ZX120DirectShearBench
{
    [Header("Normal loading")]
    [Tooltip("Constant stress adjusts the platen force as the overlap area changes. Constant load holds the same force throughout the stroke.")]
    public ZX120NormalControl normalControl = ZX120NormalControl.ConstantStress;
    [Tooltip("Constant vertical force applied by the platen in kN. Each entry starts a fresh specimen.")]
    public float[] normalLoadKN = { 2f };

    [Header("Grain size distribution (radius in metres)")]
    [Tooltip("Radii are sampled uniformly by grain count. All grains use the template density, so their masses scale with radius cubed.")]
    [Min(0f)] public float minParticleRadiusM = 0.01f;
    [UnityEngine.Serialization.FormerlySerializedAs("visualRadiusM")]
    [Min(0f)] public float maxParticleRadiusM = 0.10f;
    [Tooltip("Use each grain's sampled radius for its spherical collider. Uncheck to use the fixed contact radius for every grain.")]
    public bool matchParticleRadius = true;
    [Min(0f)] public float fixedContactRadiusM = 0.05f;
    [Tooltip("Prepare a deeper, more tightly packed specimen. Clear to reproduce the original packing for comparison.")]
    public bool compactPacking = true;

    static readonly CultureInfo InputCulture = CultureInfo.InvariantCulture;
    static readonly string[] LoadModes = { "Stress (kPa)", "Load (kN)" };
    static readonly string[] RadiusModes = { "Same as particle", "Fixed r" };
    static readonly string[] PackingModes = { "Compact", "Original" };
    readonly LevelInput pressureField = new LevelInput();
    readonly LevelInput loadField = new LevelInput();
    readonly NumberInput minRadiusField = new NumberInput();
    readonly NumberInput maxRadiusField = new NumberInput();
    readonly NumberInput contactRadiusField = new NumberInput();
    bool showInputs = true;

    // Preserve unfinished typing across IMGUI events while allowing edits in the Inspector.
    sealed class NumberInput
    {
        public string text;
        float observed;

        public void Sync(float current)
        {
            if (text != null && current.Equals(observed)) return;
            observed = current;
            text = current.ToString("R", InputCulture);
        }

        public float Read(string label) => ParsePositive(text, label);
    }

    sealed class LevelInput
    {
        public string text;
        float[] observed;

        public void Sync(float[] values)
        {
            values = values ?? Array.Empty<float>();
            if (observed != null && values.SequenceEqual(observed)) return;
            observed = (float[])values.Clone();
            text = string.Join(", ", observed.Select(v => v.ToString("R", InputCulture)));
        }

        public float[] Read(string label)
        {
            var entries = text.Split(',');
            var values = new float[entries.Length];
            for (int i = 0; i < entries.Length; i++)
                values[i] = ParsePositive(entries[i], label + " " + (i + 1));
            return values;
        }
    }

    static float ParsePositive(string text, string label)
    {
        if (!float.TryParse(text, NumberStyles.Float, InputCulture, out float value) ||
            !Finite(value) || value <= 0f)
            throw new ArgumentException(label + " must be a positive number (use a decimal point).");
        return value;
    }

    void SyncExperimentInputs()
    {
        pressureField.Sync(normalStressKPa);
        loadField.Sync(normalLoadKN);
        minRadiusField.Sync(minParticleRadiusM);
        maxRadiusField.Sync(maxParticleRadiusM);
        contactRadiusField.Sync(fixedContactRadiusM);
    }

    void ApplyExperimentInputs()
    {
        SyncExperimentInputs();
        bool pressure = normalControl == ZX120NormalControl.ConstantStress;
        float[] levels = pressure ? pressureField.Read("Stress level") : loadField.Read("Load level");
        float min = minRadiusField.Read("Minimum particle radius");
        float max = maxRadiusField.Read("Maximum particle radius");
        float contact = matchParticleRadius ? fixedContactRadiusM : contactRadiusField.Read("Fixed contact radius");
        if (max < min) throw new ArgumentException("Maximum particle radius must be at least the minimum radius.");

        if (pressure) normalStressKPa = levels;
        else normalLoadKN = levels;
        minParticleRadiusM = min;
        maxParticleRadiusM = max;
        if (!matchParticleRadius) fixedContactRadiusM = contact;
    }

    void DrawExperimentInputs()
    {
        SyncExperimentInputs();
        if (GUILayout.Button(showInputs ? "▼  Test settings" : "▶  Test settings"))
            showInputs = !showInputs;
        if (!showInputs) return;

        bool wasEnabled = GUI.enabled;
        GUI.enabled = wasEnabled && !Running;
        normalControl = (ZX120NormalControl)GUILayout.Toolbar((int)normalControl, LoadModes);
        bool pressure = normalControl == ZX120NormalControl.ConstantStress;
        LevelInput field = pressure ? pressureField : loadField;
        GUILayout.Label(pressure ? "Normal stress levels (kPa)" : "Normal load levels (kN)");
        field.text = GUILayout.TextField(field.text);
        GUILayout.Label("One value or a comma-separated list.\nMohr fit needs 3 distinct levels.");

        GUILayout.Label("Particle radius range (m)");
        GUILayout.BeginHorizontal();
        GUILayout.Label("Min", GUILayout.Width(25));
        minRadiusField.text = GUILayout.TextField(minRadiusField.text);
        GUILayout.Label("Max", GUILayout.Width(26));
        maxRadiusField.text = GUILayout.TextField(maxRadiusField.text);
        GUILayout.EndHorizontal();
        GUILayout.Label("Uniform by count, constant grain density");
        GUILayout.Label("Specimen packing");
        compactPacking = GUILayout.Toolbar(compactPacking ? 0 : 1, PackingModes) == 0;

        GUILayout.Label("Collision radius of each grain");
        matchParticleRadius = GUILayout.Toolbar(matchParticleRadius ? 0 : 1, RadiusModes) == 0;
        if (!matchParticleRadius)
        {
            GUILayout.BeginHorizontal();
            GUILayout.Label("Fixed r (m)", GUILayout.Width(76));
            contactRadiusField.text = GUILayout.TextField(contactRadiusField.text);
            GUILayout.EndHorizontal();
        }
        GUI.enabled = wasEnabled;
        GUILayout.Space(4);
    }
}
