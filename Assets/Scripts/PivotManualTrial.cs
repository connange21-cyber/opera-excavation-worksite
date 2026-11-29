#if UNITY_EDITOR
using UnityEngine;

// Installed only by the manual pivot experiment after the worksite has started.
[DefaultExecutionOrder(-1100)]
public sealed class PivotManualTrial : MonoBehaviour
{
    public float RelativeGoal { get; set; } = 35f;
    ExcavationWorksite site;
    MeshCollider[] shells;
    PhysicsMaterial[] originalMaterials;
    PhysicsMaterial shellMaterial;
    float elapsed, startYaw;
    bool ready;

    void Awake()
    {
        site = GetComponent<ExcavationWorksite>();
        shells = site.Rig.GetComponentsInChildren<MeshCollider>();
        originalMaterials = new PhysicsMaterial[shells.Length];
        shellMaterial = new PhysicsMaterial("Manual pivot test bucket")
        {
            staticFriction = 1f, dynamicFriction = 1f,
            frictionCombine = PhysicsMaterialCombine.Maximum, hideFlags = HideFlags.DontSave
        };
        for (int i = 0; i < shells.Length; i++)
        {
            originalMaterials[i] = shells[i].sharedMaterial;
            shells[i].sharedMaterial = shellMaterial;
        }
    }

    void FixedUpdate()
    {
        if (ready) return;
        elapsed += Time.fixedDeltaTime;
        if (elapsed < .65f) return;

        // The reference trial measures its goal relative to the settled undercarriage.
        var rig = site.Rig;
        startYaw = rig.Heading;
        Vector3 origin = rig.Chassis.position;
        float radius = Mathf.Max(4f, Vector3.ProjectOnPlane(site.TravelTarget - origin, Vector3.up).magnitude);
        Vector3 target = origin + Quaternion.Euler(0f, startYaw + RelativeGoal, 0f) * Vector3.forward * radius;
        target.y = site.Map.SurfaceY(target) + .04f;
        site.SetTravelTarget(target);
        ready = true;

        Camera camera = Camera.main;
        if (camera && camera.orthographic)
        {
            Bounds bounds = new Bounds(origin, Vector3.zero);
            bounds.Encapsulate(target);
            foreach (Renderer part in site.Map.Machine.GetComponentsInChildren<Renderer>())
                bounds.Encapsulate(part.bounds);
            camera.transform.position = bounds.center - camera.transform.forward * 20f;
            camera.orthographicSize = (bounds.extents.magnitude + 1f) / Mathf.Min(1f, camera.aspect);
        }
    }

    void OnGUI()
    {
        var rig = site.Rig;
        if (!rig) return;
        GUILayout.BeginArea(new Rect(12, 168, 455, 104), GUI.skin.box);
        GUILayout.Label("피벗 수동 실험   |   버킷 마찰 1.0");
        if (ready)
        {
            float yaw = Mathf.DeltaAngle(startYaw, rig.Heading);
            float error = Mathf.DeltaAngle(rig.Heading, site.PivotGoalYaw);
            GUILayout.Label($"하부 회전 {yaw:F1}°    남은 각도 {error:F1}°    좌우 기울기 {rig.SideTiltDegrees:F1}°");
            GUILayout.Label($"관절 목표    붐 {rig.JointTarget(0):F1}°    암 {rig.JointTarget(1):F1}°    버킷 {rig.JointTarget(2):F1}°");
        }
        else GUILayout.Label("차체가 자리를 잡는 중입니다.");
        GUILayout.EndArea();
    }

    void OnDestroy()
    {
        if (!shellMaterial) return;
        for (int i = 0; i < shells.Length; i++)
            if (shells[i] && shells[i].sharedMaterial == shellMaterial) shells[i].sharedMaterial = originalMaterials[i];
        Destroy(shellMaterial);
    }
}
#endif
