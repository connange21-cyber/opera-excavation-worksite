using System.Collections;
using System.Collections.Generic;
using UnityEngine;

/// <summary>
/// バケットにアタッチして、地面との接触時に粒子を生成する
/// </summary>
public class BucketRocks : MonoBehaviour
{
    [Tooltip("Only contacts inside the local cutting zones excavate terrain. Other contacts remain physical collisions.")]
    public bool restrictToCuttingZone;
    [Tooltip("Bucket frame for cutting and loading. With unrestricted cutting, contacts outside the zones release soil outside the bucket.")]
    public Transform cuttingFrame;
    public Bounds cuttingZone = new Bounds(new Vector3(0, 1.1f, 0), new Vector3(0.9f, 0.45f, 0.55f));
    [Tooltip("Extra cutting zones in the same bucket frame, e.g. a shallower section near the upper lip.")]
    public Bounds[] additionalCuttingZones = System.Array.Empty<Bounds>();
    SoilParticleSettings soil;
    Matrix4x4 previousCutFrame;
    bool hasCutFrame;

    void FixedUpdate()
    {
        hasCutFrame = soil && soil.Fee != null;
        if (hasCutFrame) previousCutFrame = (cuttingFrame ? cuttingFrame : transform).localToWorldMatrix;
    }

    internal Vector3 ContactTravel(Vector3 worldPoint)
    {
        if (!hasCutFrame) return Vector3.zero;
        var frame = cuttingFrame ? cuttingFrame : transform;
        return worldPoint - previousCutFrame.MultiplyPoint3x4(frame.InverseTransformPoint(worldPoint));
    }

    // Training rigs bind their own terrain before the bucket is activated.
    public void BindSoil(SoilParticleSettings owner) => soil = owner;

    public bool IsCuttingPoint(Vector3 worldPoint) => !restrictToCuttingZone || IsLoadingPoint(worldPoint);

    internal bool IsLoadingPoint(Vector3 worldPoint)
    {
        var frame = cuttingFrame ? cuttingFrame : transform;
        var point = frame.InverseTransformPoint(worldPoint);
        if (cuttingZone.Contains(point)) return true;
        foreach (var zone in additionalCuttingZones)
            if (zone.Contains(point)) return true;
        return false;
    }

    // The rear silhouette of the ZX120 convex bucket hull, measured in the prefab cutting frame (y,z metres).
    // Stop before the hinge and the tooth-end of the plate. Side and mouth contacts must not count as rear support.
    static readonly Vector2[] RearProfile = {
        new(-.145f,-.417f), new(.232f,-.710f), new(.387f,-.776f), new(.535f,-.766f),
        new(.668f,-.703f), new(.715f,-.650f), new(.96f,-.350f)
    };

    public bool IsRearContact(Vector3 worldPoint, Vector3 groundNormal)
    {
        var frame = cuttingFrame ? cuttingFrame : transform;
        Vector3 p = frame.InverseTransformPoint(worldPoint);
        if (p.y < RearProfile[0].x || p.y > RearProfile[RearProfile.Length - 1].x ||
            Mathf.Abs(p.x) > .37f) return false;
        Vector3 inward = frame.localToWorldMatrix.transpose.MultiplyVector(groundNormal).normalized;
        if (inward.z < .35f || Mathf.Abs(inward.x) > .70f) return false;
        for (int i = 1; i < RearProfile.Length; i++)
        {
            Vector2 a = RearProfile[i - 1], b = RearProfile[i];
            if (p.y > b.x) continue;
            float shellZ = Mathf.Lerp(a.y, b.y, (p.y - a.x) / (b.x - a.x));
            // Contact offsets, convex cooking and the rounded rear corners move the reported point slightly.
            return Mathf.Abs(p.z - shellZ) <= .065f;
        }
        return false;
    }

    private void Start()
    {
        if (!soil) soil = SoilParticleSettings.instance;
        if (soil) soil.RegisterBucket(gameObject);
    }

    private void OnDestroy()
    {
        if (soil) soil.UnregisterBucket(gameObject);
    }

    private void OnCollisionStay(Collision other)
    {
        if (soil) soil.OnBucketCollision(other, this);
    }

    private void OnCollisionEnter(Collision other)
    {
        if (soil && soil.Fee != null) soil.OnBucketCollision(other, this);
    }

    private void OnDrawGizmosSelected()
    {
        if (!restrictToCuttingZone) return;
        var previousMatrix = Gizmos.matrix;
        Gizmos.matrix = (cuttingFrame ? cuttingFrame : transform).localToWorldMatrix;
        Gizmos.color = Color.green;
        Gizmos.DrawWireCube(cuttingZone.center, cuttingZone.size);
        foreach (var zone in additionalCuttingZones)
            Gizmos.DrawWireCube(zone.center, zone.size);
        Gizmos.matrix = previousMatrix;
    }
}
