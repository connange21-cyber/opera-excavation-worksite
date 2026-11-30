using System.Collections.Generic;
using UnityEngine;

// Manual worksite scale. Observe the terrain side so the reading includes every
// load-bearing bucket collider, even when only the back plate is touching.
[RequireComponent(typeof(TerrainCollider)), DisallowMultipleComponent]
public sealed class WorksiteBucketLoadSensor : MonoBehaviour
{
    readonly HashSet<Collider> bucketColliders = new();
    readonly HashSet<Collider> sampled = new();
    ArticulationBody bucket;
    float verticalImpulse, stepSeconds;

    public float VerticalForceN => stepSeconds > 0 ? verticalImpulse / stepSeconds : 0;

    public void Bind(ArticulationBody link)
    {
        bucket = link;
        enabled = link != null;
        bucketColliders.Clear();
        sampled.Clear();
        verticalImpulse = 0;
        stepSeconds = Time.fixedDeltaTime;
        if (!link) return;
        var inner = link.transform.Find("bucket_inner");
        var tipMarker = link.transform.Find("bucket_end_link");
        foreach (var shape in link.GetComponentsInChildren<Collider>(true))
        {
            if (shape.isTrigger || shape.attachedRigidbody || (tipMarker && shape.transform.IsChildOf(tipMarker))) continue;
            var body = shape.attachedArticulationBody;
            if (body == link || (body && inner && body.transform.IsChildOf(inner))) bucketColliders.Add(shape);
        }
    }

    void FixedUpdate()
    {
        // PhysX may omit stay callbacks for a sleeping articulation in static contact.
        if (sampled.Count > 0 && bucket && bucket.IsSleeping()) bucket.WakeUp();
        sampled.Clear();
        verticalImpulse = 0;
        stepSeconds = Time.fixedDeltaTime;
    }

    void OnCollisionEnter(Collision pair) => Sample(pair);
    void OnCollisionStay(Collision pair) => Sample(pair);

    void Sample(Collision pair)
    {
        if (!enabled || pair.contactCount == 0 || !bucketColliders.Contains(pair.collider) || !sampled.Add(pair.collider)) return;
        Vector3 outward = Vector3.zero;
        for (int i = 0; i < pair.contactCount; i++)
        {
            Vector3 normal = pair.GetContact(i).normal;
            outward += normal.y < 0 ? -normal : normal;
        }
        // The solver may swap the pair order. Orient the total pair impulse onto the
        // bucket once, then project onto world up (also on a sloping work surface).
        Vector3 impulse = pair.impulse;
        verticalImpulse += Vector3.Dot(impulse, outward) < 0 ? -impulse.y : impulse.y;
    }
}
