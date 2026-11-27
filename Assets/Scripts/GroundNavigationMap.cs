using System;
using UnityEngine;

public sealed class GroundNavigationMap : MonoBehaviour
{
    [SerializeField] GameObject machinePrefab;
    [SerializeField] Collider ground;
    [SerializeField] GameObject sampleMarkers;
    GroundNavigationTraining trainer;

    // Opening the scene and pressing Play previews one trial without updating a policy.
    void Start()
    {
        if (!trainer) Begin(1, 1, 42, 60f, null, true);
    }

    public GroundNavigationTraining Begin(int episodes, int areas, int seed, float seconds, string checkpoint, bool evaluate)
    {
        if (trainer) throw new InvalidOperationException("This map already has a running experiment.");
        if (!machinePrefab || !ground) throw new InvalidOperationException("Assign the excavator prefab and flat plate in the map Inspector.");
        if (sampleMarkers) sampleMarkers.SetActive(false);
        trainer = gameObject.AddComponent<GroundNavigationTraining>();
        trainer.Configure(machinePrefab, episodes, areas, seed, seconds, checkpoint, evaluate, ground);
        return trainer;
    }
}
