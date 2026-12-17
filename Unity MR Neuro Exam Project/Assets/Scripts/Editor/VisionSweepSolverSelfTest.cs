using UnityEditor;
using UnityEngine;

public static class VisionSweepSolverSelfTest
{
    [MenuItem("Tools/Calibration/Vision Sweep Self-Test")]
    public static void Run() { Debug.Log("[VisionSweep] " + VisionSweepSolver.SelfTest()); }
}
