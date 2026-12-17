using System;
using System.IO;
using UnityEngine;

/// <summary>
/// Camera intrinsics and lens offset that the direct pipeline (camdirect mode 3) needs but cannot read
/// from MRUK, because MRUK's PassthroughCameraAccess is disabled in that mode. Mode 0 (MRUK) writes
/// &lt;persistentDataPath&gt;/camdirect_calib.json every time it publishes the intrinsics; mode 3 loads it.
/// If the file is missing the constants logged on device (Quest 3, 2026-12-02) are used and the log says so.
/// </summary>
public static class CamDirectCalib
{
    [Serializable]
    private class Json
    {
        public float fx, fy, cx, cy;
        public int width, height;
        public float lensPx, lensPy, lensPz, lensQx, lensQy, lensQz, lensQw;
        public string savedUtc;
    }

    public struct Data
    {
        public CameraIntrinsics SensorIntrinsics;   // sensor-native (1728x1728), as MRUK reports it
        public Vector3 LensPosition;                // head-local, Unity axes (MRUK LensOffset.position)
        public Quaternion LensRotation;             // MRUK LensOffset.rotation
        public bool FromFile;
    }

    private static string FilePath => Path.Combine(Application.persistentDataPath, "camdirect_calib.json");

    public static void Save(CameraIntrinsics sensor, Pose lensOffset)
    {
        try
        {
            var j = new Json
            {
                fx = sensor.fx, fy = sensor.fy, cx = sensor.cx, cy = sensor.cy,
                width = sensor.width, height = sensor.height,
                lensPx = lensOffset.position.x, lensPy = lensOffset.position.y, lensPz = lensOffset.position.z,
                lensQx = lensOffset.rotation.x, lensQy = lensOffset.rotation.y,
                lensQz = lensOffset.rotation.z, lensQw = lensOffset.rotation.w,
                savedUtc = DateTime.UtcNow.ToString("o"),
            };
            File.WriteAllText(FilePath, JsonUtility.ToJson(j, true));
            Debug.Log($"[CamDirect] cached MRUK calibration -> {FilePath} (fx={sensor.fx:F1} cx={sensor.cx:F1} cy={sensor.cy:F1} " +
                $"{sensor.width}x{sensor.height}, lens pos=({lensOffset.position.x:F4},{lensOffset.position.y:F4},{lensOffset.position.z:F4}))");
        }
        catch (Exception e) { Debug.LogWarning($"[CamDirect] calibration cache write failed: {e.Message}"); }
    }

    public static Data Load()
    {
        try
        {
            if (File.Exists(FilePath))
            {
                var j = JsonUtility.FromJson<Json>(File.ReadAllText(FilePath));
                if (j != null && j.width > 0 && j.fx > 0f)
                {
                    var q = new Quaternion(j.lensQx, j.lensQy, j.lensQz, j.lensQw);
                    if (q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w > 0.5f)
                    {
                        Debug.Log($"[CamDirect] calibration loaded from {FilePath} (saved {j.savedUtc})");
                        return new Data
                        {
                            SensorIntrinsics = MakeIntrinsics(j.fx, j.fy, j.cx, j.cy, j.width, j.height),
                            LensPosition = new Vector3(j.lensPx, j.lensPy, j.lensPz),
                            LensRotation = q.normalized,
                            FromFile = true,
                        };
                    }
                }
            }
        }
        catch (Exception e) { Debug.LogWarning($"[CamDirect] calibration cache read failed: {e.Message}"); }

        // Fallback: constants logged on device ("Passthrough intrinsics: fx=1168.0 ... res=1728x1728",
        // headLocal=(0.031,-0.018,0.063)); lens rotation from the Camera2 LENS_POSE_ROTATION of the left camera
        // (id 50) run through MRUK's formula. Approximate: run mode 0 once to cache the real values.
        var r = new Quaternion(-(-0.99536324f), -(1.4039884E-4f), -0.0054829307f, 0.09603072f);
        var lensRot = Quaternion.Inverse(r) * Quaternion.Euler(180f, 0f, 0f);
        Debug.LogWarning("[CamDirect] FALLBACK calibration (no camdirect_calib.json): run camdirect mode 0 once to cache MRUK's values.");
        return new Data
        {
            SensorIntrinsics = MakeIntrinsics(1168.0f, 1168.0f, 855.9f, 862.1f, 1728, 1728),
            LensPosition = new Vector3(0.031f, -0.018f, 0.063f),
            LensRotation = lensRot.normalized,
            FromFile = false,
        };
    }

    private static CameraIntrinsics MakeIntrinsics(float fx, float fy, float cx, float cy, int w, int h) =>
        new CameraIntrinsics
        {
            fx = fx, fy = fy, cx = cx, cy = cy, width = w, height = h,
            hfov = 2f * Mathf.Atan(w / (2f * fx)) * Mathf.Rad2Deg,
        };
}
