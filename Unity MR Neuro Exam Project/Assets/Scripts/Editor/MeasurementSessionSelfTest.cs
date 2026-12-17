using UnityEditor;
using UnityEngine;

/// <summary>Play-mode integration checks using simulated Touch input and synthetic calibration data.
/// Run in a fresh Play session without a connected BLE arm. Stop Play afterwards to reset test state.
/// The ledger/sweep artifacts are written to the Editor persistent-data directory, never the headset.
/// Reflection injects recorded data and triggers the normal fit/file/event path without requiring BLE.
/// </summary>
public static class MeasurementSessionSelfTest
{
    [MenuItem("Tools/Tracking/Run Session B Self-Test (fresh Play mode)")]
    public static void Run()
    {
        if (!EditorApplication.isPlaying)
            throw new System.InvalidOperationException("Enter a fresh Play session first.");
        if (UnityEngine.Object.FindFirstObjectByType<Tracking.MeasurementSessionUI>()?.Session == null)
            throw new System.InvalidOperationException("Wait for the session panel to initialize before running tests.");
        if (HM10BluetoothManager.Instance != null && HM10BluetoothManager.Instance.ConnectionState == BLEConnectionState.Ready)
            throw new System.InvalidOperationException("Disconnect BLE before running synthetic session checks.");
        Debug.Log("[MeasurementSessionSelfTest] " + RunInput());
        Debug.Log("[MeasurementSessionSelfTest] " + RunLedger());
        Debug.Log("[MeasurementSessionSelfTest] " + RunAccepted());
        Debug.Log("[MeasurementSessionSelfTest] PASS: controller inputs, recording locks, accepted/rejected file collection, interruption and ledger persistence.");
    }
    private static object RunInput()
    {
        var checks=new System.Collections.Generic.List<string>();
        void Check(bool ok,string name){if(!ok)throw new System.Exception("FAIL: "+name);checks.Add(name);}
        var device=UnityEngine.InputSystem.InputSystem.AddDevice("OculusTouchController");
        UnityEngine.InputSystem.InputSystem.SetDeviceUsage(device,UnityEngine.InputSystem.CommonUsages.LeftHand);
        void Press(string name) { var c=(UnityEngine.InputSystem.Controls.ButtonControl)device[name];foreach(float value in new[]{1f,0f}) { using(var buffer=UnityEngine.InputSystem.LowLevel.StateEvent.From(device,out var ev)) { UnityEngine.InputSystem.InputControlExtensions.WriteValueIntoEvent(c,value,ev); UnityEngine.InputSystem.InputSystem.QueueEvent(ev); UnityEngine.InputSystem.InputSystem.Update(); } } }
        var conditions=UnityEngine.Object.FindFirstObjectByType<TrackingSessionConditions>();
        var lag=UnityEngine.Object.FindFirstObjectByType<VisionLagRecorder>();
        var cal=UnityEngine.Object.FindFirstObjectByType<VisionBleCalibrator>();
        var ui=UnityEngine.Object.FindFirstObjectByType<Tracking.MeasurementSessionUI>();
        try {
         Check(TrackingSessionConditions.ActiveLabel=="scene","initial condition is scene");
         foreach(var expected in new[]{"A","B","B+arc","B+arc+fused","A"}) { Press("secondaryButton");Check(TrackingSessionConditions.ActiveLabel==expected,"left Y -> "+expected); }
         Press("thumbstickClicked");Check(!lag.LagFixOn,"stick does nothing outside a recording");
         Press("primaryButton");Check(lag.IsRecording,"left X starts recorder");
         Press("secondaryButton");Check(TrackingSessionConditions.ActiveLabel=="A","Y locked during lag recording");
         Press("thumbstickClicked");Check(lag.LagFixOn,"left stick enables lag fix while recording");
         Press("primaryButton");Check(!lag.IsRecording && !lag.LagFixOn,"left X stops and resets lag fix");
         Check(System.IO.File.Exists(lag.LastPath),"lag CSV written");
         conditions.enabled=false;Press("secondaryButton");Check(TrackingSessionConditions.ActiveLabel=="A","disabled Y owner does not receive input");conditions.enabled=true;
         Press("secondaryButton");Check(TrackingSessionConditions.ActiveLabel=="B","reenabled Y fires once");
         ui.SelectRun(5);Check(TrackingSessionConditions.ActiveLabel=="B+arc+fused" && ui.SelectedRun==5,"run 6 selects fused condition");
         var estimator=UnityEngine.Object.FindFirstObjectByType<HingeAngleEstimator>();
         Check(estimator.UseFusedAngle && estimator.EffectiveLearnedSigmaFloorDeg==10f,"run 6 applies the 10-degree floor");
         Check(cal.BeginMeasurementSession() && !cal.ApplyCandidate(),"measurement mode blocks Apply");
         var state=typeof(VisionBleCalibrator).GetField("state",System.Reflection.BindingFlags.Instance|System.Reflection.BindingFlags.NonPublic);
         var started=typeof(VisionBleCalibrator).GetField("_recordingStarted",System.Reflection.BindingFlags.Instance|System.Reflection.BindingFlags.NonPublic);
         started.SetValue(cal,UnityEngine.Time.realtimeSinceStartup);state.SetValue(cal,VisionBleCalibrator.CalibrationState.RecordingFit);
         Press("primaryButton");Check(!lag.IsRecording,"X cannot start lag during calibration");
         Press("secondaryButton");Check(TrackingSessionConditions.ActiveLabel=="B+arc+fused","Y cannot contaminate active calibration");
         cal.CancelRecording();
         ui.SelectRun(0);ui.StartSelectedRun();Check(!cal.IsBusy,"missing capture/BLE cannot falsely start a run");
         Check(!estimator.UseFusedAngle && estimator.EffectiveLearnedSigmaFloorDeg==2f,"direct run restores the scene's 2-degree floor");
         return new {passed=checks.Count,checks};
        } finally { if(lag.IsRecording)lag.Toggle();cal.CancelRecording();UnityEngine.InputSystem.InputSystem.RemoveDevice(device); }


    }
    private static object RunLedger()
    {
        var checks=new System.Collections.Generic.List<string>();
        void Check(bool ok,string name){if(!ok)throw new System.Exception("FAIL: "+name);checks.Add(name);}
        var ui=UnityEngine.Object.FindFirstObjectByType<Tracking.MeasurementSessionUI>();
        var cal=UnityEngine.Object.FindFirstObjectByType<VisionBleCalibrator>();
        var flags=System.Reflection.BindingFlags.Instance|System.Reflection.BindingFlags.NonPublic;
        void Set(string n,object value)=>typeof(VisionBleCalibrator).GetField(n,flags).SetValue(cal,value);
        void BeginFakeRun(int index){ui.SelectRun(index);Check(cal.BeginMeasurementSession(),"begin measurement mode "+index);Set("_mappingAtStart",typeof(VisionBleCalibrator).GetMethod("CaptureMapping",flags).Invoke(cal,null));Set("_recordingStarted",UnityEngine.Time.realtimeSinceStartup);Set("state",VisionBleCalibrator.CalibrationState.RecordingFit);((System.Action)typeof(VisionBleCalibrator).GetField("RecordingStarted",flags).GetValue(cal))?.Invoke();}
        BeginFakeRun(0);
        Set("observationCount",0);Set("bleSampleCount",0);
        typeof(VisionBleCalibrator).GetMethod("StopRecordingAndFit",flags).Invoke(cal,null);
        Check(cal.State==VisionBleCalibrator.CalibrationState.Rejected,"invalid sweep rejected by real solver");
        Check(ui.Session.runs[0].status=="Saved" && System.IO.File.Exists(ui.Session.runs[0].sweepPath),"rejected completed sweep counts as saved with file");
        Check(ui.Session.runs[0].startedUtc.Length>0 && ui.Session.runs[0].endedUtc.Length>0,"timestamps recorded");
        Check(!cal.ApplyCandidate() && cal.ActiveProfile==null,"no profile applied after rejected sweep");
        BeginFakeRun(1);cal.CancelRecording();
        Check(ui.Session.runs[1].status=="Interrupted" && string.IsNullOrEmpty(ui.Session.runs[1].sweepPath),"cancel does not count as saved");
        ui.SelectRun(0);ui.StartSelectedRun();Check(!cal.IsBusy,"saved run cannot be overwritten");
        var path=(string)typeof(Tracking.MeasurementSessionUI).GetField("_manifestPath",flags).GetValue(ui);
        var saved=UnityEngine.JsonUtility.FromJson<Tracking.MeasurementSessionUI.SessionRecord>(System.IO.File.ReadAllText(path));
        Check(saved.runs[0].status=="Saved" && saved.runs[1].status=="Interrupted" && saved.runs[5].condition=="B+arc+fused","manifest persists conditions, distances and outcomes");
        return new {passed=checks.Count,checks,manifest=path,sweep=cal.LastSweepPath};

    }
    private static object RunAccepted()
    {
        var cal=UnityEngine.Object.FindFirstObjectByType<VisionBleCalibrator>();
        var ui=UnityEngine.Object.FindFirstObjectByType<Tracking.MeasurementSessionUI>();
        var flags=System.Reflection.BindingFlags.Instance|System.Reflection.BindingFlags.NonPublic;
        var fixture=typeof(VisionCalibrationSolverSelfTest).GetMethod("Generate",System.Reflection.BindingFlags.Static|System.Reflection.BindingFlags.NonPublic);
        System.Func<float,float> trajectory=t=> -55f+40f*UnityEngine.Mathf.Sin(2f*UnityEngine.Mathf.PI*0.35f*t)+7f*UnityEngine.Mathf.Sin(2f*UnityEngine.Mathf.PI*1.3f*t);
        var data=fixture.Invoke(null,new object[]{73421,1.06f,-4.5f,0.045f,2f,0.01f,trajectory,120f,null,true});
        var obs=(VisionCalibrationObservation[])data.GetType().GetField("Observations").GetValue(data);
        var ble=(VisionBleSample[])data.GetType().GetField("Ble").GetValue(data);
        void Set(string n,object v)=>typeof(VisionBleCalibrator).GetField(n,flags).SetValue(cal,v);
        ui.SelectRun(5);cal.BeginMeasurementSession();
        var recorded=(VisionCalibrationObservation[])typeof(VisionBleCalibrator).GetField("_observations",flags).GetValue(cal);
        System.Array.Copy(obs,recorded,obs.Length);
        System.Array.Copy(ble,(System.Array)typeof(VisionBleCalibrator).GetField("_bleRing",flags).GetValue(cal),ble.Length);
        Set("observationCount",obs.Length);Set("bleSampleCount",ble.Length);Set("_bleHead",0);
        Set("_mappingAtStart",typeof(VisionBleCalibrator).GetMethod("CaptureMapping",flags).Invoke(cal,null));
        Set("_recordingStarted",UnityEngine.Time.realtimeSinceStartup);Set("state",VisionBleCalibrator.CalibrationState.RecordingFit);
        ((System.Action)typeof(VisionBleCalibrator).GetField("RecordingStarted",flags).GetValue(cal))?.Invoke();
        // Route one frame through the normal observation handler. Keep the direct
        // angle intact for the fit, but make the fused output distinguishable in CSV.
        var sample=obs[0];
        float fused=sample.RawAngleDeg+13f;
        Set("observationCount",0);
        typeof(VisionBleCalibrator).GetMethod("OnHingeObservation",flags).Invoke(cal,new object[]{
            new HingeObservation(sample.CaptureTimestamp,sample.EmitTimestamp,sample.RawAngleDeg,
                sample.RawAngleDeg,fused,HingeObservationSource.Fused,sample.RawConfidence,
                sample.ScaledConfidence,sample.Trust,sample.RejectReason,sample.CropRect,
                sample.TipConfidence,sample.MidConfidence,sample.HingeConfidence,
                sample.KeypointDisagreementPx,sample.PassedEstimatorGates,sample.WasClamped)
        });
        Set("observationCount",obs.Length);
        typeof(VisionBleCalibrator).GetMethod("StopRecordingAndFit",flags).Invoke(cal,null);
        if(cal.State!=VisionBleCalibrator.CalibrationState.Fitted) throw new System.Exception("Fit failed: "+cal.MonitorStatus);
        var run=ui.Session.runs[5];
        if(run.status!="Saved" || cal.ActiveProfile!=null || cal.ApplyCandidate()) throw new System.Exception("Accepted sweep was not safely tracked");
        var replay=VisionCalibrationReplay.Load(run.sweepPath);
        if(!System.Array.Exists(replay.Observations,o=>o.Source==HingeObservationSource.Fused
            && Mathf.Approximately(o.RawAngleDeg,sample.RawAngleDeg)
            && Mathf.Approximately(o.EmittedAngleDeg,fused)))
            throw new System.Exception("CSV did not retain the distinct raw and emitted fused angles");
        if(run.learnedSigmaFloorDeg!=10f || string.IsNullOrEmpty(ui.Session.onnxSha256)
            || !replay.RecordedVerdict.Contains("learned_sigma_floor_deg=10")
            || !replay.RecordedVerdict.Contains("onnx_sha256="+ui.Session.onnxSha256))
            throw new System.Exception("Sweep and ledger did not record matching model and floor metadata");
        return new {accepted=true,saved=run.status,notApplied=cal.ActiveProfile==null,path=run.sweepPath};


    }
}

