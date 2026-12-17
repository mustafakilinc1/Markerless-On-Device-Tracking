// CamDirectProbe.java - latency/exposure probe for the Quest passthrough camera via Camera2.
// Stage 1 of "read the camera directly": measures when a frame reaches a Camera2 client
// (ImageReader.onImageAvailable time minus SENSOR_TIMESTAMP) and what exposure / frame
// duration / AE state the HAL uses. Pixels are NOT used; each Image is closed immediately.
// Driven from Assets/Scripts/Tracking/CamDirectProbe.cs. Recipe (two surfaces, dummy
// SurfaceTexture) taken from the older Camera2Bridge.java that worked on Horizon OS.
package com.unity.mrtrainer;

import android.content.Context;
import android.graphics.ImageFormat;
import android.graphics.SurfaceTexture;
import android.hardware.camera2.CameraAccessException;
import android.hardware.camera2.CameraCaptureSession;
import android.hardware.camera2.CameraCharacteristics;
import android.hardware.camera2.CameraDevice;
import android.hardware.camera2.CameraManager;
import android.hardware.camera2.CaptureRequest;
import android.hardware.camera2.CaptureResult;
import android.hardware.camera2.TotalCaptureResult;
import android.hardware.camera2.params.OutputConfiguration;
import android.hardware.camera2.params.SessionConfiguration;
import android.hardware.camera2.params.StreamConfigurationMap;
import android.media.Image;
import android.media.ImageReader;
import android.os.Handler;
import android.os.HandlerThread;
import android.os.SystemClock;
import android.util.Log;
import android.util.Range;
import android.util.Size;
import android.view.Surface;

import java.util.ArrayList;
import java.util.Arrays;
import java.util.List;
import java.util.concurrent.Executor;

public class CamDirectProbe
{
    private static final String TAG = "CamDirect";

    private static final CameraCharacteristics.Key<Integer> KEY_SOURCE =
        new CameraCharacteristics.Key<Integer>("com.meta.extra_metadata.camera_source", Integer.class);
    private static final CameraCharacteristics.Key<Integer> KEY_POSITION =
        new CameraCharacteristics.Key<Integer>("com.meta.extra_metadata.position", Integer.class);

    private final Object _lock = new Object();
    private Context _ctx;
    private CameraManager _mgr;
    private HandlerThread _thread;
    private Handler _handler;
    private CameraDevice _device;
    private CameraCaptureSession _session;
    private ImageReader _reader;
    private SurfaceTexture _dummyTex;
    private Surface _dummySurface;
    private String _id;
    private volatile boolean _running;
    private volatile String _status = "idle";
    private volatile String _error = "";
    private boolean _tsRealtime = true;

    // request config
    private int _w = 1280, _h = 960, _fpsReq = 0, _expMs = 0, _isoReq = 0;
    private String _posWanted = "right";
    private String _idForced = null;
    private String _fpsRangeUsed = "default";
    private boolean _manualApplied = false;

    // stats (guarded by _lock); reset on every drain
    private long _n, _nRes;
    private double _lagSum, _lagMin = 1e18, _lagMax = -1e18;
    // Latency loop 12/11: 2 ms buckets of arrival lag (0..80 ms; last bucket = overflow), logged in drain().
    private final int[] _lagHist = new int[41];
    private double _expSum, _expMin = 1e18, _expMax = -1e18;
    private double _durSum;
    private long _lastTs = 0;
    private double _dtSum;
    private long _dtN;
    private int _aeState = -1, _aeMode = -1;
    private long _expNsLast, _durNsLast;
    private int _isoLast;
    private long _total;
    private int _dbgLagLines = 0;

    // direct mode (camdirect 3): frames go to native preprocessing + qinfer on this camera thread
    private volatile long _qiSession = 0;
    private long _nProc, _nSkip, _nErr;
    private double _natMsSum, _natMsMax;
    private long _totalProc, _totalSkip;
    private String _nativeErr = "";
    private boolean _nativeBroken = false;
    private long _firstFrameMs = -1, _startMs;

    public CamDirectProbe(Context ctx) { _ctx = ctx; }

    // Latency loop 12/11: <externalFilesDir>/camdirect_java.txt, space-separated key=value, read at start().
    //   imgs=N  ImageReader maxImages (default 3)
    //   copy=1  copy the YUV planes into own buffers and close the Image before nativeOnFrame, so the
    //           camera gets its buffer back at once (holding it through processing starves the HAL).
    //   dummy=1 add the old dummy SurfaceTexture output (default off since 12/11)
    //   frames=1 write per-frame rows to <externalFilesDir>/camdirect_frames.csv
    private int _imgs = 3;
    private boolean _copy = false;
    private boolean _useDummy = false;  // 12/11: the dummy output cost 4-5 ms camera lag (docs/camera-latency-2026-12-11.md); dummy=1 restores it
    //   tpl=preview|record|still|zsl|manual  capture template (default preview)
    //   isp=off|fast  ISP stages (noise reduction, edge, hot pixel, aberration, shading, tonemap, stats maps)
    //   prio=N   android.os.Process thread priority of the camera handler thread (e.g. -8 display, -19 urgent audio)
    //   nores=1  no per-frame CaptureCallback (exposure stats are then not logged)
    private String _tpl = "preview", _isp = "";
    private int _prio = Integer.MIN_VALUE;
    private boolean _noRes = false;
    private java.io.BufferedWriter _framesOut;
    private final java.nio.ByteBuffer[][] _cpy = new java.nio.ByteBuffer[2][3];
    private int _cpyIdx = 0;

    private void readJavaOptions()
    {
        try {
            java.io.File f = new java.io.File(_ctx.getExternalFilesDir(null), "camdirect_java.txt");
            if (!f.exists()) return;
            byte[] b = java.nio.file.Files.readAllBytes(f.toPath());
            for (String t : new String(b, "UTF-8").trim().split("\\s+")) {
                int e = t.indexOf('=');
                if (e <= 0) continue;
                String k = t.substring(0, e), v = t.substring(e + 1);
                if (k.equals("imgs")) _imgs = Math.max(2, Math.min(16, Integer.parseInt(v)));
                else if (k.equals("copy")) _copy = !v.equals("0");
                else if (k.equals("dummy")) _useDummy = !v.equals("0");
                else if (k.equals("tpl")) _tpl = v;
                else if (k.equals("isp")) _isp = v;
                else if (k.equals("prio")) _prio = Integer.parseInt(v);
                else if (k.equals("nores")) _noRes = !v.equals("0");
                else if (k.equals("frames") && !v.equals("0")) {
                    _framesOut = new java.io.BufferedWriter(new java.io.FileWriter(
                        new java.io.File(_ctx.getExternalFilesDir(null), "camdirect_frames.csv")), 1 << 16);
                    _framesOut.write("sensor_ts_ns,arrival_ns,done_ns,nres\n");
                }
            }
            Log.i(TAG, "camdirect_java.txt: imgs=" + _imgs + " copy=" + _copy + " dummy=" + _useDummy + " frames=" + (_framesOut != null)
                + " tpl=" + _tpl + " isp=" + _isp + " prio=" + _prio + " nores=" + _noRes);
        } catch (Throwable t) { Log.w(TAG, "camdirect_java.txt: " + t); }
    }

    private static java.nio.ByteBuffer copyPlane(java.nio.ByteBuffer src, java.nio.ByteBuffer dst)
    {
        int n = src.remaining();
        if (dst == null || dst.capacity() < n) dst = java.nio.ByteBuffer.allocateDirect(n);
        dst.clear();
        dst.put(src.duplicate());
        dst.flip();
        return dst;
    }

    /** Native QiSession* (0 = probe only, pixels unused). Call before start(). */
    // Guards _qiSession against the camera thread's nativeOnFrame call: once setNativeSession returns, no frame is
    // still running on (or about to use) the previous session, so the caller may destroy it (runtime model switch).
    private final Object _sessLock = new Object();
    public void setNativeSession(long session)
    {
        synchronized (_sessLock) { _qiSession = session; if (session != 0) { _nativeBroken = false; _nativeErr = ""; } }
    }

    // ---- one-time capability dump -------------------------------------------------
    public String describe()
    {
        StringBuilder sb = new StringBuilder();
        try {
            if (_mgr == null) _mgr = (CameraManager) _ctx.getSystemService(Context.CAMERA_SERVICE);
            String[] ids = _mgr.getCameraIdList();
            sb.append("camera ids: ").append(Arrays.toString(ids)).append('\n');
            for (String id : ids) {
                CameraCharacteristics cc = _mgr.getCameraCharacteristics(id);
                Integer src = cc.get(KEY_SOURCE), pos = cc.get(KEY_POSITION);
                sb.append("--- id ").append(id).append(" source=").append(src)
                  .append(" position=").append(pos).append(" (0=left,1=right)")
                  .append(" facing=").append(cc.get(CameraCharacteristics.LENS_FACING)).append('\n');
                Integer tsrc = cc.get(CameraCharacteristics.SENSOR_INFO_TIMESTAMP_SOURCE);
                sb.append("  timestampSource=").append(tsrc == null ? "null" : (tsrc == 1 ? "REALTIME" : "UNKNOWN(monotonic)")).append('\n');
                Range<Integer>[] fr = cc.get(CameraCharacteristics.CONTROL_AE_AVAILABLE_TARGET_FPS_RANGES);
                sb.append("  aeFpsRanges=").append(fr == null ? "null" : Arrays.toString(fr)).append('\n');
                int[] caps = cc.get(CameraCharacteristics.REQUEST_AVAILABLE_CAPABILITIES);
                sb.append("  capabilities=").append(caps == null ? "null" : Arrays.toString(caps))
                  .append(" (1=MANUAL_SENSOR,2=MANUAL_POST,3=RAW,6=BURST,...)\n");
                Range<Long> er = cc.get(CameraCharacteristics.SENSOR_INFO_EXPOSURE_TIME_RANGE);
                Range<Integer> sr = cc.get(CameraCharacteristics.SENSOR_INFO_SENSITIVITY_RANGE);
                Long maxDur = cc.get(CameraCharacteristics.SENSOR_INFO_MAX_FRAME_DURATION);
                sb.append("  exposureRangeNs=").append(er).append(" isoRange=").append(sr)
                  .append(" maxFrameDurNs=").append(maxDur).append('\n');
                int[] aeModes = cc.get(CameraCharacteristics.CONTROL_AE_AVAILABLE_MODES);
                sb.append("  aeModes=").append(aeModes == null ? "null" : Arrays.toString(aeModes)).append('\n');
                try { sb.append("  lensPoseRotation=").append(Arrays.toString(cc.get(CameraCharacteristics.LENS_POSE_ROTATION))).append('\n'); } catch (Throwable t) { sb.append("  lensPoseRotation=err ").append(t).append('\n'); }
                try { sb.append("  lensPoseTranslation=").append(Arrays.toString(cc.get(CameraCharacteristics.LENS_POSE_TRANSLATION))).append('\n'); } catch (Throwable t) {}
                try { sb.append("  lensIntrinsics=").append(Arrays.toString(cc.get(CameraCharacteristics.LENS_INTRINSIC_CALIBRATION))).append('\n'); } catch (Throwable t) {}
                try { sb.append("  lensPoseReference=").append(cc.get(CameraCharacteristics.LENS_POSE_REFERENCE)).append('\n'); } catch (Throwable t) {}
                try {
                    android.graphics.Rect a = cc.get(CameraCharacteristics.SENSOR_INFO_ACTIVE_ARRAY_SIZE);
                    sb.append("  activeArray=").append(a).append('\n');
                } catch (Throwable t) {}
                StreamConfigurationMap map = cc.get(CameraCharacteristics.SCALER_STREAM_CONFIGURATION_MAP);
                if (map != null) {
                    Size[] yuv = map.getOutputSizes(ImageFormat.YUV_420_888);
                    sb.append("  yuv420 sizes=").append(yuv == null ? "null" : Arrays.toString(yuv)).append('\n');
                    if (yuv != null && yuv.length > 0) {
                        try {
                            long minDur = map.getOutputMinFrameDuration(ImageFormat.YUV_420_888, yuv[0]);
                            sb.append("  minFrameDur(yuv,").append(yuv[0]).append(")=").append(minDur).append("ns\n");
                        } catch (Throwable t) {}
                    }
                }
            }
        } catch (Throwable t) {
            sb.append("describe failed: ").append(t).append('\n');
        }
        return sb.toString();
    }

    // ---- start / stop --------------------------------------------------------------
    /** position: "left"|"right"; cameraId may be "" for auto; fps/expMs/iso 0 = unset. */
    public synchronized void start(String position, String cameraId, int w, int h, int fps, int expMs, int iso)
    {
        if (_running) return;
        _posWanted = position == null ? "right" : position;
        _idForced = (cameraId == null || cameraId.length() == 0) ? null : cameraId;
        _w = w; _h = h; _fpsReq = fps; _expMs = expMs; _isoReq = iso;
        readJavaOptions();
        _error = ""; _status = "starting";
        resetStats(); _firstFrameMs = -1; _startMs = SystemClock.elapsedRealtime();
        _thread = new HandlerThread("CamDirectProbe");
        _thread.start();
        _handler = new Handler(_thread.getLooper());
        if (_prio != Integer.MIN_VALUE) {
            final int pr = _prio;
            _handler.post(new Runnable() { public void run() {
                try { android.os.Process.setThreadPriority(pr); Log.i(TAG, "camera thread priority " + android.os.Process.getThreadPriority(android.os.Process.myTid())); }
                catch (Throwable t) { Log.w(TAG, "setThreadPriority " + pr + ": " + t); }
            }});
        }
        _handler.post(new Runnable() { public void run() { openInner(); } });
        _running = true;
    }

    public synchronized void stop()
    {
        _running = false;
        try { if (_session != null) { _session.close(); } } catch (Throwable t) {}
        try { if (_device != null) { _device.close(); } } catch (Throwable t) {}
        try { if (_reader != null) { _reader.close(); } } catch (Throwable t) {}
        try { if (_dummySurface != null) _dummySurface.release(); } catch (Throwable t) {}
        try { if (_dummyTex != null) _dummyTex.release(); } catch (Throwable t) {}
        _session = null; _device = null; _reader = null; _dummySurface = null; _dummyTex = null;
        if (_thread != null) { _thread.quitSafely(); _thread = null; }
        _status = "stopped";
    }

    private String pickId()
    {
        try {
            if (_idForced != null) return _idForced;
            int wantPos = "left".equalsIgnoreCase(_posWanted) ? 0 : 1;
            for (String id : _mgr.getCameraIdList()) {
                CameraCharacteristics cc = _mgr.getCameraCharacteristics(id);
                Integer s = cc.get(KEY_SOURCE), p = cc.get(KEY_POSITION);
                if (s != null && s == 0 && p != null && p == wantPos) return id;
            }
            for (String id : _mgr.getCameraIdList()) {
                Integer s = _mgr.getCameraCharacteristics(id).get(KEY_SOURCE);
                if (s != null && s == 0) return id;
            }
        } catch (Throwable t) { _error = "pickId: " + t; }
        return null;
    }

    private void openInner()
    {
        try {
            if (_mgr == null) _mgr = (CameraManager) _ctx.getSystemService(Context.CAMERA_SERVICE);
            _id = pickId();
            if (_id == null) { _status = "failed"; _error = "no passthrough camera id"; return; }
            CameraCharacteristics cc = _mgr.getCameraCharacteristics(_id);
            Integer tsrc = cc.get(CameraCharacteristics.SENSOR_INFO_TIMESTAMP_SOURCE);
            _tsRealtime = tsrc != null && tsrc == 1;
            Log.i(TAG, "opening camera " + _id + " ts=" + (_tsRealtime ? "REALTIME" : "UNKNOWN") + " " + _w + "x" + _h);
            _status = "opening";
            _mgr.openCamera(_id, new CameraDevice.StateCallback() {
                @Override public void onOpened(CameraDevice d) { _device = d; _status = "opened"; createSession(); }
                @Override public void onDisconnected(CameraDevice d) { _status = "disconnected"; _error = "onDisconnected (camera taken by another client?)"; try { d.close(); } catch (Throwable t) {} }
                @Override public void onError(CameraDevice d, int e) { _status = "failed"; _error = "onError code=" + e + " (1=IN_USE,2=MAX_IN_USE,3=DISABLED,4=DEVICE,5=SERVICE)"; try { d.close(); } catch (Throwable t) {} }
            }, _handler);
        } catch (Throwable t) {
            _status = "failed"; _error = "openCamera: " + t;
        }
    }

    private void createSession()
    {
        try {
            _reader = ImageReader.newInstance(_w, _h, ImageFormat.YUV_420_888, _imgs);
            _reader.setOnImageAvailableListener(new ImageReader.OnImageAvailableListener() {
                @Override public void onImageAvailable(ImageReader r) { onImage(r); }
            }, _handler);
            if (_useDummy) try {
                _dummyTex = new SurfaceTexture(1);
                _dummyTex.setDefaultBufferSize(_w, _h);
                _dummySurface = new Surface(_dummyTex);
            } catch (Throwable t) {
                Log.w(TAG, "dummy surface failed: " + t);
                _dummySurface = null;
            }
            List<OutputConfiguration> outs = new ArrayList<OutputConfiguration>();
            outs.add(new OutputConfiguration(_reader.getSurface()));
            if (_dummySurface != null) outs.add(new OutputConfiguration(_dummySurface));
            Executor ex = new Executor() { public void execute(Runnable r) { _handler.post(r); } };
            SessionConfiguration sc = new SessionConfiguration(SessionConfiguration.SESSION_REGULAR, outs, ex,
                new CameraCaptureSession.StateCallback() {
                    @Override public void onConfigured(CameraCaptureSession s) { _session = s; startRepeating(); }
                    @Override public void onConfigureFailed(CameraCaptureSession s) { _status = "failed"; _error = "session configure failed"; }
                });
            _device.createCaptureSession(sc);
        } catch (Throwable t) {
            _status = "failed"; _error = "createSession: " + t;
        }
    }

    private void startRepeating()
    {
        try {
            int tpl = CameraDevice.TEMPLATE_PREVIEW;
            if (_tpl.equals("record")) tpl = CameraDevice.TEMPLATE_RECORD;
            else if (_tpl.equals("still")) tpl = CameraDevice.TEMPLATE_STILL_CAPTURE;
            else if (_tpl.equals("zsl")) tpl = CameraDevice.TEMPLATE_ZERO_SHUTTER_LAG;
            else if (_tpl.equals("manual")) tpl = CameraDevice.TEMPLATE_MANUAL;
            CaptureRequest.Builder b = _device.createCaptureRequest(tpl);
            b.addTarget(_reader.getSurface());
            if (_dummySurface != null) b.addTarget(_dummySurface);
            CameraCharacteristics cc = _mgr.getCameraCharacteristics(_id);

            if (_fpsReq > 0) {
                Range<Integer>[] rs = cc.get(CameraCharacteristics.CONTROL_AE_AVAILABLE_TARGET_FPS_RANGES);
                Range<Integer> best = null;
                if (rs != null) for (Range<Integer> r : rs) {
                    if (r.getLower() == _fpsReq && r.getUpper() == _fpsReq) { best = r; break; }
                }
                if (best == null && rs != null) for (Range<Integer> r : rs) {
                    if (r.getUpper() == _fpsReq && (best == null || r.getLower() > best.getLower())) best = r;
                }
                if (best != null) { b.set(CaptureRequest.CONTROL_AE_TARGET_FPS_RANGE, best); _fpsRangeUsed = best.toString(); }
                else _fpsRangeUsed = "requested " + _fpsReq + " not in list";
            }
            if (_expMs > 0) {
                int[] caps = cc.get(CameraCharacteristics.REQUEST_AVAILABLE_CAPABILITIES);
                boolean manual = false;
                if (caps != null) for (int c : caps) if (c == 1) manual = true;
                Range<Long> er = cc.get(CameraCharacteristics.SENSOR_INFO_EXPOSURE_TIME_RANGE);
                Range<Integer> sr = cc.get(CameraCharacteristics.SENSOR_INFO_SENSITIVITY_RANGE);
                if (!manual) {
                    _fpsRangeUsed += " | manual exp requested but MANUAL_SENSOR not advertised (trying anyway)";
                }
                long ns = _expMs * 1000000L;
                if (er != null) ns = Math.max(er.getLower(), Math.min(er.getUpper(), ns));
                int iso = _isoReq > 0 ? _isoReq : (sr != null ? Math.min(sr.getUpper(), Math.max(sr.getLower(), 800)) : 800);
                if (sr != null) iso = Math.max(sr.getLower(), Math.min(sr.getUpper(), iso));
                b.set(CaptureRequest.CONTROL_MODE, CaptureRequest.CONTROL_MODE_AUTO);
                b.set(CaptureRequest.CONTROL_AE_MODE, CaptureRequest.CONTROL_AE_MODE_OFF);
                b.set(CaptureRequest.SENSOR_EXPOSURE_TIME, ns);
                b.set(CaptureRequest.SENSOR_SENSITIVITY, iso);
                if (_fpsReq > 0) b.set(CaptureRequest.SENSOR_FRAME_DURATION, 1000000000L / _fpsReq);
                _manualApplied = true;
                Log.i(TAG, "manual exposure requested: " + ns + " ns, iso " + iso);
            }
            if (_isp.equals("off") || _isp.equals("fast")) {
                boolean off = _isp.equals("off");
                b.set(CaptureRequest.NOISE_REDUCTION_MODE, off ? CaptureRequest.NOISE_REDUCTION_MODE_OFF : CaptureRequest.NOISE_REDUCTION_MODE_FAST);
                b.set(CaptureRequest.EDGE_MODE, off ? CaptureRequest.EDGE_MODE_OFF : CaptureRequest.EDGE_MODE_FAST);
                b.set(CaptureRequest.HOT_PIXEL_MODE, off ? CaptureRequest.HOT_PIXEL_MODE_OFF : CaptureRequest.HOT_PIXEL_MODE_FAST);
                b.set(CaptureRequest.COLOR_CORRECTION_ABERRATION_MODE, off ? CaptureRequest.COLOR_CORRECTION_ABERRATION_MODE_OFF : CaptureRequest.COLOR_CORRECTION_ABERRATION_MODE_FAST);
                b.set(CaptureRequest.SHADING_MODE, off ? CaptureRequest.SHADING_MODE_OFF : CaptureRequest.SHADING_MODE_FAST);
                b.set(CaptureRequest.TONEMAP_MODE, CaptureRequest.TONEMAP_MODE_FAST);
                b.set(CaptureRequest.STATISTICS_LENS_SHADING_MAP_MODE, CaptureRequest.STATISTICS_LENS_SHADING_MAP_MODE_OFF);
                b.set(CaptureRequest.STATISTICS_FACE_DETECT_MODE, CaptureRequest.STATISTICS_FACE_DETECT_MODE_OFF);
            }
            Log.i(TAG, "repeating request: tpl=" + _tpl + " isp=" + _isp + " nores=" + _noRes);
            _session.setRepeatingRequest(b.build(), _noRes ? null : new CameraCaptureSession.CaptureCallback() {
                @Override public void onCaptureCompleted(CameraCaptureSession s, CaptureRequest rq, TotalCaptureResult r) { onResult(r); }
            }, _handler);
            _status = "streaming";
        } catch (Throwable t) {
            _status = "failed"; _error = "startRepeating: " + t;
        }
    }

    private void onImage(ImageReader r)
    {
        Image im = null;
        try {
            im = r.acquireLatestImage();
            if (im == null) return;
            long arrivalNs = System.nanoTime();
            long now = _tsRealtime ? SystemClock.elapsedRealtimeNanos() : arrivalNs;
            long ts = im.getTimestamp();
            double lagMs = (now - ts) / 1e6;
            int nres = 0;
            long sess;
            synchronized (_sessLock) {
            sess = _qiSession;
            if (sess != 0 && !_nativeBroken) {
                if (_tsRealtime) { _nativeBroken = true; _nativeErr = "sensor timestamps are REALTIME, not monotonic"; }
                else {
                    try {
                        Image.Plane[] pl = im.getPlanes();
                        java.nio.ByteBuffer y = pl[0].getBuffer(), u = pl[1].getBuffer(), v = pl[2].getBuffer();
                        int ys = pl[0].getRowStride(), uvs = pl[1].getRowStride(), uvp = pl[1].getPixelStride();
                        int iw = im.getWidth(), ih = im.getHeight();
                        if (_copy) {
                            java.nio.ByteBuffer[] c = _cpy[_cpyIdx]; _cpyIdx ^= 1;
                            y = c[0] = copyPlane(y, c[0]); u = c[1] = copyPlane(u, c[1]); v = c[2] = copyPlane(v, c[2]);
                            im.close(); im = null;
                        }
                        nres = com.anon.qinfer.CamDirectNative.nativeOnFrame(sess, y, u, v, ys, uvs, uvp,
                            iw, ih, ts, arrivalNs);
                    } catch (Throwable t) {
                        _nativeBroken = true; _nativeErr = "nativeOnFrame: " + t;
                        Log.e(TAG, _nativeErr);
                    }
                }
            }
            }
            long doneNs = System.nanoTime();
            double natMs = (doneNs - arrivalNs) / 1e6;
            if (_framesOut != null) {
                try {
                    _framesOut.write(ts + "," + arrivalNs + "," + doneNs + "," + nres + "\n");
                    if ((_total & 63) == 0) _framesOut.flush();
                } catch (Throwable t) { _framesOut = null; }
            }
            if (_dbgLagLines < 5) {
                _dbgLagLines++;
                Log.i(TAG, "first frames: ts=" + ts + " elapsedRealtime=" + SystemClock.elapsedRealtimeNanos()
                    + " nanoTime=" + System.nanoTime() + " uptime=" + (SystemClock.uptimeMillis() * 1000000L)
                    + " lagMs(chosen)=" + lagMs);
            }
            synchronized (_lock) {
                _n++; _total++;
                if (_firstFrameMs < 0) _firstFrameMs = SystemClock.elapsedRealtime() - _startMs;
                if (sess != 0) {
                    if (nres > 0) { _nProc++; _totalProc++; _natMsSum += natMs; if (natMs > _natMsMax) _natMsMax = natMs; }
                    else if (nres == 0) { _nSkip++; _totalSkip++; }
                    else _nErr++;
                }
                _lagSum += lagMs;
                _lagHist[Math.max(0, Math.min(40, (int) (lagMs / 2.0)))]++;
                if (lagMs < _lagMin) _lagMin = lagMs;
                if (lagMs > _lagMax) _lagMax = lagMs;
                if (_lastTs != 0) { _dtSum += (ts - _lastTs) / 1e6; _dtN++; }
                _lastTs = ts;
            }
        } catch (Throwable t) {
            _error = "onImage: " + t;
        } finally {
            if (im != null) im.close();
        }
    }

    private void onResult(CaptureResult r)
    {
        Long exp = r.get(CaptureResult.SENSOR_EXPOSURE_TIME);
        Long dur = r.get(CaptureResult.SENSOR_FRAME_DURATION);
        Integer iso = r.get(CaptureResult.SENSOR_SENSITIVITY);
        Integer ae = r.get(CaptureResult.CONTROL_AE_STATE);
        Integer aem = r.get(CaptureResult.CONTROL_AE_MODE);
        synchronized (_lock) {
            _nRes++;
            if (exp != null) {
                double e = exp / 1e6;
                _expSum += e; if (e < _expMin) _expMin = e; if (e > _expMax) _expMax = e; _expNsLast = exp;
            }
            if (dur != null) { _durSum += dur / 1e6; _durNsLast = dur; }
            if (iso != null) _isoLast = iso;
            if (ae != null) _aeState = ae;
            if (aem != null) _aeMode = aem;
        }
    }

    private void resetStats()
    {
        _n = 0; _nRes = 0; _lagSum = 0; _lagMin = 1e18; _lagMax = -1e18;
        java.util.Arrays.fill(_lagHist, 0);
        _expSum = 0; _expMin = 1e18; _expMax = -1e18; _durSum = 0; _dtSum = 0; _dtN = 0;
        _nProc = 0; _nSkip = 0; _nErr = 0; _natMsSum = 0; _natMsMax = 0;
    }

    /** Returns one summary line for the window of windowSec seconds since the last call, and resets. */
    public String drain(double windowSec)
    {
        synchronized (_lock) {
            long n = _n, nr = _nRes;
            String s;
            if (n == 0 && nr == 0) {
                s = "status=" + _status + " frames=0 err=" + _error + " total=" + _total;
            } else {
                s = String.format(java.util.Locale.US,
                    "status=%s id=%s fps=%.1f (dt %.1f ms) lag avg/min/max=%.1f/%.1f/%.1f ms ts=%s"
                    + " | exp avg/min/max=%.2f/%.2f/%.2f ms frameDur=%.1f ms iso=%d ae=%d aeMode=%d"
                    + " fpsRange=%s manual=%s total=%d",
                    _status, _id, n / windowSec, _dtN > 0 ? _dtSum / _dtN : 0.0,
                    n > 0 ? _lagSum / n : 0.0, n > 0 ? _lagMin : 0.0, n > 0 ? _lagMax : 0.0,
                    _tsRealtime ? "REALTIME" : "UNKNOWN",
                    nr > 0 ? _expSum / nr : 0.0, nr > 0 ? _expMin : 0.0, nr > 0 ? _expMax : 0.0,
                    nr > 0 ? _durSum / nr : 0.0, _isoLast, _aeState, _aeMode,
                    _fpsRangeUsed, String.valueOf(_manualApplied), _total);
                if (_qiSession != 0)
                    s += String.format(java.util.Locale.US, " | native processed=%d skipped=%d err=%d callMs avg/max=%.1f/%.1f totalProc=%d",
                        _nProc, _nSkip, _nErr, _nProc > 0 ? _natMsSum / _nProc : 0.0, _natMsMax, _totalProc);
                StringBuilder hb = new StringBuilder(" | lagHist2ms");
                for (int i = 0; i < _lagHist.length; i++) if (_lagHist[i] > 0) hb.append(' ').append(i * 2).append(':').append(_lagHist[i]);
                s += hb.toString();
                if (_nativeErr.length() > 0) s += " nativeErr=" + _nativeErr;
                if (_error.length() > 0) s += " err=" + _error;
            }
            resetStats();
            return s;
        }
    }

    /** Frames delivered to the ImageReader callback since start (for the detector's cam= field). */
    public long totalFrames() { synchronized (_lock) { return _total; } }

    public String status() { return _status; }
    public String error() { return _error; }
}
