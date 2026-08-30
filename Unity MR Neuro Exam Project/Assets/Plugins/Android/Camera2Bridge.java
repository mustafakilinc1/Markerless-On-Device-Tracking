// ──────────────────────────────────────────────────────────────
// Camera2Bridge.java
// Java bridge for Meta Quest Passthrough Camera API via Camera2.
//
// Horizon OS v74+ exposes the forward-facing RGB passthrough
// cameras through Android's Camera2 API with two vendor tags:
//   com.meta.extra_metadata.camera_source  → 0 = passthrough
//   com.meta.extra_metadata.position       → 0 = left, 1 = right
//
// CRITICAL: Per Meta's official docs & sample code, the Camera2
// session MUST have at least TWO output surfaces. A single
// ImageReader surface will NOT receive frames on the Horizon OS
// camera HAL. We add a dummy preview Surface to satisfy this
// requirement.
//
// This bridge:
//   1. Enumerates Camera2 cameras on startup
//   2. Finds the left passthrough camera by vendor tag
//   3. Opens a capture session with an ImageReader (YUV_420_888)
//      AND a dummy preview Surface (required by HAL)
//   4. Converts each YUV frame to RGB24 on-device for
//      silhouette-based 3DGS visual tracking
//   5. Makes the latest RGB frame available to Unity via
//      getLatestFrame() — used by CameraFrameProvider.cs
//
// Called from C# via AndroidJavaObject:
//   camera2Bridge.Call("initialize", gameObjectName);
//   camera2Bridge.Call("startCapture", width, height);
//   byte[] frame = camera2Bridge.Call<byte[]>("getLatestFrame");
//   camera2Bridge.Call("stopCapture");
// ──────────────────────────────────────────────────────────────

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
import android.hardware.camera2.params.OutputConfiguration;
import android.hardware.camera2.params.SessionConfiguration;
import android.media.Image;
import android.media.ImageReader;
import android.os.Handler;
import android.os.HandlerThread;
import android.util.Log;
import android.view.Surface;

import com.unity3d.player.UnityPlayer;

import java.nio.ByteBuffer;
import java.util.ArrayList;
import java.util.Collections;
import java.util.List;
import java.util.concurrent.Executor;
import java.util.concurrent.Executors;
import java.util.concurrent.atomic.AtomicBoolean;
import java.util.concurrent.locks.ReentrantLock;

public class Camera2Bridge
{
    private static final String TAG = "Camera2Bridge";

    // ── Vendor tags for passthrough camera identification ──────
    // From Meta Spatial SDK documentation:
    //   com.meta.extra_metadata.camera_source  (0x80004d00)
    //   com.meta.extra_metadata.position       (0x80004d01)
    private static final CameraCharacteristics.Key<Integer>
        KEY_CAMERA_SOURCE = new CameraCharacteristics.Key<Integer>(
            "com.meta.extra_metadata.camera_source", Integer.class);
    private static final CameraCharacteristics.Key<Integer>
        KEY_CAMERA_POSITION = new CameraCharacteristics.Key<Integer>(
            "com.meta.extra_metadata.position", Integer.class);

    private static final int SOURCE_PASSTHROUGH = 0;
    private static final int POSITION_LEFT     = 0;

    // ── Singleton ───────────────────────────────────────────────

    private static Camera2Bridge sInstance;

    public static Camera2Bridge getInstance()
    {
        if (sInstance == null)
            sInstance = new Camera2Bridge();
        return sInstance;
    }

    // ── State ───────────────────────────────────────────────────

    private CameraManager _cameraManager;
    private CameraDevice _cameraDevice;
    private CameraCaptureSession _captureSession;
    private ImageReader _imageReader;

    // Dummy surface — required by Horizon OS Camera2 HAL as a preview
    // target.  Without a SurfaceTexture/SurfaceView target, frames are
    // silently dropped even if the session configuration succeeds.
    // A second ImageReader(128x128) was tried but HAL requires a proper
    // GL SurfaceTexture.  Use texId=1 (valid GL name) instead of 0.
    private SurfaceTexture _dummySurfaceTexture;
    private Surface _dummyPreviewSurface;

    private HandlerThread _backgroundThread;
    private Handler _backgroundHandler;
    private Executor _backgroundExecutor;
    private String _cameraId;
    private String _unityGameObject;
    private int _streamWidth  = 640;
    private int _streamHeight = 480;

    // Latest frame data (RGB24, thread-safe)
    private final ReentrantLock _frameLock = new ReentrantLock();
    private byte[] _latestFrame;
    private final AtomicBoolean _frameAvailable = new AtomicBoolean(false);
    private volatile boolean _capturing;
    private volatile boolean _initialized;
    private volatile boolean _everHadFrame;

    // ── Camera intrinsics (queried from CameraCharacteristics) ───
    // Mirrors CameraController.kt getCameraProperties():
    //   LENS_INTRINSIC_CALIBRATION → [fx, fy, cx, cy, ...]
    //   LENS_POSE_TRANSLATION      → [tx, ty, tz]
    //   LENS_POSE_ROTATION         → [qx, qy, qz, qw]
    //   SENSOR_INFO_PRE_CORRECTION_ACTIVE_ARRAY_SIZE → Rect
    private float _fx, _fy, _cx, _cy;
    private float _lensTx, _lensTy, _lensTz;
    private float _lensQx, _lensQy, _lensQz, _lensQw;
    private int _sensorWidth, _sensorHeight;
    private volatile boolean _propertiesSent;

    /** Thread that monitors frame arrival and retries at a lower resolution if needed. */
    private Handler _retryHandler;
    private static final int RETRY_MS = 3000;
    private static final int FALLBACK_WIDTH  = 640;
    private static final int FALLBACK_HEIGHT = 480;

    // ── Initialization ──────────────────────────────────────────

    /** Called from C# via AndroidJavaObject.Call("initialize", gameObjectName) */
    public void initialize(String unityGameObject)
    {
        _unityGameObject = unityGameObject;
        _cameraManager = (CameraManager)
            UnityPlayer.currentActivity.getSystemService(Context.CAMERA_SERVICE);

        // Start background thread for Camera2 callbacks
        _backgroundThread = new HandlerThread("Camera2Background");
        _backgroundThread.start();
        _backgroundHandler = new Handler(_backgroundThread.getLooper());
        _backgroundExecutor = Executors.newSingleThreadExecutor();

        _initialized = true;
        Log.i(TAG, "Camera2Bridge initialized. Unity target: " + unityGameObject);

        // Enumerate cameras for diagnostics
        enumerateCameras();
    }

    /** Find and log all available cameras, highlighting passthrough cameras. */
    private void enumerateCameras()
    {
        if (_cameraManager == null) return;

        try {
            String[] ids = _cameraManager.getCameraIdList();
            Log.i(TAG, "Found " + ids.length + " camera(s)");

            for (String id : ids) {
                CameraCharacteristics cc = _cameraManager.getCameraCharacteristics(id);
                Integer source = cc.get(KEY_CAMERA_SOURCE);
                Integer position = cc.get(KEY_CAMERA_POSITION);

                String label = "unknown";
                if (source != null && source == SOURCE_PASSTHROUGH) {
                    label = "PASSTHROUGH " + (position != null && position == POSITION_LEFT ? "LEFT" : "RIGHT");
                } else if (source != null) {
                    label = "other (source=" + source + ")";
                }

                Log.i(TAG, "  Camera " + id + " → " + label
                    + "  facing=" + cc.get(CameraCharacteristics.LENS_FACING)
                    + "  source=" + source + "  position=" + position);
            }
        } catch (CameraAccessException e) {
            Log.e(TAG, "Failed to enumerate cameras: " + e.getMessage());
        }
    }

    /** Find the passthrough camera ID. Returns null if not found. */
    private String findPassthroughCamera()
    {
        if (_cameraManager == null) return null;

        try {
            for (String id : _cameraManager.getCameraIdList()) {
                CameraCharacteristics cc = _cameraManager.getCameraCharacteristics(id);
                Integer source = cc.get(KEY_CAMERA_SOURCE);
                Integer position = cc.get(KEY_CAMERA_POSITION);

                if (source != null && source == SOURCE_PASSTHROUGH
                    && position != null && position == POSITION_LEFT) {
                    Log.i(TAG, "Selected passthrough camera: " + id + " (LEFT)");
                    return id;
                }
            }
            // Fallback: any passthrough camera
            for (String id : _cameraManager.getCameraIdList()) {
                CameraCharacteristics cc = _cameraManager.getCameraCharacteristics(id);
                Integer source = cc.get(KEY_CAMERA_SOURCE);
                if (source != null && source == SOURCE_PASSTHROUGH) {
                    Log.i(TAG, "Selected passthrough camera: " + id + " (fallback)");
                    return id;
                }
            }
        } catch (CameraAccessException e) {
            Log.e(TAG, "Failed to find passthrough camera: " + e.getMessage());
        }
        Log.w(TAG, "No passthrough camera found!");
        return null;
    }

    // ── Capture Control ─────────────────────────────────────────

    /** Called from C# with desired resolution. Clamped to supported sizes. */
    public void startCapture(int width, int height)
    {
        if (!_initialized) {
            Log.w(TAG, "startCapture() called before initialize()");
            return;
        }
        if (_capturing) {
            Log.w(TAG, "Already capturing — ignoring duplicate startCapture()");
            return;
        }

        _cameraId = findPassthroughCamera();
        if (_cameraId == null) {
            Log.e(TAG, "Cannot start capture — no passthrough camera found.");
            UnityPlayer.UnitySendMessage(_unityGameObject, "OnCamera2Error",
                "No passthrough camera found");
            return;
        }

        // ── Query camera intrinsics (mirrors CameraController.getCameraProperties) ──
        queryCameraIntrinsics(_cameraId);

        // Negotiate the closest supported YUV_420_888 resolution
        int[] bestSize = findBestYuvSize(_cameraId, width, height);
        _streamWidth  = bestSize[0];
        _streamHeight = bestSize[1];
        Log.i(TAG, "Requested " + width + "x" + height
            + " → negotiated " + _streamWidth + "x" + _streamHeight);

        Log.i(TAG, "Opening passthrough camera " + _cameraId
            + " at " + _streamWidth + "x" + _streamHeight);
        openCamera();
    }

    /**
     * Query the camera's supported YUV_420_888 output sizes and
     * pick the one closest to the requested size.
     * Falls back to 640x480 if the query fails.
     */
    private int[] findBestYuvSize(String cameraId, int reqW, int reqH)
    {
        try {
            CameraCharacteristics cc = _cameraManager.getCameraCharacteristics(cameraId);
            android.hardware.camera2.params.StreamConfigurationMap map =
                cc.get(CameraCharacteristics.SCALER_STREAM_CONFIGURATION_MAP);
            if (map == null) {
                Log.w(TAG, "No stream config map — falling back to 640x480");
                return new int[] { 640, 480 };
            }

            android.util.Size[] sizes = map.getOutputSizes(ImageFormat.YUV_420_888);
            if (sizes == null || sizes.length == 0) {
                Log.w(TAG, "No YUV sizes reported — falling back to 640x480");
                return new int[] { 640, 480 };
            }

            // Log available sizes (first 20, to keep output manageable)
            StringBuilder sb = new StringBuilder("Available YUV sizes: ");
            int logCount = Math.min(sizes.length, 20);
            for (int i = 0; i < logCount; i++) {
                if (i > 0) sb.append(", ");
                sb.append(sizes[i].getWidth()).append("x").append(sizes[i].getHeight());
            }
            if (sizes.length > logCount) sb.append(" ...");
            Log.i(TAG, sb.toString());

            // Pick the closest size: minimize Euclidean distance,
            // preferring the requested aspect ratio when distances are close.
            android.util.Size best = sizes[0];
            double bestScore = Double.MAX_VALUE;
            double targetAspect = (double) reqW / Math.max(1, reqH);

            for (android.util.Size s : sizes) {
                double dw = s.getWidth()  - reqW;
                double dh = s.getHeight() - reqH;
                double dist = Math.sqrt(dw * dw + dh * dh);

                double sAspect = (double) s.getWidth() / Math.max(1, s.getHeight());
                double aspectPenalty = Math.abs(sAspect - targetAspect) * 200.0;

                double score = dist + aspectPenalty;
                if (score < bestScore) {
                    bestScore = score;
                    best = s;
                }
            }

            Log.i(TAG, "Best YUV match: " + best.getWidth() + "x" + best.getHeight()
                + " (score=" + String.format("%.1f", bestScore) + ")");
            return new int[] { best.getWidth(), best.getHeight() };
        } catch (CameraAccessException e) {
            Log.e(TAG, "Failed to query supported sizes: " + e.getMessage());
            return new int[] { 640, 480 };
        }
    }

    private void openCamera()
    {
        try {
            _cameraManager.openCamera(_cameraId, _stateCallback, _backgroundHandler);
        } catch (CameraAccessException e) {
            Log.e(TAG, "openCamera failed: " + e.getMessage());
            UnityPlayer.UnitySendMessage(_unityGameObject, "OnCamera2Error",
                "openCamera failed: " + e.getMessage());
        } catch (SecurityException e) {
            Log.e(TAG, "Camera permission denied: " + e.getMessage());
            UnityPlayer.UnitySendMessage(_unityGameObject, "OnCamera2Error",
                "Camera permission denied");
        }
    }

    private final CameraDevice.StateCallback _stateCallback = new CameraDevice.StateCallback()
    {
        @Override
        public void onOpened(CameraDevice camera) {
            _cameraDevice = camera;
            Log.i(TAG, "Camera opened: " + camera.getId());
            createCaptureSession();
        }

        @Override
        public void onDisconnected(CameraDevice camera) {
            Log.w(TAG, "Camera disconnected: " + camera.getId());
            camera.close();
            _cameraDevice = null;
            UnityPlayer.UnitySendMessage(_unityGameObject, "OnCamera2Error",
                "Camera disconnected");
        }

        @Override
        public void onError(CameraDevice camera, int error) {
            Log.e(TAG, "Camera error " + error + " on " + camera.getId());
            camera.close();
            _cameraDevice = null;
            UnityPlayer.UnitySendMessage(_unityGameObject, "OnCamera2Error",
                "Camera error " + error);
        }
    };

    private void createCaptureSession()
    {
        if (_cameraDevice == null) return;

        // Create ImageReader for YUV frame processing
        _imageReader = ImageReader.newInstance(
            _streamWidth, _streamHeight, ImageFormat.YUV_420_888, 2);
        _imageReader.setOnImageAvailableListener(_imageListener, _backgroundHandler);

        // Create dummy preview Surface via SurfaceTexture.
        // Horizon OS Camera2 HAL requires at least one GL-backed
        // SurfaceTexture target. texId=0 is rejected ("detached");
        // texId=1 is a valid GL texture name.  We never draw to it.
        try {
            _dummySurfaceTexture = new SurfaceTexture(1);
            _dummySurfaceTexture.setDefaultBufferSize(_streamWidth, _streamHeight);
            _dummyPreviewSurface = new Surface(_dummySurfaceTexture);
            Log.i(TAG, "Dummy SurfaceTexture created with texId=1");
        } catch (Exception e) {
            Log.w(TAG, "SurfaceTexture fallback: " + e.getMessage());
            // Fallback: try texId=0 (may still work on older HALs)
            try {
                _dummySurfaceTexture = new SurfaceTexture(0);
                _dummySurfaceTexture.setDefaultBufferSize(_streamWidth, _streamHeight);
                _dummyPreviewSurface = new Surface(_dummySurfaceTexture);
            } catch (Exception e2) {
                Log.e(TAG, "Cannot create dummy preview surface: " + e2.getMessage());
                _dummyPreviewSurface = null;
            }
        }

        List<OutputConfiguration> outputs = new ArrayList<>();
        outputs.add(new OutputConfiguration(_imageReader.getSurface()));
        if (_dummyPreviewSurface != null) {
            outputs.add(new OutputConfiguration(_dummyPreviewSurface));
        }

        try {
            SessionConfiguration config = new SessionConfiguration(
                SessionConfiguration.SESSION_REGULAR,
                outputs,
                _backgroundExecutor,
                _sessionStateCallback);

            _cameraDevice.createCaptureSession(config);
            Log.i(TAG, "Creating capture session with 2 surfaces: "
                + "ImageReader(" + _streamWidth + "x" + _streamHeight + ") "
                + "+ SurfaceTexture dummy preview");
        } catch (CameraAccessException e) {
            Log.e(TAG, "Failed to create capture session: " + e.getMessage());
            UnityPlayer.UnitySendMessage(_unityGameObject, "OnCamera2Error",
                "Session creation failed: " + e.getMessage());
        }
    }

    private final CameraCaptureSession.StateCallback _sessionStateCallback =
        new CameraCaptureSession.StateCallback()
    {
        @Override
        public void onConfigured(CameraCaptureSession session) {
            _captureSession = session;
            Log.i(TAG, "Capture session configured with 2 surfaces. Starting repeating request...");
            startRepeatingRequest();
        }

        @Override
        public void onConfigureFailed(CameraCaptureSession session) {
            Log.e(TAG, "Capture session configuration failed");
            UnityPlayer.UnitySendMessage(_unityGameObject, "OnCamera2Error",
                "Session configuration failed");
        }
    };

    private void startRepeatingRequest()
    {
        if (_cameraDevice == null || _captureSession == null) return;

        try {
            // Target BOTH surfaces — per Meta's official sample, both must be
            // listed in the capture request for frames to flow to ImageReader.
            CaptureRequest.Builder builder = _cameraDevice.createCaptureRequest(
                CameraDevice.TEMPLATE_PREVIEW);
            builder.addTarget(_imageReader.getSurface());
            if (_dummyPreviewSurface != null) {
                builder.addTarget(_dummyPreviewSurface);
            }

            _captureSession.setRepeatingRequest(
                builder.build(), null, _backgroundHandler);

            _capturing = true;
            Log.i(TAG, "Repeating capture request started — streaming at "
                + _streamWidth + "x" + _streamHeight + " to ImageReader + preview");
            UnityPlayer.UnitySendMessage(_unityGameObject, "OnCamera2Started", "");

            // Schedule a retry check: if no frame arrives in 3s, try lower resolution
            // Cancel any previous retry to avoid duplicates
            if (_retryHandler != null) {
                _retryHandler.removeCallbacksAndMessages(null);
            }
            _retryHandler = new Handler(_backgroundThread.getLooper());
            _retryHandler.postDelayed(new Runnable() {
                @Override
                public void run() {
                    if (_everHadFrame || !_capturing) return;
                    // Don't retry if we're already at the fallback resolution
                    if (_streamWidth == FALLBACK_WIDTH && _streamHeight == FALLBACK_HEIGHT) {
                        Log.w(TAG, "Still no frames at fallback 640x480 with dual surfaces — giving up.");
                        return;
                    }
                    Log.w(TAG, "No frames after " + RETRY_MS + "ms at "
                        + _streamWidth + "x" + _streamHeight
                        + " — retrying at " + FALLBACK_WIDTH + "x" + FALLBACK_HEIGHT);
                    _capturing = false;  // prevent new session from scheduling another retry
                    stopCaptureInner();
                    _streamWidth  = FALLBACK_WIDTH;
                    _streamHeight = FALLBACK_HEIGHT;
                    openCamera();
                }
            }, RETRY_MS);
        } catch (CameraAccessException e) {
            Log.e(TAG, "Failed to start capture: " + e.getMessage());
            UnityPlayer.UnitySendMessage(_unityGameObject, "OnCamera2Error",
                "Capture start failed: " + e.getMessage());
        }
    }

    // ── Frame Handling ──────────────────────────────────────────

    private final ImageReader.OnImageAvailableListener _imageListener =
        new ImageReader.OnImageAvailableListener()
    {
        @Override
        public void onImageAvailable(ImageReader reader) {
            Image image = null;
            try {
                image = reader.acquireLatestImage();
                if (image == null) return;

                if (!_everHadFrame) {
                    Log.i(TAG, "★★★ First ImageReader frame received! ★★★ "
                        + image.getWidth() + "x" + image.getHeight()
                        + " format=" + image.getFormat());
                }

                int w = image.getWidth();
                int h = image.getHeight();
                Image.Plane[] planes = image.getPlanes();

                // YUV_420_888 → RGB conversion.
                // Plane 0: Y (full res), Plane 1: U (quarter res), Plane 2: V (quarter res).
                // Each plane may have row-stride padding for GPU alignment.

                // Extract Y plane (row-by-row to skip padding)
                ByteBuffer yBuf = planes[0].getBuffer();
                int yRowStride = planes[0].getRowStride();
                byte[] yRow = new byte[yRowStride];
                byte[] yPlane = new byte[w * h];
                yBuf.rewind();
                for (int row = 0; row < h; row++) {
                    yBuf.get(yRow);
                    System.arraycopy(yRow, 0, yPlane, row * w, w);
                }

                // Extract U plane
                ByteBuffer uBuf = planes[1].getBuffer();
                int uRowStride = planes[1].getRowStride();
                int uPixelStride = planes[1].getPixelStride();
                int uw = w / 2;
                int uh = h / 2;
                byte[] uRow = new byte[uRowStride];
                byte[] uPlane = new byte[uw * uh];
                uBuf.rewind();
                for (int row = 0; row < uh; row++) {
                    uBuf.get(uRow);
                    for (int col = 0; col < uw; col++)
                        uPlane[row * uw + col] = uRow[col * uPixelStride];
                }

                // Extract V plane
                ByteBuffer vBuf = planes[2].getBuffer();
                int vRowStride = planes[2].getRowStride();
                int vPixelStride = planes[2].getPixelStride();
                byte[] vRow = new byte[vRowStride];
                byte[] vPlane = new byte[uw * uh];
                vBuf.rewind();
                for (int row = 0; row < uh; row++) {
                    vBuf.get(vRow);
                    for (int col = 0; col < uw; col++)
                        vPlane[row * uw + col] = vRow[col * vPixelStride];
                }

                // YUV→RGB (BT.601 limited range, integer math)
                byte[] rgb = new byte[w * h * 3];
                for (int row = 0; row < h; row++) {
                    for (int col = 0; col < w; col++) {
                        int yi = row * w + col;
                        int uvi = (row / 2) * uw + (col / 2);

                        int y  = yPlane[yi] & 0xFF;
                        int u  = (uPlane[uvi] & 0xFF) - 128;
                        int v  = (vPlane[uvi] & 0xFF) - 128;

                        // Integer YUV→RGB with clamping
                        int r = y + ((359 * v) >> 8);
                        int g = y - ((88 * u + 183 * v) >> 8);
                        int b = y + ((454 * u) >> 8);

                        int ri = yi * 3;
                        rgb[ri]     = (byte) Math.max(0, Math.min(255, r));
                        rgb[ri + 1] = (byte) Math.max(0, Math.min(255, g));
                        rgb[ri + 2] = (byte) Math.max(0, Math.min(255, b));
                    }
                }

                // Store for Unity to pick up
                _frameLock.lock();
                try {
                    _latestFrame = rgb;
                    _everHadFrame = true;
                } finally {
                    _frameLock.unlock();
                }
                _frameAvailable.set(true);

            } catch (Exception e) {
                Log.e(TAG, "Frame processing error: " + e.getMessage());
                Log.e(TAG, "Frame processing error stack: " + android.util.Log.getStackTraceString(e));
            } finally {
                if (image != null) image.close();
            }
        }
    };

    // ── Unity-facing API ────────────────────────────────────────

    /** Check if a new RGB frame is available (non-blocking). */
    public boolean isFrameAvailable()
    {
        return _frameAvailable.get();
    }

    /**
     * Get the latest RGB24 frame as a byte array.
     * Returns null if no frame is available.
     * The calling C# code should check isFrameAvailable() first.
     */
    public byte[] getLatestFrame()
    {
        if (!_frameAvailable.get()) return null;

        _frameLock.lock();
        try {
            _frameAvailable.set(false);
            return _latestFrame;
        } finally {
            _frameLock.unlock();
        }
    }

    /** Get current stream width. */
    public int getStreamWidth()  { return _streamWidth; }

    /** Get current stream height. */
    public int getStreamHeight() { return _streamHeight; }

    /** Check if the bridge is initialized. */
    public boolean isInitialized() { return _initialized; }

    /** Check if capture is active. */
    public boolean isCapturing() { return _capturing; }

    /**
     * Returns a comma-separated string of all YUV_420_888 output sizes
     * supported by the selected passthrough camera. For diagnostics.
     */
    public String getSupportedYuvSizes()
    {
        if (_cameraId == null || _cameraManager == null) return "unknown";
        try {
            CameraCharacteristics cc = _cameraManager.getCameraCharacteristics(_cameraId);
            android.hardware.camera2.params.StreamConfigurationMap map =
                cc.get(CameraCharacteristics.SCALER_STREAM_CONFIGURATION_MAP);
            if (map == null) return "no_stream_config";

            android.util.Size[] sizes = map.getOutputSizes(ImageFormat.YUV_420_888);
            if (sizes == null || sizes.length == 0) return "no_yuv_sizes";

            StringBuilder sb = new StringBuilder();
            for (int i = 0; i < sizes.length; i++) {
                if (i > 0) sb.append(",");
                sb.append(sizes[i].getWidth()).append("x").append(sizes[i].getHeight());
            }
            return sb.toString();
        } catch (CameraAccessException e) {
            return "error: " + e.getMessage();
        }
    }

    // ── Camera Intrinsics Query ─────────────────────────────────
    // Mirrors CameraController.getCameraProperties():
    // https://github.com/oculus-samples/Unity-PassthroughCameraApiSamples/blob/main/Assets/PassthroughCameraApiSamples/PassthroughCamera/Scripts/PassthroughCameraUtils.cs

    private void queryCameraIntrinsics(String cameraId)
    {
        try {
            CameraCharacteristics cc = _cameraManager.getCameraCharacteristics(cameraId);

            // Lens intrinsic calibration: [fx, fy, cx, cy, s] (s = skew, always 0)
            float[] intrinsics = cc.get(CameraCharacteristics.LENS_INTRINSIC_CALIBRATION);
            if (intrinsics != null && intrinsics.length >= 4) {
                _fx = intrinsics[0];
                _fy = intrinsics[1];
                _cx = intrinsics[2];
                _cy = intrinsics[3];
            } else {
                Log.w(TAG, "LENS_INTRINSIC_CALIBRATION unavailable — using defaults");
                _fx = _fy = _streamWidth * 0.5f / (float)Math.tan(30.0 * Math.PI / 180.0);
                _cx = _streamWidth * 0.5f;
                _cy = _streamHeight * 0.5f;
            }

            // Lens pose: physical offset from head tracking origin to camera sensor
            float[] poseTranslation = cc.get(CameraCharacteristics.LENS_POSE_TRANSLATION);
            if (poseTranslation != null && poseTranslation.length >= 3) {
                _lensTx = poseTranslation[0];
                _lensTy = poseTranslation[1];
                _lensTz = poseTranslation[2];
            } else {
                _lensTx = _lensTy = _lensTz = 0f;
            }

            float[] poseRotation = cc.get(CameraCharacteristics.LENS_POSE_ROTATION);
            if (poseRotation != null && poseRotation.length >= 4) {
                _lensQx = poseRotation[0];
                _lensQy = poseRotation[1];
                _lensQz = poseRotation[2];
                _lensQw = poseRotation[3];
            } else {
                _lensQx = _lensQy = _lensQz = 0f;
                _lensQw = 1f;
            }

            // Sensor active array size (physical pixel dimensions)
            android.graphics.Rect sensorSize =
                cc.get(CameraCharacteristics.SENSOR_INFO_PRE_CORRECTION_ACTIVE_ARRAY_SIZE);
            if (sensorSize != null) {
                _sensorWidth  = sensorSize.width();
                _sensorHeight = sensorSize.height();
            } else {
                _sensorWidth  = _streamWidth;
                _sensorHeight = _streamHeight;
            }

            Log.i(TAG, "Camera intrinsics: fx=" + _fx + " fy=" + _fy
                + " cx=" + _cx + " cy=" + _cy
                + " sensor=" + _sensorWidth + "x" + _sensorHeight);
            Log.i(TAG, "Lens pose: trans=[" + _lensTx + ", " + _lensTy + ", " + _lensTz + "]"
                + " rot=[" + _lensQx + ", " + _lensQy + ", " + _lensQz + ", " + _lensQw + "]");

            // Send to Unity (mirrors CameraController.onCameraPropertiesChanged)
            sendCameraPropertiesToUnity();
        } catch (CameraAccessException e) {
            Log.e(TAG, "Failed to query camera intrinsics: " + e.getMessage());
        }
    }

    /** Send camera properties to Unity via UnitySendMessage. */
    private void sendCameraPropertiesToUnity()
    {
        if (_propertiesSent) return;
        _propertiesSent = true;

        // Pack into a pipe-delimited string for Unity to parse:
        // "fx,fy,cx,cy,sensorW,sensorH|lensTx,lensTy,lensTz|lensQx,lensQy,lensQz,lensQw"
        String props = _fx + "," + _fy + "," + _cx + "," + _cy + ","
                     + _sensorWidth + "," + _sensorHeight + "|"
                     + _lensTx + "," + _lensTy + "," + _lensTz + "|"
                     + _lensQx + "," + _lensQy + "," + _lensQz + "," + _lensQw;

        Log.i(TAG, "Sending camera properties to Unity: " + props);
        UnityPlayer.UnitySendMessage(_unityGameObject, "OnCameraPropertiesChanged", props);
    }

    // ── Intrinsics getters (called from C#) ─────────────────────

    /** Focal length X (pixels). */
    public float getFocalLengthX() { return _fx; }
    /** Focal length Y (pixels). */
    public float getFocalLengthY() { return _fy; }
    /** Principal point X (pixels). */
    public float getPrincipalPointX() { return _cx; }
    /** Principal point Y (pixels). */
    public float getPrincipalPointY() { return _cy; }
    /** Sensor width in pixels. */
    public int getSensorWidth()  { return _sensorWidth; }
    /** Sensor height in pixels. */
    public int getSensorHeight() { return _sensorHeight; }
    /** Lens translation X (meters). */
    public float getLensTranslationX() { return _lensTx; }
    /** Lens translation Y (meters). */
    public float getLensTranslationY() { return _lensTy; }
    /** Lens translation Z (meters). */
    public float getLensTranslationZ() { return _lensTz; }
    /** Lens rotation X (quaternion). */
    public float getLensRotationX() { return _lensQx; }
    /** Lens rotation Y (quaternion). */
    public float getLensRotationY() { return _lensQy; }
    /** Lens rotation Z (quaternion). */
    public float getLensRotationZ() { return _lensQz; }
    /** Lens rotation W (quaternion). */
    public float getLensRotationW() { return _lensQw; }

    /** Internal cleanup: close session, device, ImageReader and dummy surfaces. */
    private void stopCaptureInner()
    {
        if (_captureSession != null) {
            try { _captureSession.close(); } catch (Exception ignored) {}
            _captureSession = null;
        }
        if (_cameraDevice != null) {
            _cameraDevice.close();
            _cameraDevice = null;
        }
        if (_imageReader != null) {
            _imageReader.close();
            _imageReader = null;
        }
        if (_dummyPreviewSurface != null) {
            _dummyPreviewSurface.release();
            _dummyPreviewSurface = null;
        }
        if (_dummySurfaceTexture != null) {
            _dummySurfaceTexture.release();
            _dummySurfaceTexture = null;
        }
    }

    /** Called from C# to stop capture and release resources. */
    public void stopCapture()
    {
        _capturing = false;
        _propertiesSent = false;
        if (_retryHandler != null) {
            _retryHandler.removeCallbacksAndMessages(null);
            _retryHandler = null;
        }
        stopCaptureInner();
        Log.i(TAG, "Capture stopped.");
    }

    /** Release all resources. Called from C# OnDestroy. */
    public void release()
    {
        stopCapture();

        if (_backgroundThread != null) {
            _backgroundThread.quitSafely();
            try { _backgroundThread.join(); } catch (InterruptedException ignored) {}
            _backgroundThread = null;
            _backgroundHandler = null;
            _backgroundExecutor = null;
        }

        _initialized = false;
        _cameraManager = null;
        sInstance = null;
        Log.i(TAG, "Camera2Bridge released.");
    }
}
