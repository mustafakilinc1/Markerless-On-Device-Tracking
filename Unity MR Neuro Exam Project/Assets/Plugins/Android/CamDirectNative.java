// CamDirectNative.java - JNI entry for the direct-camera pipeline (camdirect mode 3).
// The Camera2 ImageReader callback (CamDirectProbe, camera HandlerThread) hands each YUV_420_888
// frame to libqinfer_unity.so, which preprocesses and runs inference on that same thread when a
// request is pending. Symbol: Java_com_anon_qinfer_CamDirectNative_nativeOnFrame.
package com.anon.qinfer;

public final class CamDirectNative {
    static { System.loadLibrary("qinfer_unity"); }

    // returns 1 if the frame was processed (inference ran), 0 if skipped, < 0 on error
    public static native int nativeOnFrame(long session, java.nio.ByteBuffer y, java.nio.ByteBuffer u,
        java.nio.ByteBuffer v, int yRowStride, int uvRowStride, int uvPixelStride, int width, int height,
        long sensorTsNs, long arrivalNs);
}
