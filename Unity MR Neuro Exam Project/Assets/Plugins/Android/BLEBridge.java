// ──────────────────────────────────────────────────────────────
// BLEBridge.java
// Thin Java helper for Android BLE on Quest 3.
// Unity compiles this automatically when building for Android.
//
// Communicates back to C# via UnitySendMessage → methods on
// HM10BluetoothManager.cs.
//
// UUIDs match the HM-10 module (Service FFE0, Char FFE1).
//
// DATA RATE NOTE (2026-04):
//   The peripheral now sends at 1 kHz (1 ms intervals).
//   UnitySendMessage marshals to Unity's main thread and cannot
//   keep up at 1000 calls/sec.  We buffer notifications here and
//   forward only the latest value at a throttled rate (~60 Hz)
//   to avoid main-thread contention.
//
// DATA FORMAT NOTE (2026-05):
//   The robot firmware now sends binary-framed data:
//     [0xA5] [0x5A] [float32 little-endian (IEEE-754)]
//   Total = 6 bytes per packet.  The Java bridge hex-encodes the
//   raw bytes and forwards them as a string so C# can decode.
//
// FRAMING NOTE (2026-12):
//   The HM-10 does not keep firmware frames intact per notification
//   (frames split/straddle notifications). FrameAssembler reassembles
//   the byte stream and only whole 6/12-byte frames reach C#. The
//   "|count" suffix now counts decoded frames, not notifications.
//
// EVERY-FRAME DELIVERY (2026-12-11):
//   The flush thread used to forward only the LATEST frame per 16 ms
//   flush. Notifications arrive in bursts once per BLE connection event
//   (~28 ms on the HM-10 link), so C# saw ~35 frames/s out of ~300/s
//   decoded here (the "300 Hz looks like 30-40 Hz" report). Now every
//   decoded frame is queued with a receive time and the flush thread
//   sends them all as one batch message:
//     "F~t;F~t;...|count|flushNs"
//   F = frame hex (or legacy CSV line), t = estimated receive time in
//   SystemClock.elapsedRealtimeNanos, count = cumulative decoded frames,
//   flushNs = elapsedRealtimeNanos at send. Frames that shared one
//   notification are spread evenly over the gap since the previous
//   notification so their times are strictly increasing. Real sample
//   times still need the stamped A5 5B frame (device µs clock).
//   The connection is also asked for CONNECTION_PRIORITY_HIGH, which
//   shortens the connection interval and therefore the burst latency.
// ──────────────────────────────────────────────────────────────

import android.bluetooth.BluetoothAdapter;
import android.bluetooth.BluetoothDevice;
import android.bluetooth.BluetoothGatt;
import android.bluetooth.BluetoothGattCallback;
import android.bluetooth.BluetoothGattCharacteristic;
import android.bluetooth.BluetoothGattDescriptor;
import android.bluetooth.BluetoothGattService;
import android.bluetooth.BluetoothManager;
import android.bluetooth.BluetoothProfile;
import android.bluetooth.le.BluetoothLeScanner;
import android.bluetooth.le.ScanCallback;
import android.bluetooth.le.ScanFilter;
import android.bluetooth.le.ScanRecord;
import android.bluetooth.le.ScanResult;
import android.bluetooth.le.ScanSettings;
import android.content.Context;
import android.os.ParcelUuid;
import android.os.SystemClock;
import android.util.Log;

import com.unity3d.player.UnityPlayer;

import java.util.ArrayList;
import java.util.List;
import java.util.UUID;
import java.util.concurrent.ConcurrentLinkedQueue;
import java.util.concurrent.atomic.AtomicInteger;

/**
 * Singleton Java bridge for BLE operations on Android / Quest 3.
 * <p>
 * Called from C# via {@code AndroidJavaObject} / {@code AndroidJavaClass}.
 * Sends results back via {@code UnityPlayer.UnitySendMessage}.
 * <p>
 * <b>Buffering:</b> notifications arrive in bursts at kHz-class rates. Rather
 * than calling UnitySendMessage per notification, decoded frames are queued
 * with a receive time and a background thread forwards ALL of them to Unity
 * in batched messages every ~16 ms (see EVERY-FRAME DELIVERY above).
 */
public class BLEBridge {

    private static final String TAG = "BLEBridge";

    // ── HM-10 UUIDs ─────────────────────────────────────────────
    private static final UUID SERVICE_UUID =
            UUID.fromString("0000FFE0-0000-1000-8000-00805F9B34FB");
    private static final UUID CHAR_UUID =
            UUID.fromString("0000FFE1-0000-1000-8000-00805F9B34FB");
    private static final UUID CCCD_UUID =
            UUID.fromString("00002902-0000-1000-8000-00805f9b34fb");

    // ── Flush interval ──────────────────────────────────────────
    /** Milliseconds between forwarding buffered data to Unity (~60 Hz). */
    private static final long FLUSH_INTERVAL_MS = 16;

    // ── Singleton ───────────────────────────────────────────────
    private static BLEBridge sInstance;

    public static BLEBridge getInstance() {
        if (sInstance == null) sInstance = new BLEBridge();
        return sInstance;
    }

    // ── Fields ──────────────────────────────────────────────────
    private String          mUnityObject;   // GameObject name for UnitySendMessage
    private BluetoothAdapter    mAdapter;
    private BluetoothLeScanner  mScanner;
    private BluetoothGatt       mGatt;

    // ── Every-frame buffering fields ────────────────────────────
    /** One decoded frame (hex or CSV line) with its estimated receive time. */
    private static final class PendingFrame {
        final String value; final long timeNs;
        PendingFrame(String value, long timeNs) { this.value = value; this.timeNs = timeNs; }
    }
    /** Frames decoded but not yet forwarded to Unity (oldest first). */
    private final ConcurrentLinkedQueue<PendingFrame> mPending = new ConcurrentLinkedQueue<>();
    /** Approximate queue length (ConcurrentLinkedQueue.size() is O(n)). */
    private final AtomicInteger mPendingCount = new AtomicInteger(0);
    /** Queue cap: ~13 s at 300 Hz. Oldest frames are dropped beyond it (Unity stalled). */
    private static final int MAX_PENDING = 4096;
    /** Frames dropped because the queue was full (diagnostics). */
    private final AtomicInteger mQueueDropped = new AtomicInteger(0);
    /** Frames per flush message cap, so one UnitySendMessage string stays small. */
    private static final int MAX_FRAMES_PER_MESSAGE = 512;
    /** elapsedRealtimeNanos of the previous notification (0 = none yet). */
    private long mLastNotifyNs;
    /** Total complete sensor FRAMES decoded since connection (for rate monitoring;
     *  forwarded to C# as the "|count" suffix). */
    private final AtomicInteger mPacketCount = new AtomicInteger(0);
    /** Raw BLE notifications since connection (diagnostics only). */
    private final AtomicInteger mNotifyCount = new AtomicInteger(0);
    /** Reassembles A5 5A / A5 5B frames across notification boundaries. */
    private final FrameAssembler mFramer = new FrameAssembler();
    /** Background thread that flushes queued frames to Unity. */
    private Thread mFlushThread;
    private volatile boolean mFlushRunning;

    // ── Initialise ──────────────────────────────────────────────

    /**
     * Called once from C# after permissions are granted.
     *
     * @param unityObjectName name of the GameObject hosting HM10BluetoothManager.
     */
    public void initialize(String unityObjectName) {
        mUnityObject = unityObjectName;

        BluetoothManager mgr = (BluetoothManager)
                UnityPlayer.currentActivity.getSystemService(Context.BLUETOOTH_SERVICE);
        if (mgr != null) mAdapter = mgr.getAdapter();
        if (mAdapter != null) mScanner = mAdapter.getBluetoothLeScanner();

        boolean ok = (mAdapter != null && mScanner != null);
        Log.i(TAG, "initialize: adapter=" + (mAdapter != null) + " scanner=" + (mScanner != null));
        send("OnBLEInitialized", ok ? "true" : "false");
    }

    // ═════════════════════════════════════════════════════════════
    //  SCAN
    // ═════════════════════════════════════════════════════════════

    private final ScanCallback mScanCb = new ScanCallback() {
        @Override
        public void onScanResult(int callbackType, ScanResult result) {
            BluetoothDevice dev = result.getDevice();
            
            // Try extracting name from the advertising ScanRecord first (more reliable)
            String name = null;
            ScanRecord record = result.getScanRecord();
            if (record != null) {
                name = record.getDeviceName();
            }
            
            // Fallback to cached device name
            if (name == null || name.isEmpty()) {
                name = dev.getName();
            }
            
            // Final fallback
            if (name == null || name.isEmpty()) {
                name = "Unknown Device";
            }
            
            send("OnDeviceFound", name + "|" + dev.getAddress());
        }

        @Override
        public void onScanFailed(int errorCode) {
            Log.e(TAG, "onScanFailed: " + errorCode);
            send("OnScanFailed", String.valueOf(errorCode));
        }
    };

    /** Start a scan filtered to the HM-10 FFE0 service UUID. */
    public void startScan() {
        if (mScanner == null) {
            send("OnError", "Scanner not available");
            return;
        }

        List<ScanFilter> filters = new ArrayList<>();
        filters.add(new ScanFilter.Builder()
                .setServiceUuid(new ParcelUuid(SERVICE_UUID))
                .build());

        ScanSettings settings = new ScanSettings.Builder()
                .setScanMode(ScanSettings.SCAN_MODE_LOW_LATENCY)
                .build();

        mScanner.startScan(filters, settings, mScanCb);
        Log.i(TAG, "startScan: filtered for FFE0");
        send("OnScanStarted", "");
    }

    /** Stop any running scan. */
    public void stopScan() {
        if (mScanner != null) {
            try { mScanner.stopScan(mScanCb); }
            catch (Exception e) { Log.w(TAG, "stopScan: " + e.getMessage()); }
        }
    }

    // ═════════════════════════════════════════════════════════════
    //  CONNECT / GATT
    // ═════════════════════════════════════════════════════════════

    private final BluetoothGattCallback mGattCb = new BluetoothGattCallback() {

        @Override
        public void onConnectionStateChange(BluetoothGatt gatt, int status, int newState) {
            Log.i(TAG, "onConnectionStateChange: status=" + status + " newState=" + newState);
            if (newState == BluetoothProfile.STATE_CONNECTED) {
                send("OnConnected", "");
                gatt.discoverServices();
            } else if (newState == BluetoothProfile.STATE_DISCONNECTED) {
                stopFlushThread();
                send("OnDisconnected", "");
                closeGatt();
            }
        }

        @Override
        public void onServicesDiscovered(BluetoothGatt gatt, int status) {
            if (status != BluetoothGatt.GATT_SUCCESS) {
                send("OnError", "Service discovery failed (status " + status + ")");
                return;
            }

            BluetoothGattService svc = gatt.getService(SERVICE_UUID);
            if (svc == null) {
                send("OnError", "FFE0 service not found");
                return;
            }

            BluetoothGattCharacteristic ch = svc.getCharacteristic(CHAR_UUID);
            if (ch == null) {
                send("OnError", "FFE1 characteristic not found");
                return;
            }

            // Enable local notifications
            gatt.setCharacteristicNotification(ch, true);

            // Shorter connection interval = smaller, more frequent notification
            // bursts (lower latency). A request only; the peripheral may refuse.
            try {
                boolean ok = gatt.requestConnectionPriority(BluetoothGatt.CONNECTION_PRIORITY_HIGH);
                Log.i(TAG, "requestConnectionPriority(HIGH) -> " + ok);
            } catch (Exception e) {
                Log.w(TAG, "requestConnectionPriority failed: " + e.getMessage());
            }

            // Write to CCCD to enable remote notifications
            BluetoothGattDescriptor desc = ch.getDescriptor(CCCD_UUID);
            if (desc != null) {
                desc.setValue(BluetoothGattDescriptor.ENABLE_NOTIFICATION_VALUE);
                gatt.writeDescriptor(desc);
            }

            // Reset counters + reassembly buffer and start the flush thread
            mPacketCount.set(0);
            mNotifyCount.set(0);
            mQueueDropped.set(0);
            mLastNotifyNs = 0;
            mFramer.reset();
            startFlushThread();

            Log.i(TAG, "onServicesDiscovered: FFE1 notifications enabled, flush thread started");
            send("OnReady", "");
        }

        @Override
        public void onCharacteristicChanged(BluetoothGatt gatt,
                                            BluetoothGattCharacteristic ch) {
            byte[] val = ch.getValue();
            if (val != null && val.length > 0) {
                // The HM-10 is a UART→BLE bridge: it does NOT preserve the
                // firmware's frame boundaries, so one notification can hold
                // half a frame, or the tail of one frame plus the head of the
                // next ("...A041A55A00..."). Reassemble the byte stream and
                // forward only whole frames (hex-encoded) to C#.
                int n = mNotifyCount.incrementAndGet();
                long now = SystemClock.elapsedRealtimeNanos();
                List<String> frames = mFramer.push(val);
                int k = frames.size();
                if (k > 0) {
                    // Spread this notification's frames over the gap since the
                    // previous notification (capped at 20 ms/frame); the last
                    // frame keeps the receive time.
                    long gap = mLastNotifyNs == 0 ? 0 : now - mLastNotifyNs;
                    long step = Math.min(gap / k, 20_000_000L);
                    for (int j = 0; j < k; j++) enqueue(frames.get(j), now - (long) (k - 1 - j) * step);
                }
                mLastNotifyNs = now;

                // Throttled diagnostics: first 10 notifications, then ~2 Hz.
                if (n <= 10 || n % 500 == 0) {
                    Log.i(TAG, "onCharacteristicChanged #" + n
                            + " len=" + val.length + " hex=" + bytesToHex(val)
                            + " frames=" + mPacketCount.get()
                            + " resyncBytes=" + mFramer.discardedBytes
                            + " rejected=" + mFramer.rejectedFrames
                            + " textLines=" + mFramer.textLines
                            + " queued=" + mPendingCount.get()
                            + " queueDropped=" + mQueueDropped.get());
                }
            }
        }
    };

    /**
     * Connect to a BLE device by MAC address.
     * Stops any active scan first.
     */
    public void connectToDevice(String address) {
        stopScan();
        closeGatt();

        BluetoothDevice dev = mAdapter.getRemoteDevice(address);
        mGatt = dev.connectGatt(
                UnityPlayer.currentActivity,
                false,          // autoConnect
                mGattCb,
                BluetoothDevice.TRANSPORT_LE);

        Log.i(TAG, "connectToDevice: " + address);
        send("OnConnecting", "");
    }

    /** Disconnect and release GATT resources. */
    public void disconnect() {
        stopFlushThread();
        if (mGatt != null) {
            mGatt.disconnect();
            // close() happens in onConnectionStateChange → closeGatt()
        }
    }

    private void closeGatt() {
        if (mGatt != null) {
            try { mGatt.close(); } catch (Exception ignored) { }
            mGatt = null;
        }
    }

    // ═════════════════════════════════════════════════════════════
    //  BUFFERED FLUSH THREAD (~60 Hz → Unity)
    // ═════════════════════════════════════════════════════════════

    /**
     * Starts a background thread that drains {@link #mPending} and
     * forwards every queued frame to Unity in batches (~60 messages/s).
     * This decouples the 1 kHz BLE callback rate from UnitySendMessage.
     */
    private void startFlushThread() {
        stopFlushThread();
        mFlushRunning = true;
        mFlushThread = new Thread(() -> {
            Log.i(TAG, "Flush thread started (interval=" + FLUSH_INTERVAL_MS + "ms)");
            StringBuilder sb = new StringBuilder(16 * 1024);
            while (mFlushRunning) {
                // Forward EVERY queued frame (oldest first), in batches.
                while (mPendingCount.get() > 0) {
                    sb.setLength(0);
                    int taken = 0;
                    PendingFrame f;
                    while (taken < MAX_FRAMES_PER_MESSAGE && (f = mPending.poll()) != null) {
                        mPendingCount.decrementAndGet();
                        if (taken > 0) sb.append(';');
                        sb.append(f.value).append('~').append(f.timeNs);
                        taken++;
                    }
                    if (taken == 0) break;
                    sb.append('|').append(mPacketCount.get())
                      .append('|').append(SystemClock.elapsedRealtimeNanos());
                    send("OnDataReceived", sb.toString());
                }
                try {
                    Thread.sleep(FLUSH_INTERVAL_MS);
                } catch (InterruptedException e) {
                    break;
                }
            }
            Log.i(TAG, "Flush thread stopped");
        }, "BLE-Flush");
        mFlushThread.setDaemon(true);
        mFlushThread.start();
    }

    private void stopFlushThread() {
        mFlushRunning = false;
        if (mFlushThread != null) {
            mFlushThread.interrupt();
            try { mFlushThread.join(200); } catch (InterruptedException ignored) { }
            mFlushThread = null;
        }
        mPending.clear();
        mPendingCount.set(0);
    }

    private void enqueue(String value, long timeNs) {
        mPending.add(new PendingFrame(value, timeNs));
        if (mPendingCount.incrementAndGet() > MAX_PENDING && mPending.poll() != null) {
            mPendingCount.decrementAndGet();
            mQueueDropped.incrementAndGet();
        }
    }

    /**
     * Returns the total number of BLE notifications received since
     * the last connection.  Callable from C# for diagnostics.
     */
    public int getPacketCount() {
        return mPacketCount.get();
    }

    // ═════════════════════════════════════════════════════════════
    //  WRITE (TX)
    // ═════════════════════════════════════════════════════════════

    /** Write a UTF-8 string to the HM-10 characteristic. */
    public void sendData(String data) {
        if (mGatt == null) return;
        BluetoothGattService svc = mGatt.getService(SERVICE_UUID);
        if (svc == null) return;
        BluetoothGattCharacteristic ch = svc.getCharacteristic(CHAR_UUID);
        if (ch == null) return;

        ch.setValue(data.getBytes());
        mGatt.writeCharacteristic(ch);
        Log.d(TAG, "sendData: " + data);
    }

    // ═════════════════════════════════════════════════════════════
    //  FRAME REASSEMBLY (byte stream → whole frames)
    // ═════════════════════════════════════════════════════════════

    /**
     * Rolling byte buffer that scans for the frame headers and extracts
     * whole frames regardless of how the HM-10 split them into notifications:
     * <pre>
     *   A5 5A [float32 LE]                                    (6 bytes)
     *   A5 5B [float32 LE][uint16 seq LE][uint32 µs LE]      (12 bytes)
     * </pre>
     * A candidate whose angle is NaN/Inf or absurdly large is treated as a
     * false header (the float bytes themselves can contain A5 5A) and the
     * scan resumes one byte later. Called only from the GATT callback thread
     * (plus reset on connect), so methods are synchronized for safety only.
     * <p>
     * <b>Legacy ASCII firmware</b> (pre-2026-05, e.g. "45.2,12.1,0.5\n") is
     * also accepted: numeric CSV lines are forwarded as plain text, which
     * C# ArmSensorData.TryParseCsv decodes. Lines split by '\n'/'\r'; until a
     * terminator has ever been seen, notifications that are each a complete
     * numeric CSV (two in a row) count as one line apiece (the old
     * one-value-per-notification behaviour; the first one is dropped). Text decoding switches off for the connection once a binary
     * frame has been seen, so stray float bytes can never fake a CSV line.
     */
    private final class FrameAssembler {
        private static final int  CAPACITY = 256;
        private static final byte H0 = (byte) 0xA5;
        private static final byte H1_PLAIN = (byte) 0x5A;
        private static final byte H1_STAMPED = (byte) 0x5B;
        private static final int  LEN_PLAIN = 6;
        private static final int  LEN_STAMPED = 12;
        /** Plausibility bound; TTJOINT firmware legitimately drifts to ~-2e5. */
        private static final float MAX_ABS_ANGLE = 1e7f;

        private static final int  TEXT_CAPACITY = 128;
        private final java.util.regex.Pattern csvLine = java.util.regex.Pattern.compile(
                "\\s*[-+]?[0-9.]+(?:[eE][-+]?[0-9]+)?(?:\\s*,\\s*[-+]?[0-9.]+(?:[eE][-+]?[0-9]+)?){0,2}\\s*");

        private final byte[] buf = new byte[CAPACITY];
        private int len;
        private final StringBuilder text = new StringBuilder();
        private boolean sawBinary;
        private boolean sawTerminator;
        private int wholeStreak;
        volatile long discardedBytes;
        volatile long rejectedFrames;
        volatile long textLines;

        synchronized void reset() {
            len = 0;
            text.setLength(0);
            sawBinary = false;
            sawTerminator = false;
            wholeStreak = 0;
            discardedBytes = 0;
            rejectedFrames = 0;
            textLines = 0;
        }

        /**
         * Appends a notification; returns EVERY whole binary frame it completed
         * (hex, oldest first), else the legacy ASCII CSV lines, else empty.
         */
        synchronized List<String> push(byte[] data) {
            List<String> out = new ArrayList<>(4);
            pushBinary(data, out);
            if (!out.isEmpty()) {
                sawBinary = true;
                text.setLength(0);
                return out;
            }
            if (!sawBinary) pushText(data, out);
            return out;
        }

        private void pushText(byte[] data, List<String> out) {
            boolean hasTerminator = false;
            for (byte b : data) if (b == '\n' || b == '\r') { hasTerminator = true; break; }

            if (!hasTerminator && !sawTerminator) {
                // Old firmware style: one value per notification, no newline.
                // Trusted only after 2 consecutive whole-value notifications, so
                // the first chunk of a newline-terminated stream ("45.2" of
                // "45.2,12.1,0.5\n") is never mistaken for a complete value.
                String whole = asciiOrNull(data);
                if (whole != null && csvLine.matcher(whole).matches()) {
                    if (++wholeStreak >= 2) {
                        text.setLength(0);
                        textLines++;
                        mPacketCount.incrementAndGet();
                        out.add(whole.trim());
                        return;
                    }
                } else {
                    wholeStreak = 0;
                }
            }
            for (byte b : data) {
                if (b == '\n' || b == '\r') {
                    sawTerminator = true;
                    if (text.length() > 0) {
                        String line = text.toString();
                        text.setLength(0);
                        if (csvLine.matcher(line).matches()) {
                            textLines++;
                            mPacketCount.incrementAndGet();
                            out.add(line.trim());
                        }
                    }
                } else if (b >= 0x20 && b <= 0x7E && text.length() < TEXT_CAPACITY) {
                    text.append((char) b);
                } else {
                    text.setLength(0);                        // binary noise / overflow
                }
            }
        }

        private String asciiOrNull(byte[] data) {
            for (byte b : data) if (b < 0x20 || b > 0x7E) return null;
            return new String(data, java.nio.charset.StandardCharsets.US_ASCII);
        }

        private void pushBinary(byte[] data, List<String> out) {
            int off = 0;
            while (off < data.length) {
                int n = Math.min(CAPACITY - len, data.length - off);
                System.arraycopy(data, off, buf, len, n);
                len += n;
                off += n;
                extract(out);
                if (len == CAPACITY) {
                    // Nothing frame-like in a full buffer: keep the last byte
                    // (it could be a header start) and drop the rest.
                    discardedBytes += len - 1;
                    buf[0] = buf[len - 1];
                    len = 1;
                }
            }
        }

        private void extract(List<String> out) {
            int i = 0;
            while (i < len) {
                if (buf[i] != H0) { i++; discardedBytes++; continue; }
                if (i + 1 >= len) break;                      // need header byte 2
                int frameLen;
                if (buf[i + 1] == H1_PLAIN) frameLen = LEN_PLAIN;
                else if (buf[i + 1] == H1_STAMPED) frameLen = LEN_STAMPED;
                else { i++; discardedBytes++; continue; }
                if (i + frameLen > len) break;                // wait for the rest
                int bits = (buf[i + 2] & 0xFF)
                        | (buf[i + 3] & 0xFF) << 8
                        | (buf[i + 4] & 0xFF) << 16
                        | (buf[i + 5] & 0xFF) << 24;
                float angle = Float.intBitsToFloat(bits);
                if (Float.isNaN(angle) || Float.isInfinite(angle)
                        || Math.abs(angle) > MAX_ABS_ANGLE) {
                    rejectedFrames++;
                    discardedBytes++;
                    i++;                                      // false header, rescan
                    continue;
                }
                byte[] frame = new byte[frameLen];
                System.arraycopy(buf, i, frame, 0, frameLen);
                out.add(bytesToHex(frame));
                mPacketCount.incrementAndGet();
                i += frameLen;
            }
            // i = first byte not yet consumed; bytes before it that were not
            // part of a frame are garbage. Compact the remainder to the front.
            if (i > 0) {
                System.arraycopy(buf, i, buf, 0, len - i);
                len -= i;
            }
        }
    }

    // ═════════════════════════════════════════════════════════════
    //  HEX ENCODING
    // ═════════════════════════════════════════════════════════════

    private static final char[] HEX_CHARS = "0123456789ABCDEF".toCharArray();

    /**
     * Convert raw bytes to an uppercase hex string (e.g. "A55A41200000").
     * Used to forward binary BLE payloads through UnitySendMessage which
     * only supports String parameters.
     */
    private static String bytesToHex(byte[] bytes) {
        char[] hex = new char[bytes.length * 2];
        for (int i = 0; i < bytes.length; i++) {
            int v = bytes[i] & 0xFF;
            hex[i * 2]     = HEX_CHARS[v >>> 4];
            hex[i * 2 + 1] = HEX_CHARS[v & 0x0F];
        }
        return new String(hex);
    }

    // ═════════════════════════════════════════════════════════════
    //  UNITY MESSAGING
    // ═════════════════════════════════════════════════════════════

    private void send(String method, String message) {
        if (mUnityObject == null) return;
        try {
            UnityPlayer.UnitySendMessage(mUnityObject, method, message);
        } catch (Exception e) {
            Log.e(TAG, "UnitySendMessage failed: " + e.getMessage());
        }
    }
}
