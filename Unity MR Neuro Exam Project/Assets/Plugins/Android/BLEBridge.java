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
import android.util.Log;

import com.unity3d.player.UnityPlayer;

import java.util.ArrayList;
import java.util.List;
import java.util.UUID;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.concurrent.atomic.AtomicReference;

/**
 * Singleton Java bridge for BLE operations on Android / Quest 3.
 * <p>
 * Called from C# via {@code AndroidJavaObject} / {@code AndroidJavaClass}.
 * Sends results back via {@code UnityPlayer.UnitySendMessage}.
 * <p>
 * <b>1 kHz buffering:</b> The peripheral sends notifications every 1 ms.
 * Rather than calling UnitySendMessage per notification (which would
 * overwhelm Unity's main-thread marshaling), we atomically store the
 * latest value and a packet counter.  A background timer thread flushes
 * the latest value to Unity at ~60 Hz.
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

    // ── 1 kHz buffering fields ──────────────────────────────────
    /** Latest BLE value (lock-free). Null when nothing pending. */
    private final AtomicReference<String> mLatestValue = new AtomicReference<>(null);
    /** Total notifications received since connection (for rate monitoring). */
    private final AtomicInteger mPacketCount = new AtomicInteger(0);
    /** Background thread that flushes mLatestValue to Unity. */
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

            // Write to CCCD to enable remote notifications
            BluetoothGattDescriptor desc = ch.getDescriptor(CCCD_UUID);
            if (desc != null) {
                desc.setValue(BluetoothGattDescriptor.ENABLE_NOTIFICATION_VALUE);
                gatt.writeDescriptor(desc);
            }

            // Reset packet counter and start the flush thread
            mPacketCount.set(0);
            startFlushThread();

            Log.i(TAG, "onServicesDiscovered: FFE1 notifications enabled, flush thread started");
            send("OnReady", "");
        }

        @Override
        public void onCharacteristicChanged(BluetoothGatt gatt,
                                            BluetoothGattCharacteristic ch) {
            byte[] val = ch.getValue();
            if (val != null && val.length > 0) {
                // Hex-encode raw bytes since the robot sends binary
                // framed data (0xA5 0x5A + IEEE-754 float), not ASCII.
                // The flush thread will forward this to C# for decoding.
                String hex = bytesToHex(val);
                mLatestValue.set(hex);
                int n = mPacketCount.incrementAndGet();

                // Log the raw notification length + hex so mis-framing is
                // diagnosable. The C# parser assumes EXACTLY 6 bytes (12 hex
                // chars); HM-10 modules can coalesce/split UART data across
                // notifications, so capturing the true length here is essential.
                // Throttled: first 10 notifications, then ~2 Hz.
                if (n <= 10 || n % 500 == 0) {
                    Log.i(TAG, "onCharacteristicChanged #" + n
                            + " len=" + val.length + " hex=" + hex);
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
     * Starts a background thread that polls {@link #mLatestValue} and
     * forwards the most recent BLE value to Unity at ~60 Hz.
     * This decouples the 1 kHz BLE callback rate from UnitySendMessage.
     */
    private void startFlushThread() {
        stopFlushThread();
        mFlushRunning = true;
        mFlushThread = new Thread(() -> {
            Log.i(TAG, "Flush thread started (interval=" + FLUSH_INTERVAL_MS + "ms)");
            while (mFlushRunning) {
                // Atomically grab and clear the latest value
                String value = mLatestValue.getAndSet(null);
                if (value != null) {
                    // Append packet count so C# can monitor throughput
                    int count = mPacketCount.get();
                    send("OnDataReceived", value + "|" + count);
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
        mLatestValue.set(null);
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
