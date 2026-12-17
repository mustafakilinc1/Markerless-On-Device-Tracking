# BLE Angle Packet — Timestamped Format (proposal, 2026-10-14)

**For:** the robot/firmware team.
**Status:** the headset app already parses both formats, and the current 6-byte packet keeps working unchanged.

## Why

Today each notification carries only the angle (`A5 5A` + float32). The headset therefore timestamps an angle when the packet reaches the Unity main thread. That timestamp includes BLE connection-interval batching, the Android bridge and a frame of Unity scheduling, all of which vary from packet to packet.

That jitter ends up in:
- every auto-labelled camera frame (the label's angle is matched to the image by time);
- the vision↔BLE latency fit;
- the motion filter at ingest, which has to drop frames where the arm moved during the uncertain gap.

A device clock and a counter let the headset remove the variable part and detect dropped notifications.

## Format

| Bytes | Field | Type | Notes |
|---|---|---|---|
| 0 | header | `0xA5` | unchanged |
| 1 | header | `0x5B` | **5B** marks the timestamped frame (5A = legacy) |
| 2–5 | angle | float32 LE | degrees, same meaning as today |
| 6–7 | sequence | uint16 LE | +1 per angle sample, wraps at 65536 |
| 8–11 | device time | uint32 LE | microseconds from any free-running clock (e.g. `micros()`), at the moment the **angle was sampled**, wraps after ~71 min |

**Total: 12 bytes.** That's 24 hex characters through the existing Java bridge, which forwards the bytes unchanged.

## Requirements and notes

- **Sample the clock when the encoder is read,** not when the notification is sent. That is the whole point.
- **Keep one sample per notification.** If the radio batches, send multiple 12-byte frames; the parser rejects other lengths.
- **Clock accuracy doesn't matter.** Drift of ~50 ppm is fine because the headset tracks the offset continuously. Only monotonic, steady ticks matter.
- **Rate:** any rate works. ≥ 50 Hz helps at fast passive movements.

## What the headset does with it

Implemented in `Assets/Scripts/RobotArm/ArmSensorData.cs`, `BleTimingStats.cs` and `HM10BluetoothManager.cs`:

- **Removes the jitter:** measurement time = device time + the smallest (arrival − device time) seen over the last 400 packets.
- **Logs timing every 10 s** under `[BLE timing]`:
  - rate;
  - inter-arrival p50/p95;
  - dropped packets;
  - the arrival jitter that was removed.
- **Uses that measurement time** for labels and the vision↔BLE fit (`HM10BluetoothManager.LastMeasurementRealtime`).

The constant part of the latency (the fastest radio + bridge path) remains. Measure it once with a sync test, such as tapping the arm against a hard stop in camera view and comparing the image event with the BLE angle event.
