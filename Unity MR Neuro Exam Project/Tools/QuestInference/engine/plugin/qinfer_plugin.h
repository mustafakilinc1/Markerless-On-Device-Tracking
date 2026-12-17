#pragma once
#include <stdint.h>

#ifdef _WIN32
#define QI_EXPORT __declspec(dllexport)
#else
#define QI_EXPORT __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

enum {
  QI_IMAGE_FLOATS = 3 * 192 * 192,
  QI_VIEW_FLOATS = 8,
  QI_HEATMAP_FLOATS = 3 * 48 * 48,
  QI_KEYPOINT_FLOATS = 6,
  QI_PRESENCE_FLOATS = 3
};
typedef struct QiSession QiSession;

// One live session per process. The engine owns its Vulkan device and queue.
// data_dir contains weights.bin and weights.json. tune_path may be NULL.
// mode: 0 = oc4px4 FP32, 1 = opt2tw f16s with FP32 weights.
// Returns zero on success. Errors are copied into the caller's optional UTF-8 buffer.
QI_EXPORT int32_t qi_create(const char* data_dir, const char* shader_dir, const char* tune_path,
                            int32_t mode, QiSession** out, char* error, uint32_t error_size);
// Inputs are already normalized, NCHW FP32. All output buffers are required.
// Synchronous. Call from a worker thread to keep Unity's main thread free.
QI_EXPORT int32_t qi_run(QiSession* session, const float* image, uint32_t image_count,
                         const float* view, uint32_t view_count, float* heatmaps, float* keypoints,
                         float* presence, float* angle, float* sigma, char* error, uint32_t error_size);
QI_EXPORT void qi_destroy(QiSession* session);

// Round 4. Create a session from qinfer CLI flags, e.g.
//   "--variant opt3m --precision f16s --w32 --f32-tensors e1a --tune <file> --split-max-us 1800 --chunks 3"
// Split and chunk plans are measured once at creation (all-zero input; kernel time does not depend on the data).
QI_EXPORT int32_t qi_create_opts(const char* data_dir, const char* shader_dir, const char* options,
                                 QiSession** out, char* error, uint32_t error_size);
// Number of command-buffer chunks (1 unless --chunks K was given).
QI_EXPORT int32_t qi_chunk_count(QiSession* session);
// Frame-spread inference: qi_set_input, then qi_run_chunk(0..K-1) (e.g. one per rendered frame), then qi_get_output.
// qi_run_chunk is synchronous (submit + fence wait) and returns 1 after the last chunk, 0 before it, -1 on error.
QI_EXPORT int32_t qi_set_input(QiSession* session, const float* image, uint32_t image_count,
                               const float* view, uint32_t view_count, char* error, uint32_t error_size);
QI_EXPORT int32_t qi_run_chunk(QiSession* session, int32_t index, char* error, uint32_t error_size);
QI_EXPORT int32_t qi_get_output(QiSession* session, float* heatmaps, float* keypoints, float* presence,
                                float* angle, float* sigma, char* error, uint32_t error_size);
// The split plan ("c2=3y,c4=2z", empty if none) and the chunk cut points, as a UTF-8 string.
QI_EXPORT int32_t qi_describe(QiSession* session, char* text, uint32_t text_size);


// ---------------------------------------------------------------------------------------------------------------
// Direct-camera path (camdirect mode 3). Java Camera2 callback -> nativeOnFrame -> CPU preprocess + qinfer on the
// camera thread; Unity's main thread only posts requests and polls results. All *Ns times are CLOCK_MONOTONIC ns.
typedef struct QiDirectRequest {
  int32_t requestId;  // > 0, increasing
  int32_t cropX, cropY, cropSide;  // square crop, top-down pixels of the delivered frame, origin top-left
  float view[8];
} QiDirectRequest;

typedef struct QiDirectResult {
  int32_t requestId;
  int32_t status;  // 0 ok, < 0 error (message via qi_direct_last_error)
  int32_t cropX, cropY, cropSide;
  int32_t frameW, frameH;
  int64_t sensorTsNs;
  int64_t arrivalNs;
  int64_t prepStartNs, prepEndNs;
  int64_t runEndNs;
} QiDirectResult;

QI_EXPORT int64_t qi_now_ns(void);
// yuvMatrix: 0 = BT.601 full, 1 = BT.601 limited, 2 = BT.709 full, 3 = BT.709 limited
// flags: bit0 mirror X, bit1 flip Y (before cropping), bit2 gamma-space filter (variant B)
QI_EXPORT int32_t qi_direct_config(QiSession* s, int32_t yuvMatrix, int32_t flags);
QI_EXPORT int32_t qi_direct_set_request(QiSession* s, const QiDirectRequest* req);
QI_EXPORT int32_t qi_direct_cancel(QiSession* s);
QI_EXPORT int32_t qi_direct_busy(QiSession* s);
// 0 idle (nothing pending or running), 1 pending (request posted, waiting for a camera frame), 2 running
// (preprocess + engine in flight on the camera thread).
QI_EXPORT int32_t qi_direct_state(QiSession* s);
// Debug-view preview: intervalMs > 0 makes the camera thread, right AFTER publishing a result, write the crop tensor
// de-normalised as 192x192 RGBA8 (rows bottom-up, Unity texture order) at most every intervalMs. 0 = off.
QI_EXPORT int32_t qi_direct_set_preview(QiSession* s, int32_t intervalMs);
// Copies the newest preview (192*192*4 bytes) if one arrived since the last call; returns 1, else 0.
QI_EXPORT int32_t qi_direct_get_preview(QiSession* s, uint8_t* rgba, int32_t rgbaCapacity, int32_t* requestId);
// Blocks up to timeoutMs until a result is ready (then returns 1; consume it with qi_direct_poll) or no run is in
// flight any more (returns 0). Returns 0 immediately if state is idle/pending with no result. Never call it just to
// wait for a camera frame: only when qi_direct_state() == 2.
QI_EXPORT int32_t qi_direct_wait(QiSession* s, int32_t timeoutMs);
// As qi_direct_wait, but also blocks while the request is only PENDING (waiting for a camera frame): returns 1 when a
// result is ready, 0 on cancel / nothing outstanding / timeout.
QI_EXPORT int32_t qi_direct_wait_done(QiSession* s, int32_t timeoutMs);
QI_EXPORT int32_t qi_direct_poll(QiSession* s, QiDirectResult* res, float* heatmaps, float* keypoints, float* presence,
                                 float* angle, float* sigma);
QI_EXPORT int32_t qi_direct_last_error(QiSession* s, char* text, uint32_t textSize);
QI_EXPORT int32_t qi_direct_arm_debug(QiSession* s);
QI_EXPORT int32_t qi_direct_get_debug(QiSession* s, uint8_t* rgb, int32_t rgbCapacity, float* tensor, int32_t* w,
                                      int32_t* h, int64_t* sensorTsNs, QiDirectRequest* reqUsed);
QI_EXPORT int32_t qi_preprocess_rgb(const uint8_t* rgb, int32_t w, int32_t h, int32_t rowStride, int32_t cropX,
                                    int32_t cropY, int32_t cropSide, int32_t flags, float* outTensor);
// Test-only: same preprocess from planar/semi-planar YUV_420_888 buffers.
QI_EXPORT int32_t qi_preprocess_yuv(const uint8_t* y, const uint8_t* u, const uint8_t* v, int32_t yRowStride,
                                    int32_t uvRowStride, int32_t uvPixelStride, int32_t w, int32_t h,
                                    int32_t yuvMatrix, int32_t cropX, int32_t cropY, int32_t cropSide, int32_t flags,
                                    float* outTensor);

#ifdef __cplusplus
}
#endif
