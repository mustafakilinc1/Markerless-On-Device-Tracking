#include "qinfer_plugin.h"
#include "engine.h"
#include "cam_preprocess.h"

#include <atomic>
#include <ctime>
#include <cstdio>
#include <cstring>
#include <exception>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>

struct QiDirectState;  // camdirect state, defined below

struct QiSession {
  QiDirectState* dstate = nullptr;  // lazily created by the qi_direct_* calls
  qi::VkCtx ctx;
  qi::Engine engine{ctx};
  bool failed = false;
  int nextChunk = 0;          // round 4: next chunk index for qi_run_chunk
  std::string describe;       // split / chunk plan log

  ~QiSession();

  void destroyVk() {
    if (ctx.dev) engine.destroy();
    ctx.destroy();
  }
};

namespace {
std::mutex sessionMutex;
QiSession* active = nullptr;

int32_t fail(const char* message, char* error, uint32_t size) {
  if (error && size) std::snprintf(error, size, "%s", message);
  return -1;
}
}

int32_t qi_create(const char* dataDir, const char* shaderDir, const char* tunePath,
                  int32_t mode, QiSession** out, char* error, uint32_t errorSize) {
  std::lock_guard<std::mutex> lock(sessionMutex);
  if (!out) return fail("output session pointer is required", error, errorSize);
  *out = nullptr;
  if (active) return fail("an inference session is already active", error, errorSize);
  if (!dataDir || !*dataDir || !shaderDir || !*shaderDir || (mode != 0 && mode != 1))
    return fail("invalid engine options", error, errorSize);
  try {
    auto session = std::make_unique<QiSession>();
    session->ctx.shaderDir = shaderDir;
    if (!session->ctx.init(-1)) throw std::runtime_error("Vulkan initialization failed");
    auto& engine = session->engine;
    if (mode == 1) {
      if (!session->ctx.feat.storageBuffer16)
        throw std::runtime_error("device does not support 16-bit storage buffers");
      engine.precision = "f16s";
      engine.w32tex = true;
    }
    if (tunePath && *tunePath) {
      const auto bytes = qi::readFile(tunePath);
      engine.tune = qi::Json::parse(std::string(bytes.begin(), bytes.end()));
      engine.hasTune = true;
    }
    engine.loadWeights(dataDir);
    engine.build(mode == 1 ? "opt2tw" : "oc4px4");
    active = session.release();
    *out = active;
    return 0;
  } catch (const std::exception& e) {
    return fail(e.what(), error, errorSize);
  }
}

int32_t qi_run(QiSession* session, const float* image, uint32_t imageCount, const float* view,
               uint32_t viewCount, float* heatmaps, float* keypoints, float* presence,
               float* angle, float* sigma, char* error, uint32_t errorSize) {
  std::lock_guard<std::mutex> lock(sessionMutex);
  if (!session || session != active || session->failed)
    return fail("inference session is unavailable", error, errorSize);
  if (!image || imageCount != QI_IMAGE_FLOATS || !view || viewCount != QI_VIEW_FLOATS ||
      !heatmaps || !keypoints || !presence || !angle || !sigma)
    return fail("invalid inference buffers", error, errorSize);
  try {
    auto& engine = session->engine;
    engine.setInput(image, view);
    engine.run();
    const float* head = engine.headOut();
    std::memcpy(heatmaps, head + qi::head::HM, QI_HEATMAP_FLOATS * sizeof(float));
    std::memcpy(keypoints, head + qi::head::KP, QI_KEYPOINT_FLOATS * sizeof(float));
    std::memcpy(presence, head + qi::head::PRES, QI_PRESENCE_FLOATS * sizeof(float));
    *angle = head[qi::head::ANG];
    *sigma = head[qi::head::SIG];
    return 0;
  } catch (const std::exception& e) {
    session->failed = true;
    return fail(e.what(), error, errorSize);
  }
}

int32_t qi_create_opts(const char* dataDir, const char* shaderDir, const char* options, QiSession** out, char* error,
                       uint32_t errorSize) {
  std::lock_guard<std::mutex> lock(sessionMutex);
  if (!out) return fail("output session pointer is required", error, errorSize);
  *out = nullptr;
  if (active) return fail("an inference session is already active", error, errorSize);
  if (!dataDir || !*dataDir || !shaderDir || !*shaderDir) return fail("invalid engine options", error, errorSize);
  try {
    auto session = std::make_unique<QiSession>();
    session->ctx.shaderDir = shaderDir;
    auto args = qi::parseOptions(options ? options : "");
    qi::applyCtxOptions(session->ctx, args);
    if (!session->ctx.init(-1)) throw std::runtime_error("Vulkan initialization failed");
    auto& engine = session->engine;
    std::string variant = qi::configureEngine(engine, session->ctx, args, true);
    engine.loadWeights(dataDir);
    engine.build(variant);
    std::vector<float> img(QI_IMAGE_FLOATS, 0.0f), view(QI_VIEW_FLOATS, 0.0f);
    session->describe = qi::applyRuntimeOptions(engine, args, img.data(), view.data());
    {
      std::string q = "queue priority " + session->ctx.queuePriorityGranted + " (requested " + session->ctx.queuePriority + "; " + session->ctx.queuePriorityNote + ")";
      session->describe += (session->describe.empty() ? "" : "; ") + q;
    }
    active = session.release();
    *out = active;
    return 0;
  } catch (const std::exception& e) {
    return fail(e.what(), error, errorSize);
  }
}

static bool usable(QiSession* s) { return s && s == active && !s->failed; }

int32_t qi_chunk_count(QiSession* session) {
  std::lock_guard<std::mutex> lock(sessionMutex);
  return usable(session) ? session->engine.chunkCount() : -1;
}

int32_t qi_set_input(QiSession* session, const float* image, uint32_t imageCount, const float* view, uint32_t viewCount,
                     char* error, uint32_t errorSize) {
  std::lock_guard<std::mutex> lock(sessionMutex);
  if (!usable(session)) return fail("inference session is unavailable", error, errorSize);
  if (!image || imageCount != QI_IMAGE_FLOATS || !view || viewCount != QI_VIEW_FLOATS) return fail("invalid input buffers", error, errorSize);
  session->engine.setInput(image, view);
  session->nextChunk = 0;
  return 0;
}

int32_t qi_run_chunk(QiSession* session, int32_t index, char* error, uint32_t errorSize) {
  std::lock_guard<std::mutex> lock(sessionMutex);
  if (!usable(session)) return fail("inference session is unavailable", error, errorSize);
  auto& engine = session->engine;
  int K = engine.chunkCount();
  if (index < 0 || index >= K || index != session->nextChunk) return fail("chunks must run in order 0..K-1 after qi_set_input", error, errorSize);
  try {
    if (K == 1) engine.run(); else engine.runChunk(index);
    session->nextChunk = index + 1 == K ? 0 : index + 1;
    return index + 1 == K ? 1 : 0;
  } catch (const std::exception& e) {
    session->failed = true;
    return fail(e.what(), error, errorSize);
  }
}

int32_t qi_get_output(QiSession* session, float* heatmaps, float* keypoints, float* presence, float* angle, float* sigma,
                      char* error, uint32_t errorSize) {
  std::lock_guard<std::mutex> lock(sessionMutex);
  if (!usable(session)) return fail("inference session is unavailable", error, errorSize);
  if (!heatmaps || !keypoints || !presence || !angle || !sigma) return fail("invalid output buffers", error, errorSize);
  const float* head = session->engine.headOut();
  std::memcpy(heatmaps, head + qi::head::HM, QI_HEATMAP_FLOATS * sizeof(float));
  std::memcpy(keypoints, head + qi::head::KP, QI_KEYPOINT_FLOATS * sizeof(float));
  std::memcpy(presence, head + qi::head::PRES, QI_PRESENCE_FLOATS * sizeof(float));
  *angle = head[qi::head::ANG];
  *sigma = head[qi::head::SIG];
  return 0;
}

int32_t qi_describe(QiSession* session, char* text, uint32_t textSize) {
  std::lock_guard<std::mutex> lock(sessionMutex);
  if (!usable(session) || !text || !textSize) return -1;
  std::snprintf(text, textSize, "%s", session->describe.c_str());
  return 0;
}

void qi_destroy(QiSession* session) {
  std::lock_guard<std::mutex> lock(sessionMutex);
  if (session && session == active) {
    active = nullptr;
    delete session;
  }
}

// ---------------------------------------------------------------------------------------------------------------
// Direct-camera path (camdirect mode 3). See qinfer_plugin.h. nativeOnFrame (camera thread) preprocesses and runs the
// engine synchronously, only when a request is pending, nothing else holds the engine, and no run is in flight.
#ifdef _WIN32
#include <chrono>
#endif
#ifdef __ANDROID__
#include <jni.h>
#endif

struct QiDirectState {
  std::mutex mu;  // guards everything below except scratch/tensor (camera thread only)
  std::condition_variable cv;  // notified (under mu) when resultReady becomes true or a request is cancelled
  std::atomic<int> pending{0}, running{0}, armed{0};
  std::atomic<bool> warmed{false};
  std::atomic<int> yuvMatrix{0}, flags{0};
  QiDirectRequest req{};
  bool resultReady = false;
  QiDirectResult res{};
  std::vector<float> hm = std::vector<float>(QI_HEATMAP_FLOATS), kp = std::vector<float>(QI_KEYPOINT_FLOATS),
                     pr = std::vector<float>(QI_PRESENCE_FLOATS);
  float ang = 0, sig = 0;
  std::string lastError;
  bool dbgAvail = false;
  std::vector<uint8_t> dbgRgb;
  std::vector<float> dbgTensor;
  int dbgW = 0, dbgH = 0;
  int64_t dbgTs = 0;
  QiDirectRequest dbgReq{};
  qi::cp::Scratch scratch;
  std::vector<float> tensor = std::vector<float>(QI_IMAGE_FLOATS);
  // Low-rate crop preview for the debug view: de-normalised 192x192 RGBA8, rows bottom-up (Unity texture order).
  std::atomic<int> previewMs{0};
  int64_t previewNextNs = 0;           // camera thread only
  std::vector<uint8_t> prevScratch;    // camera thread only
  std::vector<uint8_t> prevRgba;       // guarded by mu
  bool prevAvail = false;
  int32_t prevReqId = 0;
};

QiSession::~QiSession() {
  destroyVk();
  delete dstate;
}

namespace {
std::mutex dstateMutex;
QiDirectState* dstateOf(QiSession* s) {
  if (!s) return nullptr;
  std::lock_guard<std::mutex> lk(dstateMutex);
  if (!s->dstate) s->dstate = new QiDirectState();
  return s->dstate;
}
}  // namespace

int64_t qi_now_ns(void) {
#ifdef _WIN32
  return (int64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(
             std::chrono::steady_clock::now().time_since_epoch()).count();
#else
  timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (int64_t)ts.tv_sec * 1000000000ll + ts.tv_nsec;
#endif
}

int32_t qi_direct_config(QiSession* s, int32_t yuvMatrix, int32_t flags) {
  auto* d = dstateOf(s);
  if (!d || yuvMatrix < 0 || yuvMatrix > 3) return -1;
  d->yuvMatrix = yuvMatrix;
  d->flags = flags;
  // Warm up (once): lookup tables, worker threads and the camera-thread scratch, so the first frame is not slow.
  if (!d->warmed.exchange(true)) {
    std::vector<uint8_t> grey((size_t)1280 * 960 * 3, 128);
    qi::cp::Src src;
    src.w = 1280; src.h = 960; src.rgb = grey.data(); src.rowStride = 1280 * 3;
    qi::cp::preprocess(src, 0, 0, 960, flags, d->tensor.data(), d->scratch);
    qi::cp::preprocess(src, 100, 100, 400, flags, d->tensor.data(), d->scratch);
  }
  return 0;
}

int32_t qi_direct_set_request(QiSession* s, const QiDirectRequest* req) {
  auto* d = dstateOf(s);
  if (!d || !req || req->cropSide <= 0) return -1;
  std::lock_guard<std::mutex> lk(d->mu);
  d->req = *req;
  d->pending = 1;
  return 0;
}

int32_t qi_direct_cancel(QiSession* s) {
  auto* d = dstateOf(s);
  if (!d) return -1;
  std::lock_guard<std::mutex> lk(d->mu);
  d->pending = 0;
  d->cv.notify_all();
  return 0;
}

int32_t qi_direct_state(QiSession* s) {
  auto* d = dstateOf(s);
  if (!d) return 0;
  std::lock_guard<std::mutex> lk(d->mu);
  if (d->running.load()) return 2;
  return d->pending.load() ? 1 : 0;
}

int32_t qi_direct_wait(QiSession* s, int32_t timeoutMs) {
  auto* d = dstateOf(s);
  if (!d) return 0;
  std::unique_lock<std::mutex> lk(d->mu);
  if (timeoutMs < 0) timeoutMs = 0;
  d->cv.wait_for(lk, std::chrono::milliseconds(timeoutMs), [&] { return d->resultReady || !d->running.load(); });
  return d->resultReady ? 1 : 0;
}

// Like qi_direct_wait but also blocks through PENDING (request posted, waiting for a camera frame): returns when a
// result is ready (1), the request was cancelled / nothing is outstanding (0) or the timeout expires (0).
int32_t qi_direct_wait_done(QiSession* s, int32_t timeoutMs) {
  auto* d = dstateOf(s);
  if (!d) return 0;
  std::unique_lock<std::mutex> lk(d->mu);
  if (timeoutMs < 0) timeoutMs = 0;
  d->cv.wait_for(lk, std::chrono::milliseconds(timeoutMs),
                 [&] { return d->resultReady || (!d->running.load() && !d->pending.load()); });
  return d->resultReady ? 1 : 0;
}

int32_t qi_direct_set_preview(QiSession* s, int32_t intervalMs) {
  auto* d = dstateOf(s);
  if (!d) return -1;
  d->previewMs = intervalMs < 0 ? 0 : intervalMs;
  return 0;
}

int32_t qi_direct_get_preview(QiSession* s, uint8_t* rgba, int32_t rgbaCapacity, int32_t* requestId) {
  auto* d = dstateOf(s);
  if (!d || !rgba) return 0;
  std::lock_guard<std::mutex> lk(d->mu);
  const int32_t need = 192 * 192 * 4;
  if (!d->prevAvail || rgbaCapacity < need) return 0;
  std::memcpy(rgba, d->prevRgba.data(), (size_t)need);
  if (requestId) *requestId = d->prevReqId;
  d->prevAvail = false;
  return 1;
}

int32_t qi_direct_busy(QiSession* s) {
  auto* d = dstateOf(s);
  return d && (d->pending.load() || d->running.load()) ? 1 : 0;
}

int32_t qi_direct_poll(QiSession* s, QiDirectResult* res, float* heatmaps, float* keypoints, float* presence,
                       float* angle, float* sigma) {
  auto* d = dstateOf(s);
  if (!d || !res) return 0;
  std::lock_guard<std::mutex> lk(d->mu);
  if (!d->resultReady) return 0;
  *res = d->res;
  if (d->res.status == 0) {
    if (heatmaps) std::memcpy(heatmaps, d->hm.data(), QI_HEATMAP_FLOATS * sizeof(float));
    if (keypoints) std::memcpy(keypoints, d->kp.data(), QI_KEYPOINT_FLOATS * sizeof(float));
    if (presence) std::memcpy(presence, d->pr.data(), QI_PRESENCE_FLOATS * sizeof(float));
    if (angle) *angle = d->ang;
    if (sigma) *sigma = d->sig;
  }
  d->resultReady = false;
  return 1;
}

int32_t qi_direct_last_error(QiSession* s, char* text, uint32_t textSize) {
  auto* d = dstateOf(s);
  if (!d || !text || !textSize) return -1;
  std::lock_guard<std::mutex> lk(d->mu);
  std::snprintf(text, textSize, "%s", d->lastError.c_str());
  return 0;
}

int32_t qi_direct_arm_debug(QiSession* s) {
  auto* d = dstateOf(s);
  if (!d) return -1;
  {
    std::lock_guard<std::mutex> lk(d->mu);
    d->dbgAvail = false;
  }
  d->armed = 1;
  return 0;
}

int32_t qi_direct_get_debug(QiSession* s, uint8_t* rgb, int32_t rgbCapacity, float* tensor, int32_t* w, int32_t* h,
                            int64_t* sensorTsNs, QiDirectRequest* reqUsed) {
  auto* d = dstateOf(s);
  if (!d) return 0;
  std::lock_guard<std::mutex> lk(d->mu);
  if (!d->dbgAvail) return 0;
  const int64_t need = (int64_t)d->dbgW * d->dbgH * 3;
  if (rgb && rgbCapacity >= need) std::memcpy(rgb, d->dbgRgb.data(), (size_t)need);
  if (tensor) std::memcpy(tensor, d->dbgTensor.data(), QI_IMAGE_FLOATS * sizeof(float));
  if (w) *w = d->dbgW;
  if (h) *h = d->dbgH;
  if (sensorTsNs) *sensorTsNs = d->dbgTs;
  if (reqUsed) *reqUsed = d->dbgReq;
  return 1;
}

int32_t qi_preprocess_rgb(const uint8_t* rgb, int32_t w, int32_t h, int32_t rowStride, int32_t cropX, int32_t cropY,
                          int32_t cropSide, int32_t flags, float* outTensor) {
  if (!rgb || rowStride < w * 3) return -1;
  thread_local qi::cp::Scratch sc;
  qi::cp::Src src;
  src.w = w; src.h = h; src.rgb = rgb; src.rowStride = rowStride;
  return qi::cp::preprocess(src, cropX, cropY, cropSide, flags, outTensor, sc);
}

int32_t qi_preprocess_yuv(const uint8_t* y, const uint8_t* u, const uint8_t* v, int32_t yRowStride,
                          int32_t uvRowStride, int32_t uvPixelStride, int32_t w, int32_t h, int32_t yuvMatrix,
                          int32_t cropX, int32_t cropY, int32_t cropSide, int32_t flags, float* outTensor) {
  if (!y || !u || !v) return -1;
  thread_local qi::cp::Scratch sc;
  qi::cp::Src src;
  src.w = w; src.h = h; src.y = y; src.u = u; src.v = v;
  src.yRowStride = yRowStride; src.uvRowStride = uvRowStride; src.uvPixelStride = uvPixelStride;
  src.coef = qi::cp::yuvCoef(yuvMatrix);
  return qi::cp::preprocess(src, cropX, cropY, cropSide, flags, outTensor, sc);
}

namespace {
// Camera-thread entry shared by JNI and tests. Returns 1 processed, 0 skipped, < 0 error.
int directFrame(QiSession* session, const qi::cp::Src& src, int64_t sensorTs, int64_t arrivalNs) {
  if (!session) return -1;
  QiDirectState* d = nullptr;
  {
    std::lock_guard<std::mutex> lk(dstateMutex);
    d = session->dstate;
  }
  if (!d || !d->pending.load()) return 0;
  std::unique_lock<std::mutex> engineLock(sessionMutex, std::try_to_lock);
  if (!engineLock.owns_lock()) return 0;  // engine busy (qi_run on another thread): skip the frame
  if (!usable(session)) return -1;
  QiDirectRequest rq;
  {
    std::lock_guard<std::mutex> lk(d->mu);
    if (!d->pending.load()) return 0;
    rq = d->req;
    d->pending = 0;
    d->running = 1;
  }
  QiDirectResult res{};
  res.requestId = rq.requestId;
  res.cropX = rq.cropX; res.cropY = rq.cropY; res.cropSide = rq.cropSide;
  res.frameW = src.w; res.frameH = src.h;
  res.sensorTsNs = sensorTs;
  res.arrivalNs = arrivalNs;
  std::string err;
  const int flags = d->flags.load();
  res.prepStartNs = qi_now_ns();
  int rc = qi::cp::preprocess(src, rq.cropX, rq.cropY, rq.cropSide, flags, d->tensor.data(), d->scratch);
  res.prepEndNs = qi_now_ns();
  if (rc != 0) err = "preprocess failed (invalid crop or frame)";
  std::vector<float> hm(QI_HEATMAP_FLOATS), kp(QI_KEYPOINT_FLOATS), pr(QI_PRESENCE_FLOATS);
  float ang = 0, sig = 0;
  if (rc == 0) {
    try {
      auto& engine = session->engine;
      engine.setInput(d->tensor.data(), rq.view);
      session->nextChunk = 0;
      engine.run();
      const float* head = engine.headOut();
      std::memcpy(hm.data(), head + qi::head::HM, QI_HEATMAP_FLOATS * sizeof(float));
      std::memcpy(kp.data(), head + qi::head::KP, QI_KEYPOINT_FLOATS * sizeof(float));
      std::memcpy(pr.data(), head + qi::head::PRES, QI_PRESENCE_FLOATS * sizeof(float));
      ang = head[qi::head::ANG];
      sig = head[qi::head::SIG];
    } catch (const std::exception& e) {
      session->failed = true;
      rc = -3;
      err = e.what();
    }
  }
  res.runEndNs = qi_now_ns();
  res.status = rc;
  engineLock.unlock();
  const bool dbg = d->armed.exchange(0) != 0;
  std::vector<uint8_t> dbgRgb;
  if (dbg) {
    dbgRgb.resize((size_t)src.w * src.h * 3);
    qi::cp::fullRgb(src, flags, dbgRgb.data());
  }
  {
    std::lock_guard<std::mutex> lk(d->mu);
    d->res = res;
    d->resultReady = true;
    if (rc == 0) {
      d->hm = hm; d->kp = kp; d->pr = pr; d->ang = ang; d->sig = sig;
    } else {
      d->lastError = err;
    }
    if (dbg) {
      d->dbgRgb.swap(dbgRgb);
      d->dbgTensor = d->tensor;
      d->dbgW = src.w; d->dbgH = src.h; d->dbgTs = sensorTs; d->dbgReq = rq;
      d->dbgAvail = true;
    }
    d->running = 0;
  }
  d->cv.notify_all();
  // Debug-view preview, AFTER the result is published so it never delays it: the camera thread is otherwise idle
  // until the next frame (>= 16 ms away). Rate-limited by previewMs.
  const int pms = d->previewMs.load();
  if (pms > 0 && rc == 0) {
    const int64_t nowNs = qi_now_ns();
    if (nowNs >= d->previewNextNs) {
      d->previewNextNs = nowNs + (int64_t)pms * 1000000ll;
      constexpr int N = 192, plane = N * N;
      d->prevScratch.resize((size_t)plane * 4);
      uint8_t* o = d->prevScratch.data();
      const float* t = d->tensor.data();
      for (int y = 0; y < N; y++) {
        const int sy = N - 1 - y;  // tensor row 0 = crop top; Unity texture row 0 = bottom
        for (int x = 0; x < N; x++, o += 4) {
          for (int c = 0; c < 3; c++) {
            float v = (t[c * plane + sy * N + x] * 0.22f + 0.45f) * 255.0f + 0.5f;
            o[c] = (uint8_t)(v < 0.0f ? 0.0f : (v > 255.0f ? 255.0f : v));
          }
          o[3] = 255;
        }
      }
      std::lock_guard<std::mutex> lk(d->mu);
      d->prevRgba.swap(d->prevScratch);
      d->prevAvail = true;
      d->prevReqId = rq.requestId;
    }
  }
  return rc == 0 ? 1 : rc;
}
}  // namespace

#ifdef __ANDROID__
extern "C" QI_EXPORT jint JNICALL Java_com_anon_qinfer_CamDirectNative_nativeOnFrame(
    JNIEnv* env, jclass, jlong session, jobject y, jobject u, jobject v, jint yRowStride, jint uvRowStride,
    jint uvPixelStride, jint width, jint height, jlong sensorTsNs, jlong arrivalNs) {
  QiSession* s = reinterpret_cast<QiSession*>(session);
  if (!s || !y || !u || !v || width <= 0 || height <= 0 || uvPixelStride < 1) return -1;
  QiDirectState* d;
  {
    std::lock_guard<std::mutex> lk(dstateMutex);
    d = s->dstate;
  }
  if (!d || !d->pending.load()) return 0;  // nothing requested: skip without touching the buffers
  const uint8_t* yp = (const uint8_t*)env->GetDirectBufferAddress(y);
  const uint8_t* up = (const uint8_t*)env->GetDirectBufferAddress(u);
  const uint8_t* vp = (const uint8_t*)env->GetDirectBufferAddress(v);
  if (!yp || !up || !vp) return -2;
  const jlong yCap = env->GetDirectBufferCapacity(y), uCap = env->GetDirectBufferCapacity(u),
              vCap = env->GetDirectBufferCapacity(v);
  const jlong yNeed = (jlong)(height - 1) * yRowStride + width;
  const jlong uvNeed = (jlong)((height + 1) / 2 - 1) * uvRowStride + (jlong)((width + 1) / 2 - 1) * uvPixelStride + 1;
  if (yCap < yNeed || uCap < uvNeed || vCap < uvNeed) return -2;
  qi::cp::Src src;
  src.w = width; src.h = height; src.y = yp; src.u = up; src.v = vp;
  src.yRowStride = yRowStride; src.uvRowStride = uvRowStride; src.uvPixelStride = uvPixelStride;
  src.coef = qi::cp::yuvCoef(d->yuvMatrix.load());
  return directFrame(s, src, sensorTsNs, arrivalNs);
}
#endif

// Test-only: runs the same camera-thread path as the JNI entry on caller-supplied planes (no JVM needed).
extern "C" QI_EXPORT int32_t qi_direct_test_frame(QiSession* s, const uint8_t* y, const uint8_t* u, const uint8_t* v,
                                                  int32_t yRowStride, int32_t uvRowStride, int32_t uvPixelStride,
                                                  int32_t w, int32_t h, int64_t sensorTsNs, int64_t arrivalNs) {
  QiDirectState* d = dstateOf(s);
  if (!d || !y || !u || !v) return -1;
  qi::cp::Src src;
  src.w = w; src.h = h; src.y = y; src.u = u; src.v = v;
  src.yRowStride = yRowStride; src.uvRowStride = uvRowStride; src.uvPixelStride = uvPixelStride;
  src.coef = qi::cp::yuvCoef(d->yuvMatrix.load());
  return directFrame(s, src, sensorTsNs, arrivalNs);
}
