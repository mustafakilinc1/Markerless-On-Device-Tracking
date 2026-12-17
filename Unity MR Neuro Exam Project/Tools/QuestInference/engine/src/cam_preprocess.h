// CPU preprocess for the direct-camera path: YUV_420_888 / RGB8 -> crop -> mip-filtered 192x192 -> normalised NCHW.
// Reproduces the GPU chain (Hidden/KeypointPreprocess on a trilinear mip RT): linear-light box pyramid on the FULL-FRAME
// grid, trilinear between the two LODs bracketing log2(side/192), sRGB re-encode, (t-0.45)/0.22.
// Only the crop's region and the two needed levels are computed. Header-only so the plugin and test binaries share it.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <chrono>
#include <cstring>
#include <vector>
#include <atomic>
#include <condition_variable>
#include <functional>
#include <mutex>
#include <thread>
#if defined(__ARM_NEON) && defined(__aarch64__)
#include <arm_neon.h>
#endif

namespace qi {
namespace cp {

constexpr int OUT = 192;
constexpr float MEAN = 0.45f, STD = 0.22f;

enum Flags { MIRROR_X = 1, FLIP_Y = 2, GAMMA_SPACE = 4, NO_SPIN = 256 };

struct YuvCoef {
  int yScale, yOff, crR, cbG, crG, cbB;  // 16.16 fixed point
};

inline YuvCoef yuvCoef(int matrix) {
  const bool limited = matrix == 1 || matrix == 3;
  const bool bt709 = matrix == 2 || matrix == 3;
  const double kr = bt709 ? 0.2126 : 0.299, kb = bt709 ? 0.0722 : 0.114, kg = 1.0 - kr - kb;
  const double ys = limited ? 255.0 / 219.0 : 1.0, cs = limited ? 255.0 / 224.0 : 1.0;
  YuvCoef c;
  c.yScale = (int)std::lround(ys * 65536.0);
  c.yOff = limited ? 16 : 0;
  c.crR = (int)std::lround(cs * 2.0 * (1.0 - kr) * 65536.0);
  c.cbB = (int)std::lround(cs * 2.0 * (1.0 - kb) * 65536.0);
  c.cbG = (int)std::lround(cs * 2.0 * kb * (1.0 - kb) / kg * 65536.0);
  c.crG = (int)std::lround(cs * 2.0 * kr * (1.0 - kr) / kg * 65536.0);
  return c;
}

inline uint8_t clamp8(int v) { return (uint8_t)(v < 0 ? 0 : (v > 255 ? 255 : v)); }

// Exact fixed-point conversion shared with the python reference (preprocess_ref.py).
inline void yuvToRgbPixel(const YuvCoef& c, int y, int cb, int cr, uint8_t* rgb) {
  const int yy = c.yScale * (y - c.yOff) + 32768;
  cb -= 128;
  cr -= 128;
  rgb[0] = clamp8((yy + c.crR * cr) >> 16);
  rgb[1] = clamp8((yy - c.cbG * cb - c.crG * cr) >> 16);
  rgb[2] = clamp8((yy + c.cbB * cb) >> 16);
}

struct Src {
  int w = 0, h = 0;
  // RGB8 source (rgb != nullptr) ...
  const uint8_t* rgb = nullptr;
  int rowStride = 0;
  // ... or YUV_420_888
  const uint8_t *y = nullptr, *u = nullptr, *v = nullptr;
  int yRowStride = 0, uvRowStride = 0, uvPixelStride = 1;
  YuvCoef coef{};
};

// Decode n pixels of source row r starting at column s0 into RGB8.
inline void decodeRow(const Src& s, int r, int s0, int n, uint8_t* out) {
  if (s.rgb) {
    std::memcpy(out, s.rgb + (size_t)r * s.rowStride + (size_t)s0 * 3, (size_t)n * 3);
    return;
  }
  const uint8_t* yr = s.y + (size_t)r * s.yRowStride + s0;
  const uint8_t* ur = s.u + (size_t)(r >> 1) * s.uvRowStride;
  const uint8_t* vr = s.v + (size_t)(r >> 1) * s.uvRowStride;
  const int ps = s.uvPixelStride;
  const YuvCoef c = s.coef;
  int x = s0;
  int i = 0;
#if defined(__ARM_NEON) && defined(__aarch64__)
  // 16 pixels per iteration. Bit-exact with the scalar path (same 16.16 maths, arithmetic shift, saturating narrow).
  // Stays >= 16 columns away from the row end so the 16-byte chroma load never reads past the plane.
  if ((x & 1) == 0) {
    const int32x4_t kRound = vdupq_n_s32(32768);
    for (; i + 16 <= n && x + 32 <= s.w; i += 16, x += 16) {
      const uint8x16_t yv = vld1q_u8(yr + i);
      uint8x8_t cb8, cr8;
      if (ps == 1) {
        cb8 = vld1_u8(ur + (x >> 1));
        cr8 = vld1_u8(vr + (x >> 1));
      } else {
        cb8 = vget_low_u8(vuzp1q_u8(vld1q_u8(ur + (x >> 1) * ps), vdupq_n_u8(0)));
        cr8 = vget_low_u8(vuzp1q_u8(vld1q_u8(vr + (x >> 1) * ps), vdupq_n_u8(0)));
      }
      const uint8x8x2_t cbz = vzip_u8(cb8, cb8), crz = vzip_u8(cr8, cr8);
      const uint8x16_t cbv = vcombine_u8(cbz.val[0], cbz.val[1]), crv = vcombine_u8(crz.val[0], crz.val[1]);
      uint8x16x3_t o;
      uint16x8_t rr[2], gg[2], bb[2];
      for (int h = 0; h < 2; h++) {
        const uint8x8_t y8 = h ? vget_high_u8(yv) : vget_low_u8(yv);
        const uint8x8_t cb8h = h ? vget_high_u8(cbv) : vget_low_u8(cbv);
        const uint8x8_t cr8h = h ? vget_high_u8(crv) : vget_low_u8(crv);
        const int16x8_t y16 = vreinterpretq_s16_u16(vmovl_u8(y8));
        const int16x8_t cb16 = vsubq_s16(vreinterpretq_s16_u16(vmovl_u8(cb8h)), vdupq_n_s16(128));
        const int16x8_t cr16 = vsubq_s16(vreinterpretq_s16_u16(vmovl_u8(cr8h)), vdupq_n_s16(128));
        const int16x8_t yo16 = vsubq_s16(y16, vdupq_n_s16((int16_t)c.yOff));
        int32x4_t r32[2], g32[2], b32[2];
        for (int q = 0; q < 2; q++) {
          const int32x4_t yl = q ? vmovl_high_s16(yo16) : vmovl_s16(vget_low_s16(yo16));
          const int32x4_t cbl = q ? vmovl_high_s16(cb16) : vmovl_s16(vget_low_s16(cb16));
          const int32x4_t crl = q ? vmovl_high_s16(cr16) : vmovl_s16(vget_low_s16(cr16));
          const int32x4_t yy = vmlaq_n_s32(kRound, yl, c.yScale);
          r32[q] = vshrq_n_s32(vmlaq_n_s32(yy, crl, c.crR), 16);
          g32[q] = vshrq_n_s32(vmlsq_n_s32(vmlsq_n_s32(yy, cbl, c.cbG), crl, c.crG), 16);
          b32[q] = vshrq_n_s32(vmlaq_n_s32(yy, cbl, c.cbB), 16);
        }
        rr[h] = vcombine_u16(vqmovun_s32(r32[0]), vqmovun_s32(r32[1]));
        gg[h] = vcombine_u16(vqmovun_s32(g32[0]), vqmovun_s32(g32[1]));
        bb[h] = vcombine_u16(vqmovun_s32(b32[0]), vqmovun_s32(b32[1]));
      }
      o.val[0] = vcombine_u8(vqmovn_u16(rr[0]), vqmovn_u16(rr[1]));
      o.val[1] = vcombine_u8(vqmovn_u16(gg[0]), vqmovn_u16(gg[1]));
      o.val[2] = vcombine_u8(vqmovn_u16(bb[0]), vqmovn_u16(bb[1]));
      vst3q_u8(out + i * 3, o);
    }
  }
#endif
  for (; i < n; i++, x++) {
    const int cb = ur[(x >> 1) * ps], cr = vr[(x >> 1) * ps];
    const int yy = c.yScale * (yr[i] - c.yOff) + 32768;
    const int cbm = cb - 128, crm = cr - 128;
    out[i * 3 + 0] = clamp8((yy + c.crR * crm) >> 16);
    out[i * 3 + 1] = clamp8((yy - c.cbG * cbm - c.crG * crm) >> 16);
    out[i * 3 + 2] = clamp8((yy + c.cbB * cbm) >> 16);
  }
}

struct Tables {
  float lin[256];        // sRGB byte -> linear
  float idn[256];        // byte -> byte/255 (gamma-space variant)
  float enc[4097];       // linear [0,1] (4096 steps) -> (srgb-MEAN)/STD
  Tables() {
    for (int i = 0; i < 256; i++) {
      const double s = i / 255.0;
      lin[i] = (float)(s <= 0.04045 ? s / 12.92 : std::pow((s + 0.055) / 1.055, 2.4));
      idn[i] = (float)s;
    }
    for (int i = 0; i <= 4096; i++) {
      const double l = i / 4096.0;
      const double t = l <= 0.0031308 ? l * 12.92 : 1.055 * std::pow(l, 1.0 / 2.4) - 0.055;
      enc[i] = (float)((t - MEAN) / STD);
    }
  }
};
inline const Tables& tables() {
  static const Tables t;
  return t;
}

struct Axis {  // per output column/row bilinear taps at two levels
  int i0[2][OUT], i1[2][OUT];
  float f[2][OUT];
};

struct Level {
  int x0 = 0, y0 = 0, w = 0, h = 0;  // region of the level held in data (texel coordinates)
  std::vector<float> data;           // w*h*3 interleaved
  float at(int x, int y, int c) const { return data[((size_t)(y - y0) * w + (x - x0)) * 3 + c]; }
};

struct Scratch {
  std::vector<uint8_t> row;
  std::vector<float> acc;
  Level l0, l1;
};

inline void buildAxis(int cropStart, int side, int dim, int lvl[2], int dimL[2], int nlev, Axis& a) {
  const float maxPx = 0.9999f * (float)dim;
  for (int o = 0; o < OUT; o++) {
    float p = (float)cropStart + ((float)o + 0.5f) / (float)OUT * (float)side;
    p = std::min(std::max(p, 0.0f), maxPx);
    const float u = p / (float)dim;
    for (int k = 0; k < nlev; k++) {
      const float q = u * (float)dimL[k] - 0.5f;
      const float fl = std::floor(q);
      a.f[k][o] = q - fl;
      a.i0[k][o] = std::min(std::max((int)fl, 0), dimL[k] - 1);
      a.i1[k][o] = std::min(std::max((int)fl + 1, 0), dimL[k] - 1);
    }
  }
}

inline void axisRange(const Axis& a, int k, int& lo, int& hi) {
  lo = 1 << 30;
  hi = -1;
  for (int o = 0; o < OUT; o++) {
    lo = std::min(lo, std::min(a.i0[k][o], a.i1[k][o]));
    hi = std::max(hi, std::max(a.i0[k][o], a.i1[k][o]));
  }
}

// Tiny persistent worker pool for row-parallel work (keeps the camera thread's preprocess short).
class Pool {
 public:
  static Pool& get() {
    static Pool* p = new Pool();  // intentionally leaked: workers outlive static destruction
    return *p;
  }
  // After finishing a chunk a worker spins this long (ns) before it sleeps on the condition variable. A frame runs two
  // jobs back to back (level 0, then the output rows), and a sleeping worker costs a futex wake-up plus a core/DVFS
  // ramp (~0.1-0.5 ms each on the Quest's big.LITTLE cores). 0 disables spinning (flags bit 8).
  static std::atomic<long long>& spinNs() {
    static std::atomic<long long> v{2000000};
    return v;
  }
  // Runs fn(begin, end) over [0, n) split into up to `threads` contiguous chunks (the caller takes chunk 0).
  template <class F>
  void run(int n, int threads, F&& fn) {
    const int maxChunks = (int)workers_.size() + 1;
    int chunks = std::min(std::min(threads, maxChunks), n);
    if (chunks <= 1) {
      fn(0, n);
      return;
    }
    std::lock_guard<std::mutex> serial(runMu_);
    std::function<void(int, int)> f = fn;
    {
      std::lock_guard<std::mutex> lk(mu_);
      job_ = &f; n_ = n; chunks_ = chunks; done_ = 0; gen_.fetch_add(1, std::memory_order_release);
    }
    // Workers still spinning (see loop) pick the job up without a futex wake-up; sleeping ones need this.
    cv_.notify_all();
    fn(0, n / chunks);
    while (done_.load(std::memory_order_acquire) < chunks - 1) std::this_thread::yield();
  }

 private:
  Pool() {
    const int w = 3;
    for (int i = 0; i < w; i++) workers_.emplace_back([this, i] { loop(i); });
  }
  void loop(int id) {
    unsigned seen = 0;
    for (;;) {
      std::function<void(int, int)>* job;
      int n, chunks;
      {
        const long long spin = spinNs().load(std::memory_order_relaxed);
        if (spin > 0 && gen_.load(std::memory_order_acquire) == seen) {
          const auto t0 = std::chrono::steady_clock::now();
          int it = 0;
          while (gen_.load(std::memory_order_acquire) == seen) {
            if ((++it & 63) == 0 &&
                std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count() >
                    spin)
              break;
#if defined(__aarch64__)
            asm volatile("yield");
#endif
          }
        }
        std::unique_lock<std::mutex> lk(mu_);
        cv_.wait(lk, [&] { return gen_.load(std::memory_order_acquire) != seen; });
        seen = gen_.load(std::memory_order_acquire);
        job = job_; n = n_; chunks = chunks_;
      }
      const int k = id + 1;
      if (k < chunks) {
        (*job)((int)((long long)n * k / chunks), (int)((long long)n * (k + 1) / chunks));
        done_.fetch_add(1, std::memory_order_release);
      }
    }
  }
  std::mutex mu_, runMu_;
  std::condition_variable cv_;
  std::vector<std::thread> workers_;
  std::function<void(int, int)>* job_ = nullptr;
  int n_ = 0, chunks_ = 0;
  std::atomic<unsigned> gen_{0};
  std::atomic<int> done_{0};
};

// Block-mean level `lvl` over texel box [bx0,bx1]x[by0,by1] (level texel coords in the FLIPPED image frame).
inline void computeLevel0(const Src& s, int flags, int lvl, int bx0, int bx1, int by0, int by1, const float* lut,
                          Level& L, Scratch& sc, int threads) {
  const int B = 1 << lvl;
  const int nc = bx1 - bx0 + 1, nr = by1 - by0 + 1;
  L.x0 = bx0; L.y0 = by0; L.w = nc; L.h = nr;
  L.data.resize((size_t)nc * nr * 3);
  const int fx0 = bx0 * B, n = nc * B;
  const bool mirror = (flags & MIRROR_X) != 0, flip = (flags & FLIP_Y) != 0;
  const int sx0 = mirror ? s.w - (fx0 + n) : fx0;
  const float inv = 1.0f / (float)(B * B);
  (void)sc;
  auto rows = [&, nc, n, B, sx0, inv, mirror, flip](int t0, int t1) {
    thread_local std::vector<uint8_t> row;
    thread_local std::vector<float> acc;
    row.resize((size_t)n * 3);
    acc.resize((size_t)nc * 3);
    for (int ty = t0; ty < t1; ty++) {
      std::fill(acc.begin(), acc.end(), 0.0f);
      for (int j = 0; j < B; j++) {
        const int yf = (by0 + ty) * B + j;
        const int r = flip ? s.h - 1 - yf : yf;
        decodeRow(s, r, sx0, n, row.data());
        for (int t = 0; t < nc; t++) {
          const uint8_t* p = row.data() + (size_t)(mirror ? nc - 1 - t : t) * B * 3;
          float r0 = 0, g0 = 0, b0 = 0;
          if (B == 4) {
            r0 = (lut[p[0]] + lut[p[3]]) + (lut[p[6]] + lut[p[9]]);
            g0 = (lut[p[1]] + lut[p[4]]) + (lut[p[7]] + lut[p[10]]);
            b0 = (lut[p[2]] + lut[p[5]]) + (lut[p[8]] + lut[p[11]]);
          } else {
            for (int k = 0; k < B; k++, p += 3) {
              r0 += lut[p[0]];
              g0 += lut[p[1]];
              b0 += lut[p[2]];
            }
          }
          acc[t * 3 + 0] += r0;
          acc[t * 3 + 1] += g0;
          acc[t * 3 + 2] += b0;
        }
      }
      float* dst = L.data.data() + (size_t)ty * nc * 3;
      for (int i = 0; i < nc * 3; i++) dst[i] = acc[i] * inv;
    }
  };
  // Threads only pay off when the decode work is large.
  const long long work = (long long)nr * B * n;
  Pool::get().run(nr, work >= 100000 ? threads : 1, rows);
}

inline void downLevel(const Level& a, int bx0, int bx1, int by0, int by1, Level& b) {
  b.x0 = bx0; b.y0 = by0; b.w = bx1 - bx0 + 1; b.h = by1 - by0 + 1;
  b.data.resize((size_t)b.w * b.h * 3);
  for (int y = by0; y <= by1; y++)
    for (int x = bx0; x <= bx1; x++)
      for (int c = 0; c < 3; c++)
        b.data[((size_t)(y - by0) * b.w + (x - bx0)) * 3 + c] =
            0.25f * (a.at(2 * x, 2 * y, c) + a.at(2 * x + 1, 2 * y, c) + a.at(2 * x, 2 * y + 1, c) +
                     a.at(2 * x + 1, 2 * y + 1, c));
}

// Main entry. Returns 0 on success.
// flags bits 4..7: worker threads to use (0 = 4, i.e. caller + 3 workers; 1 = single-threaded). Bit 8: no worker spin.
inline int preprocess(const Src& s, int cropX, int cropY, int cropSide, int flags, float* out, Scratch& sc) {
  const int threads = ((flags >> 4) & 15) ? ((flags >> 4) & 15) : 4;
  Pool::spinNs().store((flags & NO_SPIN) ? 0 : 2000000, std::memory_order_relaxed);
  if (cropSide <= 0 || s.w <= 0 || s.h <= 0 || !out) return -1;
  const Tables& T = tables();
  const bool gamma = (flags & GAMMA_SPACE) != 0;
  const float* lut = gamma ? T.idn : T.lin;
  const float lod = std::max(std::log2((float)cropSide / (float)OUT), 0.0f);
  const int l0 = (int)std::floor(lod);
  const float fl = lod - (float)l0;
  const int nlev = fl > 1e-6f ? 2 : 1;
  int lv[2] = {l0, l0 + 1};
  int dimW[2] = {std::max(1, s.w >> lv[0]), std::max(1, s.w >> lv[1])};
  int dimH[2] = {std::max(1, s.h >> lv[0]), std::max(1, s.h >> lv[1])};
  if (dimW[0] < 1 || dimH[0] < 1) return -2;
  Axis ax, ay;
  buildAxis(cropX, cropSide, s.w, lv, dimW, nlev, ax);
  buildAxis(cropY, cropSide, s.h, lv, dimH, nlev, ay);
  int x0lo, x0hi, y0lo, y0hi, x1lo = 0, x1hi = -1, y1lo = 0, y1hi = -1;
  axisRange(ax, 0, x0lo, x0hi);
  axisRange(ay, 0, y0lo, y0hi);
  int ux0 = x0lo, ux1 = x0hi, uy0 = y0lo, uy1 = y0hi;
  if (nlev == 2) {
    axisRange(ax, 1, x1lo, x1hi);
    axisRange(ay, 1, y1lo, y1hi);
    ux0 = std::min(ux0, 2 * x1lo); ux1 = std::max(ux1, 2 * x1hi + 1);
    uy0 = std::min(uy0, 2 * y1lo); uy1 = std::max(uy1, 2 * y1hi + 1);
    ux1 = std::min(ux1, dimW[0] - 1);
    uy1 = std::min(uy1, dimH[0] - 1);
  }
  computeLevel0(s, flags, l0, ux0, ux1, uy0, uy1, lut, sc.l0, sc, threads);
  if (nlev == 2) downLevel(sc.l0, x1lo, x1hi, y1lo, y1hi, sc.l1);
  const float w1 = fl, w0 = 1.0f - fl;
  const Level* lev[2] = {&sc.l0, &sc.l1};
  int ox0[2][OUT], ox1[2][OUT];
  for (int k = 0; k < nlev; k++)
    for (int x = 0; x < OUT; x++) {
      ox0[k][x] = (ax.i0[k][x] - lev[k]->x0) * 3;
      ox1[k][x] = (ax.i1[k][x] - lev[k]->x0) * 3;
    }
  auto rowsOut = [&](int yb, int ye) {
    for (int y = yb; y < ye; y++) {
      const float* r0[2];
      const float* r1[2];
      float fy[2];
      for (int k = 0; k < nlev; k++) {
        const Level& L = *lev[k];
        r0[k] = L.data.data() + (size_t)(ay.i0[k][y] - L.y0) * L.w * 3;
        r1[k] = L.data.data() + (size_t)(ay.i1[k][y] - L.y0) * L.w * 3;
        fy[k] = ay.f[k][y];
      }
      float* o = out + (size_t)y * OUT;
      for (int x = 0; x < OUT; x++) {
        float val[3];
        for (int k = 0; k < nlev; k++) {
          const float fx = ax.f[k][x], gy = fy[k];
          const float* a = r0[k] + ox0[k][x];
          const float* b = r0[k] + ox1[k][x];
          const float* c = r1[k] + ox0[k][x];
          const float* d = r1[k] + ox1[k][x];
          const float wk = nlev == 2 ? (k ? w1 : w0) : 1.0f;
          for (int ch = 0; ch < 3; ch++) {
            const float t = ((a[ch] + (b[ch] - a[ch]) * fx) * (1.0f - gy) + (c[ch] + (d[ch] - c[ch]) * fx) * gy) * wk;
            val[ch] = k ? val[ch] + t : t;
          }
        }
        for (int ch = 0; ch < 3; ch++) {
          float v = val[ch];
          if (gamma) {
            o[(size_t)ch * OUT * OUT + x] = (v - MEAN) / STD;
          } else {
            v = std::min(std::max(v, 0.0f), 1.0f) * 4096.0f;
            int i = (int)v;
            if (i > 4095) i = 4095;
            const float f = v - (float)i;
            o[(size_t)ch * OUT * OUT + x] = T.enc[i] + (T.enc[i + 1] - T.enc[i]) * f;
          }
        }
      }
    }
  };
  Pool::get().run(OUT, threads, rowsOut);
  return 0;
}

// Full-resolution RGB8 (after YUV->RGB + flags), for debug/capture. out is w*h*3, top-down.
inline void fullRgb(const Src& s, int flags, uint8_t* out) {
  const bool mirror = (flags & MIRROR_X) != 0, flip = (flags & FLIP_Y) != 0;
  std::vector<uint8_t> row((size_t)s.w * 3);
  for (int y = 0; y < s.h; y++) {
    decodeRow(s, flip ? s.h - 1 - y : y, 0, s.w, row.data());
    uint8_t* d = out + (size_t)y * s.w * 3;
    if (!mirror) std::memcpy(d, row.data(), row.size());
    else
      for (int x = 0; x < s.w; x++) std::memcpy(d + x * 3, row.data() + (size_t)(s.w - 1 - x) * 3, 3);
  }
}

}  // namespace cp
}  // namespace qi
