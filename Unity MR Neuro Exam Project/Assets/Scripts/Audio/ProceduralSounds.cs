using System;
using System.Threading;

/// <summary>
/// Pure-C# sound synthesis for <see cref="SoundDirector"/>. No Unity API is touched in Render, so these run on the
/// audio thread (AudioClip PCMReaderCallback) or on the main thread in an edit-mode test. Parameters are handed in
/// from the main thread through Volatile fields; nothing allocates after construction.
/// All "level" values are digital RMS (0..1 full scale); see SoundDirector for the dBA mapping.
/// </summary>
public static class ProceduralSounds
{
    // ---- small DSP helpers -------------------------------------------------------------------------------------

    /// <summary>xorshift32 white noise in [-1, 1). One instance per generator (never shared across threads).</summary>
    public sealed class Rng
    {
        private uint _s;
        public Rng(uint seed) { _s = seed == 0 ? 0x9E3779B9u : seed; }
        public float Next()
        {
            _s ^= _s << 13; _s ^= _s >> 17; _s ^= _s << 5;
            return (_s >> 8) * (1f / 8388608f) - 1f; // 24 bits -> [-1, 1)
        }
        public float Next01() => Next() * 0.5f + 0.5f;
    }

    public static float Coef(float fc, float sr) => 1f - (float)Math.Exp(-2.0 * Math.PI * fc / sr);

    public struct LowPass
    {
        public float a, y;
        public void Set(float fc, float sr) { a = Coef(fc, sr); }
        public float Process(float x) { y += a * (x - y); return y; }
    }

    public struct HighPass
    {
        public float a, y;
        public void Set(float fc, float sr) { a = Coef(fc, sr); }
        public float Process(float x) { y += a * (x - y); return x - y; }
    }

    /// <summary>Chamberlin state-variable band-pass (stable for fc below ~sr/6).</summary>
    public struct BandPass
    {
        public float f, damp, lp, bp;
        public void Set(float fc, float q, float sr)
        {
            f = 2f * (float)Math.Sin(Math.PI * Math.Min(fc, sr / 6.5f) / sr);
            damp = 1f / q;
        }
        public float Process(float x)
        {
            lp += f * bp;
            float hp = x - lp - damp * bp;
            bp += f * hp;
            return bp * damp; // roughly unity gain at centre
        }
    }

    /// <summary>Paul Kellet's economy pink filter (about -3 dB/oct above ~10 Hz).</summary>
    public struct Pink
    {
        private float b0, b1, b2, b3, b4, b5, b6;
        public float Process(float w)
        {
            b0 = 0.99886f * b0 + w * 0.0555179f;
            b1 = 0.99332f * b1 + w * 0.0750759f;
            b2 = 0.96900f * b2 + w * 0.1538520f;
            b3 = 0.86650f * b3 + w * 0.3104856f;
            b4 = 0.55000f * b4 + w * 0.5329522f;
            b5 = -0.7616f * b5 - w * 0.0168980f;
            float o = b0 + b1 + b2 + b3 + b4 + b5 + b6 + w * 0.5362f;
            b6 = w * 0.115926f;
            return o * 0.11f;
        }
    }

    private static float Read(ref float f) => Volatile.Read(ref f);

    /// <summary>Base class: Render fills interleaved samples.</summary>
    public abstract class Generator
    {
        public readonly int SampleRate;
        public readonly int Channels;
        protected Generator(int sampleRate, int channels) { SampleRate = sampleRate; Channels = channels; }
        public abstract void Render(float[] data);
    }

    // ---- 1. masker: pink 150 Hz - 8 kHz, +3 dB shelf 0.8 - 3 kHz, stereo decorrelated ------------------------------

    public sealed class Masker : Generator
    {
        /// <summary>Target RMS (set from the main thread, smoothed per sample).</summary>
        public float Level;
        // Unit-RMS calibration measured in an edit-mode render (Level 1 -> RMS 1 per channel).
        private const float Norm = 7.4f;

        private struct Chan
        {
            public Rng rng; public Pink pink;
            public HighPass hp1, hp2, shelfHp; public LowPass lp1, lp2, shelfLp;
        }
        private readonly Chan[] _c = new Chan[2];
        private float _g;
        private readonly float _smooth;

        public Masker(int sr, uint seed = 11) : base(sr, 2)
        {
            for (int i = 0; i < 2; i++)
            {
                var c = new Chan { rng = new Rng(seed * 2654435761u + (uint)i * 40503u + 1) };
                c.hp1.Set(150f, sr); c.hp2.Set(150f, sr);
                c.lp1.Set(8000f, sr); c.lp2.Set(8000f, sr);
                c.shelfHp.Set(800f, sr); c.shelfLp.Set(3000f, sr);
                _c[i] = c;
            }
            _smooth = Coef(8f, sr); // ~20 ms gain smoothing
        }

        public override void Render(float[] data)
        {
            float target = Read(ref Level);
            int frames = data.Length / 2;
            for (int n = 0; n < frames; n++)
            {
                _g += _smooth * (target - _g);
                for (int ch = 0; ch < 2; ch++)
                {
                    ref Chan c = ref _c[ch];
                    float x = c.pink.Process(c.rng.Next());
                    x = c.hp2.Process(c.hp1.Process(x));
                    x = c.lp2.Process(c.lp1.Process(x));
                    float band = c.shelfLp.Process(c.shelfHp.Process(x));
                    x += 0.5f * band; // about +3 dB centred on 0.8-3 kHz
                    data[n * 2 + ch] = x * Norm * _g;
                }
            }
        }
    }

    // ---- 2. breathing: band-passed noise, envelope/cutoff from breath flow --------------------------------------

    public sealed class Breath : Generator
    {
        public float Level;      // flow envelope 0..1 (main thread: derived from BreathPhase)
        public float Cutoff = 800f;
        private const float Norm = 7.65f;
        private readonly Rng _rng;
        private BandPass _bp; private LowPass _lp;
        private float _env, _fc = 800f;
        private readonly float _smooth, _fcSmooth;

        public Breath(int sr, uint seed = 21) : base(sr, 1)
        {
            _rng = new Rng(seed); _lp.Set(2500f, sr);
            _smooth = Coef(25f, sr); _fcSmooth = Coef(15f, sr);
            _bp.Set(_fc, 0.8f, sr);
        }

        public override void Render(float[] data)
        {
            float tEnv = Read(ref Level), tFc = Read(ref Cutoff);
            for (int n = 0; n < data.Length; n++)
            {
                _env += _smooth * (tEnv - _env);
                if ((n & 31) == 0) { _fc += (_fcSmooth * 32f) * (tFc - _fc); _bp.Set(_fc, 0.8f, SampleRate); }
                float x = _lp.Process(_bp.Process(_rng.Next()));
                data[n] = x * Norm * _env;
            }
        }
    }

    // ---- 3. clothing rustle: HP noise, crackle-gated bursts ----------------------------------------------------

    public sealed class Rustle : Generator
    {
        // Main thread: write Amp and Duration, then bump Trigger (in that order, Volatile).
        public float Amp, Duration;
        public int Trigger;
        private const float Norm = 17f;
        private readonly Rng _rng;
        private HighPass _hp1, _hp2; private LowPass _lp;
        private int _seen;
        private float _env, _decay, _amp, _gate, _gateSm;
        private int _gateCount, _gateLen, _samplesLeft;
        private readonly float _gateSmoothCoef;

        public Rustle(int sr, uint seed = 31) : base(sr, 1)
        {
            _rng = new Rng(seed);
            _hp1.Set(1500f, sr); _hp2.Set(1500f, sr); _lp.Set(7000f, sr);
            _gateSmoothCoef = Coef(600f, sr);
            _gateLen = sr / 40;
        }

        public override void Render(float[] data)
        {
            int trig = Volatile.Read(ref Trigger);
            if (trig != _seen)
            {
                _seen = trig;
                float dur = Math.Max(0.05f, Read(ref Duration));
                _amp = Read(ref Amp);
                _samplesLeft = (int)(dur * SampleRate);
                _decay = (float)Math.Exp(-5.0 / (dur * SampleRate)); // -43 dB over the burst
                _env = 1f;
            }
            for (int n = 0; n < data.Length; n++)
            {
                if (_samplesLeft <= 0) { data[n] = 0f; continue; }
                _samplesLeft--;
                _env *= _decay;
                if (--_gateCount <= 0)
                {
                    // sparse crackle: S&H gate at 20-60 Hz, squared twice so most cells are quiet
                    float r = _rng.Next01(); _gate = r * r * r;
                    _gateCount = (int)(SampleRate / (20f + 40f * _rng.Next01()));
                }
                _gateSm += _gateSmoothCoef * (_gate - _gateSm);
                float x = _lp.Process(_hp2.Process(_hp1.Process(_rng.Next())));
                data[n] = x * Norm * _env * (0.25f + 1.6f * _gateSm) * _amp;
            }
        }
    }

    // ---- 4. HVAC / room tone: low-passed pink with slow hum bands ---------------------------------------------

    public sealed class RoomTone : Generator
    {
        public float Level;
        private const float Norm = 6.7f;
        private readonly Rng _rng;
        private Pink _pink; private LowPass _lp1, _lp2; private BandPass _hum1, _hum2;
        private float _g, _ph1, _ph2;
        private readonly float _smooth, _w1, _w2;

        public RoomTone(int sr, uint seed) : base(sr, 1)
        {
            _rng = new Rng(seed);
            _lp1.Set(600f, sr); _lp2.Set(600f, sr);
            _hum1.Set(70f + (seed % 7), 4f, sr); _hum2.Set(110f + (seed % 11), 4f, sr);
            _smooth = Coef(8f, sr);
            _w1 = (float)(2 * Math.PI * (0.05 + 0.002 * (seed % 5)) / sr);
            _w2 = (float)(2 * Math.PI * (0.083 + 0.003 * (seed % 3)) / sr);
        }

        public override void Render(float[] data)
        {
            float t = Read(ref Level);
            for (int n = 0; n < data.Length; n++)
            {
                _g += _smooth * (t - _g);
                _ph1 += _w1; _ph2 += _w2;
                float w = _rng.Next();
                float body = _lp2.Process(_lp1.Process(_pink.Process(w)));
                float hum = _hum1.Process(w) * (0.5f + 0.5f * (float)Math.Sin(_ph1))
                          + _hum2.Process(w) * (0.5f + 0.5f * (float)Math.Sin(_ph2));
                data[n] = (body + 0.5f * hum) * Norm * _g;
            }
        }
    }

    // ---- 6. clock tick -------------------------------------------------------------------------------------------

    public sealed class Clock : Generator
    {
        public float Level;
        private int _pos, _tickPos = int.MaxValue;
        private bool _tock;
        private float _g, _ph;
        private readonly float _smooth;
        private readonly Rng _rng = new Rng(41);

        public Clock(int sr) : base(sr, 1) { _smooth = Coef(8f, sr); }

        public override void Render(float[] data)
        {
            float t = Read(ref Level);
            int len = (int)(0.012f * SampleRate);
            for (int n = 0; n < data.Length; n++)
            {
                _g += _smooth * (t - _g);
                if (++_pos >= SampleRate) { _pos = 0; _tickPos = 0; _tock = !_tock; _ph = 0f; }
                float o = 0f;
                if (_tickPos < len)
                {
                    float env = (float)Math.Exp(-_tickPos * 6.0 / len) * Math.Min(1f, _tickPos / 24f);
                    _ph += (float)(2 * Math.PI * (_tock ? 1700.0 : 2000.0) / SampleRate);
                    o = ((float)Math.Sin(_ph) * 0.8f + _rng.Next() * 0.2f) * env;
                    _tickPos++;
                }
                data[n] = o * 1.4f * _g;
            }
        }
    }
}
