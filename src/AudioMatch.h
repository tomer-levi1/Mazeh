/**
 * @file AudioMatch.h
 *
 * SOUND MATCHING: give it a recording of ONE instrument playing ONE clear note (a bass hit, a pluck, a kick, a hummed "ooh")
 * and it searches for synth patches that sound like it. No internet, no model file: it uses the real synth engine.
 *
 * HOW (analysis by synthesis):
 *   1. analyse()  - finds the note in the recording (start, end, pitch, how long the key was probably held) and measures it:
 *                   a log-spectrum at two time resolutions, the loudness curve, and (for pitched sounds) the level of each harmonic.
 *   2. match()    - starts from every factory preset (and your own saved sounds), renders each one playing the SAME note through the
 *                   engine, measures it the same way and keeps the closest ones. Each of the best starting points then evolves:
 *                   small random changes to the important settings (wavetable, position, filter, envelopes, unison...), keeping
 *                   only the changes that bring the rendered sound closer. The best result of each starting point is one option.
 *
 * Pure C++ on top of the engine (no GUI), so it is tested headless (tests/engine_test.cpp, section 26). The same machinery is what
 * will later generate training data for a learned model (render a patch -> audio -> measure).
 */
#pragma once

#include <JuceHeader.h>
#include "SynthEngine.h"
#include "FactoryPatches.h"
#include <vector>
#include <cmath>
#include <random>
#include <atomic>
#include <functional>
#include <map>
#include <thread>
#include <algorithm>

namespace audiomatch
{
constexpr double kSR = 32000.0;            ///< the rate everything is analysed and rendered at (cheaper than 48 k, still covers 0-16 kHz)
constexpr double kPre = 0.010;             ///< the note starts this long after the beginning of the analysed segment (so the attack is inside it)
constexpr double kMaxSeconds = 1.5;        ///< longest part of a recording that is used

//==============================================================================
// small FFT (power of two sizes)
//==============================================================================
class Fft
{
public:
    explicit Fft (int sizePow2) : n (sizePow2)
    {
        int l = 0; while ((1 << l) < n) ++l;
        rev.resize ((size_t) n); cs.resize ((size_t) n / 2); sn.resize ((size_t) n / 2);
        for (int i = 0; i < n; ++i) { int r = 0; for (int b = 0; b < l; ++b) if (i & (1 << b)) r |= 1 << (l - 1 - b); rev[(size_t) i] = r; }
        for (int i = 0; i < n / 2; ++i) { const double a = -2.0 * juce::MathConstants<double>::pi * i / n; cs[(size_t) i] = (float) std::cos (a); sn[(size_t) i] = (float) std::sin (a); }
    }
    int size() const noexcept { return n; }
    void forward (float* re, float* im) const
    {
        for (int i = 0; i < n; ++i) { const int j = rev[(size_t) i]; if (j > i) { std::swap (re[i], re[j]); std::swap (im[i], im[j]); } }
        for (int len = 2; len <= n; len <<= 1)
        {
            const int half = len / 2, stride = n / len;
            for (int s = 0; s < n; s += len)
                for (int k = 0; k < half; ++k)
                {
                    const float wr = cs[(size_t) (k * stride)], wi = sn[(size_t) (k * stride)];
                    const int a = s + k, b = a + half;
                    const float tr = re[b] * wr - im[b] * wi, ti = re[b] * wi + im[b] * wr;
                    re[b] = re[a] - tr; im[b] = im[a] - ti; re[a] += tr; im[a] += ti;
                }
        }
    }
private:
    int n; std::vector<int> rev; std::vector<float> cs, sn;
};

//==============================================================================
// what is measured about a sound
//==============================================================================
struct Features
{
    std::vector<float> melA, melB;     ///< log band energies (dB) per frame: short windows (time detail) and long windows (frequency detail), frames x bands, flattened
    std::vector<float> env;            ///< loudness (dB) every 10 ms
    std::vector<float> harm;           ///< level (dB) of harmonics 1..kHarm of the note (empty when unpitched)
};
constexpr int kHarm = 24;
constexpr float kFloorDb = -68.0f;       ///< quieter than this does not count (a real recording has a noise floor the synth does not)
constexpr float kFloorEnvDb = -60.0f;

/** Measures sounds; one per thread (it owns scratch buffers). */
class Analyzer
{
public:
    Analyzer() : fftA (kN_A), fftB (kN_B), fftH (kN_H)
    {
        winA.resize (kN_A); winB.resize (kN_B); winH.resize (kN_H);
        for (int i = 0; i < kN_A; ++i) winA[(size_t) i] = 0.5f - 0.5f * std::cos (2.0f * juce::MathConstants<float>::pi * i / kN_A);
        for (int i = 0; i < kN_B; ++i) winB[(size_t) i] = 0.5f - 0.5f * std::cos (2.0f * juce::MathConstants<float>::pi * i / kN_B);
        for (int i = 0; i < kN_H; ++i) winH[(size_t) i] = 0.5f - 0.5f * std::cos (2.0f * juce::MathConstants<float>::pi * i / kN_H);
        bandsA = makeBands (kN_A, kBandsA, 2); bandsB = makeBands (kN_B, kBandsB, 1);
        re.resize (kN_H); im.resize (kN_H);
    }

    /** x is `n` samples at kSR, already scaled to a known loudness. f0 <= 0 means unpitched (no harmonic profile). */
    void measure (const float* x, int n, double f0, Features& out)
    {
        spectrogram (x, n, fftA, winA, kN_A, kHopA, bandsA, out.melA);
        spectrogram (x, n, fftB, winB, kN_B, kHopB, bandsB, out.melB);
        const int blk = (int) (0.010 * kSR), frames = n / blk;
        out.env.assign ((size_t) frames, kFloorEnvDb);
        for (int f = 0; f < frames; ++f)
        {
            double e = 0; for (int i = 0; i < blk; ++i) e += (double) x[f * blk + i] * x[f * blk + i];
            out.env[(size_t) f] = (float) juce::jmax ((double) kFloorEnvDb, 10.0 * std::log10 (e / blk + 1.0e-12));
        }
        out.harm.clear();
        if (f0 > 20.0) harmonics (x, n, f0, out.harm);
    }

    static constexpr int kN_A = 512, kHopA = 128, kBandsA = 24, kN_B = 2048, kHopB = 512, kBandsB = 64, kN_H = 4096;

private:
    struct Band { int lo, hi; };

    static std::vector<Band> makeBands (int fftSize, int count, int minBins)
    {
        std::vector<Band> b;
        const double fLo = 60.0, fHi = 14000.0, binHz = kSR / fftSize;
        int prevHi = (int) std::ceil (fLo / binHz) - 1;
        for (int i = 0; i < count; ++i)
        {
            const double edge = fLo * std::pow (fHi / fLo, (i + 1.0) / count);
            int hi = (int) std::floor (edge / binHz);
            if (hi < prevHi + minBins) hi = prevHi + minBins;          // every band owns a few bins (one bin alone is mostly noise)
            hi = juce::jmin (hi, fftSize / 2 - 1);
            b.push_back ({ prevHi + 1, hi });
            prevHi = hi;
        }
        return b;
    }

    void spectrogram (const float* x, int n, const Fft& fft, const std::vector<float>& win, int size, int hop, const std::vector<Band>& bands, std::vector<float>& out)
    {
        const int frames = juce::jmax (1, (n - size) / hop + 1);
        out.assign ((size_t) frames * bands.size(), kFloorDb);
        double wPow = 0; for (float w : win) wPow += (double) w * w;
        const double norm = 1.0 / (wPow * 0.5 + 1.0e-9);
        for (int f = 0; f < frames; ++f)
        {
            const int s = f * hop;
            for (int i = 0; i < size; ++i) { re[(size_t) i] = (s + i < n ? x[s + i] : 0.0f) * win[(size_t) i]; im[(size_t) i] = 0.0f; }
            fft.forward (re.data(), im.data());
            for (size_t b = 0; b < bands.size(); ++b)
            {
                double e = 0; int cnt = 0;
                for (int k = bands[b].lo; k <= bands[b].hi; ++k) { e += (double) re[(size_t) k] * re[(size_t) k] + (double) im[(size_t) k] * im[(size_t) k]; ++cnt; }
                out[(size_t) f * bands.size() + b] = (float) juce::jmax ((double) kFloorDb, 10.0 * std::log10 (e * norm / juce::jmax (1, cnt) + 1.0e-10));
            }
        }
    }

    void harmonics (const float* x, int n, double f0, std::vector<float>& out)
    {
        // a steady stretch just after the attack (or whatever there is, for a short sound)
        int start = (int) (0.06 * kSR);
        if (start + kN_H > n) start = juce::jmax (0, n - kN_H);
        for (int i = 0; i < kN_H; ++i) { re[(size_t) i] = (start + i < n ? x[start + i] : 0.0f) * winH[(size_t) i]; im[(size_t) i] = 0.0f; }
        fftH.forward (re.data(), im.data());
        const double binHz = kSR / kN_H;
        out.assign (kHarm, kFloorDb);
        for (int h = 1; h <= kHarm; ++h)
        {
            const double fc = f0 * h;
            if (fc > 14000.0) break;
            const int c = (int) std::lround (fc / binHz), w = (int) std::ceil (fc * 0.02 / binHz) + 1;
            double best = 0;
            for (int k = juce::jmax (1, c - w); k <= juce::jmin (kN_H / 2 - 1, c + w); ++k)
                best = juce::jmax (best, (double) re[(size_t) k] * re[(size_t) k] + (double) im[(size_t) k] * im[(size_t) k]);
            out[(size_t) h - 1] = (float) juce::jmax ((double) kFloorDb, 10.0 * std::log10 (best / ((double) kN_H * kN_H * 0.375) + 1.0e-10));
        }
    }

    Fft fftA, fftB, fftH;
    std::vector<float> winA, winB, winH, re, im;
    std::vector<Band> bandsA, bandsB;
};

//==============================================================================
// the recording, found and measured
//==============================================================================
struct Target
{
    std::vector<float> x;              ///< the note, at kSR, loudness-normalised (RMS 0.1), kPre of lead-in
    double seconds = 0;                ///< its length
    double rms = 0.1;
    bool pitched = false;
    double f0 = 0;                     ///< Hz (pitched only)
    int midiNote = 60;                 ///< nearest key
    double cents = 0;                  ///< how far from that key (-50..50)
    double holdGuess = 0.7;            ///< fraction of the length the key was probably down
    bool usable = false;
    bool hissReduced = false;          ///< background noise (hiss) was found in a quiet stretch and taken out
    juce::String problem;              ///< why it is not usable ("too quiet", "no note found"...)
    Features feat;

    juce::String describe() const
    {
        if (! usable) return problem;
        juce::String s = juce::String (seconds, 2) + " s";
        if (pitched) s << ", " << juce::MidiMessage::getMidiNoteName (midiNote, true, true, 3) << (std::abs (cents) >= 5 ? (cents > 0 ? " +" : " ") + juce::String (juce::roundToInt (cents)) + " cents" : juce::String());
        else s << ", no clear pitch (drum / noise)";
        if (hissReduced) s << ", hiss reduced";
        return s;
    }
};

namespace detail
{
/** YIN pitch estimate at one position. Returns 0 if there is no clear pitch there. */
inline double yinAt (const std::vector<float>& x, int t0, int W, int tauMax, int tauMin, double& confidence)
{
    std::vector<double> d ((size_t) tauMax + 1, 0.0), cm ((size_t) tauMax + 1, 1.0);
    for (int tau = 1; tau <= tauMax; ++tau)
    {
        double s = 0;
        for (int j = 0; j < W; ++j) { const double a = (double) x[(size_t) (t0 + j)] - x[(size_t) (t0 + j + tau)]; s += a * a; }
        d[(size_t) tau] = s;
    }
    double run = 0;
    for (int tau = 1; tau <= tauMax; ++tau) { run += d[(size_t) tau]; cm[(size_t) tau] = run > 0 ? d[(size_t) tau] * tau / run : 1.0; }
    int best = -1;
    for (int tau = tauMin; tau < tauMax; ++tau)
        if (cm[(size_t) tau] < 0.15 && cm[(size_t) tau] <= cm[(size_t) tau + 1])
        {
            best = tau; break;
        }
    if (best < 0)
    {
        double mn = 1e9; for (int tau = tauMin; tau < tauMax; ++tau) if (cm[(size_t) tau] < mn) { mn = cm[(size_t) tau]; best = tau; }
        if (mn > 0.3) { confidence = 0; return 0; }
    }
    double tauF = best;
    if (best > 1 && best < tauMax)
    {
        const double a = cm[(size_t) best - 1], b = cm[(size_t) best], c = cm[(size_t) best + 1], den = a - 2 * b + c;
        if (std::abs (den) > 1e-12) tauF += 0.5 * (a - c) / den;
    }
    confidence = 1.0 - cm[(size_t) best];
    return kSR / tauF;
}

/** YIN sometimes answers an octave off (a detuned supersaw, a hollow tone). Looks at the spectrum for f/2, f and 2f: which one explains the most harmonics? Prefers the lowest that is nearly as good. */
inline double chooseOctave (const std::vector<float>& x, double f0)
{
    const int N = (int) x.size(); const int size = 4096;
    if (N < size / 2) return f0;
    Fft fft (size);
    std::vector<float> re ((size_t) size, 0.0f), im ((size_t) size, 0.0f);
    const int start = juce::jmax (0, juce::jmin (N - size, (int) (0.05 * kSR)));
    for (int i = 0; i < size; ++i) re[(size_t) i] = (start + i < N ? x[(size_t) (start + i)] : 0.0f) * (0.5f - 0.5f * std::cos (2.0f * juce::MathConstants<float>::pi * i / size));
    fft.forward (re.data(), im.data());
    const double binHz = kSR / size;
    auto mag = [&] (int k) { return std::sqrt ((double) re[(size_t) k] * re[(size_t) k] + (double) im[(size_t) k] * im[(size_t) k]); };
    auto salience = [&] (double f)
    {
        if (f < 25.0 || f > 2200.0) return 0.0;
        double s = 0; int c = 0;
        for (int h = 1; h <= 10 && f * h < 12000.0; ++h)
        {
            const int k0 = (int) std::lround (f * h / binHz), w = (int) std::ceil (f * h * 0.02 / binHz);
            double m = 0; for (int k = juce::jmax (1, k0 - w); k <= juce::jmin (size / 2 - 1, k0 + w); ++k) m = juce::jmax (m, mag (k));
            s += std::sqrt (m); ++c;
        }
        return c > 0 ? s / c : 0.0;
    };
    const double cand[3] = { f0 / 2.0, f0, f0 * 2.0 }, sal[3] = { salience (cand[0]), salience (cand[1]), salience (cand[2]) };
    // keep the detected pitch unless another octave has clearly more evidence (a pure tone looks the same at f0 and f0/2: that is a tie, and a tie keeps f0)
    if (sal[0] > 1.25 * sal[1] && sal[0] >= sal[2]) return cand[0];
    if (sal[2] > 1.25 * sal[1] && sal[2] > sal[0]) return cand[2];
    return f0;
}

/** A second opinion when YIN is unsure (a detuned supersaw has no clean period): scans possible pitches and picks the one whose harmonics carry the most energy. Returns 0 if the spectrum looks like noise. */
inline double scanPitch (const std::vector<float>& x)
{
    const int N = (int) x.size(); const int size = 4096;
    if (N < size / 2) return 0.0;
    Fft fft (size);
    std::vector<float> re ((size_t) size, 0.0f), im ((size_t) size, 0.0f);
    const int start = juce::jmax (0, juce::jmin (N - size, (int) (0.05 * kSR)));
    for (int i = 0; i < size; ++i) re[(size_t) i] = (start + i < N ? x[(size_t) (start + i)] : 0.0f) * (0.5f - 0.5f * std::cos (2.0f * juce::MathConstants<float>::pi * i / size));
    fft.forward (re.data(), im.data());
    const double binHz = kSR / size;
    std::vector<double> mag ((size_t) size / 2);
    for (int k = 0; k < size / 2; ++k) mag[(size_t) k] = std::sqrt ((double) re[(size_t) k] * re[(size_t) k] + (double) im[(size_t) k] * im[(size_t) k]);
    auto salience = [&] (double f)
    {
        double s = 0; int c = 0;
        for (int h = 1; h <= 8 && f * h < 12000.0; ++h)
        {
            const int k0 = (int) std::lround (f * h / binHz), w = (int) std::ceil (f * h * 0.015 / binHz);
            double m = 0; for (int k = juce::jmax (1, k0 - w); k <= juce::jmin (size / 2 - 1, k0 + w); ++k) m = juce::jmax (m, mag[(size_t) k]);
            s += std::sqrt (m); ++c;
        }
        return c > 0 ? s / c : 0.0;
    };
    std::vector<double> freqs, sals;
    for (double f = 30.0; f < 1500.0; f *= std::pow (2.0, 20.0 / 1200.0)) { freqs.push_back (f); sals.push_back (salience (f)); }
    if (sals.empty()) return 0.0;
    std::vector<double> sorted = sals; std::sort (sorted.begin(), sorted.end());
    const double median = sorted[sorted.size() / 2], best = sorted.back();
    if (best < 3.0 * median) return 0.0;
    for (size_t i = 0; i < sals.size(); ++i) if (sals[i] >= 0.8 * best && (i == 0 || sals[i] >= sals[i - 1]) && (i + 1 >= sals.size() || sals[i] >= sals[i + 1])) return freqs[i];      // the lowest strong peak
    return 0.0;
}

/** Sharpens a rough pitch (from YIN) by reading where the first harmonics really are in a long window. Returns the old value if nothing clear is found. */
inline double refinePitch (const std::vector<float>& x, double f0)
{
    const int N = (int) x.size();
    int size = 8192; while (size > 2048 && size > N - (int) (0.04 * kSR)) size /= 2;
    if (size < 2048 || N < size) return f0;
    const int start = juce::jmax (0, juce::jmin (N - size, (int) (0.05 * kSR)));
    Fft fft (size);
    std::vector<float> re ((size_t) size), im ((size_t) size, 0.0f);
    for (int i = 0; i < size; ++i) re[(size_t) i] = x[(size_t) (start + i)] * (0.5f - 0.5f * std::cos (2.0f * juce::MathConstants<float>::pi * i / size));
    fft.forward (re.data(), im.data());
    auto mag = [&] (int k) { return std::sqrt ((double) re[(size_t) k] * re[(size_t) k] + (double) im[(size_t) k] * im[(size_t) k]); };
    const double binHz = kSR / size;
    std::vector<double> est; double ref = 0;
    for (int h = 1; h <= 12 && f0 * h < 12000.0; ++h)
    {
        const int c = (int) std::lround (f0 * h / binHz), w = (int) std::ceil (f0 * h * 0.03 / binHz);
        int pk = -1; double pm = 0;
        for (int k = juce::jmax (2, c - w); k <= juce::jmin (size / 2 - 2, c + w); ++k) if (mag (k) > pm) { pm = mag (k); pk = k; }
        if (pk < 0) continue;
        if (h == 1) ref = pm;
        if (pm < 0.03 * ref && h > 1) continue;
        if (mag (pk - 1) > pm || mag (pk + 1) > pm) continue;
        const double a = std::log (mag (pk - 1) + 1e-12), b = std::log (pm + 1e-12), cc = std::log (mag (pk + 1) + 1e-12), den = a - 2 * b + cc;
        const double off = std::abs (den) > 1e-12 ? 0.5 * (a - cc) / den : 0.0;
        est.push_back ((pk + juce::jlimit (-0.5, 0.5, off)) * binHz / h);
    }
    if (est.size() < 2) return f0;
    std::sort (est.begin(), est.end());
    const double med = est[est.size() / 2];
    return std::abs (std::log2 (med / f0)) < 0.06 ? med : f0;                    // only a small correction is trusted
}

/** Rumble, thumps and hiss: a 35 Hz high-pass (desk bumps, handling noise, mains hum below the lowest notes), then, if the recording has a quiet stretch
    (the moment before the note, or after it), a spectral subtraction of what is heard there (hiss, fans, a cheap microphone's noise floor).
    A recording with no quiet stretch is left alone (nothing to learn the noise from). Returns true if hiss was reduced. */
inline bool cleanUp (std::vector<float>& x)
{
    const int N = (int) x.size();
    if (N < 4096) return false;
    {   // 2nd-order Butterworth high-pass at 35 Hz
        const double w0 = 2.0 * juce::MathConstants<double>::pi * 35.0 / kSR, c = std::cos (w0), s = std::sin (w0), alpha = s / std::sqrt (2.0);
        const double b0 = (1 + c) / 2, b1 = -(1 + c), b2 = (1 + c) / 2, a0 = 1 + alpha, a1 = -2 * c, a2 = 1 - alpha;
        double x1 = 0, x2 = 0, y1 = 0, y2 = 0;
        for (auto& v : x)
        {
            const double in = v, y = (b0 * in + b1 * x1 + b2 * x2 - a1 * y1 - a2 * y2) / a0;
            x2 = x1; x1 = in; y2 = y1; y1 = y; v = (float) y;
        }
    }
    // where is it quiet? (5 ms loudness, the quietest tenth sets the floor)
    const int blk = (int) (0.005 * kSR), frames = N / blk;
    if (frames < 20) return false;
    std::vector<double> rms ((size_t) frames);
    double peak = 0;
    for (int f = 0; f < frames; ++f)
    {
        double e = 0; for (int i = 0; i < blk; ++i) e += (double) x[(size_t) (f * blk + i)] * x[(size_t) (f * blk + i)];
        rms[(size_t) f] = std::sqrt (e / blk); peak = juce::jmax (peak, rms[(size_t) f]);
    }
    auto sorted = rms; std::sort (sorted.begin(), sorted.end());
    const double floorRms = juce::jmax (1.0e-7, sorted[sorted.size() / 10]);
    if (peak < 4.0 * floorRms) return false;                                                  // the note is buried in the noise, or there is no gap: leave it
    std::vector<char> quiet ((size_t) frames, 0); int quietCount = 0;
    for (int f = 0; f < frames; ++f) if (rms[(size_t) f] < 2.0 * floorRms) { quiet[(size_t) f] = 1; ++quietCount; }
    if (quietCount < 8) return false;

    const int size = 1024, hop = 256;
    Fft fft (size);
    std::vector<float> win ((size_t) size);
    for (int i = 0; i < size; ++i) win[(size_t) i] = 0.5f - 0.5f * std::cos (2.0f * juce::MathConstants<float>::pi * i / size);
    std::vector<double> noise ((size_t) size / 2 + 1, 0.0); int noiseFrames = 0;
    std::vector<float> re ((size_t) size), im ((size_t) size);
    const int numFrames = (N - size) / hop + 1;
    if (numFrames < 4) return false;
    auto isQuiet = [&] (int centre) { const int f = juce::jlimit (0, frames - 1, centre / blk); return quiet[(size_t) f] != 0; };
    for (int fr = 0; fr < numFrames; ++fr)
    {
        const int s0 = fr * hop;
        bool allQuiet = true; for (int q = 0; q < size; q += blk) if (! isQuiet (s0 + q)) { allQuiet = false; break; }
        if (! allQuiet) continue;
        for (int i = 0; i < size; ++i) { re[(size_t) i] = x[(size_t) (s0 + i)] * win[(size_t) i]; im[(size_t) i] = 0.0f; }
        fft.forward (re.data(), im.data());
        for (int k = 0; k <= size / 2; ++k) noise[(size_t) k] += (double) re[(size_t) k] * re[(size_t) k] + (double) im[(size_t) k] * im[(size_t) k];
        ++noiseFrames;
    }
    if (noiseFrames < 3) return false;
    for (auto& n : noise) n = std::sqrt (n / noiseFrames);

    std::vector<float> y ((size_t) N, 0.0f), norm ((size_t) N, 0.0f);
    constexpr double over = 1.6, floorGain = 0.12;                                           // subtract a little more than the average noise; never remove everything
    std::vector<double> gain ((size_t) size / 2 + 1), sm ((size_t) size / 2 + 1);
    for (int fr = 0; fr < numFrames; ++fr)
    {
        const int s0 = fr * hop;
        for (int i = 0; i < size; ++i) { re[(size_t) i] = x[(size_t) (s0 + i)] * win[(size_t) i]; im[(size_t) i] = 0.0f; }
        fft.forward (re.data(), im.data());
        for (int k = 0; k <= size / 2; ++k)
        {
            const double m = std::sqrt ((double) re[(size_t) k] * re[(size_t) k] + (double) im[(size_t) k] * im[(size_t) k]);
            gain[(size_t) k] = m > 1.0e-12 ? juce::jmax (floorGain, (m - over * noise[(size_t) k]) / m) : floorGain;
        }
        for (int k = 0; k <= size / 2; ++k)                                                  // smooth across neighbouring bins (less "musical noise")
            sm[(size_t) k] = (gain[(size_t) juce::jmax (0, k - 1)] + 2.0 * gain[(size_t) k] + gain[(size_t) juce::jmin (size / 2, k + 1)]) * 0.25;
        for (int k = 0; k <= size / 2; ++k)
        {
            re[(size_t) k] *= (float) sm[(size_t) k]; im[(size_t) k] *= (float) sm[(size_t) k];
            if (k > 0 && k < size / 2) { re[(size_t) (size - k)] = re[(size_t) k]; im[(size_t) (size - k)] = -im[(size_t) k]; }
        }
        std::swap (re, im);                                                                  // inverse FFT = swap, forward, swap, / n
        fft.forward (re.data(), im.data());
        std::swap (re, im);
        for (int i = 0; i < size; ++i) { y[(size_t) (s0 + i)] += re[(size_t) i] / (float) size * win[(size_t) i]; norm[(size_t) (s0 + i)] += win[(size_t) i] * win[(size_t) i]; }
    }
    for (int i = 0; i < N; ++i) if (norm[(size_t) i] > 1.0e-3f) x[(size_t) i] = y[(size_t) i] / norm[(size_t) i];
    return true;
}
}

/** Finds the note in a recording (mono samples at `sourceRate`) and measures it. */
inline Target analyse (const float* mono, int numSamples, double sourceRate)
{
    Target t;
    if (numSamples < (int) (0.05 * sourceRate)) { t.problem = "The recording is too short"; return t; }

    // 1. to kSR, remove DC
    std::vector<float> x;
    if (std::abs (sourceRate - kSR) < 1.0) x.assign (mono, mono + numSamples);
    else
    {
        const double ratio = sourceRate / kSR;
        x.resize ((size_t) ((double) numSamples / ratio));
        juce::LagrangeInterpolator interp;
        interp.process (ratio, mono, x.data(), (int) x.size(), numSamples, 0);
    }
    {   // DC blocker (a recording often has a small offset; subtracting the average would leave a constant in the silent parts)
        double xm1 = 0, ym1 = 0;
        for (auto& v : x) { const double y = (double) v - xm1 + 0.995 * ym1; xm1 = v; ym1 = y; v = (float) y; }
    }

    t.hissReduced = detail::cleanUp (x);

    // 2. loudness every 5 ms -> where the note starts and ends. A thump or a click can be louder than the note, so every stretch of sound is
    //    looked at and the one with the most "body" (long and loud, loudness counted gently) is the note; short bumps lose against a held note.
    const int blk = (int) (0.005 * kSR), frames = (int) x.size() / blk;
    std::vector<double> rms ((size_t) frames, 0.0);
    double peak = 0;
    for (int f = 0; f < frames; ++f)
    {
        double e = 0; for (int i = 0; i < blk; ++i) e += (double) x[(size_t) (f * blk + i)] * x[(size_t) (f * blk + i)];
        rms[(size_t) f] = std::sqrt (e / blk); peak = juce::jmax (peak, rms[(size_t) f]);
    }
    if (peak < 1.0e-4) { t.problem = "The recording is too quiet (nothing was heard)"; return t; }
    int on = 0, end = frames - 1;
    {
        const double thr = peak * 0.03;
        struct Seg { int a, b; double score; double top; };
        std::vector<Seg> segs;
        for (int f = 0; f < frames; ++f)
            if (rms[(size_t) f] >= thr)
            {
                int g = f, lastLoud = f;
                while (g + 1 < frames && g + 1 - lastLoud <= 8) { ++g; if (rms[(size_t) g] >= thr) lastLoud = g; }      // gaps up to 40 ms belong to the same sound
                double sc = 0, top = 0; for (int k = f; k <= lastLoud; ++k) { sc += std::sqrt (rms[(size_t) k] / peak); top = juce::jmax (top, rms[(size_t) k]); }
                segs.push_back ({ f, lastLoud, sc, top });
                f = lastLoud;
            }
        if (segs.empty()) { t.problem = "No note was found in the recording"; return t; }
        size_t bestS = 0; for (size_t i = 1; i < segs.size(); ++i) if (segs[i].score > segs[bestS].score) bestS = i;
        on = segs[bestS].a; end = segs[bestS].b;
        peak = segs[bestS].top;                                                              // the thresholds below follow the chosen note, not a louder bump
        while (end > on && rms[(size_t) end] < peak * 0.01) --end;
    }
    int startF = on; while (startF > 0 && on - startF < 6 && rms[(size_t) startF - 1] > peak * 0.02) --startF;      // back up over a soft beginning
    const int startS = juce::jmax (0, startF * blk - (int) (kPre * kSR));
    double seconds = (double) (end - startF + 1) * blk / kSR + kPre + 0.03;
    seconds = juce::jlimit (0.2, kMaxSeconds, seconds);
    const int N = (int) (seconds * kSR);
    t.seconds = seconds;
    t.x.assign ((size_t) N, 0.0f);
    for (int i = 0; i < N && startS + i < (int) x.size(); ++i) t.x[(size_t) i] = x[(size_t) (startS + i)];

    // 3. pitch (several places in the steady part, then agreement)
    {
        const int W = 2048, tauMax = (int) (kSR / 40.0), tauMin = (int) (kSR / 2000.0);
        std::vector<double> est;
        for (double at : { 0.04, 0.08, 0.14, 0.22, 0.32 })
        {
            const int t0 = (int) ((kPre + at) * kSR);
            if (t0 + W + tauMax + 1 >= N) continue;
            double conf = 0; const double f = detail::yinAt (t.x, t0, W, tauMax, tauMin, conf);
            if (f > 0 && conf > 0.7) est.push_back (f);
        }
        if (est.size() >= 2)
        {
            std::sort (est.begin(), est.end());
            const double med = est[est.size() / 2];
            int agree = 0; for (double f : est) if (std::abs (std::log2 (f / med)) < 0.04) ++agree;
            if (agree >= 2 && med > 25.0 && med < 2200.0) { t.pitched = true; t.f0 = detail::refinePitch (t.x, detail::chooseOctave (t.x, med)); }
        }
        if (! t.pitched)
        {
            const double f = detail::scanPitch (t.x);
            if (f > 25.0) { t.pitched = true; t.f0 = detail::refinePitch (t.x, f); }
        }
        if (t.pitched)
        {
            const double midi = 69.0 + 12.0 * std::log2 (t.f0 / 440.0);
            t.midiNote = juce::jlimit (12, 120, (int) std::lround (midi));
            t.cents = 100.0 * (midi - t.midiNote);
        }
    }

    // 4. when did the key come up? A sudden fall in loudness after the steady part means a release; no sudden fall = held to the end (or a pluck that dies by itself)
    {
        t.holdGuess = 1.0;
        int peakF = startF; for (int f = startF; f <= end; ++f) if (rms[(size_t) f] > rms[(size_t) peakF]) peakF = f;
        const int win = 6;                                                       // 30 ms
        double bestDrop = 0; int bestF = -1;
        for (int f = peakF + 4; f + win <= end + 2 && f + win < frames; ++f)
        {
            const double a = 20.0 * std::log10 (rms[(size_t) f] + 1.0e-9), b = 20.0 * std::log10 (rms[(size_t) f + win] + 1.0e-9);
            if (a - b > bestDrop) { bestDrop = a - b; bestF = f; }
        }
        if (bestF >= 0 && bestDrop > 14.0)
        {
            // the release began a little before the steepest part: walk back while the level is still within 3 dB of the plateau
            int f = bestF; const double level = 20.0 * std::log10 (rms[(size_t) bestF] + 1.0e-9);
            while (f > peakF && 20.0 * std::log10 (rms[(size_t) f - 1] + 1.0e-9) < level + 3.0) --f;
            t.holdGuess = juce::jlimit (0.15, 1.0, ((double) f * blk - startS) / kSR / seconds);
        }
    }

    // 5. a fade at the end (a cut-off would look like a click), loudness to a fixed RMS, then measure
    {
        const int fade = (int) (0.02 * kSR);
        for (int i = 0; i < fade && i < N; ++i) t.x[(size_t) (N - 1 - i)] *= (float) i / fade;
        double e = 0; for (float v : t.x) e += (double) v * v;
        const double r = std::sqrt (e / N);
        if (r < 1.0e-7) { t.problem = "The recording is too quiet (nothing was heard)"; return t; }
        const float g = (float) (0.1 / r); for (auto& v : t.x) v *= g;
        t.rms = 0.1;
        Analyzer an; an.measure (t.x.data(), N, t.pitched ? t.f0 : 0.0, t.feat);
    }
    t.usable = true;
    return t;
}

//==============================================================================
// patches <-> parameter arrays
//==============================================================================
namespace detail
{
inline int paramIndex (const juce::String& id)
{
    static const std::map<juce::String, int> m = [] { std::map<juce::String, int> r; for (int i = 0; i < P_COUNT; ++i) r[paramDefs[i].id] = i; return r; }();
    const auto it = m.find (id);
    return it == m.end() ? -1 : it->second;
}

inline bool isLegacyFx (const juce::String& id)
{
    return id == "FX_DRIVE" || id == "DLY_TIME" || id == "DLY_FB" || id == "DLY_MIX" || id == "DLY_SYNC" || id == "DLY_DIV" || id == "REV_SIZE" || id == "REV_MIX"
        || (id.startsWith ("FX") && id.length() > 3 && juce::CharacterFunctions::isDigit (id[2]));
}

/** Fills `P` with the defaults, then the values of a patch ({"ID": number | "option text"}). The effects are left out (the matcher listens to the dry synth). */
inline void loadPatch (const juce::var& paramsObj, SynthParams& P)
{
    for (int i = 0; i < P_COUNT; ++i) P.v[(size_t) i] = paramDefs[i].def;
    P.modWheel = 0; P.pitchBend = 0; P.bpm = 120.0;
    if (auto* o = paramsObj.getDynamicObject())
        for (auto& nv : o->getProperties())
        {
            const auto id = nv.name.toString();
            const int ix = paramIndex (id);
            if (ix < 0 || isLegacyFx (id)) continue;
            const auto& d = paramDefs[ix];
            if (d.choices != nullptr)
            {
                const auto items = juce::StringArray::fromTokens (d.choices, "|", "");
                const int c = items.indexOf (nv.value.toString());
                if (c >= 0) P.v[(size_t) ix] = (float) c;
                else if (nv.value.isInt() || nv.value.isDouble()) P.v[(size_t) ix] = juce::jlimit (d.lo, d.hi, (float) (double) nv.value);
            }
            else P.v[(size_t) ix] = juce::jlimit (d.lo, d.hi, (float) (double) nv.value);
        }
}
}

//==============================================================================
// the settings the search is allowed to change
//==============================================================================
struct Gene
{
    int p = -1;                 ///< index into paramDefs; -1 = the "how long the key is held" gene
    bool isChoice = false, isInt = false;
    float lo = 0, hi = 1, skew = 1;
    int numChoices = 0;
};

inline const std::vector<Gene>& genes()
{
    static const std::vector<Gene> g = []
    {
        std::vector<Gene> out;
        auto add = [&] (const char* id)
        {
            const int ix = detail::paramIndex (id);
            if (ix < 0) return;
            const auto& d = paramDefs[ix];
            Gene ge; ge.p = ix; ge.lo = d.lo; ge.hi = d.hi;
            if (d.choices != nullptr) { ge.isChoice = true; ge.numChoices = juce::StringArray::fromTokens (d.choices, "|", "").size(); }
            else if (d.step >= 1.0f || std::string (id).find ("_UNI") != std::string::npos || std::string (id).find ("_OCT") != std::string::npos || std::string (id).find ("_SEMI") != std::string::npos) ge.isInt = true;
            if (! ge.isChoice && ! ge.isInt && d.skewMid > d.lo && d.skewMid < d.hi) ge.skew = (float) (std::log (0.5) / std::log ((d.skewMid - d.lo) / (d.hi - d.lo)));
            out.push_back (ge);
        };
        for (auto* id : { "A_TABLE", "A_POS", "A_LEVEL", "A_OCT", "A_SEMI", "A_UNI", "A_DETUNE", "A_WARPMODE", "A_WARP",
                          "B_TABLE", "B_POS", "B_LEVEL", "B_OCT", "B_SEMI", "B_UNI", "B_DETUNE", "B_WARPMODE", "B_WARP",
                          "SUB_LEVEL", "NOISE_LEVEL",
                          "FLT_TYPE", "FLT_CUTOFF", "FLT_RES", "FLT_DRIVE", "FLT_ENV", "FLT_KEY",
                          "FENV_A", "FENV_D", "FENV_S", "FENV_R",
                          "ATTACK", "DECAY", "SUSTAIN", "RELEASE",
                          // movement: four modulation routes (source -> destination), the two main LFOs and the extra envelope: a "mmmwwwhhaaa" is a sound that MOVES
                          "MOD1_SRC", "MOD1_DST", "MOD1_AMT", "MOD2_SRC", "MOD2_DST", "MOD2_AMT", "MOD3_SRC", "MOD3_DST", "MOD3_AMT", "MOD4_SRC", "MOD4_DST", "MOD4_AMT",
                          "LFO1_SHAPE", "LFO1_RATE", "LFO1_FADE", "LFO2_SHAPE", "LFO2_RATE",
                          "MENV_A", "MENV_D", "MENV_S", "MENV_R" })
            add (id);
        out.push_back (Gene());        // the hold gene (p = -1)
        return out;
    }();
    return g;
}

using Genome = std::vector<double>;     ///< one number 0..1 per gene

inline double decodeGene (const Gene& g, double x)
{
    x = juce::jlimit (0.0, 1.0, x);
    if (g.p < 0) return 0.15 + 0.85 * x;
    if (g.isChoice) return (double) juce::roundToInt (x * (g.numChoices - 1));
    const double prop = g.skew != 1.0f ? std::pow (x, 1.0 / g.skew) : x;
    const double v = g.lo + (g.hi - g.lo) * prop;
    return g.isInt ? (double) juce::roundToInt (v) : v;
}
inline double encodeGene (const Gene& g, double v)
{
    if (g.p < 0) return juce::jlimit (0.0, 1.0, (v - 0.15) / 0.85);
    if (g.isChoice) return g.numChoices > 1 ? v / (g.numChoices - 1) : 0.0;
    const double prop = juce::jlimit (0.0, 1.0, (v - g.lo) / juce::jmax (1.0e-9, (double) (g.hi - g.lo)));
    return g.skew != 1.0f ? std::pow (prop, (double) g.skew) : prop;
}

//==============================================================================
// rendering one candidate and scoring it against the target
//==============================================================================
class Renderer
{
public:
    Renderer (const WavetableBank& bank, const Target& tgt) : target (tgt), eng (P, bank)
    {
        eng.prepare (kSR, 512);
        out.assign (tgt.x.size(), 0.0f);
    }

    /** `base` = the patch's own values (every parameter); the genome overrides the genes. */
    void apply (const std::array<float, P_COUNT>& base, const Genome& g)
    {
        P.v = base;
        const auto& gs = genes();
        for (size_t i = 0; i < gs.size(); ++i)
            if (gs[i].p >= 0) P.v[(size_t) gs[i].p] = (float) decodeGene (gs[i], g[i]);
        hold = decodeGene (gs.back(), g.back());
        note = 60;
        if (target.pitched)
        {
            // Which key must be pressed so that the patch sounds at the recording's pitch? The loudest oscillator decides how far its own
            // octave / semitone settings move the note; then every oscillator is nudged by the recording's cents.
            auto at = [&] (const char* id) { const int ix = detail::paramIndex (id); return ix >= 0 ? P.v[(size_t) ix] : 0.0f; };
            struct Osc { const char* lvl; const char* oct; const char* semi; const char* fine; };
            static const Osc oscs[3] = { { "A_LEVEL", "A_OCT", "A_SEMI", "A_FINE" }, { "B_LEVEL", "B_OCT", "B_SEMI", "B_FINE" }, { "C_LEVEL", "C_OCT", "C_SEMI", "C_FINE" } };
            int dom = 0; float best = -1;
            for (int o = 0; o < 3; ++o) if (at (oscs[o].lvl) > best) { best = at (oscs[o].lvl); dom = o; }
            double offset = 12.0 * at (oscs[dom].oct) + at (oscs[dom].semi);
            double domFine = at (oscs[dom].fine);
            if (at ("SUB_LEVEL") > best + 0.05f) { offset = -12.0 * (1.0 + at ("SUB_OCT")); domFine = 0.0; }
            note = juce::jlimit (0, 127, target.midiNote - (int) std::lround (offset));
            const double residual = (target.midiNote - note) - offset;               // when the key could not be moved all the way (range limits)
            for (int o = 0; o < 3; ++o)
            {
                const int ix = detail::paramIndex (oscs[o].fine);
                if (ix >= 0) P.v[(size_t) ix] = juce::jlimit (paramDefs[ix].lo, paramDefs[ix].hi, P.v[(size_t) ix] - (float) domFine + (float) (target.cents + 100.0 * residual));
            }
        }
    }

    /** Plays the note and returns the mono result (kept in `out`). */
    const std::vector<float>& render()
    {
        P.modWheel = 0; P.pitchBend = 0; P.bpm = 120.0;
        for (auto& f : P.lfoFree) f = 0;
        eng.allNotesOff (true);
        eng.seedRandom (12345);                                              // the same patch must always render the same, or the search chases noise
        const int N = (int) target.x.size(), onAt = (int) (kPre * kSR), offAt = juce::jlimit (onAt + 64, N, (int) (hold * N));
        int pos = 0;
        juce::AudioBuffer<float> buf (2, 512);
        while (pos < N)
        {
            const int n = juce::jmin (512, N - pos);
            buf.clear (0, n);
            juce::MidiBuffer midi;
            if (onAt >= pos && onAt < pos + n)  midi.addEvent (juce::MidiMessage::noteOn (1, note, 0.8f), onAt - pos);
            if (offAt >= pos && offAt < pos + n && offAt < N) midi.addEvent (juce::MidiMessage::noteOff (1, note), offAt - pos);
            eng.render (buf, midi);
            const float* l = buf.getReadPointer (0); const float* r = buf.getReadPointer (1);
            for (int i = 0; i < n; ++i) out[(size_t) (pos + i)] = 0.5f * (l[i] + r[i]);
            pos += n;
        }
        const int fade = (int) (0.02 * kSR);
        for (int i = 0; i < fade && i < N; ++i) out[(size_t) (N - 1 - i)] *= (float) i / fade;
        return out;
    }

    /** How different the rendered sound is from the target: 0 = identical, ~1 = clearly different, 3+ = nothing alike. Also returns the gain that would match the loudness. */
    double loss (double* gainOut = nullptr)
    {
        const int N = (int) out.size();
        double e = 0; for (float v : out) e += (double) v * v;
        const double r = std::sqrt (e / N);
        if (gainOut != nullptr) *gainOut = r > 1.0e-9 ? 0.1 / r : 1.0;
        if (r < 1.0e-6) return 6.0;                                          // silent: worse than anything audible
        const float g = (float) (0.1 / r);
        for (auto& v : out) v *= g;
        an.measure (out.data(), N, target.pitched ? target.f0 : 0.0, f);
        for (auto& v : out) v /= g;

        const auto& t = target.feat;
        auto meanDiff = [] (const std::vector<float>& a, const std::vector<float>& b)
        {
            const size_t n = juce::jmin (a.size(), b.size()); if (n == 0) return 0.0;
            double s = 0; for (size_t i = 0; i < n; ++i) s += std::abs ((double) a[i] - b[i]);
            return s / (double) n;
        };
        const double lA = meanDiff (f.melA, t.melA) / 10.0, lB = meanDiff (f.melB, t.melB) / 10.0, lE = meanDiff (f.env, t.env) / 10.0;
        terms[0] = lA; terms[1] = lB; terms[2] = lE; terms[3] = 0;
        double total = 0.8 * lA + 1.0 * lB + 1.4 * lE;
        if (target.pitched && ! f.harm.empty() && ! t.harm.empty())
        {
            double s = 0; int c = 0;
            for (int h = 0; h < kHarm; ++h)
                if (t.harm[(size_t) h] > kFloorDb + 6.0f || f.harm[(size_t) h] > kFloorDb + 6.0f) { s += std::abs ((double) f.harm[(size_t) h] - t.harm[(size_t) h]) * (h < 8 ? 1.0 : 0.6); ++c; }
            if (c > 0) { total += 0.9 * (s / c) / 10.0; terms[3] = (s / c) / 10.0; }
        }
        return total;
    }

    SynthParams P;
    double terms[4] { 0, 0, 0, 0 };      ///< the parts of the last loss (for debugging)
    int playedNote() const noexcept { return note; }
    const std::vector<float>& lastOut() const { return out; }
    /** Loudest 400 ms of the last render, in dB (RMS), for setting the patch's trim. */
    double loudestDb() const
    {
        const size_t W = (size_t) (0.4 * kSR); double best = 0;
        for (size_t i = 0; i + W <= out.size(); i += W / 4) { double e = 0; for (size_t k = i; k < i + W; ++k) e += (double) out[k] * out[k]; best = juce::jmax (best, e / (double) W); }
        if (out.size() < W) { double e = 0; for (float v : out) e += (double) v * v; best = e / juce::jmax<size_t> (1, out.size()); }
        return 10.0 * std::log10 (best + 1.0e-12);
    }
    double peakDb() const { double p = 0; for (float v : out) p = juce::jmax (p, (double) std::abs (v)); return 20.0 * std::log10 (p + 1.0e-9); }

private:
    const Target& target;
    SynthEngine eng;
    Analyzer an;
    Features f;
    std::vector<float> out;
    double hold = 0.7;
    int note = 60;
};

//==============================================================================
// the search
//==============================================================================
struct Candidate
{
    juce::var params;                  ///< {"ID": value} ready for the patch loader
    double loss = 9.0;
    double score = 0;                  ///< 0-100, for display
    juce::String seedName;             ///< which sound it grew from
    int midiNote = 60;                 ///< the key to play it on
    bool pitched = false;
    double hold = 0.7;                 ///< the fraction of the sound's length the key was held in this candidate
};

struct Seed { juce::String name; juce::var params; };

struct Options
{
    int evalsPerIsland = 450;          ///< renders spent improving each of the starting points (about 25 s on a laptop with 3 threads)
    int islands = 3;                   ///< how many different starting points are grown (= how many options come back)
    int threads = 0;                   ///< 0 = automatic
    std::uint32_t seed = 1;
    juce::StringArray skipSeeds;       ///< starting points to leave out (the self-test hides the sound it is trying to find)
    std::function<std::vector<double>(const Target&)> guess;   ///< optional: the learned model's guess (one number 0..1 per gene); becomes one more starting point ("AI guess")
    std::map<juce::String, int> picks; ///< how often this user has picked a result that grew from each starting point: those get a small head start (personal taste)
};

inline double scoreFromLoss (double loss) { return juce::jlimit (0.0, 100.0, 100.0 * (1.0 - loss / 2.6)); }

/** Every factory preset plus the extra seeds (the user's own sounds). */
inline std::vector<Seed> allSeeds (const std::vector<Seed>& extra = {})
{
    std::vector<Seed> s;
    for (int i = 0; i < numFactoryPatches; ++i)
    {
        juce::var parsed;
        if (juce::JSON::parse (factoryPatches[i].json, parsed).wasOk() && parsed.hasProperty ("params"))
            s.push_back ({ factoryPatches[i].name, parsed["params"] });
    }
    for (auto& e : extra) s.push_back (e);
    return s;
}

namespace detail
{
inline Genome genomeOf (const std::array<float, P_COUNT>& v, double hold)
{
    const auto& gs = genes(); Genome g (gs.size(), 0.5);
    for (size_t i = 0; i < gs.size(); ++i) g[i] = gs[i].p >= 0 ? encodeGene (gs[i], v[(size_t) gs[i].p]) : encodeGene (gs[i], hold);
    return g;
}

/** Changes a few genes of a genome at random (sigma = how far the numbers move; choices jump). */
inline Genome mutate (const Genome& g, double sigma, std::mt19937& rng)
{
    const auto& gs = genes();
    std::normal_distribution<double> nd (0.0, 1.0);
    std::uniform_real_distribution<double> ud (0.0, 1.0);
    Genome ch = g;
    const int changes = 1 + (int) (ud (rng) * 3.0) + (ud (rng) < 0.15 ? 3 : 0);
    for (int k = 0; k < changes; ++k)
    {
        const size_t i = (size_t) (ud (rng) * (double) gs.size()) % gs.size();
        if (gs[i].isChoice)
            ch[i] = ud (rng) < 0.6 ? encodeGene (gs[i], (double) (int) (ud (rng) * gs[i].numChoices)) : ch[i];
        else if (gs[i].isInt)
        {
            const double span = gs[i].hi - gs[i].lo;
            ch[i] = juce::jlimit (0.0, 1.0, ch[i] + (ud (rng) < 0.5 ? -1.0 : 1.0) * (1.0 + (ud (rng) < 0.3 ? 1.0 : 0.0)) / juce::jmax (1.0, span));
        }
        else ch[i] = juce::jlimit (0.0, 1.0, ch[i] + sigma * nd (rng));
    }
    return ch;
}

/** Roughly how different two genomes are (0 = the same). */
inline double genomeDistance (const Genome& a, const Genome& b)
{
    double s = 0; for (size_t i = 0; i < a.size(); ++i) s += std::abs (a[i] - b[i]);
    return s / (double) a.size();
}

/** The sound to try: its own settings (`base`) with the genome's values put on top. */
struct Individual { Genome g; double loss = 99; size_t seed = 0; };

/** A group of starting points evolving together: children come from mutating one parent or mixing two; a child that beats the worst member replaces it. */
inline void evolvePopulation (Renderer& R, const std::vector<std::array<float, P_COUNT>>& bases, std::vector<Individual>& pop, int budget, std::mt19937& rng,
                              std::atomic<bool>* cancel, std::atomic<int>* spent)
{
    std::uniform_real_distribution<double> ud (0.0, 1.0);
    double sigma = 0.2; int tries = 0, wins = 0;
    for (int used = 0; used < budget && (cancel == nullptr || ! cancel->load()); ++used)
    {
        std::sort (pop.begin(), pop.end(), [] (const Individual& a, const Individual& b) { return a.loss < b.loss; });
        auto pick = [&]                                          // tournament: the better of two random members (the best members are chosen more often)
        {
            const size_t a = (size_t) (ud (rng) * (double) pop.size()) % pop.size(), b = (size_t) (ud (rng) * (double) pop.size()) % pop.size();
            return juce::jmin (a, b);
        };
        const size_t pa = pick();
        Individual child; child.seed = pop[pa].seed; child.g = pop[pa].g;
        if (ud (rng) < 0.3 && pop.size() > 1)                    // mix two parents of the same family of sounds (same starting point -> the same base settings make sense)
        {
            const size_t pb = pick();
            if (pop[pb].seed == child.seed) for (size_t i = 0; i < child.g.size(); ++i) if (ud (rng) < 0.5) child.g[i] = pop[pb].g[i];
        }
        child.g = mutate (child.g, sigma, rng);
        R.apply (bases[child.seed], child.g); R.render();
        child.loss = R.loss();
        ++tries;
        if (child.loss < pop.back().loss) { pop.back() = child; ++wins; }
        if (spent != nullptr) spent->fetch_add (1);
        if (tries >= 24) { const double rate = (double) wins / tries; sigma = juce::jlimit (0.03, 0.35, sigma * (rate > 0.2 ? 1.25 : 0.8)); tries = wins = 0; }
    }
    std::sort (pop.begin(), pop.end(), [] (const Individual& a, const Individual& b) { return a.loss < b.loss; });
}

/** One sound, fine-tuned: small steps, only improvements are kept. */
inline void evolve (Renderer& R, const std::array<float, P_COUNT>& base, Genome& g, double& gl, int budget, std::mt19937& rng, std::atomic<bool>* cancel, std::atomic<int>* spent)
{
    double sigma = 0.1; int tries = 0, wins = 0;
    for (int used = 0; used < budget && (cancel == nullptr || ! cancel->load()); ++used)
    {
        Genome ch = mutate (g, sigma, rng);
        R.apply (base, ch); R.render();
        const double l = R.loss();
        ++tries;
        if (l < gl) { gl = l; g = ch; ++wins; }
        if (spent != nullptr) spent->fetch_add (1);
        if (tries >= 20) { const double rate = (double) wins / tries; sigma = juce::jlimit (0.01, 0.25, sigma * (rate > 0.2 ? 1.3 : 0.75)); tries = wins = 0; }
    }
}

/** Genome -> the patch as JSON (all parameters that differ from the defaults, effects off, loudness set like the factory sounds). */
inline juce::var buildPatch (Renderer& R, const std::array<float, P_COUNT>& base, const Genome& g, const Target& tgt)
{
    R.apply (base, g);
    // loudness like the factory sounds: loudest 400 ms about -17 dB RMS, peak not above -3 dB
    const int trimIx = paramIndex ("PATCH_TRIM");
    for (int it = 0; it < 3 && trimIx >= 0; ++it)
    {
        R.render();
        double gain = std::pow (10.0, (-17.0 - R.loudestDb()) / 20.0);
        if (R.peakDb() + 20.0 * std::log10 (gain) > -3.0) gain = std::pow (10.0, (-3.0 - R.peakDb()) / 20.0);
        if (std::abs (gain - 1.0) < 0.03) break;
        R.P.v[(size_t) trimIx] = juce::jlimit (paramDefs[trimIx].lo, paramDefs[trimIx].hi, R.P.v[(size_t) trimIx] * (float) gain);
    }
    auto* o = new juce::DynamicObject();
    for (int i = 0; i < P_COUNT; ++i)
    {
        const auto& d = paramDefs[i];
        const juce::String id (d.id);
        if (isLegacyFx (id) || id == "MASTER" || id == "TEMPO") continue;
        const float v = R.P.v[(size_t) i];
        if (std::abs (v - d.def) < 1.0e-6f && id != "PATCH_TRIM") continue;
        if (d.choices != nullptr) o->setProperty (id, juce::StringArray::fromTokens (d.choices, "|", "")[juce::jlimit (0, (int) d.hi, juce::roundToInt (v))]);
        else if (std::string (d.id).find ("_UNI") != std::string::npos || d.step >= 1.0f) o->setProperty (id, juce::roundToInt (v));
        else o->setProperty (id, std::round ((double) v * 10000.0) / 10000.0);
    }
    (void) tgt;
    return juce::var (o);
}
}

/**
 * Finds patches that sound like the target. Blocks until done (run it on a background thread). `progress` (0..1) and `cancel` are optional.
 * Returns up to `opt.islands` candidates, best first.
 */
inline std::vector<Candidate> match (const Target& target, const WavetableBank& bank, const Options& opt = {}, const std::vector<Seed>& extraSeeds = {},
                                     std::atomic<float>* progress = nullptr, std::atomic<bool>* cancel = nullptr)
{
    std::vector<Candidate> results;
    if (! target.usable) return results;
    auto seeds = allSeeds (extraSeeds);
    for (int i = (int) seeds.size() - 1; i >= 0; --i) if (opt.skipSeeds.contains (seeds[(size_t) i].name)) seeds.erase (seeds.begin() + i);
    if (opt.guess)
    {
        const Genome gg = opt.guess (target);
        if (gg.size() == genes().size())
        {
            std::array<float, P_COUNT> defaults; for (int i = 0; i < P_COUNT; ++i) defaults[(size_t) i] = paramDefs[i].def;
            Renderer R0 (bank, target);
            seeds.push_back ({ "AI guess", detail::buildPatch (R0, defaults, gg, target) });
        }
    }
    if (seeds.empty()) return results;

    // ---- 1. every starting point, rendered and scored (spread over the threads) ----
    struct Scored { size_t seed; double loss; double key; };
    std::vector<Scored> scored (seeds.size());
    std::vector<double> holds (seeds.size(), target.holdGuess);
    const int hw = (int) std::thread::hardware_concurrency();
    const int threads = juce::jlimit (1, 8, opt.threads > 0 ? opt.threads : juce::jmax (1, hw - 1));
    std::vector<std::array<float, P_COUNT>> bases (seeds.size());
    for (size_t i = 0; i < seeds.size(); ++i) { SynthParams tmp; detail::loadPatch (seeds[i].params, tmp); bases[i] = tmp.v; }

    std::atomic<size_t> nextSeed { 0 };
    std::atomic<int> spent { 0 };
    const int total = (int) seeds.size() + opt.islands * opt.evalsPerIsland;
    {
        juce::ThreadPool pool (threads);
        for (int t = 0; t < threads; ++t)
            pool.addJob ([&]
            {
                Renderer R (bank, target);
                for (;;)
                {
                    const size_t i = nextSeed.fetch_add (1);
                    if (i >= seeds.size() || (cancel != nullptr && cancel->load())) break;
                    // the same sound with the key released at a few different moments: the closest one is this starting point's hold time
                    double best = 1e9, bestHold = target.holdGuess;
                    for (double hold : { target.holdGuess, 1.0, 0.7, 0.45 })
                    {
                        const auto g = detail::genomeOf (bases[i], hold);
                        R.apply (bases[i], g); R.render();
                        const double l = R.loss();
                        if (l < best) { best = l; bestHold = hold; }
                    }
                    holds[i] = bestHold;
                    double bias = 1.0;
                    { auto it = opt.picks.find (seeds[i].name); if (it != opt.picks.end()) bias = 1.0 - 0.035 * juce::jmin (it->second, 6); }
                    scored[i] = { i, best, best * bias };
                    const int s = spent.fetch_add (1) + 1;
                    if (progress != nullptr) progress->store (0.9f * (float) s / (float) total);
                }
            });
        while (pool.getNumJobs() > 0) juce::Thread::sleep (20);
    }
    if (cancel != nullptr && cancel->load()) return results;
    std::sort (scored.begin(), scored.end(), [] (const Scored& a, const Scored& b) { return a.key < b.key; });

    // ---- 2. successive halving: the best starting points all get a few improvement steps, the better half gets twice as many, and so on.
    //         What is left are the best, DIFFERENT sounds (each one grew from its own starting point). ----
    struct Climber { size_t seed; Genome g; double loss; };
    const int K = juce::jmin ((int) scored.size(), 12);
    std::vector<Climber> climbers;
    for (int k = 0; k < K; ++k) climbers.push_back ({ scored[(size_t) k].seed, detail::genomeOf (bases[scored[(size_t) k].seed], holds[scored[(size_t) k].seed]), scored[(size_t) k].loss });
    const int totalBudget = opt.islands * opt.evalsPerIsland;                       // renders to spend on improving
    int round = 0;
    while ((int) climbers.size() > opt.islands && (cancel == nullptr || ! cancel->load()))
    {
        const int rounds = (int) std::ceil (std::log2 ((double) K / opt.islands)) + 1;          // halving rounds + the final one
        const int per = juce::jmax (4, (int) (0.7 * totalBudget / rounds / (int) climbers.size()));
        juce::ThreadPool pool (juce::jmin (threads, (int) climbers.size()));
        for (size_t c = 0; c < climbers.size(); ++c)
            pool.addJob ([&, c, round]
            {
                Renderer R (bank, target);
                std::mt19937 rng (opt.seed * 7919u + (std::uint32_t) (c * 131 + round * 7919));
                detail::evolve (R, bases[climbers[c].seed], climbers[c].g, climbers[c].loss, per, rng, cancel, &spent);
                if (progress != nullptr) progress->store (0.9f * juce::jmin (1.0f, (float) spent.load() / (float) total));
            });
        while (pool.getNumJobs() > 0) juce::Thread::sleep (20);
        std::sort (climbers.begin(), climbers.end(), [] (const Climber& a, const Climber& b) { return a.loss < b.loss; });
        climbers.resize (juce::jmax ((size_t) opt.islands, climbers.size() / 2));
        ++round;
    }
    if (cancel != nullptr && cancel->load()) return results;

    // ---- 3. the survivors, fine-tuned with what is left of the budget ----
    results.resize (climbers.size());
    {
        const int per = juce::jmax (8, (int) (0.3 * totalBudget / juce::jmax<size_t> (1, climbers.size())));
        juce::ThreadPool pool (juce::jmin (threads, (int) climbers.size()));
        for (size_t c = 0; c < climbers.size(); ++c)
            pool.addJob ([&, c]
            {
                Renderer R (bank, target);
                std::mt19937 rng (opt.seed * 31u + (std::uint32_t) c * 977u);
                auto& cl = climbers[c];
                detail::evolve (R, bases[cl.seed], cl.g, cl.loss, per * 1, rng, cancel, &spent);
                if (progress != nullptr) progress->store (0.9f * juce::jmin (1.0f, (float) spent.load() / (float) total));
                R.apply (bases[cl.seed], cl.g); R.render(); const double gl = R.loss();
                Candidate cand;
                cand.params = detail::buildPatch (R, bases[cl.seed], cl.g, target);
                cand.loss = gl; cand.score = scoreFromLoss (gl);
                cand.seedName = seeds[cl.seed].name; cand.midiNote = R.playedNote(); cand.pitched = target.pitched; cand.hold = decodeGene (genes().back(), cl.g.back());
                results[c] = cand;
            });
        while (pool.getNumJobs() > 0) juce::Thread::sleep (20);
    }
    std::sort (results.begin(), results.end(), [] (const Candidate& a, const Candidate& b) { return a.loss < b.loss; });
    if (progress != nullptr) progress->store (1.0f);
    return results;
}
} // namespace audiomatch
