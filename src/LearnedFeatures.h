/**
 * @file LearnedFeatures.h
 *
 * The fixed-size "what a sound looks like" vector that the learned Match model reads.
 * ONE definition, used by BOTH the training-data tool (tools/render_dataset.cpp) and (later) the plugin itself,
 * so the model sees exactly the same numbers at training time and at run time.
 *
 * Layout (all roughly 0..1; 0 = silence floor):
 *   [0 .. kMelA)       melA: 24 bands x 93 frames (the 128-sample-hop spectrogram, 4 frames averaged into 1; padded with silence)
 *   [.. + kMelB)       melB: 64 bands x 90 frames (the long-window spectrogram, padded with silence)
 *   [.. + kEnv)        loudness curve, 150 values (every 10 ms, padded with silence)
 *   [.. + kHarm)       level of harmonics 1..24 (silence when unpitched)
 *   [.. + kScalars)    pitched(0/1), log-pitch, length, hold guess, key/127, loudness-curve peak position
 */
#pragma once
#include "AudioMatch.h"
#include <vector>

namespace learned
{
constexpr int kFramesA = 93, kBandsA = audiomatch::Analyzer::kBandsA;      // 24
constexpr int kFramesB = 90, kBandsB = audiomatch::Analyzer::kBandsB;      // 64
constexpr int kEnv = 150, kHarm = audiomatch::kHarm, kScalars = 6;
constexpr int kMelA = kFramesA * kBandsA, kMelB = kFramesB * kBandsB;
constexpr int kFeatureSize = kMelA + kMelB + kEnv + kHarm + kScalars;

/** A sound rendered for `renderSeconds` and then analysed gets trimmed to `t.seconds`: the "key held" gene is a FRACTION of the length,
 *  so it is re-expressed against the trimmed length (the same key-up moment, measured against the shorter sound). */
inline void fixHold (audiomatch::Genome& g, double renderSeconds, const audiomatch::Target& t)
{
    const auto& gs = audiomatch::genes();
    const double heldSeconds = audiomatch::decodeGene (gs.back(), g.back()) * renderSeconds;
    g.back() = audiomatch::encodeGene (gs.back(), juce::jlimit (0.15, 1.0, heldSeconds / juce::jmax (0.05, t.seconds)));
}

/** Makes a clean render sound a little more like a real recording (so the model is not surprised by one): a rolled-off top or bottom, a tilt, noise,
 *  saturation / compression, a small room. Everything is random and mild; `strength` 0..1 scales how often and how much. */
inline void augment (std::vector<float>& x, std::mt19937& rng, double strength = 1.0)
{
    std::uniform_real_distribution<double> ud (0.0, 1.0);
    auto chance = [&] (double p) { return ud (rng) < p * strength; };
    const double sr = audiomatch::kSR, pi = 3.14159265358979;
    auto onePole = [&] (double fc) { return 1.0 - std::exp (-2.0 * pi * fc / sr); };
    const size_t n = x.size();
    if (chance (0.5))                       // rolled-off top (a darker microphone / a lossy file)
    {
        const double a = onePole (2500.0 + 9000.0 * ud (rng)); double y = 0;
        const int passes = ud (rng) < 0.4 ? 2 : 1;
        for (int k = 0; k < passes; ++k) { y = 0; for (auto& v : x) { y += a * (v - y); v = (float) y; } }
    }
    if (chance (0.4))                       // rolled-off bottom
    {
        const double a = onePole (30.0 + 170.0 * ud (rng)); double y = 0;
        for (auto& v : x) { y += a * (v - y); v = v - (float) y; }
    }
    if (chance (0.5))                       // tilt: more or less low end / top end (a low shelf around 400-900 Hz)
    {
        const double a = onePole (400.0 + 500.0 * ud (rng)), g = (ud (rng) - 0.5) * 1.6; double y = 0;
        for (auto& v : x) { y += a * (v - y); v += (float) (g * y); }
    }
    if (chance (0.4))                       // saturation / compression
    {
        double pk = 1e-6; for (float v : x) pk = std::max (pk, (double) std::abs (v));
        const double drive = 1.0 + 3.0 * ud (rng), nz = std::tanh (drive);
        for (auto& v : x) v = (float) (pk * std::tanh (drive * v / pk) / nz);
    }
    if (chance (0.4))                       // a small room: four comb filters + two all-passes
    {
        const int combs[4] = { 1116, 1188, 1277, 1356 }, aps[2] = { 225, 556 };
        const double fb = 0.55 + 0.3 * ud (rng), mix = 0.05 + 0.25 * ud (rng), scale = 0.5 + 0.7 * ud (rng);
        std::vector<float> wet (n, 0.0f);
        for (int c = 0; c < 4; ++c)
        {
            const int d = (int) (combs[c] * scale); std::vector<float> buf ((size_t) d, 0.0f); size_t w = 0; double lp = 0;
            for (size_t i = 0; i < n; ++i) { const float o = buf[w]; lp += 0.4 * (o - lp); buf[w] = x[i] + (float) (fb * lp); w = (w + 1) % buf.size(); wet[i] += 0.25f * o; }
        }
        for (int a = 0; a < 2; ++a)
        {
            const int d = (int) (aps[a] * scale); std::vector<float> buf ((size_t) d, 0.0f); size_t w = 0;
            for (size_t i = 0; i < n; ++i) { const float b = buf[w]; const float in = wet[i] + 0.5f * b; buf[w] = in; wet[i] = b - 0.5f * in; w = (w + 1) % buf.size(); }
        }
        for (size_t i = 0; i < n; ++i) x[i] = (float) ((1.0 - mix) * x[i] + mix * wet[i] * 2.0);
    }
    if (chance (0.5))                       // background noise (a recording's hiss), 20-55 dB below the sound
    {
        double e = 0; for (float v : x) e += (double) v * v;
        const double rms = std::sqrt (e / (double) std::max<size_t> (1, n)), level = rms * std::pow (10.0, -(20.0 + 35.0 * ud (rng)) / 20.0);
        std::normal_distribution<double> nd (0.0, 1.0); double lp = 0; const double tone = ud (rng);     // white to pinkish
        for (auto& v : x) { const double w = nd (rng); lp += 0.1 * (w - lp); v += (float) (level * ((1.0 - tone) * w + tone * 3.0 * lp)); }
    }
}

/** Is the detected pitch the pitch the oscillators were set to play? The search places a sound at the DETECTED pitch, so if the detector heard
 *  something else (an octave lower because of a strong low oscillator, say) the same settings would NOT reproduce the audio: such samples are left
 *  out of training (they would teach the model contradictions). */
inline bool pitchConsistent (const audiomatch::Target& t, int intendedNote)
{
    return ! t.pitched || t.midiNote == intendedNote;
}

inline void pack (const audiomatch::Target& t, float* out)
{
    using namespace audiomatch;
    auto norm = [] (float db) { return (db - kFloorDb) / -kFloorDb; };       // floor -> 0, 0 dB -> 1
    std::fill (out, out + kFeatureSize, 0.0f);
    float* p = out;
    {   // melA: average 4 frames into 1
        const int frames = (int) (t.feat.melA.size() / (size_t) kBandsA);
        for (int f = 0; f < kFramesA; ++f)
            for (int b = 0; b < kBandsA; ++b)
            {
                double s = 0; int c = 0;
                for (int k = 0; k < 4; ++k) { const int src = f * 4 + k; if (src < frames) { s += norm (t.feat.melA[(size_t) src * kBandsA + (size_t) b]); ++c; } }
                p[f * kBandsA + b] = c > 0 ? (float) (s / c) : 0.0f;
            }
        p += kMelA;
    }
    {
        const int frames = (int) (t.feat.melB.size() / (size_t) kBandsB);
        for (int f = 0; f < kFramesB && f < frames; ++f)
            for (int b = 0; b < kBandsB; ++b) p[f * kBandsB + b] = norm (t.feat.melB[(size_t) f * kBandsB + (size_t) b]);
        p += kMelB;
    }
    {
        for (int f = 0; f < kEnv && f < (int) t.feat.env.size(); ++f) p[f] = (t.feat.env[(size_t) f] - kFloorEnvDb) / -kFloorEnvDb;
        p += kEnv;
    }
    {
        for (int h = 0; h < kHarm && h < (int) t.feat.harm.size(); ++h) p[h] = norm (t.feat.harm[(size_t) h]);
        p += kHarm;
    }
    int peakAt = 0;
    for (int f = 1; f < (int) t.feat.env.size(); ++f) if (t.feat.env[(size_t) f] > t.feat.env[(size_t) peakAt]) peakAt = f;
    p[0] = t.pitched ? 1.0f : 0.0f;
    p[1] = t.pitched ? (float) (std::log2 (t.f0 / 110.0) / 5.0) : 0.0f;
    p[2] = (float) (t.seconds / kMaxSeconds);
    p[3] = (float) t.holdGuess;
    p[4] = t.pitched ? (float) t.midiNote / 127.0f : 0.0f;
    p[5] = (float) peakAt / (float) kEnv;
}
}
