/**
 * @file LearnedMatch.h
 *
 * The learned part of Match: a small neural network (trained offline from sounds Mazeh made itself, see tools/train_match.py)
 * that listens to a sound's measurements (LearnedFeatures.h) and GUESSES the synth settings in a few milliseconds.
 * The guess is a starting point: the normal search (AudioMatch.h) then improves it. No internet, no runtime library: plain C++ matrix maths.
 *
 * File format "MZM1" (written by tools/train_match.py):
 *   "MZM1", int numLayers, int inputSize, int outputSize, int numGenes, float mean[inputSize], float std[inputSize],
 *   per layer: int rows, int cols, half weights[rows*cols], float bias[rows];   then per gene: int from, int to, int isChoice.
 */
#pragma once
#include "LearnedFeatures.h"
#include <cmath>
#include <cstring>
#include <memory>

namespace learned
{
inline float halfToFloat (std::uint16_t h)
{
    const std::uint32_t s = (std::uint32_t) (h & 0x8000u) << 16; std::uint32_t e = (h >> 10) & 0x1f, m = h & 0x3ffu, bits;
    if (e == 0) { if (m == 0) bits = s; else { e = 1; while (! (m & 0x400u)) { m <<= 1; --e; } m &= 0x3ffu; bits = s | ((e + 112) << 23) | (m << 13); } }
    else if (e == 31) bits = s | 0x7f800000u | (m << 13);
    else bits = s | ((e + 112) << 23) | (m << 13);
    float f; std::memcpy (&f, &bits, 4); return f;
}

class Model
{
public:
    bool load (const juce::File& file)
    {
        juce::MemoryBlock mb; if (! file.loadFileAsData (mb)) return false;
        return load (mb.getData(), mb.getSize());
    }

    bool load (const void* data, size_t size)
    {
        const auto* p = static_cast<const std::uint8_t*> (data); const auto* end = p + size;
        auto need = [&] (size_t n) { return (size_t) (end - p) >= n; };
        if (! need (20) || std::memcmp (p, "MZM1", 4) != 0) return false;
        p += 4;
        int hdr[4]; std::memcpy (hdr, p, 16); p += 16;
        const int nLayers = hdr[0]; inSize = hdr[1]; outSize = hdr[2]; numGenes = hdr[3];
        if (nLayers < 1 || nLayers > 8 || inSize != kFeatureSize || outSize < numGenes || outSize > 4096 || numGenes != (int) audiomatch::genes().size()) return false;
        mean.resize ((size_t) inSize); stdv.resize ((size_t) inSize);
        if (! need (8 * (size_t) inSize)) return false;
        std::memcpy (mean.data(), p, 4 * (size_t) inSize); p += 4 * (size_t) inSize;
        std::memcpy (stdv.data(), p, 4 * (size_t) inSize); p += 4 * (size_t) inSize;
        layers.clear();
        for (int l = 0; l < nLayers; ++l)
        {
            if (! need (8)) return false;
            int rc[2]; std::memcpy (rc, p, 8); p += 8;
            const size_t rows = (size_t) rc[0], cols = (size_t) rc[1];
            if (rows == 0 || cols == 0 || rows > 8192 || cols > 16384 || ! need (rows * cols * 2 + rows * 4)) return false;
            Layer L; L.rows = (int) rows; L.cols = (int) cols; L.w.resize (rows * cols); L.b.resize (rows);
            const auto* h = reinterpret_cast<const std::uint16_t*> (p);
            for (size_t i = 0; i < rows * cols; ++i) { std::uint16_t v; std::memcpy (&v, p + 2 * i, 2); L.w[i] = halfToFloat (v); }
            (void) h; p += rows * cols * 2;
            std::memcpy (L.b.data(), p, rows * 4); p += rows * 4;
            layers.push_back (std::move (L));
        }
        if (layers.front().cols != inSize || layers.back().rows != outSize) return false;
        slices.clear();
        for (int g = 0; g < numGenes; ++g)
        {
            if (! need (12)) return false;
            int s[3]; std::memcpy (s, p, 12); p += 12;
            if (s[0] < 0 || s[1] > outSize || s[1] <= s[0]) return false;
            slices.push_back ({ s[0], s[1], s[2] != 0 });
        }
        return true;
    }

    bool isLoaded() const noexcept { return ! layers.empty(); }

    /** The model's guess for a measured sound: one number 0..1 per gene (the same encoding the search uses). */
    audiomatch::Genome predict (const audiomatch::Target& t) const
    {
        std::vector<float> x ((size_t) inSize);
        pack (t, x.data());
        for (int i = 0; i < inSize; ++i) x[(size_t) i] = (x[(size_t) i] - mean[(size_t) i]) / stdv[(size_t) i];
        std::vector<float> y;
        for (size_t l = 0; l < layers.size(); ++l)
        {
            const auto& L = layers[l];
            y.assign ((size_t) L.rows, 0.0f);
            for (int r = 0; r < L.rows; ++r)
            {
                const float* w = &L.w[(size_t) r * (size_t) L.cols]; float s = L.b[(size_t) r];
                for (int c = 0; c < L.cols; ++c) s += w[c] * x[(size_t) c];
                y[(size_t) r] = (l + 1 < layers.size() && s < 0.0f) ? 0.0f : s;           // ReLU on every layer but the last
            }
            x.swap (y);
        }
        const auto& gs = audiomatch::genes();
        audiomatch::Genome g ((size_t) numGenes, 0.5);
        for (int k = 0; k < numGenes; ++k)
        {
            const auto& s = slices[(size_t) k];
            if (s.choice)
            {
                int best = 0; for (int i = 1; i < s.to - s.from; ++i) if (x[(size_t) (s.from + i)] > x[(size_t) (s.from + best)]) best = i;
                const int n = gs[(size_t) k].numChoices;
                g[(size_t) k] = n > 1 ? (double) juce::jmin (best, n - 1) / (n - 1) : 0.0;
            }
            else g[(size_t) k] = 1.0 / (1.0 + std::exp (-(double) x[(size_t) s.from]));
            if (! std::isfinite (g[(size_t) k])) g[(size_t) k] = 0.5;                  // never hand the search a broken number
        }
        return g;
    }

private:
    struct Layer { int rows = 0, cols = 0; std::vector<float> w, b; };
    struct Slice { int from, to; bool choice; };
    int inSize = 0, outSize = 0, numGenes = 0;
    std::vector<float> mean, stdv;
    std::vector<Layer> layers;
    std::vector<Slice> slices;
};
}
