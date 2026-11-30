/**
 * match_notes: gives the learned model REAL sounds to learn from.
 *   Real recordings have no "settings" attached, so Mazeh's own Match search finds the best settings it can for each recording;
 *   a result is kept only if (re-rendered on the default sound, using only the settings the model predicts) it is a good match.
 *
 *   usage: match_notes <notes.f32> <numNotes> <samplesPerNote> <sampleRate> <out_prefix> [threads] [evals] [maxLoss] [index0]
 *   input : raw float32 mono, numNotes x samplesPerNote
 *   output: <out_prefix>_X.f16, _Y.f32, _meta.json (same format as render_dataset)  +  <out_prefix>_idx.txt: "noteIndex loss" per kept note
 */
#include <JuceHeader.h>
#include "LearnedFeatures.h"
#include <cstdio>
#include <cstring>
#include <thread>
#include <mutex>
#include <atomic>
using namespace audiomatch;

static uint16_t toHalf (float f)
{
    uint32_t x; std::memcpy (&x, &f, 4);
    const uint32_t sign = (x >> 16) & 0x8000u; int32_t e = (int32_t) ((x >> 23) & 0xff) - 127 + 15; uint32_t m = x & 0x7fffffu;
    if (e <= 0) return (uint16_t) sign;
    if (e >= 31) return (uint16_t) (sign | 0x7bffu);
    return (uint16_t) (sign | ((uint32_t) e << 10) | (m >> 13));
}

int main (int argc, char** argv)
{
    if (argc < 6) { std::fprintf (stderr, "usage: match_notes <notes.f32> <numNotes> <samplesPerNote> <sampleRate> <out_prefix> [threads] [evals] [maxLoss] [index0]\n"); return 1; }
    const int numNotes = std::atoi (argv[2]), L = std::atoi (argv[3]); const double sr = std::atof (argv[4]); const std::string prefix = argv[5];
    int nThreads = argc > 6 ? std::atoi (argv[6]) : (int) std::thread::hardware_concurrency(); if (nThreads < 1) nThreads = 1;
    const int evals = argc > 7 ? std::atoi (argv[7]) : 300;
    const double maxLoss = argc > 8 ? std::atof (argv[8]) : 1.1;
    const int index0 = argc > 9 ? std::atoi (argv[9]) : 0;

    std::vector<float> all ((size_t) numNotes * (size_t) L);
    { FILE* f = std::fopen (argv[1], "rb"); if (f == nullptr) { std::fprintf (stderr, "cannot open input\n"); return 1; }
      const size_t got = std::fread (all.data(), 4, all.size(), f); std::fclose (f); if (got != all.size()) { std::fprintf (stderr, "input too short\n"); return 1; } }

    WavetableBank bank;
    const auto& gs = genes(); const int G = (int) gs.size(), F = learned::kFeatureSize;
    std::array<float, P_COUNT> defaults; for (int i = 0; i < P_COUNT; ++i) defaults[(size_t) i] = paramDefs[i].def;

    struct Row { bool ok = false; double loss = 0; std::vector<uint16_t> x; std::vector<float> y; };
    std::vector<Row> rows ((size_t) numNotes);
    std::atomic<int> next { 0 }, done { 0 };
    auto worker = [&]
    {
        std::vector<float> feat ((size_t) F);
        for (;;)
        {
            const int i = next.fetch_add (1); if (i >= numNotes) break;
            const Target t = analyse (&all[(size_t) i * (size_t) L], L, sr);
            if (t.usable)
            {
                Options o; o.evalsPerIsland = evals; o.threads = 1; o.seed = (std::uint32_t) (i + 1 + index0);
                const auto res = match (t, bank, o);
                double bestL = 1e9; Genome bestG;
                for (auto& c : res)
                {
                    SynthParams sp; detail::loadPatch (c.params, sp);
                    Genome g = detail::genomeOf (sp.v, c.hold);
                    Renderer R (bank, t); R.apply (defaults, g); R.render();     // does it still sound right when only the learnable settings are used?
                    const double l = R.loss();
                    if (l < bestL) { bestL = l; bestG = g; }
                }
                if (! bestG.empty() && bestL <= maxLoss)
                {
                    auto& r = rows[(size_t) i]; r.ok = true; r.loss = bestL;
                    learned::pack (t, feat.data());
                    r.x.resize ((size_t) F); for (int k = 0; k < F; ++k) r.x[(size_t) k] = toHalf (feat[(size_t) k]);
                    r.y.resize ((size_t) G); for (int k = 0; k < G; ++k) r.y[(size_t) k] = (float) bestG[(size_t) k];
                }
            }
            const int d = ++done; if (d % 20 == 0) { std::fprintf (stderr, "\r%d / %d", d, numNotes); std::fflush (stderr); }
        }
    };
    std::vector<std::thread> th; for (int t = 0; t < nThreads; ++t) th.emplace_back (worker); for (auto& t : th) t.join();

    FILE* fx = std::fopen ((prefix + "_X.f16").c_str(), "wb"); FILE* fy = std::fopen ((prefix + "_Y.f32").c_str(), "wb"); FILE* fi = std::fopen ((prefix + "_idx.txt").c_str(), "w");
    int kept = 0;
    for (int i = 0; i < numNotes; ++i) if (rows[(size_t) i].ok)
    { std::fwrite (rows[(size_t) i].x.data(), 2, (size_t) F, fx); std::fwrite (rows[(size_t) i].y.data(), 4, (size_t) G, fy); std::fprintf (fi, "%d %.3f\n", i + index0, rows[(size_t) i].loss); ++kept; }
    std::fclose (fx); std::fclose (fy); std::fclose (fi);
    juce::String meta = "{\n  \"count\": " + juce::String (kept) + ",\n  \"featureSize\": " + juce::String (F) + ",\n  \"numGenes\": " + juce::String (G) + ",\n  \"genes\": [\n";
    for (int k = 0; k < G; ++k)
    {
        const auto name = gs[(size_t) k].p >= 0 ? juce::String (paramDefs[gs[(size_t) k].p].id) : juce::String ("HOLD");
        meta << "    {\"name\": \"" << name << "\", \"choice\": " << (gs[(size_t) k].isChoice ? "true" : "false") << ", \"n\": " << gs[(size_t) k].numChoices << ", \"int\": " << (gs[(size_t) k].isInt ? "true" : "false") << "}" << (k + 1 < G ? "," : "") << "\n";
    }
    meta << "  ]\n}\n";
    juce::File ((prefix + "_meta.json")).replaceWithText (meta);
    std::fprintf (stderr, "\nkept %d good matches of %d notes\n", kept, numNotes);
    return 0;
}
