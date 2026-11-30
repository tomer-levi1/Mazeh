/**
 * render_dataset: makes TRAINING DATA for the learned Match model, entirely from Mazeh's own engine.
 *   For every sample: pick a random sound (a "genome" = the settings the matcher is allowed to change), play one note,
 *   analyse the audio exactly like the Match feature analyses a recording, and store
 *      X = the feature vector (LearnedFeatures.h)     Y = the genome that made it.
 *   A model that learns X -> Y can then guess the settings of a recording in milliseconds (the search refines the guess).
 *
 *   usage: render_dataset <count> <out_prefix> [seed] [threads] [augment 0..1]
 *   writes: <out_prefix>_X.f16 (count x F, float16, row-major)   <out_prefix>_Y.f32 (count x G, float32)   <out_prefix>_meta.json
 */
#include <JuceHeader.h>
#include "LearnedFeatures.h"
#include "PatchGenerator.h"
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
    if (e <= 0) return (uint16_t) sign;                       // too small -> 0 (our values are 0..~1.2)
    if (e >= 31) return (uint16_t) (sign | 0x7bffu);
    return (uint16_t) (sign | ((uint32_t) e << 10) | (m >> 13));
}

int main (int argc, char** argv)
{
    if (argc < 3) { std::fprintf (stderr, "usage: render_dataset <count> <out_prefix> [seed] [threads] [augment 0..1]\n"); return 1; }
    const int count = std::atoi (argv[1]);
    const std::string prefix = argv[2];
    const std::uint32_t seed0 = argc > 3 ? (std::uint32_t) std::atoi (argv[3]) : 1;
    int nThreads = argc > 4 ? std::atoi (argv[4]) : (int) std::thread::hardware_concurrency();
    if (nThreads < 1) nThreads = 1;
    const double augmentChance = argc > 5 ? std::atof (argv[5]) : 0.0;     // share of sounds made to sound like a real recording (learned::augment)

    WavetableBank bank;
    const auto& gs = genes();
    const int G = (int) gs.size(), F = learned::kFeatureSize;
    const auto seeds = allSeeds();

    std::vector<uint16_t> X ((size_t) count * (size_t) F, 0);
    std::vector<float> Y ((size_t) count * (size_t) G, 0.0f);
    std::vector<char> ok ((size_t) count, 0);
    std::atomic<int> next { 0 }, done { 0 };

    auto worker = [&] (int tid)
    {
        std::mt19937 rng (seed0 * 7919u + (unsigned) tid * 104729u);
        std::uniform_real_distribution<double> ud (0.0, 1.0);
        Target fake; fake.pitched = true; fake.cents = 0; fake.x.assign ((size_t) (kMaxSeconds * kSR), 0.0f); fake.seconds = kMaxSeconds;
        Renderer R (bank, fake);
        std::array<float, P_COUNT> base; for (int i = 0; i < P_COUNT; ++i) base[(size_t) i] = paramDefs[i].def;
        std::vector<float> feat ((size_t) F);

        for (;;)
        {
            const int i = next.fetch_add (1);
            if (i >= count) break;
            // 1. a random sound
            Genome g;
            const double kind = ud (rng);
            auto fromPatch = [&] (const juce::var& params)
            {
                SynthParams sp; detail::loadPatch (params, sp);
                return detail::genomeOf (sp.v, 0.3 + 0.7 * ud (rng));
            };
            if (kind < 0.40)       g = fromPatch (PatchGenerator::randomPatch ((std::uint32_t) rng()).params);
            else if (kind < 0.60)  g = detail::mutate (fromPatch (PatchGenerator::randomPatch ((std::uint32_t) rng()).params), 0.05 + 0.25 * ud (rng), rng);
            else if (kind < 0.85)  { const auto& s = seeds[(size_t) (rng() % seeds.size())]; g = detail::mutate (fromPatch (s.params), 0.03 + 0.2 * ud (rng), rng); }
            else { g.assign ((size_t) G, 0.0); for (auto& v : g) v = ud (rng); }
            if (ud (rng) < 0.5) { const int extra = (int) (ud (rng) * 3); for (int k = 0; k < extra; ++k) g = detail::mutate (g, 0.15, rng); }

            // 2. play one note and listen to it like the matcher listens to a recording
            fake.midiNote = 33 + (int) (rng() % 48);                 // A1 .. G#5
            R.apply (base, g);
            std::vector<float> audio = R.render();
            double e = 0; for (float v : audio) e += (double) v * v;
            if (e / (double) audio.size() < 1.0e-8) { done++; continue; }      // silent: useless
            if (ud (rng) < augmentChance) learned::augment (audio, rng);
            const Target t = analyse (audio.data(), (int) audio.size(), kSR);
            if (! t.usable) { done++; continue; }
            if (! learned::pitchConsistent (t, fake.midiNote)) { done++; continue; }
            learned::fixHold (g, kMaxSeconds, t);
            learned::pack (t, feat.data());
            for (int k = 0; k < F; ++k) X[(size_t) i * (size_t) F + (size_t) k] = toHalf (feat[(size_t) k]);
            for (int k = 0; k < G; ++k) Y[(size_t) i * (size_t) G + (size_t) k] = (float) g[(size_t) k];
            ok[(size_t) i] = 1;
            const int d = ++done;
            if (d % 1000 == 0) { std::fprintf (stderr, "\r%d / %d", d, count); std::fflush (stderr); }
        }
    };
    std::vector<std::thread> th;
    for (int t = 0; t < nThreads; ++t) th.emplace_back (worker, t);
    for (auto& t : th) t.join();

    // 3. keep only the rows that worked
    FILE* fx = std::fopen ((prefix + "_X.f16").c_str(), "wb"); FILE* fy = std::fopen ((prefix + "_Y.f32").c_str(), "wb");
    int kept = 0;
    for (int i = 0; i < count; ++i) if (ok[(size_t) i]) { std::fwrite (&X[(size_t) i * (size_t) F], 2, (size_t) F, fx); std::fwrite (&Y[(size_t) i * (size_t) G], 4, (size_t) G, fy); ++kept; }
    std::fclose (fx); std::fclose (fy);

    juce::String meta = "{\n  \"count\": " + juce::String (kept) + ",\n  \"featureSize\": " + juce::String (F) + ",\n  \"numGenes\": " + juce::String (G) + ",\n  \"layout\": {\"melA\": [" + juce::String (learned::kFramesA) + "," + juce::String (learned::kBandsA) + "], \"melB\": [" + juce::String (learned::kFramesB) + "," + juce::String (learned::kBandsB) + "], \"env\": " + juce::String (learned::kEnv) + ", \"harm\": " + juce::String (learned::kHarm) + ", \"scalars\": " + juce::String (learned::kScalars) + "},\n  \"genes\": [\n";
    for (int k = 0; k < G; ++k)
    {
        const auto name = gs[(size_t) k].p >= 0 ? juce::String (paramDefs[gs[(size_t) k].p].id) : juce::String ("HOLD");
        meta << "    {\"name\": \"" << name << "\", \"choice\": " << (gs[(size_t) k].isChoice ? "true" : "false") << ", \"n\": " << gs[(size_t) k].numChoices << ", \"int\": " << (gs[(size_t) k].isInt ? "true" : "false") << "}" << (k + 1 < G ? "," : "") << "\n";
    }
    meta << "  ]\n}\n";
    juce::File ((prefix + "_meta.json")).replaceWithText (meta);
    std::fprintf (stderr, "\nwrote %d usable samples (of %d)\n", kept, count);
    return 0;
}
