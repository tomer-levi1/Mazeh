/**
 * eval_match: does the learned guess actually help?  For N fresh random sounds (never seen in training):
 *   loss of the TRUE settings (floor), of the model's guess, and of the best factory preset (what Match starts from today).
 *   usage: eval_match <model.mzmodel> [count] [seed]
 */
#include <JuceHeader.h>
#include "LearnedMatch.h"
#include "PatchGenerator.h"
#include <cstdio>
using namespace audiomatch;
int main (int argc, char** argv)
{
    if (argc < 2) return 1;
    learned::Model model; if (! model.load (juce::File (argv[1]))) { std::fprintf (stderr, "cannot load model\n"); return 1; }
    const int N = argc > 2 ? std::atoi (argv[2]) : 150; std::mt19937 rng (argc > 3 ? std::atoi (argv[3]) : 99991);
    WavetableBank bank; const auto seeds = allSeeds();
    std::array<float, P_COUNT> base; for (int i = 0; i < P_COUNT; ++i) base[(size_t) i] = paramDefs[i].def;
    std::vector<std::array<float, P_COUNT>> seedBase;
    for (auto& s : seeds) { SynthParams sp; detail::loadPatch (s.params, sp); seedBase.push_back (sp.v); }
    std::uniform_real_distribution<double> ud (0, 1);
    double sumTrue = 0, sumModel = 0, sumSeed = 0, sumBest = 0; int n = 0, modelWins = 0;
    for (int i = 0; i < N; ++i)
    {
        SynthParams sp; detail::loadPatch (PatchGenerator::randomPatch ((std::uint32_t) rng()).params, sp);
        Genome g = detail::mutate (detail::genomeOf (sp.v, 0.3 + 0.7 * ud (rng)), 0.1, rng);
        Target fake; fake.pitched = true; fake.x.assign ((size_t) (kMaxSeconds * kSR), 0.0f); fake.seconds = kMaxSeconds; fake.midiNote = 33 + (int) (rng() % 48);
        Renderer R0 (bank, fake); R0.apply (base, g);
        const Target t = analyse (R0.render().data(), (int) R0.lastOut().size(), kSR);
        if (! t.usable) continue;
        if (! learned::pitchConsistent (t, fake.midiNote)) continue;
        learned::fixHold (g, kMaxSeconds, t);
        Renderer R (bank, t);
        R.apply (base, g); R.render(); const double lt = R.loss();
        R.apply (base, model.predict (t)); R.render(); const double lm = R.loss();
        double ls = 99; const Genome gSelf = g;    // the best factory preset, played as it is (genes of the preset itself)
        for (size_t s = 0; s < seeds.size(); ++s) { R.apply (seedBase[s], detail::genomeOf (seedBase[s], 0.7)); R.render(); ls = juce::jmin (ls, R.loss()); }
        (void) gSelf;
        sumTrue += lt; sumModel += lm; sumSeed += ls; sumBest += juce::jmin (lm, ls); if (lm < ls) ++modelWins; ++n;
    }
    if (argc > 4 && juce::String (argv[4]) == "--full")
    {
        // the real thing: the whole Match search, with and without the model's guess as an extra starting point
        double sumA = 0, sumB = 0; int m = 0, wins = 0;
        std::mt19937 r2 (4242);
        for (int i = 0; i < 24; ++i)
        {
            SynthParams sp; detail::loadPatch (PatchGenerator::randomPatch ((std::uint32_t) r2()).params, sp);
            Genome g = detail::mutate (detail::genomeOf (sp.v, 0.3 + 0.7 * ud (r2)), 0.1, r2);
            Target fake; fake.pitched = true; fake.x.assign ((size_t) (kMaxSeconds * kSR), 0.0f); fake.seconds = kMaxSeconds; fake.midiNote = 33 + (int) (r2() % 48);
            Renderer R0 (bank, fake); R0.apply (base, g);
            const Target t = analyse (R0.render().data(), (int) R0.lastOut().size(), kSR);
            if (! t.usable || ! learned::pitchConsistent (t, fake.midiNote)) continue;
            Options o; o.evalsPerIsland = 200; o.threads = 2; o.seed = 5;
            const auto a = match (t, bank, o);
            o.guess = [&] (const Target& tt) { return model.predict (tt); };
            const auto b = match (t, bank, o);
            if (a.empty() || b.empty()) continue;
            sumA += a[0].loss; sumB += b[0].loss; ++m; if (b[0].loss < a[0].loss - 1e-6) ++wins;
            std::printf ("  sound %d: search alone %.3f   search + AI guess %.3f   (best came from: %s)\n", m, a[0].loss, b[0].loss, b[0].seedName.toRawUTF8()); std::fflush (stdout);
        }
        std::printf ("FULL SEARCH over %d sounds: alone %.3f   with AI guess %.3f   (AI helps in %d)\n", m, sumA / m, sumB / m, wins);
        return 0;
    }
    std::printf ("%d held-out sounds   (loss: lower = closer; ~1 = clearly different)\n", n);
    std::printf ("  true settings (floor)        %.3f\n  model's guess                %.3f\n  best factory preset (today)  %.3f\n  best of the two              %.3f\n  guess beats best preset in   %.0f%% of sounds\n", sumTrue / n, sumModel / n, sumSeed / n, sumBest / n, 100.0 * modelWins / n);
}
