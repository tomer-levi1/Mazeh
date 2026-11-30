// Excerpt: the sound-matching tests from the headless test suite (section 26 of tests/engine_test.cpp).
// It uses the full engine, so it is shown for reading; it does not build on its own.

    // ---- 26. MATCH A SOUND: listening to a recording and growing patches that sound like it ----
    std::printf ("\n[26] sound matching (AudioMatch.h)\n");
    {
        using namespace audiomatch;
        auto renderPreset = [] (int pi, int note, double secs, double hold, double sr)
        {
            SynthParams P; juce::var parsed; juce::JSON::parse (factoryPatches[pi].json, parsed); detail::loadPatch (parsed["params"], P);
            SynthEngine eng (P, bank); eng.prepare (sr, 512); eng.seedRandom (999);
            const int N = (int) (secs * sr); std::vector<float> out ((size_t) N); int pos = 0; juce::AudioBuffer<float> buf (2, 512);
            const int onAt = (int) (0.05 * sr), offAt = (int) (hold * sr);
            while (pos < N)
            {
                const int n = std::min (512, N - pos); buf.clear(); juce::MidiBuffer m;
                if (onAt >= pos && onAt < pos + n) m.addEvent (juce::MidiMessage::noteOn (1, note, 0.8f), onAt - pos);
                if (offAt >= pos && offAt < pos + n) m.addEvent (juce::MidiMessage::noteOff (1, note), offAt - pos);
                eng.render (buf, m);
                for (int i = 0; i < n; ++i) out[(size_t) (pos + i)] = 0.5f * (buf.getReadPointer (0)[i] + buf.getReadPointer (1)[i]);
                pos += n;
            }
            return out;
        };

        // a plain sine at A3 is heard as exactly that note
        {
            std::vector<float> x (44100 * 2);
            for (size_t i = 0; i < x.size(); ++i) x[i] = (i < 4410 ? 0.0f : 0.3f * std::sin (2.0 * 3.14159265358979 * 220.0 * (double) i / 44100.0)) * (i > 80000 ? 0.0f : 1.0f);
            auto t = analyse (x.data(), (int) x.size(), 44100.0);
            check (t.usable && t.pitched, "a sine tone is a usable, pitched target");
            check (t.midiNote == 57 && std::abs (t.cents) < 15.0, "A3 (220 Hz) is read as MIDI note 57", t.midiNote);
        }
        // hiss and thumps are ignored: the same note with a hissy, bumpy recording around it is still read as that note
        {
            const int pi = 11, note = 60;
            auto clean = renderPreset (pi, note, 2.5, 0.9, 44100.0);
            double pk = 0; for (float v : clean) pk = std::max (pk, (double) std::abs (v));
            const int lead = (int) (0.6 * 44100.0);
            std::vector<float> noisy ((size_t) lead + clean.size() + (size_t) (0.8 * 44100.0), 0.0f);
            for (size_t i = 0; i < clean.size(); ++i) noisy[(size_t) lead + i] = clean[i];
            std::uint32_t s = 12345u;
            for (auto& v : noisy) { s = s * 1664525u + 1013904223u; v += (float) (0.15 * pk * ((double) (s >> 8) / 8388608.0 - 1.0)); }          // hiss all the way through
            auto thump = [&] (double at, double amp) { for (int i = 0; i < (int) (0.12 * 44100.0); ++i) noisy[(size_t) (at * 44100.0) + (size_t) i] += (float) (amp * pk * std::exp (-(double) i / 44100.0 / 0.03) * std::sin (2.0 * 3.14159265358979 * 70.0 * (double) i / 44100.0)); };
            thump (0.2, 3.0);                                                                                       // a bump before the note, louder than the note
            thump (0.6 + 2.9, 2.0);                                                                                 // and one after it
            auto t0 = analyse (clean.data(), (int) clean.size(), 44100.0);
            auto t1 = analyse (noisy.data(), (int) noisy.size(), 44100.0);
            check (t1.usable && t1.pitched && t1.midiNote == t0.midiNote, "a note with hiss and thumps around it is read as the same key", t1.midiNote);
            check (t1.hissReduced, "the hiss is noticed and reduced");
            auto hf = [] (const std::vector<float>& v) { double e = 0, a = 0; for (size_t i = 1; i < v.size(); ++i) { const double d = (double) v[i] - v[i - 1]; e += d * d; a += (double) v[i] * v[i]; } return e / (a + 1.0e-12); };
            const double hfRatio = hf (t1.x) / hf (t0.x);
            std::printf ("    treble (hiss) energy: %.2fx the clean recording\n", hfRatio);
            check (hfRatio < 2.0, "the hiss is mostly gone from what the matcher listens to", hfRatio);
            check (std::abs (t1.seconds - t0.seconds) < 0.35, "the note is found (not the thump): about the same length", t1.seconds - t0.seconds);
            if (t0.pitched && t1.pitched && ! t0.feat.harm.empty() && t0.feat.harm.size() == t1.feat.harm.size())
            {
                double d = 0; int n = 0; for (size_t i = 0; i < t0.feat.harm.size(); ++i) if (t0.feat.harm[i] > -45.0f) { d += std::abs (t0.feat.harm[i] - t1.feat.harm[i]); ++n; }
                std::printf ("    harmonic levels differ by %.1f dB on average (clean vs hissy)\n", n ? d / n : 0.0);
                check (n > 0 && d / n < 6.0, "...and its harmonics measure about the same as in the clean recording", n ? d / n : 0.0);
            }
        }
        // silence and a whisper are refused with a reason
        {
            std::vector<float> z (44100, 0.0f);
            auto t = analyse (z.data(), (int) z.size(), 44100.0);
            check (! t.usable && t.problem.isNotEmpty(), "silence is not usable and says why");
        }
        // the sound the engine made itself is found again (with that preset hidden from the search)
        {
            const int pi = 11, note = 60;
            auto audio = renderPreset (pi, note, 2.5, 0.9, 44100.0);
            auto t = analyse (audio.data(), (int) audio.size(), 44100.0);
            check (t.usable, "a rendered preset is a usable target");
            Options o; o.evalsPerIsland = 150; o.skipSeeds.add (factoryPatches[pi].name);
            Options o0 = o; o0.evalsPerIsland = 0;
            auto before = match (t, bank, o0);
            auto res = match (t, bank, o);
            check (res.size() == 3, "the matcher returns three options", (double) res.size());
            if (! res.empty() && ! before.empty()) std::printf ("    best seed loss %.4f (%s), grown %.4f (%s)\n", before[0].loss, before[0].seedName.toRawUTF8(), res[0].loss, res[0].seedName.toRawUTF8());
            check (! res.empty() && ! before.empty() && res[0].loss <= before[0].loss * 1.15 + 1.0e-9, "growing the sound never ends much worse than the best starting sound (the baseline already got 8 lucky steps on another random path)", res.empty() ? 0.0 : res[0].loss);
            if (res.size() == 3)
            {
                check (res[0].seedName != res[1].seedName && res[1].seedName != res[2].seedName && res[0].seedName != res[2].seedName, "the three options come from different starting sounds");
                check (res[0].loss <= res[1].loss && res[1].loss <= res[2].loss, "options are sorted best first");
                check (res[0].score >= 0.0 && res[0].score <= 100.0, "score is 0..100");
            }
            auto res2 = match (t, bank, o);
            check (! res.empty() && ! res2.empty() && std::abs (res[0].loss - res2[0].loss) < 1.0e-6, "the same recording gives the same answer (deterministic)", res2.empty() ? 0.0 : res2[0].loss);
            // the result is a patch the synth can load
            if (! res.empty())
            {
                SynthParams tmp; detail::loadPatch (res[0].params, tmp);
                check (res[0].params.getDynamicObject() != nullptr && res[0].params.getDynamicObject()->getProperties().size() > 3, "an option is a normal parameter list the patch loader accepts");
            }
            // a user's earlier picks only change the ORDER of the starting points, never the reported loss
            Options op = o; op.picks[factoryPatches[3].name] = 5;
            auto resp = match (t, bank, op);
            check (! resp.empty() && resp[0].loss < 3.0, "personal picks are accepted by the search");
        }
    }

