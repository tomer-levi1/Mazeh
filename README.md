# Mazeh: sound matching (code excerpt)

**Mazeh** is a free, offline wavetable synthesizer (C++ / JUCE; Windows VST3 + standalone, Linux standalone).
Website and downloads: https://mazeh.netlify.app/

This repository is a **selected excerpt** of the project: the part that listens to a recording and finds synth settings that sound like it, the training pipeline for the learned part, and the tests for it. The rest of the synth (engine, presets, UI) is not published here.

> The excerpt depends on the full engine and on JUCE, so it **does not build on its own**. It is here to be read.

## What "Match a sound" does

Input: a recording of one instrument playing one clear note. Output: three synth patches that sound like it, each with a 0-100 score.

It is **analysis by synthesis**: instead of trying to compute settings from the audio directly, it renders candidate patches through the real synth engine, measures them the same way it measured the recording, and keeps what gets closer.

1. **Analyse** (`src/AudioMatch.h`, `analyse()`): finds the note in the recording, removes hiss, estimates pitch (YIN plus sanity checks) and how long the key was probably held. Then measures:
   - a log-spectrum at two time resolutions (24 bands / 512-point FFT, and 64 bands / 2048-point FFT; 60 Hz to 14 kHz, log-spaced),
   - the loudness curve (10 ms steps, in dB),
   - the level of harmonics 1 to 24 (for pitched sounds).
2. **Compare:** loss = 0.8 x (coarse spectrum) + 1.0 x (fine spectrum) + 1.4 x (loudness curve) + 0.9 x (harmonics), each a mean difference in dB scaled by 10. The score shown is `100 x (1 - loss / 2.6)`.
3. **Search** (`match()`): renders all factory presets playing the same note at several hold times, keeps the best 12, and evolves them with small random changes to the important settings (wavetable, position, filter, envelopes, unison). Successive halving cuts them down to three islands with different seeds. The result is deterministic for a given recording.

## The learned part

Files: `src/LearnedFeatures.h`, `src/LearnedMatch.h`, `src/MatchModelLoader.h`, `tools/`.

A neural network guesses the settings of a recording in a few milliseconds. The guess is **one extra starting point** for the search above; it never replaces the search. With no model file, Match works exactly as before.

- **Input:** the same measurements as above, flattened: 8,172 numbers per sound.
- **Output:** 56 settings. Continuous settings are predicted as 0 to 1 values (sigmoid, MSE loss). Choice settings (wavetable, filter type, ...) are predicted as a probability per option (cross-entropy).
- **Network:** a fully connected network, 8,172 -> 2048 -> 1024 -> 512 -> output, trained with AdamW and a one-cycle schedule (`tools/train_match.py`).
- **Training data** (`tools/render_dataset.cpp`): made entirely by the synth itself. Pick random settings, play one note, run the same analysis used on recordings, and store (features, settings). About 60% of the examples are degraded to look like real recordings (EQ-style filtering, saturation, a small room and similar changes).
- **Real recordings** (`tools/prep_nsynth.py`, `tools/match_notes.cpp`): real recordings have no known settings, so Match itself finds the best settings it can for 2,500 NSynth notes. A result is kept only if the re-rendered sound is a good match (loss <= 1.1). About 6.5% pass, giving 164 real examples, which are weighted 8x in training.
- **Current dataset:** 272,332 examples (164 of them real). The model (about 19 million weights, 38 MB) trained for 60 epochs; the result is below.
- **Model file** (`MZM1`, documented in `LearnedMatch.h`): float16 weights, loaded by plain C++ matrix code with no runtime library. A file that does not fit the current synth (wrong number of settings) is ignored.

### Evaluation

`tools/eval_match.cpp` answers "does the guess help?" on fresh random sounds the model never saw. It reports the loss of (a) the true settings (the floor), (b) the model's guess, and (c) the best factory preset (what Match starts from without a model).

### Results (model v2)

Training: final loss 0.103; on held-out data the average error is 0.069 on the 0-1 scale and 78.9% of the choice settings (wavetable, filter type, ...) are right. It beats "always guess the average" on almost every setting (for example sustain 0.110 vs 0.359, filter type 75.8% vs 40.6% correct), and learns nothing for the two semitone-offset settings.

Does it help Match? Tested on 97 fresh sounds made by the synth itself (**not** real recordings), running the full search with and without the model's guess as one extra starting point:

| | average loss (lower is better) |
|---|---|
| search alone | 1.617 |
| search + the model's guess | 1.568 |

That is about **3% better**: the guess helped on 26 of the 97 sounds, made no difference on 57, and made 14 slightly worse. On its own, the guess is worse than simply picking the best factory preset (loss 3.3 vs 2.6 on 75 sounds), so it is only useful as one extra starting point for the search.

**What I conclude:** a small, real gain, and not yet a headline feature. The loss stopped improving at about 0.103 with training and validation error equal, so more training or a bigger network would not help. The limits are (1) the synth cannot make many real sounds (only about 6.5% of the real notes could be matched well enough to use as training data), (2) many different settings sound the same, and (3) the similarity measure was chosen by hand and has not yet been checked against human listeners. Next steps: a small set of real recordings rated by ear, then fitting the measure to those ratings.

## Tests

`tests/match_tests_excerpt.cpp` is the sound-matching section of the project's headless test suite. Examples of what it checks: a 220 Hz sine is read as MIDI note 57, a note buried in hiss and thumps is read as the same key, silence is reported as unusable with a reason, the three options are sorted and come from different starting sounds, and the same recording always gives the same answer.

## Limits (honest ones)

- It can only match what Mazeh's own engine can make. A piano or a voice comes out as a synth impression of it, not a copy.
- It is designed for single notes. Chords, drum loops and full mixes are not handled.

## License

Copyright (c) Mizeh. All rights reserved. Shared for reading and evaluation.
