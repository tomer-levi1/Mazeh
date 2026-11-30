#pragma once
#include <JuceHeader.h>
#include "AudioMatch.h"
#include "LearnedMatch.h"
#include <memory>

//==============================================================================
/** The learned "AI guess" (optional). If a file called match.mzmodel sits beside the app / inside the plug-in bundle / in the settings folder,
    it is loaded once (on the matcher's thread, so the interface never waits) and its guess becomes one more starting point for the search.
    No file, or a file that does not fit this version of the synth = nothing changes, the search works as before. */
namespace matchmodel
{
    inline juce::File find()
    {
        const auto exeDir = juce::File::getSpecialLocation (juce::File::currentExecutableFile).getParentDirectory();
        const juce::File candidates[] = {
            exeDir.getChildFile ("match.mzmodel"),
            exeDir.getParentDirectory().getChildFile ("Resources").getChildFile ("match.mzmodel"),          // plug-in bundle: Contents/Resources
            juce::File::getSpecialLocation (juce::File::userApplicationDataDirectory).getChildFile ("NewProjectSynth").getChildFile ("match.mzmodel") };
        for (const auto& f : candidates) if (f.existsAsFile()) return f;
        return {};
    }

    /** The loaded model, or nullptr. Thread-safe; the (big) file is read only the first time. */
    inline const learned::Model* get()
    {
        static const std::unique_ptr<learned::Model> model = []() -> std::unique_ptr<learned::Model>
        {
            const auto f = find();
            if (f == juce::File()) return nullptr;
            auto m = std::make_unique<learned::Model>();
            if (m->load (f) && m->isLoaded()) return m;
            return nullptr;
        }();
        return model.get();
    }
}

