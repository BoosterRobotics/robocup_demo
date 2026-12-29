#pragma once

#include <opencv2/core.hpp>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <optional>

// Spectral branch inspired by B-Human's WhistleDetector (LICENSE.bhuman).
// 16 kHz signed PCM, 64 ms Hamming window, 50% overlap. No NN dependency.
class KickoffWhistleDetector {
public:
    static constexpr int rate=16000, window=1024, hop=window/2;
    struct Frame {
        double hz=0., bandRatio=0.;
        int streak=0;
        const char* reason="warmup";
    };
    const Frame& frame() const { return last; }
    bool push(const int16_t* pcm,int stride) {
        std::copy(samples.begin()+hop,samples.end(),samples.begin());
        for (int i=0;i<hop;++i) samples[i+hop]=pcm[i*stride]/32768.f;
        if (!primed) { primed=true; return false; }
        std::array<float,window> tapered;
        static const auto weights=[] {
            std::array<float,window> w;
            for (int i=0;i<window;++i) w[i]=.54-.46*std::cos(2.*CV_PI*i/(window-1));
            return w;
        }();
        for (int i=0;i<window;++i) tapered[i]=samples[i]*weights[i];
        cv::Mat spectrum;
        cv::dft(cv::Mat(window,1,CV_32F,tapered.data()),spectrum,cv::DFT_COMPLEX_OUTPUT);
        const auto power=[&](int i) {
            const auto& bin=spectrum.at<cv::Vec2f>(i,0);
            return bin.dot(bin);
        };
        int peak=0;
        double total=0., maximum=0.;
        for (int i=16;i<window/2;++i) {
            const auto value=power(i);
            total+=value;
            if (value>maximum) { maximum=value; peak=i; }
        }
        const double hz=peak*double(rate)/window;
        double band=0.;
        const bool inBand=hz>=2500. && hz<=3700.;
        if (inBand && maximum>.12) {
            for (int i=peak-5;i<=peak+5;++i) band+=power(i);
        }
        // Reject broad noise, transients and unrelated successive peaks.
        if (band<=.35*total || maximum<.06*total) consecutive=0;
        else consecutive=std::abs(peak-lastPeak)<=12 ? consecutive+1 : 1;
        lastPeak=peak;
        last={hz,total>0. ? band/total : 0.,consecutive,
              maximum<=.12 ? "weak" : !inBand ? "frequency" : !consecutive ? "noise" :
              consecutive<3 ? "short" : "hit"};
        return consecutive>=3;
    }
private:
    std::array<float,window> samples{};
    Frame last;
    bool primed=false;
    int consecutive=0,lastPeak=-1;
};

// One decision per hop. Reference channels must never count towards a vote.
class KickoffWhistleVote {
public:
    explicit KickoffWhistleVote(int channels) : microphones(std::min(channels,3)) {}
    const int microphones;
    std::array<KickoffWhistleDetector,3> detectors{};
    int votes=0;
    bool silent=false;
    static int activeMicrophones(const int16_t* pcm,int stride) {
        int active=0;
        for (int i=0;i<std::min(stride,3);++i) {
            for (int n=0;n<KickoffWhistleDetector::hop;++n) {
                if (pcm[n*stride+i]) { ++active; break; }
            }
        }
        return active;
    }
    bool push(const int16_t* pcm,int stride) {
        votes=0;
        silent=activeMicrophones(pcm,stride)==0;
        for (int i=0;i<microphones;++i)
            if (detectors[i].push(pcm+i,stride)) ++votes;
        return votes>microphones/2;
    }
};

// Capture stays live across referee states. Only an eligible SET owns a
// detector window, and no samples or votes carry over to the next SET.
class KickoffWhistleStream {
    const int channels;
    unsigned epoch=0;
    int buffered=0;
    std::optional<KickoffWhistleVote> vote;
public:
    explicit KickoffWhistleStream(int count) : channels(count) {}
    unsigned currentEpoch() const { return epoch; }
    void setEpoch(unsigned next,int queuedFrames) {
        epoch=next;
        buffered=queuedFrames;
        if (epoch) vote.emplace(channels);
        else vote.reset();
    }
    bool push(const int16_t* pcm) {
        if (!vote) return false;
        if (buffered>0) {
            buffered-=KickoffWhistleDetector::hop;
            return false;
        }
        return vote->push(pcm,channels);
    }
};
