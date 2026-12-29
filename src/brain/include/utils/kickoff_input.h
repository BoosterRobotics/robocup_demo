#pragma once

#include "utils/kickoff_whistle.h"
#include <alsa/asoundlib.h>
#include <dlfcn.h>
#include <string>
#include <vector>

namespace kickoff_audio {
// The six-channel K1 array can supply DuerWen-encoded samples. Use the
// vendor decoder when installed, without a binary dependency on other hosts.
class K1Microphones {
    using Init=int(*)(void**,int);
    using Decode=int(*)(void*,short*,short*,short*,short*,short*,short*,short*,short*);
    using Close=int(*)(void*);
    void* library=nullptr;
    void* handle=nullptr;
    Decode decode=nullptr;
    Close close=nullptr;
    std::array<std::array<short,1024>,8> buffers{};
    K1Microphones() {
        library=dlopen("libduerwen_wakeup_DOA_v1.1.0_20251113.so",RTLD_NOW|RTLD_LOCAL);
        if (!library) library=dlopen("libduerwen_wakeup_DOA.so",RTLD_NOW|RTLD_LOCAL);
        if (!library) library=dlopen("/opt/booster/BoosterAudio/lib/libduerwen_wakeup_DOA.so",RTLD_NOW|RTLD_LOCAL);
        if (!library) return;
        const auto init=reinterpret_cast<Init>(dlsym(library,"Duerwen_wakeup_init"));
        decode=reinterpret_cast<Decode>(dlsym(library,"Duerwen_wakeup_three_write_data"));
        close=reinterpret_cast<Close>(dlsym(library,"Duerwen_wakeup_unit"));
        if (init && decode && close && init(&handle,0)!=0) handle=nullptr;
    }
public:
    // One capture worker per process. The vendor SDK starts a detached worker;
    // a capture retry must not unmap its code or free its context while it sleeps.
    // Keep exactly one decoder until process exit, independent of the ALSA handle.
    static K1Microphones& forProcess() {
        static auto* const decoder = new K1Microphones;
        return *decoder;
    }
    K1Microphones(const K1Microphones&)=delete;
    K1Microphones& operator=(const K1Microphones&)=delete;
    bool encoded() const { return handle!=nullptr; }
    bool process(int16_t* pcm) {
        if (!handle) return true;
        // As in AudioProvider::duerWenDecode, take channels 0..2 after
        // decoding. The voice AEC outputs (4..6) can suppress a steady whistle.
        auto& b=buffers;
        for (int i=0;i<1024;++i)
            for (int ch=0;ch<4;++ch) b[ch][i]=pcm[6*i+ch];
        if (decode(handle,b[0].data(),b[1].data(),b[2].data(),b[3].data(),
                          b[4].data(),b[5].data(),b[6].data(),b[7].data())!=0) return false;
        for (int i=0;i<1024;++i)
            for (int ch=0;ch<3;++ch) pcm[6*i+ch]=b[ch][i];
        return true;
    }
};

// Shared non-blocking capture path for Brain and the stand-alone probe.
// A successful read returns exactly one 32 ms hop, including for a decoder
// that needs two hops at once. Keep the second half until the next call.
class Input {
    using Detector=KickoffWhistleDetector;
    snd_pcm_t* input=nullptr;
    const int channels;
    K1Microphones* array=nullptr;
    std::vector<int16_t> pcm;
    int filled=0;
    bool pending=false;
    std::string device;

    int openDevice(const std::string& name) {
        device=name;
        int err=snd_pcm_open(&input,name.c_str(),SND_PCM_STREAM_CAPTURE,SND_PCM_NONBLOCK);
        if (err<0) return err;
        err=snd_pcm_set_params(input,SND_PCM_FORMAT_S16_LE,SND_PCM_ACCESS_RW_INTERLEAVED,
                               channels,Detector::rate,1,128000);
        if (err<0) { snd_pcm_close(input); input=nullptr; }
        if (err >= 0 && channels == 6) array = &K1Microphones::forProcess();
        return err;
    }
public:
    explicit Input(int count) : channels(count),pcm(Detector::window*count) {}
    ~Input() { if (input) snd_pcm_close(input); }
    Input(const Input&)=delete;
    Input& operator=(const Input&)=delete;
    int open(const std::string& name) {
        if (name!="auto") return openDevice(name);
        // The K1 audio service owns the USB array; its dsnoop endpoint
        // shares all six original channels. PulseAudio's default can be silent.
        if (channels==6 && openDevice("boosteraec_capture")==0) return 0;
        return openDevice("default");
    }
    const char* name() const { return device.c_str(); }
    bool encoded() const { return array && array->encoded(); }
    const char* mode() const { return encoded() ? "duerwen" : "pcm"; }
    // Include the partially filled block and the decoder's second hop. Drain
    // these through the decoder normally, but never vote on pre-SET audio.
    int bufferedFrames() const {
        const auto available=snd_pcm_avail(input);
        if (available<0) return static_cast<int>(available);
        return static_cast<int>(available)+filled+(pending ? Detector::hop : 0);
    }
    int read(const int16_t*& hop) {
        if (pending) {
            pending=false;
            hop=pcm.data()+Detector::hop*channels;
            return 1;
        }
        const int frames=encoded()?Detector::window:Detector::hop;
        const auto n=snd_pcm_readi(input,pcm.data()+filled*channels,frames-filled);
        if (n==-EAGAIN || n==0) return 0;
        if (n<0) return n;
        filled+=n;
        if (filled<frames) return 0;
        filled=0;
        if (array && !array->process(pcm.data())) return -EIO;
        pending=encoded();
        hop=pcm.data();
        return 1;
    }
};
} // namespace kickoff_audio
