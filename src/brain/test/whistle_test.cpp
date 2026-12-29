// Stand-alone probe: no ROS node, referee input or motion commands.
#include "utils/kickoff_input.h"
#include <chrono>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <memory>
#include <thread>

namespace {
using Detector=KickoffWhistleDetector;
using Clock=std::chrono::steady_clock;
constexpr auto usage=
    "whistle_test [--device auto|NAME] [--channels 1..6] [--seconds 1..600] [--record FILE]\n"
    "whistle_test --replay FILE [--channels 1..6]\n"
    "Add --verbose for every 32 ms hop. FILE: decoded interleaved S16_LE, 16000 Hz,\n"
    "first min(3, channels) microphones only. Defaults: auto, 6 channels, 15 s.\n";

int number(const std::string& s,int limit) {
    size_t used=0;
    const int n=std::stoi(s,&used);
    if (used!=s.size() || n<1 || n>limit) throw std::invalid_argument(s);
    return n;
}

void report(const KickoffWhistleVote& vote,const int16_t* pcm,int stride,int samples,bool onset) {
    std::printf("%6.3fs %s votes=%d/%d",double(samples)/Detector::rate,
                onset?"WHISTLE":"       ",vote.votes,vote.microphones);
    for (int i=0;i<vote.microphones;++i) {
        const auto& frame=vote.detectors[i].frame();
        double sum=0.;
        for (int n=0;n<Detector::hop;++n) {
            const double v=pcm[n*stride+i];
            sum+=v*v;
        }
        std::printf("  mic%d rms=%.1f %.0fHz band=%.0f%% streak=%d %s",i+1,
                    std::sqrt(sum/Detector::hop),frame.hz,100.*frame.bandRatio,frame.streak,frame.reason);
    }
    std::puts(vote.silent?" ZERO":"");
    std::fflush(stdout);
}
}

int main(int argc,char** argv) try {
    std::string device="auto",record,replay;
    int channels=6,seconds=15;
    bool verbose=false;
    for (int i=1;i<argc;++i) {
        const std::string key=argv[i];
        if (key=="--help" || key=="-h") { std::cout<<usage; return 0; }
        if (key=="--verbose") { verbose=true; continue; }
        if (++i>=argc || !argv[i][0]) throw std::invalid_argument(key);
        if (key=="--device") device=argv[i];
        else if (key=="--channels") channels=number(argv[i],6);
        else if (key=="--seconds") seconds=number(argv[i],600);
        else if (key=="--record") record=argv[i];
        else if (key=="--replay") replay=argv[i];
        else throw std::invalid_argument(key);
    }
    if (!replay.empty() && !record.empty()) throw std::invalid_argument("record + replay");
    KickoffWhistleVote vote(channels);
    const int stride=replay.empty()?channels:vote.microphones;
    std::array<int16_t,Detector::hop*3> packed{};
    const int bytes=Detector::hop*vote.microphones*sizeof(int16_t);
    std::ifstream file;
    std::ofstream output;
    std::unique_ptr<kickoff_audio::Input> input;
    if (replay.empty()) {
        input=std::make_unique<kickoff_audio::Input>(channels);
        const int err=input->open(device);
        if (err<0) {
            std::cerr<<input->name()<<": "<<snd_strerror(err)<<"; check arecord -L\n";
            return 2;
        }
        if (!record.empty()) {
            output.open(record,std::ios::binary);
            if (!output) throw std::runtime_error("cannot write "+record);
        }
        std::cout<<"device="<<input->name()<<" channels="<<channels<<" input="<<input->mode()
                 <<" seconds="<<seconds<<std::endl;
    } else {
        file.open(replay,std::ios::binary);
        if (!file) throw std::runtime_error("cannot read "+replay);
        std::cout<<"replay="<<replay<<" microphones="<<stride<<std::endl;
    }

    int samples=0,events=0,mostVotes=0,zeroHops=0;
    bool active=false;
    auto lastRead=Clock::now();
    while (!input || samples<seconds*Detector::rate) {
        const int16_t* pcm=nullptr;
        if (input) {
            const int rc=input->read(pcm);
            if (rc<0) throw std::runtime_error(snd_strerror(rc));
            if (!rc) {
                if (Clock::now()-lastRead>std::chrono::seconds(2))
                    throw std::runtime_error("no samples for 2 s");
                std::this_thread::sleep_for(std::chrono::milliseconds(5));
                continue;
            }
            lastRead=Clock::now();
            if (output.is_open()) {
                for (int i=0;i<Detector::hop;++i)
                    std::copy_n(pcm+i*stride,vote.microphones,packed.data()+i*vote.microphones);
                output.write(reinterpret_cast<const char*>(packed.data()),bytes);
                if (!output) throw std::runtime_error("recording failed");
            }
        } else {
            if (!file.read(reinterpret_cast<char*>(packed.data()),bytes)) {
                if (!file.eof() || file.gcount()) throw std::runtime_error("incomplete PCM block");
                break;
            }
            pcm=packed.data();
        }
        samples+=Detector::hop;
        const bool hit=vote.push(pcm,stride);
        const bool onset=hit && !active;
        events+=onset;
        zeroHops+=vote.silent;
        mostVotes=std::max(mostVotes,vote.votes);
        if (verbose || onset || (samples/Detector::hop)%8==0 || (vote.votes>0 && !hit))
            report(vote,pcm,stride,samples,onset);
        active=hit;
    }
    if (!samples) throw std::runtime_error("empty input");
    if (output.is_open()) {
        output.close();
        if (!output) throw std::runtime_error("recording failed");
    }
    const bool zero=zeroHops==samples/Detector::hop;
    std::printf("summary samples=%d zero_hops=%d/%d max_votes=%d/%d events=%d %s\n",samples,
                zeroHops,samples/Detector::hop,mostVotes,vote.microphones,events,
                zero?"ALL_ZERO":events?"DETECTED":"NO_WHISTLE");
    return zero?3:events?0:1;
} catch (const std::invalid_argument& e) {
    std::cerr<<"invalid option or value: "<<e.what()<<'\n'<<usage;
    return 2;
} catch (const std::exception& e) {
    std::cerr<<"whistle_test: "<<e.what()<<'\n';
    return 2;
}
