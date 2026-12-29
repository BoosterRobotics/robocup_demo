#include "kickoff_audio.h"
#include "brain.h"

#ifdef BRAIN_ALSA_CAPTURE
#include "utils/kickoff_input.h"
#include <thread>
#endif

void runKickoffAudio(Brain& brain,const std::atomic<bool>& stopping) {
    const auto device=brain.get_parameter("strategy.kickoff_whistle.device").as_string();
    if (device.empty() || !brain.get_parameter("strategy.kickoff_whistle.enable").as_bool() ||
        brain.get_parameter("simulation.use_simulated_carpet").as_bool()) return;
#ifdef BRAIN_ALSA_CAPTURE
    using namespace std::chrono_literals;
    using Detector=KickoffWhistleDetector;
    const int channels=brain.get_parameter("strategy.kickoff_whistle.channels").as_int();
    if (channels<1 || channels>6) {
        RCLCPP_WARN(brain.get_logger(),"kickoff_whistle.channels must be 1..6; using external events only");
        return;
    }
    while (!stopping) {
        kickoff_audio::Input input(channels);
        RCLCPP_INFO_THROTTLE(brain.get_logger(),*brain.get_clock(),5000,
            "kickoff audio opening device=%s channels=%d",device.c_str(),channels);
        int err=input.open(device);
        if (err>=0) {
            KickoffWhistleStream stream(channels);
            const int microphones=std::min(channels,3);
            bool ready=false;
            int quietSamples=0;
            auto lastRead=std::chrono::steady_clock::now();
            while (!stopping) {
                const auto epoch=brain.kickoffWhistleEpoch();
                if (epoch!=stream.currentEpoch()) {
                    const int queued=epoch ? input.bufferedFrames() : 0;
                    if (queued<0) { err=queued; break; }
                    stream.setEpoch(epoch,queued);
                    if (epoch) {
                        RCLCPP_INFO(brain.get_logger(),
                            "team_kickoff listening device=%s channels=%d input=%s epoch=%u",
                            input.name(),channels,input.mode(),epoch);
                    }
                }
                const int16_t* pcm=nullptr;
                err=input.read(pcm);
                if (err<0) break;
                if (!err) {
                    if (std::chrono::steady_clock::now()-lastRead>2s) { err=-ETIMEDOUT; break; }
                    std::this_thread::sleep_for(5ms);
                    continue;
                }
                lastRead=std::chrono::steady_clock::now();
                const int active=KickoffWhistleVote::activeMicrophones(pcm,channels);
                if (active>microphones/2) {
                    if (!ready) {
                        RCLCPP_INFO(brain.get_logger(),
                            "kickoff audio ready device=%s channels=%d input=%s active_mics=%d/%d",
                            input.name(),channels,input.mode(),active,microphones);
                    }
                    ready=true;
                    quietSamples=0;
                } else if ((quietSamples+=Detector::hop)>=Detector::rate) {
                    RCLCPP_WARN_THROTTLE(brain.get_logger(),*brain.get_clock(),5000,
                        "kickoff audio %s: insufficient microphone input for 1s (active_mics=%d/%d); check with whistle_test",
                        input.name(),active,microphones);
                    ready=false;
                    quietSamples=0;
                }
                if (stream.push(pcm)) brain.kickoffWhistle(epoch);
            }
        }
        if (err<0) {
            RCLCPP_WARN_THROTTLE(brain.get_logger(),*brain.get_clock(),5000,
                "kickoff audio %s: %s; /whistle_detected and referee PLAY still available",
                input.name(),snd_strerror(err));
            std::this_thread::sleep_for(250ms);
        }
    }
#else
    RCLCPP_WARN(brain.get_logger(),"Built without ALSA; kickoff whistle uses /whistle_detected only");
#endif
}
