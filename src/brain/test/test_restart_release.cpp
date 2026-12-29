#include "utils/restart_release.h"
#include "utils/kickoff_whistle.h"
#include <iostream>
#include <random>
#include <stdexcept>

namespace {
void check(bool condition,const char* why) {
    if (!condition) throw std::runtime_error(why);
}

void testSound() {
    using Detector=KickoffWhistleDetector;
    std::mt19937 noise(50);
    const auto detect=[&](int frequency,int duration) {
        Detector detector;
        std::array<int16_t,Detector::hop*6> pcm{};
        bool result=false;
        for (int frame=0;frame<12;++frame) {
            for (int i=0;i<Detector::hop;++i) {
                const int n=frame*Detector::hop+i;
                pcm[i*6+1]=(frame<duration ? 2400.*std::sin(2.*CV_PI*frequency*n/Detector::rate) : 0.)+
                    int(noise()%600)-300;
            }
            result|=detector.push(pcm.data()+1,6);
        }
        return result;
    };
    check(detect(3120,7),"sustained whistle in the microphone channel");
    check(!detect(3000,1) && !detect(1600,10) && !detect(0,0) && !detect(4500,10),
          "ignore brief tones, speech-band tones, broadband noise and high tones");

    KickoffWhistleVote vote(6);
    std::array<int16_t,Detector::hop*6> pcm{};
    for (int frame=0;frame<16;++frame) {
        for (int i=0;i<Detector::hop;++i) {
            const auto tone=int16_t(4000.*std::sin(2.*CV_PI*3100*(frame*Detector::hop+i)/Detector::rate));
            for (int ch=0;ch<6;++ch)
                pcm[6*i+ch]=(ch>=3 || (ch==0 && frame>=4) || (ch==2 && frame>=10)) ? tone : 0;
        }
        const bool heard=vote.push(pcm.data(),6);
        check(vote.silent==(frame<4),"reference channels are not microphones");
        if (frame<10) check(!heard,"one microphone cannot release SET");
        if (frame==9) check(vote.votes==1,"report a lone microphone");
        if (frame==15) check(heard && vote.votes==2,"two simultaneous microphone votes");
    }
}

void testWhistleGate() {
    restart_release::OpeningWhistle gate;
    using State=restart_release::OpeningWhistle::State;
    auto set=[&](bool allowed,bool own,bool normal=true) {
        return gate.referee(State::set,true,normal,allowed,own);
    };
    check(!gate.hear() && !set(false,true) && !gate.hear(),"STOP / penalty");
    check(!set(true,true,false) && !gate.hear(),"not a centre kick");
    check(!set(true,true) && gate.hear() && !gate.hear() && set(true,true),"one whistle across repeated SET");
    check(!set(false,true) && !gate.hear() && !set(true,false),"STOP and side changes revoke PLAY");
    check(gate.hear() && set(true,false),"opponent whistle starts waiting for movement");
    gate.referee(State::play,true,true,true,false);
    check(!gate.hear(),"official PLAY closes the listening window");
    check(!set(true,true,false) && !gate.hear(),"set plays after PLAY still ignore whistles");
    check(!set(false,true) && !gate.hear(),"penalized player cannot hear a restart");
    check(!set(true,true) && gate.hear(),"centre SET after a goal works even if READY was missed");
    const auto previous=gate.epoch;
    gate.referee(State::set,false,true,true,true);
    check(gate.epoch!=previous && gate.hear(),"a half change clears an anticipated PLAY");
}

void testWarmWhistleCapture() {
    using State=restart_release::OpeningWhistle::State;
    using Detector=KickoffWhistleDetector;
    restart_release::OpeningWhistle gate;
    KickoffWhistleStream stream(6);
    std::array<int16_t,Detector::hop*6> pcm{};
    for (int n=0;n<Detector::hop;++n)
        pcm[n*6+4]=int16_t(4000.*std::sin(2.*CV_PI*3125*n/Detector::rate));
    check(KickoffWhistleVote::activeMicrophones(pcm.data(),6)==0,"reference audio is not microphone input");
    for (int n=0;n<Detector::hop;++n)
        pcm[n*6]=pcm[n*6+2]=pcm[n*6+4];
    check(KickoffWhistleVote::activeMicrophones(pcm.data(),6)==2,"two live microphones before SET");
    auto state=[&](State raw,int queued=0,bool own=true) {
        gate.referee(raw,true,true,true,own);
        const unsigned epoch=gate.listening ? gate.epoch : 0;
        if (epoch!=stream.currentEpoch()) stream.setEpoch(epoch,queued);
    };
    auto reject=[&](int hops) {
        while (hops-->0) check(!stream.push(pcm.data()),"unexpected whistle outside a fresh SET window");
    };
    state(State::initial);
    reject(8);
    state(State::ready);
    reject(8);
    state(State::set,Detector::hop*4+1);
    reject(5); // discard even a hop that straddles the SET boundary
    reject(3); // warmup and two consecutive hits, still too early
    state(State::ready);
    state(State::set);
    reject(3); // a cancelled SET must not leave votes behind
    state(State::set);
    check(stream.push(pcm.data()) && gate.hear(),"fresh whistle releases SET across repeated referee packets");
    state(State::set);
    reject(8);
    state(State::play);
    reject(8);
    // Cover both consecutive kickoffs for the same team and changes of side.
    for (bool own : {true,true,false,false,true}) {
        const auto previous=gate.epoch;
        state(State::ready,0,own);
        reject(8);
        state(State::set,0,own);
        check(gate.epoch==previous+1 && gate.own==own,"new listening window after every goal");
        reject(3);
        state(State::set,0,own);
        check(stream.push(pcm.data()) && gate.hear(),"post-goal whistle releases either side");
        state(State::set,0,own);
        check(gate.anticipated && gate.epoch==previous+1,"repeated SET cannot rearm a released kickoff");
        reject(8);
        state(State::play,0,own);
        reject(8);
    }
    state(State::finished);
    reject(8);
}

void testMovement() {
    using namespace restart_release;
    Movement track;
    for (int i=0;i<30;++i)
        check(!track.observe(.1*i,.1*i,{3.+.01*(i%2),0.},{},3.-.05*i,false,3.,1.5),
              "changing robot range with a stationary odometry ball is not a kick");
    check(!track.observe(3.,2.9,{1.,0.},{-3.,0.},1.,false,0.,1.5),"duplicate observation");
    check(!track.observe(3.,3.,{1.,0.},{-3.,0.},1.,false,0.,1.5),"one bad depth frame");
    check(!track.observe(3.1,3.1,{3.,0.},{},3.,false,0.,1.5),"return from bad depth");
    track={};
    check(!track.observe(1.,.1,{},{},.8,true,0.,1.5),"stale close ball");
    for (int i=0;i<5;++i)
        check(track.observe(1.+i*.1,1.+i*.1,{2.,0.},{},3.,true,2.,1.5)==(i==4),
              "centre-circle release needs five independent observations");
    track={};
    check(track.observe(1.,1.,{},{},.8,true,.5,1.5),"close centre kick");
    for (bool centre : {false,true}) {
        track={};
        for (int i=0;i<3;++i) {
            const double t=1.+.05*i;
            check(track.observe(t,t,{3.-.12*i,.6},{-2.4,0.},3.,centre,.12*i,1.5)==(i==2),
                  "a coherent fast pass is detected before the median window fills");
        }
        track={};
        for (int i=0;i<6;++i) {
            const double x=i<3?2.:1.55;
            check(track.observe(.1*i,.1*i,{x,0.},{},x,centre,0.,1.5)==(i==5),
                  "slower displacement with unavailable velocity uses median positions");
        }
    }
}

void testLateralBlock() {
    const active_player::Field pitch{7.,4.5,2.,2.,1.,1.};
    active_player::Agent me;
    me.position={0.,0.};
    me.ball={{2.,-.25},{-2.,1.},.03,true,false};
    const auto incoming=active_player::fieldIntercept(me,.30,pitch);
    const auto& hit=incoming.motionCrossing;
    check(hit.valid && std::abs(hit.atAxis.x)<1e-6 && std::abs(hit.atAxis.y-.75)<1e-6 &&
          hit.intercept.x>.1,"block a diagonal pass at current depth, not at the nearest point");
    me.ball.age=.3;
    check(!active_player::fieldIntercept(me,.30,pitch,incoming).motionCrossing.valid,
          "stale ball must not continue a block");
    me.ball.age=.03;
    me.ball.velocity={0.,0.};
    check(!active_player::fieldIntercept(me,.30,pitch,incoming).motionCrossing.valid,
          "stationary ball must not continue a block");
}

void testOpponentPermission() {
    using namespace restart_release;
    Opponent centre;
    centre.enter(Kind::none,true,1.);
    centre.ballMoved();
    centre.enter(Kind::none,true,1.1);
    check(!centre.waiting() && !centre.interceptOnly(),"centre kick still releases on movement");

    for (auto kind : {Kind::goalKick,Kind::throwIn,Kind::corner,Kind::direct,Kind::indirect}) {
        Opponent phase;
        phase.enter(kind,false,2.);
        phase.ballMoved();
        check(phase.waiting() && !phase.interceptOnly(),"STOP cannot enable an intercept");
        phase.enter(kind,true,3.);
        // A step in measured range can fool the median without a moving ball.
        for (int i=0;i<6;++i) {
            const double t=3.+i*.11, x=i<3?3.:2.;
            if (phase.movement.observe(t,t,{x,0.},{},x,false,0.,1.5)) phase.ballMoved();
        }
        check(phase.interceptOnly() && phase.waiting(),"depth jump must not authorize a chase or kick");
        check(!phase.blockThisFrame(true,false,false,false) && phase.blockThisFrame(false,false,false,false),
              "a depth jump without a crossing leaves coordinated defence running, legacy still holds");
        check(phase.blockThisFrame(true,true,false,false) && !phase.blockThisFrame(true,true,true,false) &&
              phase.blockThisFrame(true,true,true,true),"only a goal threat may take over the keeper");
        check(!phase.blockThisFrame(true,false,false,false) && phase.waiting(),
              "resume formation on the first frame without a crossing, still no chase or kick");
        phase.enter(kind,true,18.);
        check(phase.waiting() && phase.interceptOnly(),"repeated packets and elapsed time cannot free the ball");
        check(phase.awaitingFreeTeam(true,14) && !phase.awaitingFreeTeam(true,255) &&
              !phase.awaitingFreeTeam(false,14),"partial v20 release versus legacy end of restart");
        phase.ballFree();
        check(!phase.waiting() && !phase.interceptOnly(),"BALL_FREE immediately restores normal play");
        phase.enter(kind,true,19.);
        check(phase.waiting() && !phase.interceptOnly(),"same kind, new restart");
        phase.ballMoved();
        phase.enter(kind,false,20.);
        phase.enter(kind,true,21.);
        check(phase.waiting() && !phase.interceptOnly(),"STOP resets prior movement evidence");
        phase.ballFree();
        check(!phase.waiting() && !phase.interceptOnly(),"referee may release without visual evidence");
    }
}
}

int main() {
    testSound();
    testWhistleGate();
    testWarmWhistleCapture();
    testMovement();
    testLateralBlock();
    testOpponentPermission();
    std::cout<<"restart release checks passed\n";
}
