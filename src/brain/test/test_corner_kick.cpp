#include "utils/set_play_decision.h"
#include <cstdlib>
#include <iostream>

namespace {
using namespace bhuman_play_ball;
using set_play::Kind;
const Field field{7.,4.5,2.6,1.,3.,1.5,2.1,.05,.55,.05,3.};

void require(bool ok,const char* why) {
    if (!ok) { std::cerr<<why<<'\n'; std::exit(EXIT_FAILURE); }
}

set_play::Decision select(Point ball,const std::vector<Mate>& mates,int previous=0,
                          const set_play::RestartObstacles& scene={},int remaining=42) {
    auto blockers=scene.opponents;
    for (const auto& body:scene.bodies) blockers.push_back(body.position);
    const auto clearTarget=[&]{return freeKickClear(ball,field,mates,blockers,.25,true);};
    for (const auto& mate:mates) blockers.push_back(mate.position);
    return set_play::decide(Kind::corner,ball,.52,field,mates,scene,blockers,previous,nullptr,false,remaining,clearTarget);
}

void replay(double side) {
    // The taker changed token 84 to 86 despite still aiming for #3.
    // In either case no matching reply was available at the kick.
    const Point ball{6.98,side*4.48}, receiver{6.,side*.375};
    const Point waiting{ball.x,ball.y+side*.50}, sway{ball.x,ball.y+side*.45};
    require(set_play::waitingPoseReached(waiting,waiting,ball,0.,false,Kind::corner) &&
            set_play::waitingPoseReached(sway,waiting,ball,0.,true,Kind::corner) &&
            !set_play::waitingPoseReached(sway,waiting,ball,0.,false,Kind::corner) &&
            set_play::waitingPoseReached(sway,waiting,ball,0.,true,Kind::throwIn),
            "sway during a free-kick scan does not restart the wait or bypass initial staging");
    const std::vector<Mate> mates{{1,{-6.,0.},true},{3,receiver,false}};
    const auto plan=select(ball,mates,3);
    const auto& c=plan.choice;
    require(c.action==Choice::passTo && c.receiver==3 && distance(c.pass.target,receiver)<1e-6 &&
            c.pass.target.x<ball.x && !plan.immediate(),"aim for a cutback to the named field player");
    require(!set_play::finishWait(3,c.pass.rating,2.65,8.,34) &&
             set_play::finishWait(3,c.pass.rating,2.71,8.,34) &&
            !set_play::finishWait(3,.1,2.71,8.,34),
            "use target quality after the sweep, independent of an absent or stale reply");
    const auto length=plan.passLength(ball,{.49,0.},receiver);
    require(length && std::abs(*length-3.*distance(ball,receiver))<1e-6 &&
            kick_distance::nativeSpeedForLength(*length)>2.5,"commit native direct-pass strength");
    set_play::RestartObstacles scene;
    scene.bodies.push_back({receiver,.34,0.,3});
    require(select(ball,mates,3,scene).choice.receiver==3,"do not block the identified receiver");
    scene.bodies.push_back({polar(ball,.6,bearing(ball,receiver)),.34,0.,0});
    const auto blocked=select(ball,mates,3,scene);
    require(!blocked.choice.receiver && blocked.choice.action==Choice::waitForPass &&
            !blocked.passLength(ball,{.49,0.},receiver),
            "a body closing both sectors beats the previous receiver's decision bonus");
    require(set_play::finishWait(0,0.,2.71,8.,34) &&
            !set_play::finishWait(0,0.,2.6,8.,34),
            "abort a still-empty pass request after the minimum wait");
    const auto nearLine=select(ball,{{5,{6.36,side*.23},false}});
    require(nearLine.choice.receiver==5 && nearLine.choice.pass.target.x<=field.x-.8 &&
            std::fmod(nearLine.choice.pass.target.x*8.,1.)==0.,
            "the advertised endpoint is on the radio grid and retains the field inset");

    const Point outside{7.01,side*4.50};
    const auto silent=select(outside,{{1,{-6.,0.},true}});
    require(silent.choice.action==Choice::clear && silent.immediate() && !silent.choice.receiver,
            "only a keeper left: take the open clearance instead of advancing along the goal line");
    const Point wide{2.,side*4.47};
    const auto poor=select(ball,{{5,wide,false}});
    require(poor.choice.receiver==5 && !poor.passLength(ball,{.49,0.},wide),
            "a low combined score cannot force a cross just because time ran out");
}
} // namespace

int main() {
    replay(-1.);
    replay(1.);
}
