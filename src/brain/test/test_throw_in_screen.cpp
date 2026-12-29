#include "utils/set_play.h"
#include <cstdlib>
#include <iostream>

namespace {
using team_play::Point;
using team_play::distance;
const set_play::Pitch pitch{7.,4.5,4.,2.5,6.,2.,5.5,1.3,1.5};
const bhuman_play_ball::Field field{7.,4.5,2.6,1.,3.,1.5};
void require(bool ok,const char* message) {
    if (!ok) {std::cerr<<message<<'\n';std::exit(1);}
}

void checkSide(double sign) {
    // Opponent restarts at -2.75, +/-4.50 in the first recorded half.
    // The recipient stays around the middle, free for a first-time shot.
    const Point ball{-2.75,sign*4.5}, receiver{-3.2,-sign*.44};
    formation::Assignment roles;
    roles.slots=set_play::layout(set_play::Kind::throwIn,false,ball,pitch).slots;
    if (sign<0.) for (auto& s:roles.slots) s.home.y=-s.home.y;
    roles.indices={0,1,2,3};
    const auto cell=formation::voronoi(roles,0,{field.x,field.y});
    const auto home=roles.slots[0].home;
    const auto noOne=std::vector<Point>{};
    const auto mark=formation::throwInScreen(home,cell,ball,field,{receiver},noOne);
    require(formation::contains(cell,mark) && distance(mark,receiver)<.7 &&
        std::abs(distance(ball,receiver)-distance(ball,mark)-distance(mark,receiver))<.001,
        "cover the incoming pass in our own cell, before the receiver");
    auto support=[&](const std::vector<Point>* visible) {
        const Point robot{-1.2,-sign*.75};
        formation::SupportState state;
        formation::Support result;
        for (int i=0;i<80;++i)
            result=formation::support(state,roles,0,robot,0.,ball,true,field,noOne,{receiver},
                i*.02,3,robot,false,0.,visible);
        return result;
    };
    const std::vector<Point> visible{receiver};
    require(distance(support(&visible).position,mark)<.35 && support(&visible).walk,
        "the central support role must actually walk to the defensive side of the pass");
    require(distance(support(&noOne).position,home)<.35,
        "without confirmed opponents keep the central home instead of seeking an attacking pass");
    require(distance(formation::throwInScreen(home,cell,ball,field,{ball,{6.,1.},
        {NAN,0.},receiver},{receiver}),home)<.01,
        "ignore the taker, a far forward, a bad observation and a receiver already marked");
    const set_play::DefenseArea legal(set_play::Kind::throwIn,ball,pitch);
    require(legal.legal(legal.route(home,mark)), "the actual restart route retains the legal stand-off");
}

}

int main() {checkSide(1.);checkSide(-1.);}
