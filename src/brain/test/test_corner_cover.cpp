#include "utils/set_play.h"
#include <cstdlib>
#include <iostream>

namespace {
using team_play::Point;
using team_play::distance;
const set_play::Pitch pitch{7.,4.5,4.,2.5,6.,2.,5.5,1.3,1.5};
void require(bool ok,const char* msg) {
    if (!ok) {std::cerr<<msg<<'\n';std::exit(EXIT_FAILURE);}
}

void defend(double side) {
    const Point anchor{-7.,side*4.5};
    const auto layout=set_play::layout(set_play::Kind::corner,false,anchor,pitch);
    const std::vector<Point> reds{anchor,{-3.98,side*3.09},{-3.53,side*.88}};
    for (int wall=2;wall<=5;++wall) {
        std::vector<team_play::Player> blues{
            {2,{-6.04,side*2.63},-1,0.}, {3,{.96,-side*.71},-1,0.},
            {4,{-4.14,-side*1.01},-1,0.}, {5,{-3.11,side*.57},-1,0.}};
        set_play::reserveCornerWall(blues,wall);
        auto roles=formation::assign(blues,layout.slots,side<0.);
        auto slots=roles.indices;
        std::sort(slots.begin(),slots.end());
        require(slots==std::vector<int>({0,1,2}),"any wall shirt leaves three different cover roles");
        std::vector<Point> aims;
        for (int slot:slots) {
            const auto aim=set_play::cornerCover(roles,slot,anchor,pitch,reds);
            const auto home=roles.slots[slot].home;
            const auto empty=set_play::cornerCover(roles,slot,anchor,pitch,{{NAN,1.},{5.,0.},anchor});
            require(distance(empty,home)<1e-6,"no fresh receiver: hold our own zone");
            require(aim.x<0. && set_play::DefenseArea(set_play::Kind::corner,anchor,pitch).legal(aim),
                    "all committed cover stays goal-side and beyond the restart stand-off");
            if (slot==0 || slot==1) {
                const auto receiver=slot==1?reds[1]:reds[2];
                require(distance(aim,receiver)<distance(home,receiver) &&
                        distance(aim,anchor)<distance(receiver,anchor),
                        "cover the incoming side of the receiver assigned to this zone");
            } else require(distance(aim,home)<1e-6,"other two markers cannot empty the far post");
            aims.push_back(aim);
        }
        require(distance(aims[0],aims[1])>.9,"central and near-side jobs stay distinct");
        blues.pop_back();
        roles=formation::assign(blues,layout.slots,side<0.);
        slots=roles.indices; std::sort(slots.begin(),slots.end());
        require(slots==std::vector<int>({0,1}),"if penalized keep central cutback and near-side outlet");
    }
    const Point moving{-6.2,side*4.25}, v{2.5,-side*.75};
    require(set_play::cornerBallLeaving(anchor,moving,v,.07,pitch) &&
            !set_play::cornerBallLeaving(anchor,moving,v,.4,pitch) &&
            !set_play::cornerBallLeaving(anchor,{-6.98,side*4.45},v,.08,pitch) &&
            !set_play::cornerBallLeaving(anchor,moving,{-v.x,-v.y},.06,pitch) &&
            !set_play::cornerBallLeaving(anchor,moving,{NAN,v.y},.06,pitch),
            "look along a fresh outgoing pass, not stale vision, placement jitter, or backwards motion");

    // Rendered corner: after BALL_FREE the taker is no longer a restart
    // opponent, but his receiver is still in shooting range until 584.745.
    set_play::CornerSecondBall second;
    const Point mark{-4.,side*.59};
    second.observe(0,mark,581.35);
    second.release(581.45);
    require(second.pending(581.70,true,{-5.24,side*2.96},-pitch.penX,pitch.y) &&
        second.pending(584.74,true,{-3.79,side*1.55},-pitch.penX,pitch.y) &&
        distance(second.mark,mark)<.001,"preserve the near receiver's mark until the shot");
    require(!second.pending(584.78,false,{},-pitch.penX,pitch.y),
        "no fresh local or shared ball: never command an old cover target");
    require(!second.pending(584.88,true,{-2.96,side*1.24},-pitch.penX,pitch.y) &&
        !second.pending(584.90,true,moving,-pitch.penX,pitch.y),
        "clearance out of danger ends the phase, even if another ball returns");
    for (int role : {1,2,3,-1}) {
        set_play::CornerSecondBall candidate;
        candidate.observe(role,mark,10.);
        candidate.release(10.3);
        require(candidate.pending(10.4,true,moving,-pitch.penX,pitch.y)==(role==1),
            "other field roles keep their normal open-play positioning");
        require(!candidate.pending(14.,true,moving,-pitch.penX,pitch.y),
            "support switches back to open play when even a stationary second ball times out");
    }
    second.observe(0,mark,13.);
    second.release(14.); // lost ball before release
    require(!second.pending(14.1,true,moving,-pitch.penX,pitch.y),"ignore stale corner flight");
    second.observe(0,mark,15.);
    second.release(15.2);
    require(!second.pending(12.,true,moving,-pitch.penX,pitch.y),"clock rollback expires the delivery");
}
}
int main(){defend(1.);defend(-1.);}
