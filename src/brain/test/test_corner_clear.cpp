#include "utils/play_ball/clearance.h"
#include <cstdlib>
#include <iostream>
#include <string_view>

namespace {
using namespace bhuman_play_ball;
const Field field{7.,4.5,2.6,1.,3.,1.5,2.1,.05,.55,.05,3.};

void require(bool ok,const char* message) {
    if (!ok) { std::cerr<<message<<'\n'; std::exit(EXIT_FAILURE); }
}

void checkRollout(Point ball,const Kick& kick,double decay) {
    const double speed=kick_distance::nativeSpeedForLength(kick.length,kick.strong);
    require(kick.rating>0. && std::string_view(kick.action)=="clear" && !kick.receiver && !kick.strong &&
            inside(kick.target,field) && kick.target.x<ball.x &&
            std::abs(speed*speed/(2.*decay)-distance(ball,kick.target))<1e-6,
            "execute the rated in-field stopping point even without a receiver");
}

void recordedCorner(Point ball) {
    for (double decay:{.25,.95,1.6}) {
        const auto kick=freeKickClear(ball,field,{}, {},decay,true);
        const auto other=freeKickClear({ball.x,-ball.y},field,{}, {},decay,true);
        checkRollout(ball,kick,decay);
        checkRollout({ball.x,-ball.y},other,decay);
        require(kick.target.x>field.x-field.penaltyLength && kick.target.x<field.x-.5 &&
                std::abs(kick.target.y)<field.penaltyHalfWidth &&
                distance(kick.target,{other.target.x,-other.target.y})<1e-6,
                "both corner flags have a cutback into the box, not an end-line dribble");
    }
    const auto free=freeKickClear(ball,field,{}, {},.25,true);
    const double heading=bearing(ball,free.target);
    const auto body=polar(ball,1.5,heading);
    const auto diverted=freeKickClear(ball,field,{}, {body},.25,true,heading,.8);
    const auto unavailable=freeKickClear(ball,field,{{3,body,false,false}}, {},.25,true);
    checkRollout(ball,diverted,.25);
    checkRollout(ball,unavailable,.25);
    require(edgeDistance(ball,diverted.target,body)>.47 && edgeDistance(ball,unavailable.target,body)>.445,
            "an opponent or rejected receiver closes even the incumbent delivery lane");
    const auto wall=polar(ball,.68,135.*degree);
    require(freeKickClear(ball,field,{}, {wall},.25,true).rating<0.,
            "when the whole in-field sector is blocked do not force a cross");
    require(freeKickClear(ball,field,{}, {},3.,true).rating<0.,
            "no reachable kick in the native range search must not become a saturated kick");
}
} // namespace

int main() {
    // ClearTargetProvider erases the far goal as well on indirect kicks.
    for (double side : {-1.,1.}) {
        for (const auto origin : {Point{-6.,side*2.},Point{2.,side*4.5},Point{0.,0.}}) {
            const auto kick=freeKickClear(origin,field,{}, {},.25,false);
            const auto ray=bearing(origin,kick.target);
            const auto goalLineY=origin.y+(field.x-origin.x)*std::tan(ray);
            require(kick.rating>0. && inside(kick.target,field) && kick.target.x>origin.x &&
                    std::abs(goalLineY)>field.goalWidth*.5+field.postRadius+.095+.50,
                    "a receiver-less indirect restart must clear outside the expanded goal mouth");
        }
    }
    // Blue 4, 17:35:25 and 17:36:47. The second estimate is just over the line.
    recordedCorner({6.98,-4.48});
    recordedCorner({7.01,-4.50});
    const Point ball{6.98,-4.48}, mate{5.,-1.5}, rival{4.,.5};
    const auto marked=freeKickClear(ball,field,{{3,mate,false,false}},{rival},.25,true);
    const auto supported=freeKickClear(ball,field,{{3,mate,false,true}},{rival},.25,true);
    checkRollout(ball,supported,.25);
    require(distance(marked.target,mate)>distance(marked.target,rival) &&
            distance(supported.target,mate)<distance(supported.target,rival),
            "among open endpoints prefer space our available teammate reaches first");
    const auto held=freeKickClear(ball,field,{}, {},.25,true,105.*degree,1.);
    require(std::abs(bearing(ball,held.target)-105.*degree)<5.*degree,
            "retain a still-playable direction across equal-value sectors");
}
