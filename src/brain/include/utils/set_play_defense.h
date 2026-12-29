#pragma once

#include "utils/set_play.h"

namespace set_play {
// Side-neutral positions until a real placement can select the mirrored
// template. Reuse the normal assignment and its reduced-roster priorities.
inline Layout searchLayout(Kind kind,const Pitch& p) {
    using formation::Role;
    if (kind==Kind::goalKick)
        return {{{{0.,0.},Role::midfielder,0},{{-.5*p.x,p.boxY},Role::defender,1},
                 {{p.penX-.60,0.},Role::forward,2},{{-p.penX,-p.boxY},Role::defender,3}},1};
    if (kind==Kind::corner)
        return {{{{-p.penX,p.boxY},Role::defender,0},{{-p.penX,-p.boxY},Role::defender,1},
                 {{-p.mark,0.},Role::defender,2},{{-p.circle,0.},Role::midfielder,3}},1};
    return layout(Kind::none,false,{},p);
}

struct SearchPose {
    Point home;
    std::optional<Point> look;
    double heading;
};

inline SearchPose searchPose(Kind kind,const Pitch& p,const formation::Assignment& roles,
                             int slot,Point robot,double elapsed) {
    // The goalkeeper stays centred and uses the ordinary camera search.
    if (slot<0) return {{-p.boxX-.15,0.},std::nullopt,0.};
    const auto& job=roles.slots[slot];
    const Point home=job.home;
    if (!placedRestart(kind)) return {home,std::nullopt,0.};

    // Split the touchlines by depth. Central players sweep opposite sides
    // without swapping walking targets. A lone player checks both sides.
    const double phase=std::fmod(elapsed,4.)<2. ? 1. : -1.;
    double side=home.y<0. ? -1. : 1.;
    if (roles.indices.size()==1 || std::abs(home.y)<.01)
        side=job.role==formation::Role::forward ? -phase : phase;
    const Point look=kind==Kind::throwIn ? Point{home.x,side*p.y} : placementCorner(kind,p,side);
    const double bearing=pass_plan::faceBall(robot,look,0.);
    // Keep the body facing the play when the head alone can reach the point.
    const double heading=bearing-std::clamp(bearing,-.85,.85);
    return {home,look,heading};
}
} // namespace set_play
