#include "utils/set_play_defense.h"
#include <iostream>
#include <set>
#include <stdexcept>

namespace {
using namespace set_play;
constexpr Pitch pitch{7.,4.5,4.,3.,6.,2.,4.9,1.3,1.5};

void check(bool result,const char* why) {
    if (!result) throw std::runtime_error(why);
}

void missingGoalKick() {
    // 2026-12-27 14:57, first GET_READY field poses. #5 was penalized.
    constexpr double deg=3.141592653589793/180.;
    const team_play::Player keeper{1,{-6.10,-.98},-1,-41.09*deg};
    const std::vector<team_play::Player> field{
        {2,{-4.01,.34},-1,-53.98*deg},{3,{-1.49,-1.65},-1,8.06*deg},{4,{2.18,.12},-1,-154.97*deg}};
    const auto kind=Kind::goalKick;
    const DefenseArea area(kind,{},pitch,false);
    const auto roles=formation::assign(field,searchLayout(kind,pitch).slots,false);
    check(roles.indices==std::vector<int>({1,0,2}),"back, centre and forward must all be occupied");
    const auto plan=[&](const team_play::Player& player,int slot,double elapsed) {
        const auto search=searchPose(kind,pitch,roles,slot,player.pose,elapsed);
        const auto to=area.route(player.pose,search.home);
        check(area.legal(to) && area.segment(player.pose,to),"the assignment must have a legal first segment");
        const double c=std::cos(player.yaw),s=std::sin(player.yaw);
        const double x=to.x-player.pose.x,y=to.y-player.pose.y;
        const auto walk=pass_plan::focusWalk(c*x+s*y,-s*x+c*y,team_play::angle(search.heading-player.yaw),
            pass_plan::WalkIntent::restart,pass_plan::kK1WalkLimits);
        check(std::hypot(walk.vx,walk.vy)>.05,"no anchor: each displaced player must get a walking command");
        return search;
    };
    const auto guard=plan(keeper,-1,.2);
    check(guard.home.x<-pitch.boxX && guard.home.y==0.,"keeper must return to the middle of the goal");
    const auto back=plan(field[0],roles.indices[0],.2);
    const auto mid=plan(field[1],roles.indices[1],.2);
    const auto front=plan(field[2],roles.indices[2],.2);
    const auto next=plan(field[2],roles.indices[2],2.2);
    check(back.home.x<0. && mid.home.x==0. && front.home.x>0. && front.home.x<area.front,
        "the search must keep depth outside the box");
    check(mid.look && front.look && next.look && mid.look->y==-front.look->y &&
        std::abs(front.look->y)==pitch.boxY && front.look->x==pitch.boxX &&
        next.look->y==-front.look->y && distance(front.home,next.home)==0.,
        "check both corners without chasing a candidate or switching walking targets");
    check(!placedBall(kind,{5.,-2.},pitch,false,631.736,633.684) &&
          !placedBall(kind,{-2.42,.82},pitch,false,637.051,634.186) &&
          !placedBall(kind,{1.65,3.55},pitch,false,644.534,634.186),
          "the pre-STOP ball and the two out-of-region detections cannot set the wall");
}

void routesAndRosters() {
    for (Kind kind:{Kind::goalKick,Kind::corner,Kind::throwIn,Kind::direct,Kind::indirect}) {
        const DefenseArea area(kind,{},pitch,false);
        std::vector<team_play::Player> players;
        for (int n=1;n<=4;++n) {
            players.push_back({n+1,{-1.,n-2.5}});
            const auto roles=formation::assign(players,searchLayout(kind,pitch).slots,false);
            check(int(std::set<int>(roles.indices.begin(),roles.indices.end()).size())==n,
                "each available shirt must have a distinct assignment");
            for (int slot:roles.indices) {
                const auto pose=searchPose(kind,pitch,roles,slot,{},.2);
                const auto to=area.route({},pose.home);
                check(area.legal(to) && area.segment({},to),"safe unconfirmed defence target");
                check(bool(pose.look)==placedRestart(kind),"unmarked free kicks must keep normal camera search");
                if (kind==Kind::corner)
                    check(pose.look->x==-pitch.x && std::abs(pose.look->y)==pitch.y,"search our corner flags");
                if (kind==Kind::throwIn)
                    check(std::abs(pose.look->y)==pitch.y,"search touchlines by zone");
            }
        }
    }
    for (double side:{1.,-1.}) {
        const DefenseArea goal(Kind::goalKick,{},pitch,false);
        const Point from{5.,side*.5};
        const Point exit=goal.route(from,{3.4,0.});
        check(goal.inBox(from) && goal.legal(exit) && goal.segment(from,exit),"exit the box before placement");
        const Point trapped{6.4,side*1.7};
        const auto via=goal.route(trapped,{0.,0.});
        const auto outside=goal.route(via,{0.,0.});
        check(distance(via,trapped)>.1 && goal.segment(trapped,via) && goal.segment(via,outside) &&
            goal.legal(outside),"when behind the spot, sidestep without approaching it, then leave the box");
        check(!goal.legal({6.,side*3.3}) && !goal.segment({4.,side*3.3},{6.,side*3.3}),
            "guard both goal-kick candidates including the strip outside the box");
        const DefenseArea corner(Kind::corner,{},pitch,false);
        check(!corner.legal({-6.,side*4.}),"protect both unconfirmed corner spots");
        const DefenseArea line(Kind::throwIn,{},pitch,false);
        check(!line.legal({0.,side*4.}) && !line.segment({0.,side*3.},{0.,side*3.5}) &&
            line.legal(line.route({1.,side*4.},{1.,side*4.})),"withdraw from either possible touchline");
    }
    DefenseArea freeKick(Kind::direct,{},pitch,false);
    check(freeKick.legal({}),"no artificial exclusion circle at midfield");
    freeKick.avoidObservation({0.,0.});
    check(!freeKick.segment({-2.,0.},{2.,0.}),"an unconfirmed sighting can already protect the walking path");
}

void confirmPlacement() {
    PlacementConfirmation filter;
    check(!filter.observe({5.96,-1.93},1.) && !filter.observe({5.96,-1.93},1.) &&
          !filter.observe({5.96,1.93},1.10) && !filter.observe({5.96,1.93},1.7) &&
          filter.observe({6.,1.95},1.78),"reject replayed frames, side jumps and stale samples");
    const auto wall=wallTarget(Kind::goalKick,{5.96,-1.93},pitch);
    check(distance(wall,{2.81,-1.37})<.02,"confirmed placement restores the 3.2 m wall");
}
}

int main() {
    missingGoalKick();
    routesAndRosters();
    confirmPlacement();
    std::cout<<"Opponent restart defence checks passed\n";
}
