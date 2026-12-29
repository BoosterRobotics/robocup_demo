#include "utils/play_ball/pass_search.h"
#include <iostream>
#include <random>
#include <string_view>

namespace {
using namespace bhuman_play_ball;

bool same(const PassDelivery& a, const PassDelivery& b) {
    return a.target.x == b.target.x && a.target.y == b.target.y && a.length == b.length &&
        a.speed == b.speed && a.race == b.race && a.reject == b.reject && a.range == b.range &&
        a.mateTime == b.mateTime && a.ballTime == b.ballTime && a.exitMargin == b.exitMargin &&
        a.blocker.x == b.blocker.x && a.blocker.y == b.blocker.y &&
        std::string_view(a.blockerKind) == b.blockerKind && a.rivalTime == b.rivalTime;
}
}

int main() {
    // Run in bursts, destroying all caller-owned inputs after each search.
    // A blocked exit can finish before the helper has even been scheduled.
    std::mt19937 random(1234);
    std::uniform_real_distribution<double> x(-6.8,6.8), y(-4.4,4.4);
    const Field field{7.,4.5,2.6,.6,3.,.75};
    unsigned accepted=0, rejected=0;
    for (int run=0;run<12;++run) {
        PassSearchWorker worker;
        if (run) worker.start(); // Also exercise the disabled, synchronous path.
        for (int frame=0;frame<300;++frame) {
            const bool restart=frame%3==0, quick=!restart && frame%2;
            const Point ball{x(random),y(random)};
            const bool deep=restart && ball.x< -4.;
            const Mate mate{2,{x(random),y(random)},false};
            const std::vector<Mate> mates{mate,{3,{x(random),y(random)},false}};
            std::vector<Point> rivals;
            std::vector<Obstacle> blockers;
            for (int i=0;i<frame%9;++i) {
                rivals.push_back({x(random),y(random)});
                blockers.push_back({rivals.back()});
            }
            if (frame%5==0) blockers.push_back({polar(ball,.12,bearing(ball,mate.position)),.5});
            const std::vector<PassRisk> risks{{{x(random),y(random)},.35}};
            const Point* old=frame%4==0?&mate.position:nullptr;
            const double decay=frame%7<3?.95:.30;
            const auto expected=searchDelivery(ball,mate,field,mates,rivals,blockers,decay,quick,deep,old,2.4,restart,risks);
            const auto actual=worker.search(ball,mate,field,mates,rivals,blockers,decay,quick,deep,old,2.4,restart,risks);
            if (!same(actual,expected)) {
                std::cerr << "pass search mismatch at run " << run << " frame " << frame << '\n';
                return 1;
            }
            if (actual.valid()) ++accepted;
            else ++rejected;
        }
    }
    std::cout << "Serial/parallel matches: " << accepted << " accepted, " << rejected << " rejected\n";
    return accepted && rejected ? 0 : 1;
}
