#pragma once
#include "utils/bhuman_play_ball.h"
#include "utils/set_play.h"
#include "utils/set_play_model.h"

namespace set_play {
// B-Human 2026 PlayBall, PassTargetEvaluator and PassToTeammate (LICENSE.bhuman).
// Every own free kick uses the same sector search. The referee's restart
// kind determines whether shooting is legal, independently of the formation.
struct Decision {
    bhuman_play_ball::Choice choice;
    bhuman_play_ball::Kick shot;
    bool immediate() const {
        return choice.action != bhuman_play_ball::Choice::passTo &&
               choice.action != bhuman_play_ball::Choice::waitForPass;
    }
    std::optional<double> passLength(Point ball,Point relativeBall,Point receiver) const {
        if (!choice.receiver || !choice.pass.free || choice.pass.combinedRating<.10) return std::nullopt;
        return pass_plan::nativePassKickLength(ball,relativeBall,choice.pass.target,receiver);
    }
};

template<typename Clearance>
Decision decide(Kind kind, Point ball, double ballRange, bhuman_play_ball::Field field,
                const std::vector<bhuman_play_ball::Mate>& mates, const RestartObstacles& scene,
                const std::vector<Point>& shotBlockers, int previous, const Point* oldShot,
                bool strong, int secondsLeft, const Clearance& clearance, bool allowGoalKickShot=false) {
    using namespace bhuman_play_ball;
    Decision result;
    const bool direct=directAllowed(kind,allowGoalKickShot);
    if (direct) {
        std::vector<Obstacle> blockers;
        blockers.reserve(shotBlockers.size());
        for (const auto p : shotBlockers) blockers.push_back({p});
        result.shot=shot(ball,field,blockers,!oldShot || strong,oldShot,true);
    }
    PlayBall scorer;
    scorer.lastReceiver=previous;
    const FreeKick restart{kind==Kind::goalKick || kind==Kind::direct ? .20 : .50,secondsLeft};
    auto actors=mates;
    // Unidentified bodies block the sector wheel. A matched teammate already
    // has a model, and must not block a pass addressed to that player.
    for (const auto& body : scene.bodies)
        if (!body.teammate)
            actors.push_back({0,body.position,false,false});
    result.choice=scorer.choose(ball,ball,ballRange,field,actors,scene.opponents,result.shot.rating>0.,
        {},false,clearance,direct,{},nullptr,{},&restart);
    if (result.choice.receiver) {
        auto& pass=result.choice.pass;
        // Both robots use the same endpoint. Round the 0.8 m field inset
        // inward on the radio's 1/8 m grid. PassToTeammate re-rates this
        // point for waiting, retaining the evaluator's original combined score.
        const auto coordinate=[](double value,double half) {
            const double limit=std::floor((half-.8)*8.)/8.;
            return team_play::coordinate(std::clamp(value,-limit,limit))/8.;
        };
        pass.target={coordinate(pass.target.x,field.x),coordinate(pass.target.y,field.y)};
        pass.rating=passRating(ball,pass.target,field,scene.opponents);
    }
    return result;
}

// GoToBallWaitAndKick's initial sweep counts toward the minimum. Player
// zero means no pass opened: leave the wait for ClearBall / DribbleToGoal.
inline bool finishWait(int receiver,double rating,double wait,double elapsed,int remaining) {
    return wait>=Scan::minWait && (!receiver || rating>waitRating(elapsed,remaining));
}
} // namespace set_play
