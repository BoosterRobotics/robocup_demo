#pragma once

// Adapted from B-Human 2026 PlayBall, PassTargetEvaluator,
// PassEvaluationProvider and ExpectedGoalsProvider. Field units are metres.
// This façade keeps existing callers compatible; scoring lives in play_ball/.
#include "utils/play_ball/clearance.h"
#include "utils/play_ball/dribble.h"
#include "utils/play_ball/duel.h"
#include "utils/play_ball/pass.h"
#include "utils/play_ball/shot.h"
#include "utils/play_ball/team_colors.h"
#include <functional>

namespace bhuman_play_ball {
struct Candidate {
    int id;
    double range, value, penalty;
    Pass pass;
    const char* state;
};
struct Choice {
    int receiver=0;
    double shot=0., alternative=0., value=0.;
    bool directShotPriority=false;
    Pass pass;
    enum Action { shoot, passTo, clear, dribbleTo, waitForPass } action=shoot;
    std::vector<Candidate> candidates;
};

// PlayBall::smashOrPass uses waitShoot(-1) for KickAtGoal (which can
// clear or dribble) and waitShoot(0) to wait for a pass that isn't open yet.
struct FreeKick {
    double shootThreshold;
    int secondsLeft;
};

struct PlayBall {
    int lastReceiver=0;
    double clearBias=0.;
    DuelPassRequest duelPass;
    DuelPose duelPose;

    template<typename ClearTarget>
    Choice choose(Point ball,Point passBase,double ballRange,Field f,const std::vector<Mate>& mates,
                  const std::vector<Point>& opponents,bool goalValid,Point dribble,bool keeper,
                  const ClearTarget& clearTarget,bool allowDirect=true,
                  const std::function<PassDelivery(const Mate&)>& executable={},
                  const std::vector<Point>* passRivals=nullptr, const std::vector<PassRisk>& risks={},
                  const FreeKick* restart=nullptr) {
        const auto& rivals = passRivals ? *passRivals : opponents;
        Choice c;
        constexpr double shootThreshold=.5, riskyShootThreshold=.3, minRating=.01;
        const auto shoot=[&] {
            lastReceiver=-1;
            c.action=Choice::shoot;
            c.directShotPriority=true;
            return c;
        };
        const double penalty=.8-.7*scale(ballRange,.2,.3);
        c.shot=goalValid?goalRating(ball,f,opponents,false):0.;
        c.alternative=allowDirect?c.shot:minRating;
        if (allowDirect) {
            if (c.alternative>(restart ? restart->shootThreshold : shootThreshold)) return shoot();
            if (!restart && !keeper) {
                const double afterDribble=.5*(c.shot+goalRating(dribble,f,opponents,false))-
                    (lastReceiver>0?penalty:0.);
                c.alternative=std::max(c.alternative,afterDribble);
                if (c.alternative>shootThreshold) return shoot();
            }
        }
        if (lastReceiver>0) c.alternative-=penalty;
        c.value=c.alternative;
        // The release config uses maxSearchDepth=1: evaluate only the
        // receiver's shot (with distance), and prune by the current score.
        for (const auto& m:mates) {
            if (m.id<=0 || m.keeper || !m.available) continue;
            const double h=m.id==lastReceiver?.30:0.;
            const double range=distance(passBase,m.position);
            const double switchPenalty=lastReceiver>0 && m.id!=lastReceiver?penalty:0.;
            // PlayBall::findPassTarget applies the nominal teammate range,
            // not the physically reachable length of the eventual kick.
            if (range<3.-h || range>20.+h) {
                c.candidates.push_back({m.id,range,0.,switchPenalty,{},"range"});
                continue;
            }
            // Only open play uses K1's executable-delivery grid. For a free
            // kick PlayBall ranks the raw PassTargetEvaluator result, before
            // PassToTeammate clips and announces the executed endpoint.
            if (!restart && executable) {
                const auto delivery=executable(m);
                const auto p=delivery.target;
                const double rating=delivery.valid()?
                    passRating(ball,p,f,rivals)*delivery.race*passConfidence(ball,p,risks):0.;
                // A viable execution point is required by our transport.
                // Like PlayBall, evaluate the following shot at the mate's
                // position; a shifted pass target is not another shooter.
                const double value=delivery.valid()?rating*goalRating(m.position,f,rivals,true)*
                    opponentRating(m.position,f)-switchPenalty:0.;
                const Pass pass{p,rating,delivery.valid()};
                c.candidates.push_back({m.id,range,value,switchPenalty,pass,passRejectName(delivery.reject)});
                if (delivery.valid() && rating>=c.value && value>c.value && value>c.alternative*2.) {
                    c.value=value;
                    c.receiver=m.id;
                    c.pass=pass;
                }
                continue;
            }
            auto pass=evaluate(passBase,m.position,m.id,f,mates,rivals,restart!=nullptr);
            if (!restart && pass.free) pass.rating *= passConfidence(passBase,pass.target,risks);
            const double rating=pass.free?pass.rating:0.;
            const double value=rating<c.value?0.:rating*goalRating(m.position,f,rivals,true)*
                opponentRating(m.position,f)-switchPenalty;
            c.candidates.push_back({m.id,range,value,switchPenalty,pass,pass.free?"open":"blocked"});
            if (pass.free && rating>=c.value && value>c.value && value>c.alternative*2.) {
                c.value=value;
                c.receiver=m.id;
                c.pass=pass;
            }
        }
        if (c.receiver) {
            lastReceiver=c.receiver;
            c.action=Choice::passTo;
            return c;
        }
        // The release never sets lastPassTargetTimestamp when selecting a
        // pass. Its 1 s config therefore does not retain a rejected pass
        // during a match. Keep the per-frame decision penalty instead.
        lastReceiver=-1;
        if (allowDirect && c.alternative>=riskyShootThreshold) return c;
        const auto clearance=clearTarget();
        if (restart) {
            const bool hasFieldPlayer=std::any_of(mates.begin(),mates.end(),
                [](const Mate& m) { return m.id>0 && !m.keeper; });
            if (hasFieldPlayer && !(restart->secondsLeft < 35 && clearance.rating > c.alternative))
                c.action=Choice::waitForPass;
            else if (!allowDirect || !goalValid)
                c.action=clearance.rating>=0. ? Choice::clear : Choice::dribbleTo;
            return c;
        }
        const double clearRating=clearance.rating>=0.?clearance.rating:0.;
        if (allowDirect) {
            lastReceiver=c.value>minRating?-1:0;
            const double currentShot=goalValid?c.shot:goalRating(ball,f,opponents,false);
            if (currentShot>=clearRating+clearBias) return c;
        }
        if (c.alternative>clearRating+clearBias || clearance.rating<0.) {
            if (keeper && clearance.rating>=0.) {
                c.action=Choice::clear;
                return c;
            }
            clearBias=-.05;
            c.action=allowDirect?Choice::shoot:Choice::dribbleTo;
            return c;
        }
        clearBias=.05;
        c.action=Choice::clear;
        return c;
    }
};
}  // namespace bhuman_play_ball
