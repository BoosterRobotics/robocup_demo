#include "brain_team_play_detail.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <iterator>
#include <string_view>

using brain_team_play_detail::point;

namespace {
team_play::Point trackPosition(const Pose2D& odom, const Pose2D& fieldPose, team_play::Point track) {
    const auto relative = field_localization::relative({odom.x, odom.y, odom.theta}, {track.x, track.y, 0.});
    const auto field = field_localization::compose({fieldPose.x, fieldPose.y, fieldPose.theta}, relative);
    return {field.x(), field.y()};
}
}  // namespace

bool Brain::hasTeammatePoseEstimate(int id) const {
    return id > 0 && id <= HL_MAX_NUM_PLAYERS && teammatePoseFilters_[id].estimate().valid;
}

team_play::Point Brain::teammatePosePosition(int id, team_play::Point fallback) const {
    return hasTeammatePoseEstimate(id) ? teammatePoseFilters_[id].estimate().position : fallback;
}

void Brain::updateTeammatePoseEstimates(const std::vector<int>& peers) {
    auto& d = *data;
    std::vector<teammate_pose::Teammate> teammates;
    teammates.reserve(peers.size());
    std::array<bool, HL_MAX_NUM_PLAYERS + 1> tracked{};
    const bool ownFreeKick = d.restartPlan && set_play::isFreeKick(d.restartKind) &&
        tree->getEntry<bool>("gc_is_sub_state_kickoff_side");
    const double now = ownFreeKick ? restartClock() : 0.;
    // GlobalTeammatesTracker uses the active GC roster. The normal role
    // election drops silent peers after 5 s; don't revive them for voting.
    std::vector<int> freeKickRoster;
    if (ownFreeKick) {
        const int count = std::clamp(config->numOfPlayers, 1, HL_MAX_NUM_PLAYERS);
        for (int i = 0; i < count; ++i)
            if (d.penalty[i] == PENALTY_NONE && (d.tmStatus[i].isAlive || restart_.players[i+1].valid()))
                freeKickRoster.push_back(i);
    }
    for (const int index : ownFreeKick ? freeKickRoster : peers) {
        if (index < 0 || index >= HL_MAX_NUM_PLAYERS) continue;
        const auto& status = d.tmStatus[index];
        const double age = teamReportAge(status);
        const int id = index + 1;
        if (id == config->playerId || !status.coordination.poseValid || age < 0.) continue;
        if (ownFreeKick) {
            if (!status.trustedSourceTime) continue;
            auto& model = restart_.players[id];
            const auto key = (uint64_t{status.radioSequence.session} << 32) | status.poseSequence;
            if (!model.canTrackFreeKick(key, age, now, restart_.placementEpoch, status.isAlive, status.intent))
                continue;
            auto walk = status.coordination.walk;
            const auto pose = point(status.robotPoseToField);
            if (walk.speed < 0.) {
                // Some reports have no destination. Bound the extrapolation to the
                // previous half-second displacement instead of drifting forever.
                const auto v = status.walkingVelocity;
                walk = {{pose.x + .5*v.x, pose.y + .5*v.y}, std::hypot(v.x, v.y)};
            }
            model.update(key, pose, walk, age, status.coordination.poorLocalization ? 1.44 : .09, ownFreeKick);
            if (!model.valid()) continue;
            tracked[id] = true;
            teammates.push_back({id, model.position, model.variance(), age, true, id == d.activeGoaliePlayerId});
            continue;
        }
        if (age > 2.3 || !team_play::upright(status.intent)) continue;
        tracked[id] = true;
        auto radioPosition = status.trackedPosition;
        if (status.trustedSourceTime && status.coordination.walk.speed >= 0. &&
            !status.coordination.restart && d.restartKind == set_play::Kind::none) {
            radioPosition = team_world::predict(point(status.robotPoseToField), status.coordination.walk, age);
        } else {
            radioPosition.x += std::min(age,.5) * status.walkingVelocity.x;
            radioPosition.y += std::min(age,.5) * status.walkingVelocity.y;
        }
        const double radioSigma = (status.coordination.poorLocalization ? 1.2 : status.trustedSourceTime ? .30 : .52) + .42 * age;
        const double radioVariance = radioSigma * radioSigma;
        const auto communicationKey = status.modernRadio ?
            (uint64_t{status.radioSequence.session} << 32) | status.poseSequence :
            static_cast<uint32_t>(status.communicationSequence);
        teammatePoseFilters_[id].updateCommunication(communicationKey,radioPosition,radioVariance,age);
        const bool openingReceiver = d.kickoffTaker == config->playerId && openingPass_.receiver == id &&
            !openingPass_.requestedAfter && !openingPass_.completed &&
            (openingKickoff_.playing() || openingKickoff_.preparing(
                tree->getEntry<bool>("gc_is_kickoff_side")));
        teammates.push_back({id,radioPosition,radioVariance,age,true,
            id == d.activeGoaliePlayerId,
            openingReceiver,openingPass_.nominal});
    }
    for (int id = 1; id <= HL_MAX_NUM_PLAYERS; ++id) {
        if (!tracked[id] || ownFreeKick) teammatePoseFilters_[id].reset();
        if (!tracked[id] || !ownFreeKick) restart_.players[id].clear();
    }
    if (ownFreeKick) {
        for (auto& track : visualTracks_) track.teammateMatchFresh = false;
        updatePassIdentities(teammates);
        return;
    }

    const auto& odom = d.robotPoseToOdom;
    const auto& fieldPose = d.robotPoseToField;
    std::vector<teammate_pose::VisualObservation> observations;
    observations.reserve(visualTracks_.size());
    for (size_t i = 0; i < visualTracks_.size(); ++i) {
        const auto& track = visualTracks_[i];
        const double age = msecsSince(track.time) * .001;
        if (track.post || track.passOnly || track.shirt != bhuman_play_ball::Shirt::own || age < 0. || age > .65)
            continue;
        if (!fieldUkf_.initialized() || poorFieldLocalization()) continue;
        const auto field = trackPosition(odom, fieldPose, track.odom);
        const auto& covariance = fieldUkf_.covariance();
        const double localPoseVariance = std::max(0.,.5*(covariance(0,0)+covariance(1,1))) +
            track.range*track.range*std::max(0.,covariance(2,2));
        observations.push_back({static_cast<int>(i),field,
            std::max(.0025,track.positionVariance+localPoseVariance),track.time.seconds(),age,
            track.teammateClass,track.teammateMatchFresh ? track.teammate : 0,
            track.teammateSightings,true,track.fallen>.52});
    }

    const auto matches = teammate_pose::associate(teammates,observations);
    for (auto& track : visualTracks_) track.teammateMatchFresh = false;
    for (const auto& match : matches) {
        if (match.visualKey < 0 || static_cast<size_t>(match.visualKey) >= visualTracks_.size()) continue;
        auto& track = visualTracks_[match.visualKey];
        const auto observation = std::find_if(observations.begin(),observations.end(),[&](const auto& item) {
            return item.key == match.visualKey;
        });
        if (observation == observations.end()) continue;
        auto& filter = teammatePoseFilters_[match.teammateId];
        if (!filter.updateVision(*observation, match.anchored)) continue;
        track.teammate = match.teammateId;
        track.teammateMatchFresh = true;
        const auto& estimate = filter.estimate();
        RCLCPP_INFO_THROTTLE(get_logger(),*get_clock(),1000,
            "team_pose_fusion player=%d radio_visual_gap=%.2f estimate=(%.2f,%.2f) variance=%.3f "
            "vision_weight=%.2f reliable=%d age=%.3f sightings=%u vision=(%.2f,%.2f)",
            match.teammateId,match.separation,estimate.position.x,estimate.position.y,estimate.variance,
            estimate.visionWeight,estimate.reliableVision,observation->age,observation->sightings,
            observation->position.x,observation->position.y);
    }

    updatePassIdentities(teammates);
}

// Resolve pass identities once, before either restart or open-play planning.
void Brain::updatePassIdentities(const std::vector<teammate_pose::Teammate>& teammates) {
    const auto& d = *data;
    const auto& odom = d.robotPoseToOdom;
    const auto& fieldPose = d.robotPoseToField;
    std::vector<pass_identity::Report> reports;
    const double now = get_clock()->now().seconds();
    const bool farEnabled = d.restartPlan && set_play::isFreeKick(d.restartKind) &&
        tree->getEntry<bool>("gc_is_sub_state_kickoff_side");
    for (const auto& mate : teammates) {
        const auto& status = d.tmStatus[mate.id - 1];
        const bool restart = restart_.own && restart_.kind == d.restartKind && restart_.token &&
            restart_.receiver == mate.id && !restart_.departed && !restart_.requestedAfter &&
            now >= restart_.planAt && now - restart_.planAt <= .75;
        const bool open = d.restartKind == set_play::Kind::none && openPass_.token &&
            openPass_.receiver == mate.id && !openPass_.requestedAfter;
        reports.push_back({mate, status.walkingVelocity, status.trustedSourceTime,
                           restart || open, restart ? restart_.target : openPass_.target,
                           farEnabled ? restart_.players[mate.id].generation : 0u,
                           farEnabled});
    }
    std::vector<pass_identity::Observation> seen;
    std::vector<VisualTrack*> tracks;
    for (auto& track : visualTracks_) {
        const double age = msecsSince(track.time) * .001;
        if (track.post || (track.passOnly && !farEnabled) || age < 0. ||
            age > (farEnabled ? pass_identity::scanGap : .65)) {
            track.passIdentity = {};
            track.passMemory = {};
            continue;
        }
        seen.push_back({trackPosition(odom, fieldPose, track.odom), track.odom, track.time.seconds(), age,
                        track.positionVariance, track.passShirt, track.teammateMatchFresh ? track.teammate : 0,
                        track.fallen > .52 || (farEnabled && track.passFallen), track.teammateClass, track.passMemory,
                        track.passOnly, {fieldPose.x, fieldPose.y}, farEnabled});
        tracks.push_back(&track);
    }
    const auto decisions = pass_identity::associate(seen, reports, fieldPose.theta - odom.theta);
    for (size_t i = 0; i < tracks.size(); ++i) {
        auto& track = *tracks[i];
        const auto& id = decisions[i];
        if (farEnabled && id.teammate && track.passShirt == bhuman_play_ball::Shirt::own &&
            seen[i].age <= .35 && fieldUkf_.initialized() && !poorFieldLocalization()) {
            const auto& cov = fieldUkf_.covariance();
            const double noise = track.positionVariance + std::max(0., .5*(cov(0,0)+cov(1,1))) +
                track.range*track.range*std::max(0., cov(2,2));
            restart_.players[id.teammate].observe(seen[i].position, noise, seen[i].stamp);
        }
        const auto& previous = track.passIdentity;
        if (std::string_view(previous.reason) != id.reason || previous.teammate != id.teammate ||
            previous.suspected != id.suspected || track.lastIdentityLog < 0. || now - track.lastIdentityLog >= 5.) {
            RCLCPP_INFO(get_logger(),
                "team_pass_identity track=%u color=%d shirt=%s mate=%d suspected=%d gap=%.2f radio_age=%.3f "
                "vision_age=%.3f frames=%u reason=%s rival=%d visual=(%.2f,%.2f) pass_only=%d range=%.2f evidence=%d",
                track.trackId, track.shirtColor, track.passShirt == bhuman_play_ball::Shirt::own ? "own" :
                    track.passShirt == bhuman_play_ball::Shirt::opponent ? "opponent" : "unknown",
                id.teammate, id.suspected, id.gap, id.radioAge, seen[i].age, track.passMemory.frames,
                id.reason, id.rival(track.passShirt), seen[i].position.x, seen[i].position.y,
                track.passOnly, track.range, track.passMemory.evidence);
            track.lastIdentityLog = now;
        }
        track.passIdentity = id;
        if (id.teammate || id.suspected || track.teammateMatchFresh)
            opponentModel_.associateTeammate(track.trackId);
    }
}

std::vector<team_world::OpponentModel::Estimate> Brain::fieldOpponents() {
    const auto& field = config->fieldDimensions;
    const auto& transform = data->odomToField;
    return opponentModel_.estimates(get_clock()->now().seconds(), point(transform), transform.theta,
                                    {field.length * .5, field.width * .5});
}

Brain::TacticalRobots Brain::collectTacticalRobots(const std::vector<int>& peers, bool prepareKick)
{
    const auto& d = *data;
    TacticalRobots robots;
    if (config->enableCom) for (int i : peers) {
        const auto& teammate = d.tmStatus[i];
        const double age = teamReportAge(teammate);
        if (age < 0. || age >= 5. || !teammate.coordination.poseValid) continue;
        const auto& estimate = teammatePoseFilters_[i+1].estimate();
        auto position = teammate.trackedPosition;
        if (age <= 2.3 && estimate.valid) {
            position = estimate.position;
        } else {
            const double dt = std::min(age, .5);
            position.x += dt * teammate.walkingVelocity.x;
            position.y += dt * teammate.walkingVelocity.y;
        }
        const bool reliablePose = !teammate.coordination.poorLocalization || (age <= 2.3 && estimate.reliableVision);
        robots.mates.push_back({i+1, position, i+1 == d.activeGoaliePlayerId,
            reliablePose && hasUsableFormationReport(i)});
    }

    // Refresh track identities for supporting players too. Keep teammates without a known shirt number.
    std::vector<unsigned> observedIds;
    if (prepareKick) {
        observedIds.reserve(visualTracks_.size());
        robots.visibleBlockers.reserve(visualTracks_.size());
        robots.visibleCenters.reserve(visualTracks_.size());
        robots.tacticalBlockers.reserve(visualTracks_.size());
    }
    for (auto& track : visualTracks_) {
        const double age = msecsSince(track.time);
        if (track.post || track.passOnly || age < 0. || age > 650.) continue;
        if (!track.teammateMatchFresh) track.teammate = 0;
        const auto& identity = track.passIdentity;
        const bool own = track.shirt == bhuman_play_ball::Shirt::own;
        const bool unassigned = !track.teammate && !identity.teammate;
        if (!prepareKick && !(unassigned && own)) continue;

        const auto position = trackPosition(d.robotPoseToOdom, d.robotPoseToField, track.odom);
        if (unassigned && own) robots.mates.push_back({0, position, false, false});
        if (!prepareKick) continue;

        observedIds.push_back(track.trackId);
        if (identity.suspected) robots.passRisks.push_back({position, pass_identity::riskPenalty});
        const bhuman_play_ball::Obstacle obstacle{position, 2.*track.radius, age*.001, identity.teammate};
        robots.tacticalBlockers.push_back(obstacle);
        robots.visibleBlockers.push_back(obstacle);
        if (unassigned && !own) {
            robots.visibleCenters.push_back(position);
            if (stabilizeDuelDirection_ && track.duelMotion.valid && age<=150.) {
                const auto v=track.duelMotion.velocity;
                const double theta=d.robotPoseToField.theta-d.robotPoseToOdom.theta;
                robots.approaches.push_back({obstacle,{v.x*std::cos(theta)-v.y*std::sin(theta),
                                                       v.x*std::sin(theta)+v.y*std::cos(theta)}});
            }
            robots.shotBlockers.push_back(position);
        }
    }

    using Model = team_world::OpponentModel;
    for (const auto& o : fieldOpponents()) {
        const bool fresh = o.age <= Model::interceptionAge;
        if (fresh) robots.opponents.push_back(o.position);
        if (!prepareKick) continue;

        // Older opponent tracks can still block shooting sectors. Account for their age
        // when estimating pass interception.
        if (!o.localId || std::find(observedIds.begin(), observedIds.end(), o.localId) == observedIds.end()) {
            robots.tacticalBlockers.push_back({o.position, 2. * o.radius, o.age});
            if (fresh) robots.shotBlockers.push_back(o.position);
        }
        if (!fresh) robots.passRisks.push_back({o.position, .35 * (Model::lifetime - o.age) /
            (Model::lifetime - Model::interceptionAge)});
    }
    if (prepareKick) {
        for (const auto& mate : robots.mates)
            if (mate.id == 0 || teamReportAge(d.tmStatus[mate.id-1])*1000. < 2300.)
                robots.shotBlockers.push_back(mate.position);
    }
    return robots;
}

void Brain::observeVisualObstacles(std::vector<GameObject>& robots, const std::vector<GameObject>& posts) {
    if (!get_parameter("strategy.team_play.enable").as_bool() &&
        !get_parameter("obstacle_avoidance.vision_enable").as_bool() &&
        !get_parameter("obstacle_avoidance.arm_clearance").as_bool()) return;
    if (isFallLocalizationHoldActive()) { visualTracks_.clear(); opponentModel_.clear(); return; }
    const auto stamp = lastDetectionFrameTime_;
    Pose2D capture;
    if (!lookupRobotPoseToOdomAt(stamp, capture, nullptr, 85., true)) return;
    std::vector<team_world::OpponentModel::Percept> perceived;
    perceived.reserve(robots.size());
    // Only our restart scan tracks distant bodies for pass identification.
    // The tactical model has a separate range limit and never steers the robot.
    const bool farEnabled = data->restartPlan && set_play::isFreeKick(data->restartKind) &&
        tree->getEntry<bool>("gc_is_sub_state_kickoff_side");
    visualTracks_.erase(std::remove_if(visualTracks_.begin(),visualTracks_.end(),[&](const auto& t) {
        if (t.passOnly && !farEnabled) return true;
        const bool confirmedOpponent=!t.post && t.sightings>=3 && !t.teammate &&
            t.shirt!=bhuman_play_ball::Shirt::own;
        const auto age=msecsSince(t.time);
        const double expiry = farEnabled && !t.post ?
            1000. * (t.shirt == bhuman_play_ball::Shirt::opponent && t.sightings >= 3 ?
                pass_identity::opponentLifetime : pass_identity::scanGap) : confirmedOpponent ? 2200. : 850.;
        return age > expiry || age < 0.;
    }),visualTracks_.end());
    auto observe = [&](const GameObject& obj, bool post, unsigned* trackId) {
        const double age = msecsSince(obj.timePoint);
        const bool distant = obj.range > pass_identity::nearRange;
        if (age < 0. || age > 300. || !std::isfinite(obj.confidence) || obj.confidence < 50. ||
            !(obj.range >= .13 && obj.range <= pass_identity::passRange) || (distant && post)) return;
        const auto p = field_localization::compose({capture.x,capture.y,capture.theta},
                                                    {obj.posToRobot.x,obj.posToRobot.y,0.});
        const double width = obj.boundingBox.xmax-obj.boundingBox.xmin;
        const double height = obj.boundingBox.ymax-obj.boundingBox.ymin;
        const bool fallen = !post && (obj.label=="FallenRobot" || (obj.label=="Opponent" && width > 1.25*height));
        const double radius = post ? .09 : obj.obstacleHalfWidth > 0. ?
            std::clamp(obj.obstacleHalfWidth,fallen?.22:.11,fallen?.46:.27) : fallen?.34:.19;
        const int color=bhuman_play_ball::shirtColorId(obj.color);
        const auto shirt=post?bhuman_play_ball::Shirt::unknown:
            bhuman_play_ball::shirtForColorId(color,data->teamShirtColors,data->opponentShirtColors);
        auto teammateClass=teammate_pose::VisualClass::any;
        if (!post && shirt==bhuman_play_ball::Shirt::own) {
            const int fieldColor=data->teamShirtColors[0];
            const int keeperColor=data->teamShirtColors[1];
            if (fieldColor!=keeperColor && color==fieldColor)
                teammateClass=teammate_pose::VisualClass::fieldPlayer;
            else if (fieldColor!=keeperColor && color==keeperColor)
                teammateClass=teammate_pose::VisualClass::goalkeeper;
        }
        const double covarianceX=obj.positionCovariance[0];
        const double covarianceY=obj.positionCovariance[3];
        const double modelSigma=.12+.045*obj.range;
        double positionVariance=std::isfinite(covarianceX) && std::isfinite(covarianceY) &&
            covarianceX>0. && covarianceY>0. ? .5*(covarianceX+covarianceY) : modelSigma*modelSigma;
        const double confidenceScale=100./std::clamp(obj.confidence,50.,100.);
        positionVariance=std::clamp(positionVariance*confidenceScale,.01,9.);
        const bool global = !post && obj.range <= team_world::OpponentModel::maxRange &&
            (!distant || (obj.boundingBox.ymin > 1 && shirt != bhuman_play_ball::Shirt::unknown));
        if (global)
            perceived.push_back({{p.x(), p.y()}, positionVariance, radius, shirt, fallen, 0});
        if (distant && !farEnabled) return;
        auto best = visualTracks_.end();
        double distance = distant ? 1. : .48;
        for (auto it=visualTracks_.begin();it!=visualTracks_.end();++it) {
            if (it->time >= obj.timePoint || it->post!=post || (!farEnabled && it->passOnly != distant)) continue;
            if (farEnabled && !post && (obj.timePoint - it->time).seconds() >
                (it->passMemory.confirmed || it->sightings >= 3 ? pass_identity::scanGap : .35))
                continue;
            if (shirt!=bhuman_play_ball::Shirt::unknown && it->shirt!=bhuman_play_ball::Shirt::unknown &&
                shirt!=it->shirt) continue;
            const double error = distant ?
                pass_identity::farTrackCost({capture.x,capture.y}, it->odom, {p.x(),p.y()}) :
                team_play::distance(it->odom,{p.x(),p.y()});
            if (error < distance) { distance = error; best = it; }
        }
        const bool classified=teammateClass!=teammate_pose::VisualClass::any && !fallen;
        if (best == visualTracks_.end()) {
            const auto count = std::count_if(visualTracks_.begin(), visualTracks_.end(),
                [&](const auto& t) { return t.passOnly == distant; });
            if (count >= (distant ? 12 : 22)) return;
            visualTracks_.push_back({{p.x(), p.y()}, obj.timePoint, radius, obj.range, positionVariance,
                                     fallen ? 1. : 0., post, 0, shirt, teammateClass, 1, false, classified ? 1u : 0u});
            best = std::prev(visualTracks_.end());
            best->trackId = ++nextVisualTrackId_;
        } else {
            // Generic obstacle sightings cannot promote a single jersey reading into
            // a confirmed identity, and a break in classification ends continuity.
            if (!classified || best->teammateClass!=teammateClass ||
                (obj.timePoint-best->time).seconds()>.35) {
                best->teammateSightings=0;
                best->teammateMatchFresh=false;
            }
            if (classified) best->teammateSightings=std::min(best->teammateSightings+1,100u);
            if (best->passOnly != distant) {
                // Preserve the shirt history across the range boundary, but
                // never feed distant depth into near-field avoidance.
                best->odom = {p.x(),p.y()};
                best->radius = radius;
                best->range = obj.range;
                best->positionVariance = positionVariance;
            } else best->odom = {.25*best->odom.x+.75*p.x(),.25*best->odom.y+.75*p.y()};
            best->time = obj.timePoint;
            best->sightings=std::min(best->sightings+1,100u);
            best->radius = .35*best->radius+.65*radius;
            best->range = .35*best->range+.65*obj.range;
            best->positionVariance = .25*best->positionVariance+.75*positionVariance;
            best->fallen = .55*best->fallen+.45*(fallen?1.:0.);
            if (bhuman_play_ball::ambiguousShirtChange(best->shirt,shirt,color)) {
                best->shirt=bhuman_play_ball::Shirt::unknown;
                best->passMemory={};
                best->teammateClass=teammate_pose::VisualClass::any;
            }
            if (shirt!=bhuman_play_ball::Shirt::unknown) best->shirt=shirt;
            if (shirt==bhuman_play_ball::Shirt::own) best->teammateClass=teammateClass;
        }
        // Preserve the tracker's color history for pose fusion and avoidance.
        // Passes require recent own-shirt evidence, and never soften a known rival.
        best->shirtColor = color;
        best->clipped = obj.boundingBox.ymin <= 1;
        best->passFallen = fallen;
        best->passOnly = distant;
        best->passShirt = best->shirt == bhuman_play_ball::Shirt::opponent ? best->shirt : shirt;
        if (stabilizeDuelDirection_ && !distant && !fallen && shirt==bhuman_play_ball::Shirt::opponent)
            best->duelMotion.observe({p.x(),p.y()},obj.timePoint.seconds());
        else best->duelMotion={};
        if (trackId) *trackId = best->trackId;
        if (global) perceived.back().localId = best->trackId;
    };
    for (auto& robot : robots) observe(robot, false, &robot.visualTrackId);
    for (const auto& post : posts) observe(post, true, nullptr);

    team_world::OpponentModel::Footprint view{};
    const auto& box = data->visionBox;
    if (box.posToRobot.size() >= 8 && box.timePoint == stamp) {
        for (size_t i = 0; i < view.size(); ++i) {
            const auto p = field_localization::compose({capture.x, capture.y, capture.theta},
                {box.posToRobot[2 * i], box.posToRobot[2 * i + 1], 0.});
            view[i] = {p.x(), p.y()};
        }
    }
    const auto state = tree->getEntry<std::string>("gc_game_state");
    if ((state == "READY" || state == "SET" || state == "PLAY") &&
        !tree->getEntry<bool>("gc_is_under_penalty") && !tree->getEntry<bool>("penalty_kick_active") &&
        tree->getEntry<bool>("odom_calibrated"))
        opponentModel_.update(stamp.seconds(), {capture.x, capture.y}, view, perceived);
    else
        opponentModel_.clear();
}

std::vector<visual_avoidance::Obstacle> Brain::visualObstacles() {
    // RobotClient may add a ball or clear its local copy when steering.
    return visualObstacleView();
}

const std::vector<visual_avoidance::Obstacle>& Brain::visualObstacleView() {
    auto& obstacles = obstacleScan_.visual;
    if (obstacleScan_.visualReady) return obstacles;
    obstacles.clear();
    const auto& current = data->robotPoseToOdom;
    if (data->recoveryState == RobotRecoveryState::IS_READY)
        for (const auto& t : visualTracks_) {
            if (t.passOnly) continue;
            const double age = msecsSince(t.time);
            if (age < 0. || age > 650.) continue;
            const auto p = field_localization::relative({current.x,current.y,current.theta},{t.odom.x,t.odom.y,0.});
            const bool fallen = t.fallen > .52;
            obstacles.push_back({{p.x(),p.y()},t.radius,fallen?.23:.18,fallen,t.post});
        }
    if (tree->getEntry<bool>("odom_calibrated")) {
        const auto& f = config->fieldDimensions;
        const auto add = [&](double x,double y,double radius) {
            const auto p = data->field2robot({x,y,0.});
            if (std::hypot(p.x,p.y) < 2.8) obstacles.push_back({{p.x,p.y},radius,.20,false,true});
        };
        for (double side : {-1.,1.}) {
            const double x = side*f.length*.5;
            // The deepest part of the goal is 55 cm behind its line.
            if (std::abs(data->robotPoseToField.x-x) > 2.8+.55) continue;
            for (double y : {-f.goalWidth*.5,f.goalWidth*.5}) {
                add(x,y,.085);
                for (double depth : {.18,.36,.54}) add(x+side*depth,y,.11);
            }
            for (double y=-f.goalWidth*.5; y<=f.goalWidth*.5; y+=.18) add(x+side*.55,y,.11);
        }
    }
    obstacleScan_.visualReady = obstacleScan_.inTick;
    return obstacles;
}
