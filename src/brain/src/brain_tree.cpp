// Behavior-tree node registration, blackboard defaults, and ticking.

#include "brain.h"
#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>
#include "utils/pass_plan.h"

using namespace std;
using namespace BT;

/**
 * The macro binds each behavior tree node to the same Brain instance.
 * For example, REGISTER_BUILDER(Test) expands to
 * factory.registerBuilder<Test>(  \
 * "Test",                    \
 * [this](const string& name, const NodeConfig& config) { return std::make_unique<Test>(name, config, brain); });
 */
#define REGISTER_BUILDER(Name)     \
    factory.registerBuilder<Name>( \
        #Name,                     \
        [this](const string &name, const NodeConfig &config) { return std::make_unique<Name>(name, config, brain); });

void BrainTree::init()
{
    BehaviorTreeFactory factory;

    // Action Nodes

    REGISTER_BUILDER(RobotFindBall)
    REGISTER_BUILDER(Chase)
    REGISTER_BUILDER(SimpleChase)
    REGISTER_BUILDER(Adjust)
    REGISTER_BUILDER(Kick)
    REGISTER_BUILDER(StandStill)
    REGISTER_BUILDER(CalcKickDir)
    REGISTER_BUILDER(StrikerDecide)
    REGISTER_BUILDER(CamTrackBall)
    REGISTER_BUILDER(CamFindBall)
    REGISTER_BUILDER(CamFastScan)
    REGISTER_BUILDER(CamScanField)

    // Localization actions
    REGISTER_BUILDER(SelfLocate)
    REGISTER_BUILDER(SelfLocateLine)
    REGISTER_BUILDER(SelfLocateEnterField)
    REGISTER_BUILDER(SelfLocateLocal)
    REGISTER_BUILDER(SelfLocate1P)
    REGISTER_BUILDER(SelfLocate1M)
    REGISTER_BUILDER(SelfLocate2X)
    REGISTER_BUILDER(SelfLocate2T)
    REGISTER_BUILDER(SelfLocateLT)
    REGISTER_BUILDER(SelfLocatePT)
    REGISTER_BUILDER(SelfLocateBorder)

    REGISTER_BUILDER(SetVelocity)
    REGISTER_BUILDER(RobocupWalk)
    REGISTER_BUILDER(StepOnSpot)
    REGISTER_BUILDER(MoveToFarSetPlaySearchArea)
    REGISTER_BUILDER(GoToFreekickPosition)
    REGISTER_BUILDER(GoToReadyPosition)
    REGISTER_BUILDER(GoToGoalBlockingPosition)
    REGISTER_BUILDER(TurnOnSpot)
    REGISTER_BUILDER(MoveToPoseOnField)
    REGISTER_BUILDER(GoBackInField)
    REGISTER_BUILDER(Analyze2)
    REGISTER_BUILDER(GoalieIdleHome)
    REGISTER_BUILDER(DecideCheckBehind)
    REGISTER_BUILDER(WaveHand)
    REGISTER_BUILDER(MoveHead)
    REGISTER_BUILDER(CheckAndStandUp)
    REGISTER_BUILDER(RLVisionKick)
    REGISTER_BUILDER(Intercept2)

    REGISTER_BUILDER(RoleSwitchIfNeeded)

    REGISTER_BUILDER(Assist)
    // ReceivePass in B-Human keeps the camera on the ball while the body
    // walks sideways into the pass. Keep both commands together here.
    const auto trackLook=[this](const Point& look) {
        const auto p=brain->data->field2robot({look.x,look.y,0.});
        brain->client->moveHead(std::atan2(brain->config->robotHeight,std::max(.18,std::hypot(p.x,p.y))),
                                std::clamp(std::atan2(p.y,p.x),-1.2,1.2));
    };
    const auto walkLimits=[this] {
        const auto& c=*brain->config;
        return pass_plan::WalkLimits{c.vxLimit,c.vyLimit,c.vthetaLimit};
    };
    const auto observedBallRange=[this] {
        return getEntry<bool>("ball_location_known") ? brain->data->ball.range :
            getEntry<bool>("tm_ball_pos_reliable") ?
                std::hypot(brain->data->tmBall.posToField.x-brain->data->robotPoseToField.x,
                           brain->data->tmBall.posToField.y-brain->data->robotPoseToField.y) :
                std::numeric_limits<double>::infinity();
    };
    factory.registerSimpleAction("TrackPassBall", [this,trackLook](TreeNode&) {
        trackLook(brain->data->receiveLook);
        return NodeStatus::SUCCESS;
    });
    factory.registerSimpleAction("ReceiveTeamPass", [this,walkLimits,observedBallRange](TreeNode&) {
        if (!getEntry<bool>("odom_calibrated")) {
            brain->client->setVelocity(0.,0.,0.);
            return NodeStatus::SUCCESS;
        }
        const bool setPlay=brain->data->restartPlan;
        auto p=brain->data->field2robot(setPlay?brain->data->restartTarget:brain->data->receiveTarget);
        const auto forwardLimit=brain->data->receiveForwardLimit;
        if (forwardLimit) p.x=*forwardLimit>0. ? std::max(0.,p.x) : 0.;
        // setVelocity applies the visual obstacle and arm clearance layer.
        // Avoid the ordinary walk-to-point detour that holds a stale goal
        // for several seconds while the intercept point is moving.
        const double time=brain->data->receiveInterceptTime;
        const double range=observedBallRange();
        auto limits=walkLimits();
        if (forwardLimit) limits.forward=std::min(limits.forward,*forwardLimit);
        // If motion cannot use a fresh foot-step hint, keep the near-ball
        // velocity fallback planted instead of sprinting into contact.
        if (time>0. && range<.85) limits.lateral=std::min(limits.lateral,.95);
        const auto intent=forwardLimit && *forwardLimit>0. ? pass_plan::WalkIntent::approach :
            setPlay ? pass_plan::WalkIntent::restart : pass_plan::WalkIntent::receive;
        const auto walk=time>0. ? pass_plan::interceptWalk(p.x,p.y,p.theta,time,limits) :
            pass_plan::focusWalk(p.x,p.y,p.theta,intent,limits,range);
        // MotionCore's intercept input replaces the velocity command with
        // a single foot-placement step. Use that only for the final block.
        if (pass_plan::useReceiveInterceptStep(p.x,p.y,p.theta,time,range,forwardLimit))
            brain->walkRollingIntercept(walk.vx,walk.vy,walk.yaw,time,p.theta);
        else brain->client->setVelocity(walk.vx,walk.vy,walk.yaw,false,false,false,
                                        nullptr,nullptr,nullptr,forwardLimit);
        return NodeStatus::SUCCESS;
    });
    factory.registerSimpleAction("InterceptRollingBall", [this,walkLimits,observedBallRange](TreeNode&) {
        const auto p=brain->data->field2robot(brain->data->rollingInterceptTarget);
        const double time=brain->data->rollingInterceptTime;
        const auto walk=pass_plan::interceptWalk(p.x,p.y,p.theta,time,walkLimits());
        if (pass_plan::useReceiveInterceptStep(p.x,p.y,p.theta,time,observedBallRange(),std::nullopt))
            brain->walkRollingIntercept(walk.vx,walk.vy,walk.yaw,time,p.theta);
        else brain->client->setVelocity(walk.vx,walk.vy,walk.yaw,false,false,false);
        return NodeStatus::SUCCESS;
    });
    factory.registerSimpleAction("BlockOpponentRestart", [this,walkLimits](TreeNode&) {
        auto& d=*brain->data;
        double vy=0.;
        if (d.tmImAlive && d.recoveryState==RobotRecoveryState::IS_READY &&
            d.interceptRollingBall && !getEntry<bool>("ball_out") &&
            (getEntry<string>("player_role")=="striker" || d.keeperGoalThreat)) {
            const auto p=d.field2robot(d.rollingInterceptTarget);
            vy=pass_plan::interceptWalk(0.,p.y,0.,d.rollingInterceptTime,walkLimits()).vy;
        }
        // No motion step hint: it could reintroduce a forward step. Clamp
        // forward velocity again after the obstacle avoidance layer.
        brain->client->setVelocity(0.,vy,0.,false,false,false,nullptr,nullptr,nullptr,0.);
        return NodeStatus::SUCCESS;
    });
    factory.registerSimpleAction("DuelBlock", [this,walkLimits](TreeNode&) {
        const auto& target=brain->data->shotTarget;
        const auto p=brain->data->field2robot({target.x,target.y,target.z});
        const auto walk=pass_plan::focusWalk(p.x,p.y,p.theta,pass_plan::WalkIntent::guard,walkLimits());
        brain->client->setVelocity(walk.vx,walk.vy,walk.yaw,false,false,false);
        return NodeStatus::SUCCESS;
    });
    const auto positionRole=[this,trackLook,walkLimits,observedBallRange](TreeNode&) {
        auto& d = *brain->data;
        if (!d.supportTargetValid || !getEntry<bool>("odom_calibrated")) {
            brain->client->setVelocity(0.,0.,0.);
            return NodeStatus::SUCCESS;
        }
        if (getEntry<bool>("ball_location_known") || getEntry<bool>("tm_ball_pos_reliable"))
            trackLook(d.supportLook);
        if (!d.supportWalk) {
            brain->client->setVelocity(0.,0.,0.);
            return NodeStatus::SUCCESS;
        }
        const auto p=d.field2robot(d.supportTarget);
        const auto mode=!d.passDeparted && (d.isKickingOff || d.isOpponentKickingOff ||
            getEntry<string>("gc_game_sub_state_type")!="NONE") ? pass_plan::WalkIntent::restart :
            d.yieldingPassLane ? pass_plan::WalkIntent::guard : pass_plan::WalkIntent::position;
        const auto walk=pass_plan::focusWalk(p.x,p.y,p.theta,mode,walkLimits(),observedBallRange());
        const double localAge=brain->msecsSince(d.ball.timePoint)*.001;
        const bool local=getEntry<bool>("ball_location_known") && localAge>=0. && localAge<.55;
        const bool shared=getEntry<bool>("tm_ball_pos_reliable") && d.teamBallAge>=0. && d.teamBallAge<.65;
        const bool useShared=shared && (!local || (localAge>.23 && d.teamBallAge<localAge));
        const auto& ball=useShared?d.tmBall.posToField:d.ball.posToField;
        const auto relativeBall=d.field2robot({ball.x,ball.y,0.});
        const team_play::Point ballObstacle{relativeBall.x,relativeBall.y};
        if (d.passDeparted) {
            const double yaw=std::clamp(walk.yaw,-.6,.6);
            if (!local && !shared) {
                brain->client->setVelocity(0.,0.,yaw,false,false,false);
                return NodeStatus::SUCCESS;
            }
            const auto v=useShared?d.tmBallVelocity:team_play::Point{d.ballEstVelX,d.ballEstVelY};
            const double age=useShared?d.teamBallAge:localAge;
            const double dt=restart_touch::horizon+age;
            const auto next=d.field2robot({ball.x+dt*v.x,ball.y+dt*v.y,0.});
            const team_play::Point future{next.x,next.y};
            const double speed=std::hypot(walk.vx,walk.vy);
            const bool cautious=age>.23 || std::hypot(relativeBall.x,relativeBall.y)<1.;
            const double scale=cautious ? .35/std::max(.35,speed) : 1.;
            brain->client->setVelocity(scale*walk.vx,scale*walk.vy,yaw,false,false,false,
                nullptr,&ballObstacle,&future);
            return NodeStatus::SUCCESS;
        }
        brain->client->setVelocity(walk.vx,walk.vy,walk.yaw,false,false,false,nullptr,
            mode!=pass_plan::WalkIntent::restart && (local || shared) ? &ballObstacle : nullptr);
        return NodeStatus::SUCCESS;
    };
    factory.registerSimpleAction("PositionRole", positionRole);
    factory.registerSimpleAction("ObserveTeamBall", [this,walkLimits](TreeNode&) {
        // Keep ObservePoint's stand-off. Fade into the slower viewing
        // request as we arrive or the report ages, without a gait switch.
        auto& d=*brain->data;
        const bool shared=getEntry<bool>("tm_ball_pos_reliable");
        const double localAge=getEntry<bool>("ball_location_known") ? brain->msecsSince(d.ball.timePoint)*.001 :
            std::numeric_limits<double>::infinity();
        const bool useShared=shared && (localAge<0. || d.teamBallAge<localAge);
        const auto& b=useShared?d.tmBall:d.ball;
        const double age=useShared?d.teamBallAge:localAge;
        const auto p=d.field2robot({b.posToField.x,b.posToField.y,0.});
        const double range=std::hypot(p.x,p.y);
        const double bearing=std::atan2(p.y,p.x);
        const double remaining=std::max(0.,range-1.25);
        const double approach=std::min(.6*remaining,.52);
        const pass_plan::FocusWalk slow{approach*std::max(0.,std::cos(bearing)),
            approach*.55*std::sin(bearing),std::clamp(1.3*bearing,-.85,.85)};
        const double distanceBlend=std::clamp((range-1.55)/.80,0.,1.);
        const double ageBlend=age>=0. ? std::clamp(((useShared?.75:.60)-age)/.35,0.,1.) : 0.;
        const double blend=distanceBlend*ageBlend;
        auto walk=slow;
        if (blend>0.) {
            const double scale=remaining/range;
            const auto fast=pass_plan::focusWalk(scale*p.x,scale*p.y,bearing,pass_plan::WalkIntent::position,
                walkLimits(),range);
            const auto blendSpeed=[blend](double cautious,double full) {
                return cautious+(full-cautious)*blend;
            };
            walk={blendSpeed(slow.vx,fast.vx),blendSpeed(slow.vy,fast.vy),blendSpeed(slow.yaw,fast.yaw)};
        }
        brain->client->setVelocity(walk.vx,walk.vy,walk.yaw,false,false,false);
        return NodeStatus::SUCCESS;
    });
    factory.registerSimpleAction("SetPlayPosition", [this,trackLook,walkLimits,observedBallRange,positionRole](TreeNode& node) {
        auto& d=*brain->data;
        if (d.passDeparted && d.restartMove && brain->config->playerId!=d.activeGoaliePlayerId)
            return positionRole(node);
        const bool localized=getEntry<bool>("odom_calibrated");
        // K1's forward camera needs a shallow tilt to see distant jerseys.
        if (localized && d.restartScanYaw) brain->client->moveHead(set_play::Scan::pitch, *d.restartScanYaw);
        else if (localized && d.restartLookValid) trackLook(d.restartLook);
        if (!d.restartMove || !localized) {
            brain->client->setVelocity(0.,0.,0.);
            return NodeStatus::SUCCESS;
        }
        const auto p=d.field2robot(d.restartTarget);
        const auto walk=pass_plan::focusWalk(p.x,p.y,p.theta,pass_plan::WalkIntent::restart,
            walkLimits(),observedBallRange(),d.restartStagingWaypoint);
        brain->client->setVelocity(walk.vx,walk.vy,walk.yaw,false,false,false);
        return NodeStatus::SUCCESS;
    });
    REGISTER_BUILDER(KickoffStand)
    factory.registerSimpleAction("PenaltyKickApproach", [this](TreeNode&) {
        if (!getEntry<bool>("odom_calibrated")) {
            brain->client->setVelocity(0., 0., 0.);
            return NodeStatus::SUCCESS;
        }
        const auto& f = brain->config->fieldDimensions;
        brain->client->moveHead(.65, 0.);
        // Walk only to the setup point behind the mark. Start the kick only
        // after the regular ball tracker has a fresh local observation.
        brain->client->moveToPoseOnField(f.length*.5-f.penaltyDist-.75, 0., 0.,
                                        2., .5, .32, .23, .55, .14, .14, .16, true);
        return NodeStatus::SUCCESS;
    });

    // Action Nodes for debug
    REGISTER_BUILDER(CrabWalk)
    REGISTER_BUILDER(AutoCalibrateVision)
    REGISTER_BUILDER(CalibrateOdom)
    REGISTER_BUILDER(PrintMsg)
    REGISTER_BUILDER(PlaySound)
    REGISTER_BUILDER(Speak)

    factory.registerBehaviorTreeFromFile(brain->config->treeFilePath);
    tree = factory.createTree("MainTree");

    // Initialize the blackboard after constructing the tree.
    initEntry();
}

void BrainTree::initEntry()
{
    // Normal-play actions share the robot's command ceilings; cautious actions
    // keep explicit lower ports or apply their own context limits.
    setEntry<double>("normal_vx_limit", brain->config->vxLimit);
    setEntry<double>("normal_vy_limit", brain->config->vyLimit);
    setEntry<double>("normal_vtheta_limit", brain->config->vthetaLimit);
    setEntry<string>("player_role", brain->config->playerRole);
    setEntry<bool>("ball_location_known", false);
    setEntry<bool>("tm_ball_pos_reliable", false);
    setEntry<bool>("ball_out", false);
    setEntry<bool>("track_ball", true);
    setEntry<bool>("odom_calibrated", false);
    setEntry<bool>("team_restart_look_known", false);
    setEntry<bool>("external_walk_localizing", false);
    setEntry<string>("decision", "");
    setEntry<string>("defend_decision", "chase");
    setEntry<double>("ball_range", 0);

    // Release an opponent kickoff on ball movement or timeout.
    setEntry<bool>("gamecontroller_isKickOff", true);
    setEntry<string>("gc_game_state", "");
    setEntry<string>("gc_game_sub_state_type", "NONE");
    setEntry<string>("gc_game_sub_state", "");
    setEntry<bool>("gc_is_kickoff_side", false);
    setEntry<bool>("gc_is_sub_state_kickoff_side", false);
    setEntry<bool>("gc_is_under_penalty", false);
    setEntry<bool>("gc_play_stopped", false);
    setEntry<int>("gc_set_play", 0);
    setEntry<int>("gc_protocol_version", 0);
    setEntry<int>("gc_secondary_time", 0);
    setEntry<int>("gc_opponent_set_play_search_direction", 0);

    setEntry<bool>("need_check_behind", false);

    // Team coordination
    setEntry<bool>("is_lead", true); // The lead player controls the ball and teammates provide support.
    setEntry<string>("goalie_mode", "guard_idle");
    setEntry<bool>("goalie_block_kick_active", false);
    setEntry<bool>("penalty_kick_active", false);
    setEntry<bool>("penalty_taker_allowed", true);
    setEntry<bool>("team_restart_active", false);
    setEntry<bool>("team_receive_active", false);
    setEntry<bool>("team_opening_scan", false);
    setEntry<double>("opening_scan_pitch", 0.);
    setEntry<double>("opening_scan_yaw", 0.);
    setEntry<bool>("team_restart_receive", false);
    setEntry<bool>("team_restart_kick", false);
    setEntry<bool>("team_play_enabled", brain->get_parameter("strategy.team_play.enable").as_bool());
    setEntry<bool>("penalty_kick_defending", false);
    setEntry<double>("penalty_kick_goalie_dist_to_goalline", 0.05);
    setEntry<double>("penalty_kick_goalie_dist_tolerance", 0.12);
    setEntry<double>("penalty_kick_goalie_theta_tolerance", 0.25);
    setEntry<double>("penalty_kick_goalie_vx_limit", 0.35);
    setEntry<double>("penalty_kick_goalie_vy_limit", 0.45);

    setEntry<int>("test_choice", 0);
    setEntry<int>("control_state", brain->get_parameter("motion.backend").as_string() == "bhuman" ? 1 : 3);
    setEntry<bool>("assist_chase", false);
    setEntry<bool>("assist_kick", false);
    setEntry<bool>("go_manual", false);

    setEntry<bool>("we_just_scored", false);
    setEntry<bool>("wait_for_opponent_kickoff", false);
    setEntry<bool>("opponent_intercept_only", false);

    // Vision calibration
    setEntry<string>("calibrate_state", "pitch");
    setEntry<double>("calibrate_pitch_center", 0.0);
    setEntry<double>("calibrate_pitch_step", 1.0);
    setEntry<double>("calibrate_yaw_center", 0.0);
    setEntry<double>("calibrate_yaw_step", 1.0);
    setEntry<double>("calibrate_z_center", 0.0);
    setEntry<double>("calibrate_z_step", 0.01);
}

void BrainTree::tick()
{
    tree.tickOnce();
}
