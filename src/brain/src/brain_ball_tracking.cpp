#include "brain.h"

#include <ament_index_cpp/get_package_share_directory.hpp>
#include <robocup_common/ball_physics.hpp>
#include <robocup_common/time.hpp>
#include <Eigen/Geometry>
#include <iomanip>
#include <sstream>

void Brain::configureBallTracking(const YAML::Node &visionConfig) {
    useSimBallModel_ = get_parameter("motion.backend").as_string() == "bhuman" &&
                       get_parameter("simulation.native_ball_model").as_bool();
    const auto source = visionConfig["camera"]["pose_source"].as<std::string>("head_pose_stamped");
    if (source != "bhuman" && source != "head_pose_stamped")
        throw std::invalid_argument("camera.pose_source must be bhuman or head_pose_stamped");
    bhumanHeadPose_ = source == "bhuman";
    auto &p = ballTrackingParameters_;
    const auto n = visionConfig["ball_tracking"];
    auto number = [&](const char *key, auto &value) {
        using T = std::decay_t<decltype(value)>;
        if (n && n[key])
            value = n[key].as<T>();
    };
    number("process_position_stddev", p.positionDeviation);
    number("process_velocity_stddev", p.velocityDeviation);
    number("odometry_translation_deviation", p.odometryTranslationDeviation);
    number("odometry_rotation_deviation", p.odometryRotationDeviation);
    number("initial_state_weight", p.initialWeight);
    if (n && n["friction"])
        throw std::invalid_argument("Remove ball_tracking.friction; use robocup_common/config/ball_physics.yaml");
    number("min_speed", p.minSpeed);
    number("max_speed", p.maxSpeed);
    number("previous_percept_timeout", p.previousPerceptTimeout);
    number("reset_timeout", p.resetTimeout);
    number("percept_buffer_timeout", p.perceptBufferTimeout);
    number("rolling_measurements", p.rollingMeasurements);
    number("max_hypotheses", p.maxHypotheses);
    number("near_count", p.nearCount);
    number("far_count", p.farCount);
    number("near_distance", p.nearDistance);
    number("far_distance", p.farDistance);
    number("far_threshold", p.farThreshold);
    number("max_observation_age", p.maxObservationAge);
    number("max_odom_lookup_age", p.maxOdomLookupAge);
    number("log_interval", p.logInterval);
    simulatedCarpet_ = useSimBallModel_ || get_parameter("simulation.use_simulated_carpet").as_bool();
    if (simulatedCarpet_) {
        // The simulator uses K1 tracking defaults and two separately measured delivery profiles.
        passRolloutDeceleration_ = robocup_common::checkedRollingDeceleration(
            get_parameter("simulation.pass_rollout_deceleration").as_double(), "simulation.pass_rollout_deceleration");
        openingRolloutDeceleration_ = robocup_common::checkedRollingDeceleration(
            get_parameter("simulation.opening_rollout_deceleration").as_double(), "simulation.opening_rollout_deceleration");
    } else {
        const double a = robocup_common::loadRollingDeceleration(
            ament_index_cpp::get_package_share_directory("robocup_common") + "/config/ball_physics.yaml");
        p.friction = -a;
        passRolloutDeceleration_ = openingRolloutDeceleration_ = a;
    }
    p.validate();
    std::ostringstream text;
    text << "units=m,s covariance=m^2 process_stddev=" << p.positionDeviation << ',' << p.velocityDeviation
         << " odom_deviation=" << p.odometryTranslationDeviation << ',' << p.odometryRotationDeviation
         << " initial_weight=" << p.initialWeight << " friction=" << p.friction << " linear_friction=0"
         << " speed=" << p.minSpeed << ':' << p.maxSpeed << " rolling_measurements=" << p.rollingMeasurements
         << " max_hypotheses=" << p.maxHypotheses << " perception_count=" << p.nearCount << ',' << p.farCount
         << " perception_distance=" << p.nearDistance << ',' << p.farDistance
         << " far_threshold=" << p.farThreshold << " buffer_timeout=" << p.perceptBufferTimeout
         << " previous_timeout=" << p.previousPerceptTimeout << " reset_timeout=" << p.resetTimeout
         << " max_observation_age=" << p.maxObservationAge << " max_odom_lookup_age=" << p.maxOdomLookupAge
         << " log_interval=" << p.logInterval << " pass_rollout_mps2=" << passRolloutDeceleration_
         << " opening_rollout_mps2=" << openingRolloutDeceleration_
         << " carpet=" << (simulatedCarpet_ ? "simulation" : "ball_physics.yaml")
         << " source=" << (useSimBallModel_ ? "native_sim_model" : "bhuman_percept_filter")
         << " size_based_distance=false estimated_ball_center=false other_half_filter=false";
    ballTrackingConfigText_ = text.str();
    RCLCPP_INFO(get_logger(), "[ball_tracking_config] %s", ballTrackingConfigText_.c_str());
}

bool Brain::acceptBallObservation(const GameObject &ball) {
    rawBall_ = ball;
    ballObservationAgeMs_ = msecsSince(ball.timePoint);
    ballOdomAgeMs_ = -1.;
    auto reject = [&](const char *reason) {
        ballTrackingReason_ = reason;
        ++ballInputRejected_;
        return false;
    };
    if (isTrueFallRecoveryState(data->recoveryState))
        return reject("fall_recovery");
    if (ball.timePoint.nanoseconds() <= 0 || ballObservationAgeMs_ < 0 ||
        ballObservationAgeMs_ > ballTrackingParameters_.maxObservationAge * 1000.)
        return reject("observation_age");
    Pose2D odom;
    std::optional<ball_state_estimator::FootSample> feet;
    if (!lookupRobotPoseToOdomAt(ball.timePoint, odom, &ballOdomAgeMs_,
                                 ballTrackingParameters_.maxOdomLookupAge * 1000., true, !client->usesBHuman(), &feet)) {
        ++ballOdomRejected_;
        return reject("odometry_not_matched");
    }
    // A fresh stand status is the only basis for using the lower stand noise.
    const bool standing = client->motionConnected() && client->motionStatus().rfind("stand:", 0) == 0 &&
                          ballStandingSince_ > 0. && ball.timePoint.seconds() >= ballStandingSince_;
    ballMeasurementInStand_ = standing;
    const auto &values = standing ? ball.positionCovarianceStand : ball.positionCovariance;
    Eigen::Matrix2d covariance;
    covariance << values[0], values[1], values[2], values[3];
    const auto status = client->motionStatus();
    const bool kicking = status.rfind("pass:", 0) == 0 || status.rfind("shoot:", 0) == 0;
    const bool guessed = ball.confidence < config->ballConfidenceThreshold;
    const bool accepted = ballStateEstimator->observe({ball.posToRobot.x, ball.posToRobot.y}, covariance,
        ball.timePoint.seconds(), {odom.x, odom.y, odom.theta}, false, feet, guessed, kicking);
    ballTrackingReason_ = ballStateEstimator->reason();
    if (accepted) {
        const auto observed=Eigen::Rotation2Dd(odom.theta)*Eigen::Vector2d(ball.posToRobot.x,ball.posToRobot.y);
        const auto atCapture=ballStateEstimator->estimate(ball.timePoint.seconds(),{odom.x,odom.y,odom.theta});
        const auto speed=Eigen::Rotation2Dd(odom.theta)*atCapture.velocity;
        flightPercept_={{observed.x()+odom.x,observed.y()+odom.y},{speed.x(),speed.y()},ball.timePoint.seconds()};
    }
    return accepted;
}

void Brain::drainBallObservationQueue() {
    const auto now = std::chrono::steady_clock::now();
    const auto maxWait = std::chrono::duration<double>(ballTrackingParameters_.maxOdomLookupAge);
    while (!ballObservationQueue_.empty()) {
        auto &frame = ballObservationQueue_.front();
        const bool needsOdom = client->usesBHuman() && frame.stamp > data->timeLastOdom;
        if (needsOdom && !frame.waitingForOdometry) {
            frame.waitingForOdometry = true;
            ++ballOdomDeferred_;
        }
        // Bound both wait time and queue size if odometry stalls or ROS
        // delivers a burst of detections. Consume frames in capture order.
        const bool waitExpired = frame.waitingForOdometry && now - frame.received >= maxWait;
        const double age=msecsSince(frame.stamp)*.001;
        const bool expired=age<0. || age>ballTrackingParameters_.maxObservationAge;
        if (needsOdom && !waitExpired && !expired && ballObservationQueue_.size() <= 8)
            break;
        bool accepted = false, realMiss = false, measured=false;
        if (needsOdom || expired) {
            if (frame.ball) rawBall_ = *frame.ball;
            ballObservationAgeMs_ = msecsSince(frame.stamp);
            ballOdomAgeMs_ = -1.;
            ballTrackingReason_ = expired?"stale_queued_frame":"odometry_wait_expired";
            ++ballInputRejected_;
            if (needsOdom) ++ballOdomRejected_;
        } else if (frame.ball) {
            accepted = acceptBallObservation(*frame.ball);
            measured=ballOdomAgeMs_>=0.;
            if (measured && frame.waitingForOdometry) ++ballOdomRecovered_;
        } else if (!isTrueFallRecoveryState(data->recoveryState)) {
            Pose2D odom;
            std::optional<ball_state_estimator::FootSample> feet;
            if (lookupRobotPoseToOdomAt(frame.stamp, odom, nullptr,
                    ballTrackingParameters_.maxOdomLookupAge * 1000., true, !client->usesBHuman(), &feet)) {
                ballStateEstimator->miss(frame.stamp.seconds(), {odom.x, odom.y, odom.theta}, feet);
                measured=true;
                // A much older frame no longer describes the current head
                // frustum; it can advance the filter but is not a visibility miss.
                realMiss=age<=.23;
                if (frame.waitingForOdometry) ++ballOdomRecovered_;
                updateBallPrediction();
            }
        }
        if (measured) applyBallObservationResult(accepted ? &*frame.ball : nullptr,realMiss);
        ballObservationQueue_.pop_front();
    }
}

void Brain::resetBallTracking(const std::string &reason) {
    teamBallModel_.reset(worldTime());
    tree->setEntry<bool>("tm_ball_pos_reliable", false);
    data->teamBallAge = 8.;
    data->tmBallVelocity = {};
    visualTracks_.clear();
    opponentModel_.clear();
    teammatePoseFilters_ = {};
    openingPass_.scan = {};
    for (auto& player : restart_.players) player.clear();
    if (ballStateEstimator)
        ballStateEstimator->reset();
    ballEstimate_ = {};
    flightPercept_={};
    if (!restart_.departed) {
        restart_.departure = {};
        restart_.passArmed = false;
    }
    restart_.launch = {};
    opponentRestart_.movement={};
    simBallEstimate_ = {};
    simBallSeenTime_ = -1.;
    fieldIntercept_ = {};
    fieldContact_ = {};
    localBlock_ = {};
    reservedLane_ = {};
    cornerSecondBall_={};
    interceptFrame_ = -1.;
    restartTouch_.forgetVision(); // re-localization is not evidence of a different player's touch
    ballVisibility_ = {};
    ballObservationQueue_.clear();
    ballStandingSince_ = 0.;
    ballTrackingReason_ = reason;
    data->ballDetected = data->reliableBallPredict = data->ballEstIsRolling = false;
    data->ballEstVelX = data->ballEstVelY = data->ballEstSpeed = 0.;
    data->ball.timePoint = rclcpp::Time(0, 0, RCL_ROS_TIME);
    data->predictedBallPos.clear();
    tree->setEntry<bool>("ball_location_known", false);
    lastDetectionFrameTime_ = rclcpp::Time(0, 0, RCL_ROS_TIME);
    incomingPass_={};
    openPass_={};
}

void Brain::logBallTracking() {
    const double now = get_clock()->now().seconds();
    if (!ballTrackingPublisher_ ||
        (now >= ballTrackingLastLog_ && now - ballTrackingLastLog_ < ballTrackingParameters_.logInterval))
        return;
    ballTrackingLastLog_ = now;
    const char *controlReason = ball_state_estimator::controlRejection(
        ballEstimate_, now, ballTrackingParameters_);
    std::ostringstream text;
    text << std::setprecision(6) << "stamp=" << std::fixed << now << " " << ballTrackingConfigText_
         << " reason=" << ballTrackingReason_ << " accepted=" << ballStateEstimator->accepted
         << " rejected=" << ballStateEstimator->rejected + ballInputRejected_
         << " odom_wait=" << ballOdomDeferred_ << " odom_recovered=" << ballOdomRecovered_
         << " odom_rejected=" << ballOdomRejected_ << " foot_contacts=" << ballStateEstimator->contacts
         << " measurement_in_stand=" << ballMeasurementInStand_
         << " raw_stamp=" << rawBall_.timePoint.seconds() << " raw_xy=" << rawBall_.posToRobot.x << ','
         << rawBall_.posToRobot.y << " observation_age_ms=" << ballObservationAgeMs_
         << " odom_match_ms=" << ballOdomAgeMs_ << " valid=" << ballEstimate_.valid
         << " control_usable=" << bhumanBallUsable()
         << " control_ball_reason=" << (controlReason ? controlReason : "usable")
         << " odom_source_age_ms=" << (data->timeLastOdom.nanoseconds() > 0 ?
             (now-data->timeLastOdom.seconds())*1000. : -1.)
         << " estimate_stamp=" << ballEstimate_.time << " reference_odom="
         << ballReferenceOdom_.x << ',' << ballReferenceOdom_.y << ',' << ballReferenceOdom_.theta
         << " rolling=" << ballEstimate_.rolling << " estimate_xy=" << ballEstimate_.position.x() << ','
         << ballEstimate_.position.y() << " velocity_xy=" << ballEstimate_.velocity.x() << ','
         << ballEstimate_.velocity.y()
         << " stddev_xy=" << std::sqrt(std::max(0., ballEstimate_.covariance(0, 0))) << ','
         << std::sqrt(std::max(0., ballEstimate_.covariance(1, 1))) << " last_seen_age_ms="
         << (ballEstimate_.lastSeen > 0 ? (now - ballEstimate_.lastSeen) * 1000. : -1.)
         << " hypotheses=" << ballStateEstimator->stationaryCount() << ','
         << ballStateEstimator->rollingCount();
    std_msgs::msg::String msg;
    msg.data = text.str();
    ballTrackingPublisher_->publish(msg);
    if (data->tmImInVisualKick) {
        RCLCPP_INFO(get_logger(),
            "ball_track_kick reason=%s seen_ms=%.0f odom_match_ms=%.1f odom_wait=%llu odom_recovered=%llu odom_rejected=%llu foot_contacts=%llu",
            ballTrackingReason_.c_str(), ballEstimate_.lastSeen>0.?1000.*(now-ballEstimate_.lastSeen):-1., ballOdomAgeMs_,
            static_cast<unsigned long long>(ballOdomDeferred_), static_cast<unsigned long long>(ballOdomRecovered_),
            static_cast<unsigned long long>(ballOdomRejected_), static_cast<unsigned long long>(ballStateEstimator->contacts));
    }
    log->setTimeNow();
    log->log("debug/ball_tracking", rerun::TextLog(msg.data));
}

bool Brain::bhumanBallUsable() {
    if (odomRuntimeId_.empty() || data->timeLastOdom.nanoseconds() <= 0) return false;
    const double now = get_clock()->now().seconds();
    const double odomAge = now - data->timeLastOdom.seconds();
    // Search/attention can use memory; motion needs a current odometry
    // frame to put the observation on the ground at the right place.
    if (odomAge < 0. || odomAge > (useSimBallModel_?.50:.12)) return false;
    if (useSimBallModel_) {
        // The camera/model age is simulation time. The stamp age above
        // still prevents use of a stale ROS/odometry stream.
        const double estimateAge=now-ballEstimate_.time;
        return ballEstimate_.valid && simTeamTime_>=0. && simBallSeenTime_>=0. &&
            simBallSeenTime_<=simTeamTime_ && strategyBallAge()<=ballTrackingParameters_.maxObservationAge &&
            estimateAge>=0. && estimateAge<=.30 && ballEstimate_.position.allFinite() &&
            ballEstimate_.velocity.allFinite();
    }
    return ball_state_estimator::controlRejection(ballEstimate_, now, ballTrackingParameters_) == nullptr;
}

void Brain::walkRollingIntercept(double vx, double vy, double yawVelocity, double seconds, double facing) {
    const double age=strategyBallAge();
    if (client->interceptStepSupported() && bhumanBallUsable() && age>=0. && age<=.22 &&
        ballEstimate_.velocity.norm()>=.30 && seconds>0. && seconds<=4.) {
        // Position, velocity and odometry all refer to this estimate. The
        // receiver may use the proposed point to select a role, but motion must
        // solve the actual locally measured trajectory through the next step.
        const auto& p=ballEstimate_.position;
        const auto& v=ballEstimate_.velocity;
        const auto& o=ballReferenceOdom_;
        namespace clock_units = robocup_common::time;
        const RobotClient::RollingIntercept sample{p.x(),p.y(),v.x(),v.y(),o.x,o.y,o.theta,seconds,facing,
            clock_units::secondsToNanoseconds(ballEstimate_.time),
            clock_units::secondsToNanoseconds(ballEstimate_.lastSeen),
            useSimBallModel_?clock_units::secondsToMicroseconds(simTeamTime_):-1,
            useSimBallModel_?clock_units::secondsToMicroseconds(simBallSeenTime_):-1,odomRuntimeId_};
        client->setVelocity(vx,vy,yawVelocity,false,false,false,&sample);
    } else client->setVelocity(vx,vy,yawVelocity,false,false,false);
}

Brain::BallFlightSample Brain::flightObservation() const {
    if (useSimBallModel_) return {{data->ball.posToField.x,data->ball.posToField.y},
        {data->ballEstVelX,data->ballEstVelY},simBallSeenTime_};
    auto sample=flightPercept_; // captured in stable odometry coordinates
    const auto& toField=data->odomToField;
    const auto rotation=Eigen::Rotation2Dd(toField.theta);
    const auto pos=rotation*Eigen::Vector2d(sample.position.x,sample.position.y);
    const auto vel=rotation*Eigen::Vector2d(sample.velocity.x,sample.velocity.y);
    sample.position={pos.x()+toField.x,pos.y()+toField.y};
    sample.velocity={vel.x(),vel.y()};
    return sample;
}

double Brain::strategyBallAge() {
    if (useSimBallModel_ && simBallSeenTime_ >= 0.)
        return std::max(0., simTeamTime_ - simBallSeenTime_);
    return data->ball.timePoint.nanoseconds() > 0 ? msecsSince(data->ball.timePoint) * .001 : 8.;
}

double Brain::teamReportAge(const TMStatus& mate) {
    if (useSimBallModel_ && simTeamTime_>=0. && mate.simSourceTime>=0.)
        return std::max(0.,simTeamTime_-mate.simSourceTime);
    if (mate.receivedAt==std::chrono::steady_clock::time_point{}) return 1e6;
    return std::chrono::duration<double>(std::chrono::steady_clock::now()-mate.receivedAt).count()
        +mate.ageOnArrival;
}

void Brain::lookAtBHumanBallModel() {
    // B-Human LookAtBall uses a point on the ground, with the ball model
    // propagated 200 ms ahead. A detector box is not needed.
    const double age = strategyBallAge();
    const bool local = tree->getEntry<bool>("ball_location_known") && age >= 0.;
    const bool own = !team_world::useTeamBall(local, age, ballVisibility_.disappeared(),
        tree->getEntry<bool>("tm_ball_pos_reliable"), data->teamBallAge);
    if (own && (!local || age > 2. || (ballVisibility_.disappeared() && age > .5))) return;
    const auto &ball = own ? data->ball : data->tmBall;
    double x = ball.posToField.x, y = ball.posToField.y;
    if (own) {
        double vx = data->ballEstVelX, vy = data->ballEstVelY;
        ball_state_estimator::BallPhysics::propagateWithSpeedFriction(
            x, y, vx, vy, .2, ballTrackingParameters_.friction, 0.);
    }
    const auto relative = data->field2robot({x, y, 0.});
    client->moveHead(std::atan2(config->robotHeight - .095, std::hypot(relative.x, relative.y)),
                     std::atan2(relative.y, relative.x));
}

void Brain::stampedOdometerCallback(const booster_msgs::msg::RpcRespMsg &msg) {
    std::lock_guard<std::recursive_mutex> stateLock(brainStateMutex_);
    try {
        const auto body = nlohmann::json::parse(msg.body);
        if (body.at("protocol").get<int>() != 1) return;
        const auto runtime = body.at("runtime_id").get<std::string>();
        const int64_t ns = body.at("stamp_ns").get<int64_t>();
        if (runtime.empty() || ns <= 0) return;
        const rclcpp::Time stamp(ns, RCL_ROS_TIME);
        const double age = (get_clock()->now() - stamp).seconds();
        if (age < 0. || age > .5) return;
        if (bhumanHeadPose_ && body.value("kinematics_version", 0) == 1 && body.value("head_pose_valid", false)) {
            const auto &head = body.at("head_to_ground");
            geometry_msgs::msg::PoseStamped head_msg;
            head_msg.header.stamp = stamp;
            head_msg.pose.position.x = head.at(0).get<double>();
            head_msg.pose.position.y = head.at(1).get<double>();
            head_msg.pose.position.z = head.at(2).get<double>();
            head_msg.pose.orientation.x = head.at(3).get<double>();
            head_msg.pose.orientation.y = head.at(4).get<double>();
            head_msg.pose.orientation.z = head.at(5).get<double>();
            head_msg.pose.orientation.w = head.at(6).get<double>();
            headPoseCallback(head_msg);
        }
        const auto &pose = body.at("pose");
        booster_interface::msg::Odometer odom;
        odom.x = pose.at(0).get<double>(); odom.y = pose.at(1).get<double>(); odom.theta = pose.at(2).get<double>();
        if (!std::isfinite(odom.x) || !std::isfinite(odom.y) || !std::isfinite(odom.theta)) return;
        if (runtime != odomRuntimeId_) {
            fieldUkf_.clear();
            resetBallTracking("motion_runtime_changed");
            std::lock_guard<std::mutex> lock(odomPoseBufferMutex_);
            odomPoseBuffer_.clear();
            data->timeLastOdom = rclcpp::Time(0, 0, RCL_ROS_TIME);
            odomRuntimeId_ = runtime;
        }
        // Factory walking has a valid measured head pose, but BHuman has not
        // started its odometry frame yet. Never feed that frozen pose to a track.
        if (!body.value("odometry_valid", false) || stamp <= data->timeLastOdom) return;
        stampedFeet_.reset();
        if (!useSimBallModel_ && body.value("feet_valid", false)) {
            const auto &feet = body.at("feet");
            ball_state_estimator::FootSample sample{{feet.at(0).get<double>(), feet.at(1).get<double>()},
                                                    {feet.at(2).get<double>(), feet.at(3).get<double>()},
                                                    stamp.seconds()};
            if (sample.left.allFinite() && sample.right.allFinite()) stampedFeet_ = sample;
        }
        applyOdometry(odom, stamp);
        // The local DDS snapshot refers to the sensors' stamp; the Rerun row
        // timestamp is receipt/processing time. Older runners expose odometry
        // alone. Never interpret an absent step report as "not adopted".
        if (const int token=receiveTraceToken()) {
            const auto step=body.find("pass_step");
            const bool feedback=step!=body.end() && step->is_object() && step->contains("token") &&
                (*step)["token"]==token;
            const bool active=feedback && step->contains("intercept_active") && (*step)["intercept_active"]==true;
            log->passSample("pass/motion_feedback",format("%d:%d:%d",token,feedback,active),25.,[&] {
                return format("token=%d sensor_ns=%lld odom_m_rad=(%.4f,%.4f,%.4f) runtime=%.64s step=%.520s",
                    token,static_cast<long long>(ns),odom.x,odom.y,odom.theta,runtime.c_str(),
                    feedback?step->dump().c_str():"unreported");
            });
        }
        if (useSimBallModel_) {
            const auto model = body.find("simulation_ball_model");
            if (model == body.end()) return;
            const double frameTime = model->at("frame_us").get<int64_t>() * 1e-6;
            if (frameTime < simTeamTime_) {
                resetBallTracking("simulation_time_rewind");
                data->sentBallKnown = false;
                for (auto& mate : data->tmStatus) mate = {};
            }
            simTeamTime_ = frameTime;
            const auto simulatorSeen = model->at("seen_us").get<int64_t>();
            simBallSeenTime_ = simulatorSeen < 0 ? -1. : simulatorSeen * 1e-6;
            const int64_t seen = model->at("seen_stamp_ns").get<int64_t>();
            const auto &p = model->at("position"), &v = model->at("velocity");
            ball_state_estimator::Estimate estimate;
            estimate.position = {p.at(0).get<double>(), p.at(1).get<double>()};
            estimate.velocity = {v.at(0).get<double>(), v.at(1).get<double>()};
            estimate.valid = seen > 0 && seen <= ns && estimate.position.allFinite() && estimate.velocity.allFinite();
            estimate.rolling = estimate.velocity.norm() >= ballTrackingParameters_.minSpeed;
            estimate.time = stamp.seconds();
            estimate.lastSeen = seen * 1e-9;
            simBallEstimate_ = estimate;
            ballTrackingReason_ = !estimate.valid ? "simulation_no_ball" :
                model->at("seen").get<bool>() ? "simulation_ball_seen" : "simulation_ball_predicted";
            data->ballDetected = estimate.valid && model->at("seen").get<bool>();
            data->ball.timePoint = estimate.valid ? rclcpp::Time(seen, RCL_ROS_TIME) : rclcpp::Time(0, 0, RCL_ROS_TIME);
            data->ball.confidence = estimate.valid ? 100. : 0.;
            data->lose_ball = !estimate.valid || now() - data->ball.timePoint >
                rclcpp::Duration::from_seconds(get_parameter("strategy.ball_memory_timeout").as_double());
        }
    } catch (const std::exception &e) {
        RCLCPP_WARN_THROTTLE(get_logger(), *get_clock(), 2000, "Invalid stamped motion odometry: %s", e.what());
    }
}
