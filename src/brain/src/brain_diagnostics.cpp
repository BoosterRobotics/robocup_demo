// Visual overlays, event traces and audio feedback.

#include "brain.h"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iomanip>
#include <map>
#include <sstream>
#include "utils/math.h"
#include "utils/misc.h"
#include "utils/print.h"

using namespace std;

void Brain::playSound(string soundName, double blockMsecs, bool allowRepeat)
{
    if (!pubSoundPlay) return;

    static string _lastSound;
    static rclcpp::Time _lastTime;
    static double _lastBlockMsecs = 0;

    auto now = get_clock()->now();
    if (msecsSince(_lastTime) < _lastBlockMsecs) return;

    if (_lastSound == soundName && (!allowRepeat)) return;

    // else

    std_msgs::msg::String msg;
    msg.data = soundName;
    pubSoundPlay->publish(msg);

    _lastBlockMsecs = blockMsecs;
    _lastTime = now;
    _lastSound = soundName;
}

void Brain::speak(string text, bool allowRepeat)
{
    if (!pubSpeak || !config->soundEnable || config->soundPack != "espeak") return;

    constexpr double COOLDOWN_MSECS = 2000.;
    static string _lastText;
    static rclcpp::Time _lastTime;
    if (msecsSince(_lastTime) < COOLDOWN_MSECS || (_lastText == text && !allowRepeat)) return;

    _lastTime = get_clock()->now();
    std_msgs::msg::String msg;
    msg.data = text;
    pubSpeak->publish(msg);

    _lastText = text;
}

void Brain::logDetection(const vector<GameObject> &gameObjects, bool logBoundingBox) {
    if (gameObjects.empty()) {
        if (logBoundingBox) log->log("image/detection_boxes", rerun::Clear::FLAT);
        log->log("field/detection_points", rerun::Clear::FLAT);
        return;
    }

    const bool drawPoints = log->visualDue("field/detection_points");
    const bool drawBoxes = logBoundingBox && log->visualDue("image/detection_boxes");
    if (!drawPoints && !drawBoxes) return;
    log->setTimeSeconds(gameObjects.front().timePoint.seconds());

    static const map<std::string, rerun::Color> detectColorMap = {
        {"LCross", rerun::Color(0xFFFF00FF)},
        {"TCross", rerun::Color(0x00FF00FF)},
        {"XCross", rerun::Color(0x0000FFFF)},
        {"Person", rerun::Color(0xFF00FFFF)},
        {"Goalpost", rerun::Color(0x00FFFFFF)},
        {"Opponent", rerun::Color(0xFF0000FF)},
        {"PenaltyPoint", rerun::Color(0xFF9900FF)},
    };

    vector<rerun::Vec2D> mins, sizes, points;
    vector<rerun::Text> labels;
    vector<rerun::Color> colors;
    colors.reserve(gameObjects.size());
    if (drawBoxes) {
        mins.reserve(gameObjects.size());
        sizes.reserve(gameObjects.size());
        labels.reserve(gameObjects.size());
    }
    if (drawPoints) points.reserve(gameObjects.size());

    for (const auto& obj : gameObjects) {
        const auto& label = obj.label;
        if (drawBoxes) {
            labels.emplace_back(format("%s x:%.2f y:%.2f c:%.1f",
                label == "Opponent" || label == "Person" ? (label + "[" + obj.color + "]").c_str() : label.c_str(),
                obj.posToRobot.x, obj.posToRobot.y, obj.confidence));
            const auto& box = obj.boundingBox;
            mins.push_back({box.xmin, box.ymin});
            sizes.push_back({box.xmax - box.xmin, box.ymax - box.ymin});
        }
        if (drawPoints) points.push_back({obj.posToField.x, -obj.posToField.y});

        const auto it = detectColorMap.find(label);
        auto color = it == detectColorMap.end() ? rerun::Color(0xFFFFFFFF) : it->second;
        if (label == "Ball") {
            if (obj.confidence < config->ballConfidenceThreshold) color = rerun::Color(0xAAAAAAFF);
            else if (isBallOut(0.2, 10.0)) color = rerun::Color(0x000000FF);
        }
        colors.push_back(color);
    }

    if (drawBoxes)
        log->log("image/detection_boxes",
                 rerun::Boxes2D::from_mins_and_sizes(mins, sizes).with_labels(labels).with_colors(colors));
    if (drawPoints)
        log->log("field/detection_points", rerun::Points2D(points).with_colors(colors).with_radii(0.1));
}

void Brain::logTeammates(int numOfPlayers, int selfIdx) {
    log->setTimeNow();
    for (int i = 0; i < numOfPlayers; ++i) {
        if (i == selfIdx || data->penalty[i] != PENALTY_NONE) continue;
        const auto& tm = data->tmStatus[i];
        const auto robotPath = format("field/teammate-%d", i + 1);
        if (log->visualDue(robotPath)) {
            const auto color = !tm.isAlive ? 0x006666FF : tm.isLead ? 0x00FFFFFF : 0x00CCCCFF;
            log->logRobot(robotPath, tm.robotPoseToField, color, format("ID: %d, Cost: %.1f", i + 1, tm.cost));
        }
        log->logBall(format("tm_ball-%d", i + 1), tm.ballPosToField,
            tm.ballDetected ? 0x00FFFFFF : (tm.isAlive ? 0x006666FF : 0x003333FF),
            tm.ballConfidence, tm.ballLocationKnown);
    }
}

void Brain::logMemRobots(const vector<GameObject>& rbts) {
    if (!log->enabled()) return;
    if (rbts.empty()) {
        log->log("field/mem_robots", rerun::Clear::FLAT);
        log->log("field/robots", rerun::Clear::FLAT);
        return;
    }
    if (!log->visualDue("field/robots")) return;
    log->setTimeNow();
    vector<rerun::LineStrip2D> lines;
    lines.reserve(rbts.size() * 2);
    for (const auto &rbt : rbts) {
        const auto &pos = rbt.posToField;
        lines.push_back(log->circle(pos.x, -pos.y, 0.3));
        lines.emplace_back(rerun::LineStrip2D({{pos.x, -pos.y}, {pos.x - 0.6, -pos.y}}));
    }
    log->log("field/robots", rerun::LineStrips2D(lines).with_colors(0xFF0000FF).with_radii(0.01));
}

void Brain::logObstacles() {
    if (!log->visualDue("field/obstacles")) return;
    // log->setTimeNow();
    // time is set on the outside

    // Record occupied obstacle cells.
    auto obs = data->getObstacles();
    vector<rerun::Vec2D> points;
    vector<rerun::Color> colors;
    vector<rerun::Text> labels;
    const int occThreshold = get_parameter("obstacle_avoidance.occupancy_threshold").as_int();
    const double mem_msecs = get_parameter("obstacle_avoidance.obstacle_memory_msecs").as_double();
    for (const auto& o : obs) {

        if (o.confidence < occThreshold) continue; // Hide cells below the occupancy threshold.

        points.push_back(rerun::Vec2D{o.posToField.x, -o.posToField.y});
        auto age = msecsSince(o.timePoint);
        uint8_t alpha = static_cast<uint8_t>(0xFF - 0xFF * age / mem_msecs);
        uint32_t color = (o.confidence > occThreshold) ? (0xFF000000 | alpha) : (0xFFFF0000 | alpha);
        colors.push_back(rerun::Color(color));

        labels.push_back(rerun::Text(format("count: %.0f age: %.0fms", o.confidence, age)));
    }
    log->log(
        "field/obstacles",
        rerun::Points2D(points)
        .with_colors(colors)
        .with_labels(labels)
        .with_radii(0.1)
    );
}

void Brain::logDepth(const depth_obstacles::Grid &grid, const depth_obstacles::Parameters &parameters) {
    if (!log->depthDue()) return;
    // Use the exact per-frame settings used to compute this grid.
    const int grid_x_count = grid.width(), grid_y_count = grid.height();
    const double grid_size = parameters.gridSize;
    const double x_min = 0., y_min = -parameters.maxY;
    vector<rerun::Vec3D> points_robot;
    points_robot.reserve(grid.points().size());
    for (const auto &point : grid.points()) points_robot.push_back({point[0], point[1], point[2]});

    // Record raw points and the occupancy grid.
    vector<rerun::Position3D> vertices;
    vector<rerun::Color> vertex_colors;
    vector<array<uint32_t, 3>> triangle_indices;
    const int OCCUPANCY_THRESHOLD = get_parameter("obstacle_avoidance.occupancy_threshold").as_int(); // Display threshold.

    for (int i = 0; i < grid_x_count; i++) {
        for (int j = 0; j < grid_y_count; j++) {
            if (grid.at(i, j) > 0) {
                // Compute the four corners of an occupied cell.
                double x0 = x_min + i * grid_size;
                double y0 = y_min + j * grid_size;
                double x1 = x0 + grid_size;
                double y1 = y0 + grid_size;

                // Append the four vertices.
                uint32_t base_index = vertices.size();
                vertices.push_back({x0, y0, 0.0});
                vertices.push_back({x1, y0, 0.0});
                vertices.push_back({x1, y1, 0.0});
                vertices.push_back({x0, y1, 0.0});

                // Color the cell by occupancy.
                rerun::Color color;
                if (grid.at(i, j) > OCCUPANCY_THRESHOLD) {
                    color = rerun::Color(255, 0, 0, 255);  // Occupied.
                } else {
                    color = rerun::Color(255, 255, 0, 255);  // Below threshold.
                }
                vertex_colors.push_back(color);
                vertex_colors.push_back(color);
                vertex_colors.push_back(color);
                vertex_colors.push_back(color);

                // Render each quadrilateral as two triangles.
                triangle_indices.push_back({base_index, base_index + 1, base_index + 2});
                triangle_indices.push_back({base_index, base_index + 2, base_index + 3});
            }
        }
    }

    vector<uint32_t> point_colors;
    point_colors.reserve(points_robot.size());
    const double obstacleMinHeight = parameters.minHeight;
    for (auto &point : points_robot) {
        float z_val = std::clamp(point.z(), 0.0f, 1.0f);
        if (z_val < obstacleMinHeight) {
            point_colors.push_back(0x0000FFFF);
        } else {
            uint8_t r = static_cast<uint8_t>(z_val * 255);
            uint8_t g = static_cast<uint8_t>((1 - z_val) * 255);
            point_colors.push_back((r << 24) | (g << 16) | 0xFF);
        }
    }

    log->log("depth/depth_points",
            rerun::Points3D(points_robot)
                .with_radii(0.01)
                .with_colors(point_colors)
    );

    log->log("depth/grid_mesh",
            rerun::Mesh3D(vertices)
                .with_vertex_colors(vertex_colors)
                .with_triangle_indices(triangle_indices)
    );

    // Show the ball exclusion box.
    double r = parameters.ballRadius;
    double h = parameters.ballHeight;
    log->log(
        "depth/ball_exclusion_box",
        rerun::Boxes3D::from_centers_and_half_sizes(
            {{ parameters.ballX, parameters.ballY, h/2}},
            {{ r, r, h/2}})
        .with_colors(0x00FF0044)     // Translucent green.
    );
}

void Brain::logDebugInfo() {
    if (!log->enabled()) return;
    log->setTimeNow();
    const string motionState = format("control=%d recovery=%d mode=%d",
        tree->getEntry<int>("control_state"), static_cast<int>(data->recoveryState),
        data->currentRobotModeIndex);
    log->logState("event/motion_state", motionState, rerun::TextLog(motionState));
    string gameState = tree->getEntry<string>("gc_game_state");
    string gameSubState = tree->getEntry<string>("gc_game_sub_state");
    string gameSubStateType = tree->getEntry<string>("gc_game_sub_state_type");
    string isLead = data->tmImLead ? "ON" : "OFF";
    string decision = tree->getEntry<string>("decision");
    string freeKickKickingOff = data->isFreekickKickingOff ? "YES" : "NO";
    string directShoot = data->isDirectShoot ? "YES" : "NO";
    string primaryStriker = isPrimaryStriker() ? "YES" : "NO";
    const auto summary = format("Game State: %s, SubState: %s, SubStateType: %s, Lead: %s, Decision: %s, FreeKickKickingOff: %s, DirectShoot: %s, PrimaryStriker: %s",
        gameState.c_str(), gameSubState.c_str(), gameSubStateType.c_str(), isLead.c_str(), decision.c_str(), freeKickKickingOff.c_str(), directShoot.c_str(), primaryStriker.c_str());
    log->logState("debug/brain_tick", summary, rerun::TextLog(summary));
    log->log("debug/my_cost_scalar", rerun::Scalar(data->tmMyCost));
    log->log("debug/my_lead_scalar", rerun::Scalar(data->tmImLead));
}

void Brain::updateLogFile() {
    if (config->rerunLogEnableFile && msecsSince(data->timeLastLogSave) > config->rerunLogMaxFileMins * 60000)
        log->updateLogFilePath();
}

void Brain::logLags() {
    if (!log->enabled()) return;
    log->setTimeNow();
    const auto record = [&](const char* imagePath, const char* seriesPath, const char* label,
                            double lag, double y, double warning, double error) {
        // Geometry and scalar series have independent sampling frequencies.
        if (log->visualDue(imagePath)) {
            const auto color = lag > error ? 0xFF0000FF : lag > warning ? 0xFFFF00FF : 0x00FF00FF;
            const double width = std::min(lag, static_cast<double>(config->camPixX));
            log->log(imagePath,
                rerun::LineStrips2D(rerun::LineStrip2D({{10., y}, {10. + width, y}}))
                    .with_colors(color)
                    .with_radii(2.0)
                    .with_draw_order(10)
                    .with_labels({format("%s %.0fms", label, lag)}));
        }
        log->log(seriesPath, rerun::Scalar(lag));
    };
    record("image/detection_lag", "performance/detection_lag_timeseries",
           "Det Lag", msecsSince(data->timeLastDet), -150., 100., 500.);
    record("image/fieldline_detection_lag", "performance/fieldline_detection_lag_timeseries",
           "Line Det Lag", msecsSince(data->timeLastLineDet), -100., 100., 500.);
    record("image/gamecontrol_lag", "performance/gamecontrol_lag_timeseries",
           "GC Lag", msecsSince(data->timeLastGamecontrolMsg), -50., 1000., 5000.);
}

void Brain::statusReport() {
    const double detectionAge=msecsSince(data->timeLastDet);
    const bool camOK=detectionAge<1000.;
    if (!camOK)
        RCLCPP_WARN_THROTTLE(get_logger(),*get_clock(),5000,
            "vision_stale player=%d detection_age_ms=%.0f line_age_ms=%.0f",
            config->playerId,detectionAge,msecsSince(data->timeLastLineDet));
    if (!config->soundEnable || config->soundPack != "espeak") return;

    static string lastReport = "";
    string report;
    bool gcOK = msecsSince(data->timeLastGamecontrolMsg) < 1000;

    if (camOK && gcOK) {
        report = "Team" + to_string(config->teamId) + " Player " + to_string(config->playerId) + " " + tree->getEntry<string>("player_role") + " " + " OK";
    } else {
        report = "";
        if (!camOK) report += "camera lost";
        if (!gcOK) report += "gamecontrol lost";
    }
    if (lastReport != report) {
        speak(report);
        lastReport = report;
    }
}

void Brain::playSoundForFun() {
    string soundPack = config->soundPack;
    if (config->soundEnable && soundPack != "espeak") {
        string gcGameState = tree->getEntry<string>("gc_game_state");

        static bool gameStarted = false;
        if (gcGameState == "PLAY") gameStarted = true;
        if (gcGameState == "READY")
        {
            if (!gameStarted) playSound(soundPack + "-ready", 2000);
            else if (tree->getEntry<bool>("we_just_scored")) playSound(soundPack + "-celebrate", 2000);
            else playSound(soundPack + "-regret", 2000);
        }

        if (gcGameState == "PLAY") {
            auto decision = tree->getEntry<string>("decision");
            if (decision == "chase") playSound(soundPack + "-chase", 5000);
            else if (decision == "adjust") playSound(soundPack + "-adjust", 2000);
            else if (decision == "kick") playSound(soundPack + "-kick", 2000);
        }
    }
}

// Each robot uses its own ROS timeline. Pair radio rows across robots by
// (sender, session, sequence) and the shared referee reference, not wall time.
void Brain::tracePassRadio(const team_radio::Snapshot& p, bool sending,
                           const char* disposition, double age, bool retry) {
    // All players need the flight trace to diagnose a contested reception.
    if (!log->enabled() || (!p.intent.offerTo && !team_play::acknowledged(p.intent) &&
        !opening_pass::reservedToken(p.intent.token))) return;
    log->setTimeNow();
    log->logEvent(sending ? "pass/radio_tx" : "pass/radio_rx", rerun::TextLog(format(
        "sender=%d session=%u seq=%u receiver=%d token=%u ready_token=%u possession=%d armed=%d flight=%d "
        "result=%s age_ms=%.1f retry=%d clock=%d referee_packet=%u source_ms=%u",
        int(p.player),p.session,p.sequence,int(p.intent.offerTo),unsigned(p.intent.token),
        unsigned(team_play::acknowledged(p.intent)),team_play::possession(p.intent),p.status.passArmed,
        team_play::inFlight(p.intent),disposition,age<0.?-1.:age*1000.,retry,int(p.clockKind),unsigned(p.refereePacket),p.sourceMs)));
}

void Brain::traceOpeningPass(const char* gate, double elapsed, double offered, bool ready) {
    if (!log->enabled()) return;
    const auto& p=openingPass_;
    const auto token=unsigned(openingKickoff_.token());
    log->passSample("pass/opening",format("%u:%s:%d",token,gate,p.armed),5.,[&] {
        return format("taker=%d receiver=%d token=%u gate=%s kickoff_s=%.3f offer_s=%.3f "
            "ready=%d armed=%d flight=%d origin=(%.2f,%.2f) target=(%.2f,%.2f) target_mps=%.2f",
            config->playerId,p.receiver,token,gate,elapsed,offered,ready,p.armed,p.flightAt>=0.,
            p.origin.x,p.origin.y,p.target.x,p.target.y,kick_distance::nativeSpeedForLength(p.length));
    });
}

int Brain::receiveTraceToken() const {
    return receiveTraceToken_ && std::chrono::steady_clock::now()<receiveTraceUntil_ ? receiveTraceToken_ : 0;
}

void Brain::tracePassReception(const char* phase, const char* reason) {
    const auto& r=incomingPass_;
    if (!log->enabled()) return;
    if (std::string_view(phase)=="local_intercept") {
        const auto& pose=data->receiveTarget;
        log->passSample("pass/local_intercept",reason,10.,[&] {
            return format("receiver=%d sender=%d token=%u flight=%d lead=%d seen_age_ms=%.1f "
                "stance_field_m=(%.3f,%.3f) facing_rad=%.3f eta_s=%.3f",
                config->playerId,r.sender,unsigned(r.token),data->receiveFlight,data->tmImLead,
                strategyBallAge()*1000.,pose.x,pose.y,pose.theta,data->receiveInterceptTime);
        });
        return;
    }
    if (!r.sender || !r.token) return;
    // Include the brief interval after acquisition/expiry: it distinguishes
    // a step completing from a turn or a transition to the regular ball skill.
    receiveTraceToken_=r.token;
    receiveTraceUntil_=std::chrono::steady_clock::now()+std::chrono::milliseconds(650);
    const auto key=format("%u:%s:%s:%d:%d",unsigned(r.token),phase,reason,r.armed,r.confirmedFlight);
    log->passSample("pass/receive",key,10.,[&] {
        const double now=useSimBallModel_ && simTeamTime_>=0. ? simTeamTime_ : get_clock()->now().seconds();
        const auto& b=data->ball;
        return format("receiver=%d sender=%d session=%u seq=%u token=%u phase=%s reason=%s armed=%d "
            "radio_flight=%d flight=%d ready_token=%u eta_s=%.3f report_age_s=%.3f seen_age_ms=%.1f "
            "ball_body_m=(%.3f,%.3f) ball_field_m=(%.3f,%.3f) ball_field_mps=(%.3f,%.3f) target_field_m=(%.3f,%.3f) "
            "roll_m=%.3f arrival_mps=%.3f toe_gap_m=%.3f forward_limit_mps=%.3f "
            "stance_field_m=(%.3f,%.3f) facing_rad=%.3f",
            config->playerId,r.sender,r.session,r.sequence,unsigned(r.token),phase,reason,r.armed,r.confirmedFlight,
            r.flyingAt>0.,unsigned(team_play::acknowledged(data->teamIntent)),data->receiveInterceptTime,
            r.lastAnnouncement>0.?now-r.lastAnnouncement:-1.,strategyBallAge()*1000.,
            b.posToRobot.x,b.posToRobot.y,b.posToField.x,b.posToField.y,data->ballEstVelX,data->ballEstVelY,
            r.target.x,r.target.y,r.approach.prediction.remaining,r.approach.prediction.arrivalSpeed,
            r.approach.prediction.gap,data->receiveForwardLimit.value_or(-1.),
            data->receiveTarget.x,data->receiveTarget.y,data->receiveTarget.theta);
    });
}
