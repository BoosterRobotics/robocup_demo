// Query the SDK mode and report robot, match and field diagnostics at low frequency.

#include "brain.h"
#include <algorithm>
#include <cctype>
#include <cmath>
#include <functional>
#include <iomanip>
#include <sstream>
#include "utils/math.h"
#include "utils/misc.h"
#include "utils/print.h"

using namespace std;

using std::placeholders::_1;

namespace
{
bool extractJsonIntField(const std::string &json, const std::string &field, int *value)
{
    if (value == nullptr)
        return false;

    const std::string key = "\"" + field + "\"";
    size_t pos = json.find(key);
    if (pos == std::string::npos)
        return false;

    pos = json.find(':', pos + key.size());
    if (pos == std::string::npos)
        return false;

    ++pos;
    while (pos < json.size() && std::isspace(static_cast<unsigned char>(json[pos])))
        ++pos;
    if (pos < json.size() && json[pos] == '"')
        ++pos;

    const size_t start = pos;
    if (pos < json.size() && (json[pos] == '-' || json[pos] == '+'))
        ++pos;
    while (pos < json.size() && std::isdigit(static_cast<unsigned char>(json[pos])))
        ++pos;

    if (pos == start ||
        (pos == start + 1 && (json[start] == '-' || json[start] == '+')))
        return false;

    try {
        *value = std::stoi(json.substr(start, pos - start));
    } catch (const std::exception &) {
        return false;
    }
    return true;
}
} // namespace

void Brain::setupLowFrequencyDiagnostics()
{
    get_parameter("debug.low_frequency_status.enable", lowFrequencyStatusEnable_);
    get_parameter("debug.low_frequency_status.mode_enable", lowFrequencyStatusModeEnable_);
    get_parameter("debug.low_frequency_status.field_ascii_enable", lowFrequencyStatusFieldAsciiEnable_);
    get_parameter("debug.low_frequency_status.log_interval_ms", lowFrequencyStatusLogIntervalMs_);
    get_parameter("debug.low_frequency_status.mode_query_interval_ms", lowFrequencyStatusModeQueryIntervalMs_);
    get_parameter("debug.low_frequency_status.mode_query_timeout_ms", lowFrequencyStatusModeQueryTimeoutMs_);
    get_parameter("debug.low_frequency_status.field_ascii_interval_ms", lowFrequencyStatusFieldAsciiIntervalMs_);
    get_parameter("debug.low_frequency_status.field_ascii_char_aspect", lowFrequencyStatusFieldAsciiCharAspect_);
    get_parameter("debug.low_frequency_status.field_ascii_width", lowFrequencyStatusFieldAsciiWidth_);

    lowFrequencyStatusLogIntervalMs_ = std::max(500.0, lowFrequencyStatusLogIntervalMs_);
    lowFrequencyStatusModeQueryIntervalMs_ = std::max(500.0, lowFrequencyStatusModeQueryIntervalMs_);
    lowFrequencyStatusModeQueryTimeoutMs_ = std::max(100.0, lowFrequencyStatusModeQueryTimeoutMs_);
    lowFrequencyStatusFieldAsciiIntervalMs_ = std::max(1000.0, lowFrequencyStatusFieldAsciiIntervalMs_);
    lowFrequencyStatusFieldAsciiCharAspect_ = std::clamp(lowFrequencyStatusFieldAsciiCharAspect_, 1.0, 3.0);
    lowFrequencyStatusFieldAsciiWidth_ = std::clamp(lowFrequencyStatusFieldAsciiWidth_, 20, 90);

    if (!lowFrequencyStatusEnable_)
        return;

    if (lowFrequencyStatusModeEnable_) {
        auto locoApiQos = rclcpp::QoS(rclcpp::KeepLast(10)).reliable().durability_volatile();
        modeQueryPublisher_ = create_publisher<booster_msgs::msg::RpcReqMsg>(
            "LocoApiTopicReq", locoApiQos);
        locoApiResponseSubscription_ = create_subscription<booster_msgs::msg::RpcRespMsg>(
            "LocoApiTopicResp",
            locoApiQos,
            bind(&Brain::locoApiResponseCallback, this, _1));
    } else {
        std::lock_guard<std::mutex> lock(lowFrequencyStatusMutex_);
        sdkRobotModeError_ = "mode_query_disabled";
    }

    RCLCPP_INFO(
        get_logger(),
        "[low_frequency_status] enabled mode=%d mode_interval=%.0fms field_ascii=%d field_interval=%.0fms",
        lowFrequencyStatusModeEnable_ ? 1 : 0,
        lowFrequencyStatusModeQueryIntervalMs_,
        lowFrequencyStatusFieldAsciiEnable_ ? 1 : 0,
        lowFrequencyStatusFieldAsciiIntervalMs_);
}

void Brain::sendModeQueryIfNeeded(const rclcpp::Time &now)
{
    if (!lowFrequencyStatusModeEnable_ || modeQueryPublisher_ == nullptr)
        return;

    std::string uuid;
    {
        std::lock_guard<std::mutex> lock(lowFrequencyStatusMutex_);

        if (!pendingModeQueryUuid_.empty()) {
            const bool timeout =
                pendingModeQueryTime_.nanoseconds() > 0 &&
                pendingModeQueryTime_.get_clock_type() == now.get_clock_type() &&
                (now - pendingModeQueryTime_).nanoseconds() / 1e6 > lowFrequencyStatusModeQueryTimeoutMs_;
            if (!timeout)
                return;

            sdkRobotModeError_ = "query_timeout";
            pendingModeQueryUuid_.clear();
        }

        if (lastModeQueryTime_.nanoseconds() > 0 &&
            lastModeQueryTime_.get_clock_type() == now.get_clock_type() &&
            (now - lastModeQueryTime_).nanoseconds() / 1e6 < lowFrequencyStatusModeQueryIntervalMs_) {
            return;
        }

        uuid = gen_uuid();
        pendingModeQueryUuid_ = uuid;
        pendingModeQueryTime_ = now;
        lastModeQueryTime_ = now;
    }

    booster_msgs::msg::RpcReqMsg msg;
    msg.uuid = uuid;
    msg.header = "{\"api_id\":2017,\"expect_response\":true}";
    msg.body = "";
    modeQueryPublisher_->publish(msg);
}

void Brain::locoApiResponseCallback(const booster_msgs::msg::RpcRespMsg &msg)
{
    if (!lowFrequencyStatusEnable_ || !lowFrequencyStatusModeEnable_)
        return;

    std::lock_guard<std::mutex> lock(lowFrequencyStatusMutex_);
    if (pendingModeQueryUuid_.empty() || msg.uuid != pendingModeQueryUuid_)
        return;

    pendingModeQueryUuid_.clear();
    const auto now = get_clock()->now();

    int status = 0;
    if (!msg.header.empty() && !extractJsonIntField(msg.header, "status", &status)) {
        sdkRobotModeStatus_ = -1;
        sdkRobotModeError_ = "bad_response_header";
        return;
    }

    sdkRobotModeStatus_ = status;
    if (status != 0) {
        sdkRobotModeError_ = format("response_status_%d", status);
        return;
    }

    int mode = -1;
    if (!extractJsonIntField(msg.body, "mode", &mode)) {
        sdkRobotModeError_ = "bad_response_body";
        return;
    }

    sdkRobotMode_ = mode;
    sdkRobotModeTime_ = now;
    sdkRobotModeError_.clear();
}

void Brain::logLowFrequencyDiagnostics(const rclcpp::Time &now)
{
    const bool shouldLogStatus =
        lastLowFrequencyStatusLogTime_.nanoseconds() == 0 ||
        lastLowFrequencyStatusLogTime_.get_clock_type() != now.get_clock_type() ||
        (now - lastLowFrequencyStatusLogTime_).nanoseconds() / 1e6 >= lowFrequencyStatusLogIntervalMs_;
    const bool shouldLogField =
        lowFrequencyStatusFieldAsciiEnable_ &&
        (lastFieldAsciiLogTime_.nanoseconds() == 0 ||
         lastFieldAsciiLogTime_.get_clock_type() != now.get_clock_type() ||
         (now - lastFieldAsciiLogTime_).nanoseconds() / 1e6 >= lowFrequencyStatusFieldAsciiIntervalMs_);

    if (!shouldLogStatus && !shouldLogField)
        return;

    int mode = -1;
    int modeStatus = -1;
    double modeAgeMs = -1.0;
    bool modePending = false;
    std::string modeError;
    {
        std::lock_guard<std::mutex> lock(lowFrequencyStatusMutex_);
        mode = sdkRobotMode_;
        modeStatus = sdkRobotModeStatus_;
        modePending = !pendingModeQueryUuid_.empty();
        modeError = sdkRobotModeError_;
        if (sdkRobotModeTime_.nanoseconds() > 0 &&
            sdkRobotModeTime_.get_clock_type() == now.get_clock_type()) {
            modeAgeMs = (now - sdkRobotModeTime_).nanoseconds() / 1e6;
        }
    }

    const Pose2D robotPose = data->robotPoseToField;
    const Pose2D odomPose = data->robotPoseToOdom;
    const uint64_t odomUpdateCount = data->odomUpdateCount;
    double odomAgeMs = -1.0;
    if (data->timeLastOdom.nanoseconds() > 0 &&
        data->timeLastOdom.get_clock_type() == now.get_clock_type()) {
        odomAgeMs = (now - data->timeLastOdom).nanoseconds() / 1e6;
    }
    Point ballField{0.0, 0.0, 0.0};
    bool ballDetected = false;
    bool ballKnown = false;
    double ballAgeMs = -1.0;
    double ballRange = -1.0;
    double ballConfidence = 0.0;
    if (data->ballDetected)
        lowFrequencyStatusBallSeenOnce_ = true;
    if (lowFrequencyStatusBallSeenOnce_) {
        ballDetected = data->ballDetected;
        ballField = data->ball.posToField;
        ballRange = data->ball.range;
        ballConfidence = data->ball.confidence;
        ballKnown = std::isfinite(ballField.x) &&
            std::isfinite(ballField.y) &&
            data->ball.timePoint.nanoseconds() > 0;
        if (ballKnown && data->ball.timePoint.get_clock_type() == now.get_clock_type())
            ballAgeMs = (now - data->ball.timePoint).nanoseconds() / 1e6;
    }

    string gameState = "-----";
    string gameSubState = "-----";
    string decision = "-----";
    int controlState = -1;
    try {
        gameState = tree->getEntry<string>("gc_game_state");
        gameSubState = tree->getEntry<string>("gc_game_sub_state");
        decision = tree->getEntry<string>("decision");
        controlState = tree->getEntry<int>("control_state");
        if (gameState.empty()) gameState = "-----";
        if (gameSubState.empty()) gameSubState = "-----";
        if (decision.empty()) decision = "-----";
    } catch (const std::exception &e) {
        decision = string("blackboard_error:") + e.what();
    }

    if (shouldLogStatus) {
        std::ostringstream ss;
        ss << std::fixed << std::setprecision(2);
        ss << "MODE: " << modeNameFromIndex(mode) << "(" << mode << ")"
           << " sdk_status=" << modeStatus
           << " cache_age_ms=" << std::setprecision(0) << modeAgeMs
           << " next_query_pending=" << (modePending ? 1 : 0)
           << " error=" << (modeError.empty() ? "none" : modeError) << "\n";
        ss << std::setprecision(2)
           << "robot_field_pose x=" << robotPose.x
           << " y=" << robotPose.y
           << " theta_deg=" << robotPose.theta * 180.0 / M_PI
           << " heading=" << headingChar(robotPose.theta) << "\n";
        ss << "robot_odom_pose x=" << odomPose.x
           << " y=" << odomPose.y
           << " theta=" << odomPose.theta
           << " age_ms=" << std::setprecision(0) << odomAgeMs
           << " update_count=" << odomUpdateCount
           << " recovery_hold=" << (fallLocalizationHoldActive_ ? 1 : 0) << "\n";
        ss << "ball_field_pos x=" << ballField.x
           << " y=" << ballField.y
           << " detected=" << (ballDetected ? 1 : 0)
           << " known=" << (ballKnown ? 1 : 0)
           << " age_ms=" << std::setprecision(0) << ballAgeMs
           << " range=" << std::setprecision(2) << ballRange
           << " confidence=" << ballConfidence << "\n";
        ss << "game_state=" << gameState
           << " sub_state=" << gameSubState
           << " control_state=" << controlState
           << " decision=" << decision
           << " player=" << config->playerId
           << " keeper=" << data->activeGoaliePlayerId
           << " lead=" << data->tmImLead
           << " cost_rank=" << data->tmMyCostRank
           << " score=" << data->score << ":" << data->oppoScore;
        const string statusText = ss.str();

        RCLCPP_INFO(get_logger(), "[low_frequency_status]\n%s", statusText.c_str());
        log->setTimeNow();
        log->log("debug/low_frequency_status", rerun::TextLog(statusText));
        lastLowFrequencyStatusLogTime_ = now;
    }

    if (shouldLogField) {
        const string fieldText = makeLowFrequencyFieldAscii(robotPose, ballField, ballKnown);
        RCLCPP_INFO(get_logger(), "[field_ascii]\n%s", fieldText.c_str());
        log->setTimeNow();
        log->log("debug/field_ascii", rerun::TextLog(fieldText));
        lastFieldAsciiLogTime_ = now;
    }
}

std::string Brain::makeLowFrequencyFieldAscii(
    const Pose2D &robotPose,
    const Point &ballField,
    bool ballKnown) const
{
    const auto &fd = config->fieldDimensions;
    if (fd.length <= 0.0 || fd.width <= 0.0)
        return "field dimensions invalid";

    const int innerW = std::clamp(lowFrequencyStatusFieldAsciiWidth_, 20, 90);
    const double charAspect = std::clamp(lowFrequencyStatusFieldAsciiCharAspect_, 1.0, 3.0);
    const int innerH = std::clamp(
        static_cast<int>(std::round(innerW * fd.width / fd.length / charAspect)), 8, 60);
    const double halfL = fd.length * 0.5;
    const double halfW = fd.width * 0.5;
    std::vector<std::string> grid(innerH + 2, std::string(innerW + 2, ' '));

    for (int c = 0; c < innerW + 2; ++c) {
        grid.front()[c] = '-';
        grid.back()[c] = '-';
    }
    for (int r = 0; r < innerH + 2; ++r) {
        grid[r].front() = '|';
        grid[r].back() = '|';
    }
    grid.front().front() = '+';
    grid.front().back() = '+';
    grid.back().front() = '+';
    grid.back().back() = '+';

    auto colForX = [&](double x) {
        const double ratio = (x + halfL) / fd.length;
        return 1 + std::clamp(
            static_cast<int>(std::lround(ratio * (innerW - 1))), 0, innerW - 1);
    };
    auto rowForY = [&](double y) {
        const double ratio = (halfW - y) / fd.width;
        return 1 + std::clamp(
            static_cast<int>(std::lround(ratio * (innerH - 1))), 0, innerH - 1);
    };
    auto put = [&](int row, int col, char ch, bool overwrite = true) {
        if (row < 1 || row > innerH || col < 1 || col > innerW)
            return;
        if (overwrite || grid[row][col] == ' ')
            grid[row][col] = ch;
    };
    auto putField = [&](double x, double y, char ch, bool overwrite = true) {
        if (!std::isfinite(x) || !std::isfinite(y))
            return;
        put(rowForY(y), colForX(x), ch, overwrite);
    };
    auto drawVertical = [&](double x, double y0, double y1, char ch) {
        const int c = colForX(x);
        int r0 = rowForY(y0);
        int r1 = rowForY(y1);
        if (r0 > r1) std::swap(r0, r1);
        for (int r = r0; r <= r1; ++r)
            put(r, c, ch, false);
    };
    auto drawHorizontal = [&](double y, double x0, double x1, char ch) {
        const int r = rowForY(y);
        int c0 = colForX(x0);
        int c1 = colForX(x1);
        if (c0 > c1) std::swap(c0, c1);
        for (int c = c0; c <= c1; ++c)
            put(r, c, ch, false);
    };
    auto drawBox = [&](double x0, double x1, double y0, double y1, char ch) {
        drawVertical(x0, y0, y1, ch);
        drawVertical(x1, y0, y1, ch);
        drawHorizontal(y0, x0, x1, ch);
        drawHorizontal(y1, x0, x1, ch);
    };

    drawVertical(0.0, -halfW, halfW, ':');
    drawBox(halfL - fd.penaltyAreaLength, halfL,
            -fd.penaltyAreaWidth * 0.5, fd.penaltyAreaWidth * 0.5, '.');
    drawBox(-halfL, -halfL + fd.penaltyAreaLength,
            -fd.penaltyAreaWidth * 0.5, fd.penaltyAreaWidth * 0.5, '.');
    drawBox(halfL - fd.goalAreaLength, halfL,
            -fd.goalWidth * 0.5, fd.goalWidth * 0.5, ',');
    drawBox(-halfL, -halfL + fd.goalAreaLength,
            -fd.goalWidth * 0.5, fd.goalWidth * 0.5, ',');

    putField(0.0, 0.0, 'o');
    putField(fd.length * 0.5 - fd.penaltyDist, 0.0, '+');
    putField(-fd.length * 0.5 + fd.penaltyDist, 0.0, '+');
    if (ballKnown)
        putField(ballField.x, ballField.y, 'B');

    if (std::isfinite(robotPose.x) && std::isfinite(robotPose.y) &&
        std::isfinite(robotPose.theta)) {
        const int robotRow = rowForY(robotPose.y);
        const int robotCol = colForX(robotPose.x);
        const double hx = std::cos(robotPose.theta);
        const double hy = std::sin(robotPose.theta);
        int dr = 0;
        int dc = 0;
        if (std::abs(hx) >= std::abs(hy))
            dc = hx >= 0.0 ? 1 : -1;
        else
            dr = hy >= 0.0 ? -1 : 1;

        const int pdr = -dc;
        const int pdc = dr;
        put(robotRow, robotCol, 'T');
        put(robotRow + dr, robotCol + dc, 'T');
        put(robotRow + 2 * dr, robotCol + 2 * dc, 'T');
        put(robotRow + pdr, robotCol + pdc, 'T');
        put(robotRow - pdr, robotCol - pdc, 'T');
    }

    std::ostringstream ss;
    ss << std::fixed << std::setprecision(2);
    ss << "Field " << fd.length << "m x " << fd.width << "m, grid "
       << innerW << "x" << innerH << " char_aspect=" << charAspect
       << " (x+ right/opponent goal, y+ up/left touchline)\n";
    ss << "Legend: T robot body, T stem points heading, B ball, : midfield, . penalty area, o center mark\n";
    for (const auto &line : grid)
        ss << line << "\n";
    return ss.str();
}

std::string Brain::modeNameFromIndex(int mode) const
{
    switch (mode) {
    case -1: return "kUnknown";
    case 0: return "kDamping";
    case 1: return "kPrepare";
    case 2: return "kWalking";
    case 3: return "kCustom";
    case 4: return "kSoccer";
    default: return "kInvalid";
    }
}

char Brain::headingChar(double theta) const
{
    const double x = std::cos(theta);
    const double y = std::sin(theta);
    if (std::abs(x) >= std::abs(y))
        return x >= 0.0 ? '>' : '<';
    return y >= 0.0 ? '^' : 'v';
}
