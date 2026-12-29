#include "brain_log.h"
#include "brain.h"
#include "utils/math.h"
#include "utils/print.h"
#include "utils/misc.h"

BrainLog::BrainLog(Brain *argBrain) : brain(argBrain), log_tcp("robocup"), log_file("robocup")
{
    enable_log_tcp = brain->config->rerunLogEnableTCP;
    enable_log_file = brain->config->rerunLogEnableFile;
    visual_hz_ = brain->config->rerunLogVisualHz;
    timeseries_hz_ = brain->config->rerunLogTimeseriesHz;
    debug_hz_ = brain->config->rerunLogDebugHz;
    image_hz_ = brain->config->rerunLogImageHz;
    depth_hz_ = brain->config->rerunLogDepthHz;
    if (enable_log_tcp)
    {
        rerun::Error err = log_tcp.connect(brain->config->rerunLogServerIP);
        if (err.is_err()) prtErr("Connect rerunLog server failed: " + err.description);
        // A missing receiver may cause a timeout without an error from the SDK.
        // This branch handles only failures explicitly reported by the connection call.
    }


    if (enable_log_file)
    {
        brain->data->timeLastLogSave = brain->get_clock()->now();

        auto dir = brain->config->rerunLogLogDir;
        dir = gen_timestamped_filename(dir, format("_P%d_T%d", brain->config->playerId, brain->config->teamId));
        brain->config->rerunLogLogDir = dir;
        mkdir_if_not_exist(brain->config->rerunLogLogDir);

        auto file_name = gen_timestamped_filename(brain->config->rerunLogLogDir, ".rrd");
        auto saveError = log_file.save(file_name);
        if (saveError.is_err()) prtErr("Rerun log save Error: " + saveError.description);
    }

}

void BrainLog::setTimeNow()
{
    if (!enabled()) return;
    setTimeSeconds(brain->get_clock()->now().seconds());
}

void BrainLog::setTimeSeconds(double seconds)
{
    if (enable_log_tcp)
    {
        log_tcp.set_time_seconds("time", seconds);
    }

    if (enable_log_file)
    {
        log_file.set_time_seconds("time", seconds);
    }

}

bool BrainLog::visualDue(std::string_view path) const {
    return enabled() && rate_limiter_.due(normalizePath(path), visual_hz_, "sample");
}

bool BrainLog::imageDue() const {
    return enabled() && rate_limiter_.due("image/img", image_hz_, "sample");
}

bool BrainLog::depthDue() const {
    return enabled() && rate_limiter_.due("depth/depth_points", depth_hz_, "sample");
}

void BrainLog::logStatics()
{
    if (!enabled()) return;
    FieldDimensions &fd = brain->config->fieldDimensions;

    // draw lines
    vector<rerun::LineStrip2D> mapLines = {};
    mapLines.reserve(brain->config->mapLines.size() + 7);
    for (const auto& fieldLine : brain->config->mapLines) {
        const auto& line = fieldLine.posToField;
        mapLines.push_back(rerun::LineStrip2D({
            {line.x0, -line.y0},
            {line.x1, -line.y1},
        }));
    }

    // draw center circle
    vector<rerun::Vec2D> circle = {{fd.circleRadius, 0}};
    circle.reserve(361);
    for (int i = 0; i < 360; i++)
    {
        double r = fd.circleRadius;
        double theta = (i + 1) * M_PI / 180;
        circle.push_back(rerun::Vec2D{r * cos(theta), r * sin(theta)});
    }
    mapLines.push_back(rerun::LineStrip2D(circle));

    // draw penalty points
    mapLines.push_back(rerun::LineStrip2D({{fd.length / 2 - fd.penaltyDist - 0.2, 0}, {fd.length / 2 - fd.penaltyDist + 0.2, 0}}));
    mapLines.push_back(rerun::LineStrip2D({{fd.length / 2 - fd.penaltyDist, -0.2}, {fd.length / 2 - fd.penaltyDist, 0.2}}));
    mapLines.push_back(rerun::LineStrip2D({{-fd.length / 2 + fd.penaltyDist - 0.2, 0}, {-fd.length / 2 + fd.penaltyDist + 0.2, 0}}));
    mapLines.push_back(rerun::LineStrip2D({{-fd.length / 2 + fd.penaltyDist, -0.2}, {-fd.length / 2 + fd.penaltyDist, 0.2}}));

    // draw goals
    mapLines.push_back(rerun::LineStrip2D({
        {fd.length / 2, fd.goalWidth / 2},
        {fd.length / 2 + 1.0, fd.goalWidth / 2},
        {fd.length / 2 + 1.0, -fd.goalWidth / 2},
        {fd.length / 2, -fd.goalWidth / 2},
    }));
    mapLines.push_back(rerun::LineStrip2D({
        {-fd.length / 2, fd.goalWidth / 2},
        {-fd.length / 2 - 1.0, fd.goalWidth / 2},
        {-fd.length / 2 - 1.0, -fd.goalWidth / 2},
        {-fd.length / 2, -fd.goalWidth / 2},
    }));


    logEvent(
        "field/mapLines",
        rerun::LineStrips2D(mapLines)
            .with_colors({0xFFFFFFFF})
            .with_radii({0.03})
            .with_draw_order(0.0));
}

void BrainLog::prepare()
{
    setTimeNow();
    logStatics();
}

void BrainLog::updateLogFilePath() {
    brain->data->timeLastLogSave = brain->get_clock()->now();
    auto file_name = gen_timestamped_filename(brain->config->rerunLogLogDir, ".rrd");
    auto saveError = log_file.save(file_name);
    if (saveError.is_err()) prtErr("Rerun log save Error: " + saveError.description);
    rate_limiter_.reset();
    state_limiter_.reset();
    logStatics();
}

void BrainLog::logToScreen(string logPath, string text, u_int32_t color, double padding)
{
    if (!visualDue(logPath)) return;
    log(
        logPath,
        rerun::Boxes2D::from_mins_and_sizes({{-padding, -padding}}, {{brain->config->camPixX + 2 * padding, brain->config->camPixY + 3 * padding}})
            .with_labels({text})
            .with_colors({color}));
}

rerun::LineStrip2D BrainLog::circle(float x, float y, float r, int nSegs) {
    vector<array<float, 2>> res = {};
    res.reserve(nSegs + 1);
    for (int i = 0; i < nSegs + 1; i++)
    {
        float theta = (i + 1) * 2 * M_PI / nSegs;
        res.push_back(array<float, 2>({x + r * cos(theta), y + r * sin(theta)}));
    }
    return rerun::LineStrip2D(res);
}

void BrainLog::logRobot(string logPath, Pose2D pose, u_int32_t color, string label, bool draw2mCircle) {
    if (!visualDue(logPath)) return;
    vector<rerun::LineStrip2D> lines = {};
    auto dirLine = rerun::LineStrip2D({{pose.x, -pose.y}, {pose.x + 0.6 * cos(-pose.theta), -pose.y + 0.6 * sin(-pose.theta)}});
    auto body = circle(pose.x, -pose.y, 0.3);
    vector<double> widths = {};
    lines.push_back(body); widths.push_back(0.01);
    lines.push_back(dirLine); widths.push_back(0.01);
    if (draw2mCircle) {
        lines.push_back(circle(pose.x, -pose.y, 2.0));
        widths.push_back(0.01);
    }



    log(logPath,
        rerun::LineStrips2D(rerun::Collection<rerun::components::LineStrip2D>(lines))
        .with_radii(widths)
        .with_colors(color)
        .with_labels({label})
    );
}

void BrainLog::logBall(string logPath, Point pos, u_int32_t color, bool detected, bool known) {
    if (!visualDue(logPath)) return;
    vector<rerun::LineStrip2D> lines = {};
    lines.push_back(circle(pos.x, -pos.y, 0.1)); // ball
    lines.push_back(rerun::LineStrip2D({{pos.x, -pos.y - 0.5}, {pos.x, -pos.y + 0.5}})); // corsshair
    lines.push_back(rerun::LineStrip2D({{pos.x - 0.5, -pos.y}, {pos.x + 0.5, -pos.y}})); // crosshair
    if (known) lines.push_back(circle(pos.x, -pos.y, 0.2));
    if (detected) lines.push_back(circle(pos.x, -pos.y, 0.3));

    log(logPath,
        rerun::LineStrips2D(rerun::Collection<rerun::components::LineStrip2D>(lines))
       .with_radii({0.01, 0.01, 0.01})
       .with_colors(color));
}
