// Field line callbacks and identifying observed field features.

#include "brain.h"
#include <algorithm>
#include <cmath>
#include <utility>
#include "utils/math.h"
#include "utils/misc.h"
#include "utils/print.h"

using namespace std;

void Brain::updateLinePosToField(FieldLine& line) {
    double __; // __ is a placeholder for transformations
    transCoord(
        line.posToRobot.x0, line.posToRobot.y0, 0,
        data->robotPoseToField.x, data->robotPoseToField.y, data->robotPoseToField.theta,
        line.posToField.x0, line.posToField.y0, __
    );
    transCoord(
        line.posToRobot.x1, line.posToRobot.y1, 0,
        data->robotPoseToField.x, data->robotPoseToField.y, data->robotPoseToField.theta,
        line.posToField.x1, line.posToField.y1, __
    );
}

void Brain::fieldLineCallback(const vision_interface::msg::LineSegments &msg)
{
    std::lock_guard<std::recursive_mutex> stateLock(brainStateMutex_);

    const auto timePoint = timePointFromHeader(msg.header);
    data->timeLastLineDet = timePoint;

    const size_t count = std::min(msg.coordinates.size(), msg.coordinates_uv.size()) / 4;
    vector<FieldLine> lines;
    vector<field_localization::Segment> rawLines;
    lines.reserve(count);
    rawLines.reserve(count);
    for (size_t i = 0; i < count; ++i) {
        FieldLine line;
        const size_t index = i * 4;
        line.posToRobot.x0 = msg.coordinates[index]; line.posOnCam.x0 = msg.coordinates_uv[index];
        line.posToRobot.y0 = msg.coordinates[index + 1]; line.posOnCam.y0 = msg.coordinates_uv[index + 1];
        line.posToRobot.x1 = msg.coordinates[index + 2]; line.posOnCam.x1 = msg.coordinates_uv[index + 2];
        line.posToRobot.y1 = msg.coordinates[index + 3]; line.posOnCam.y1 = msg.coordinates_uv[index + 3];
        if (!std::isfinite(line.posToRobot.x0) || !std::isfinite(line.posToRobot.y0) ||
            !std::isfinite(line.posToRobot.x1) || !std::isfinite(line.posToRobot.y1)) continue;
        rawLines.push_back({{line.posToRobot.x0, line.posToRobot.y0}, {line.posToRobot.x1, line.posToRobot.y1}});
        updateLinePosToField(line);
        line.timePoint = timePoint;
        lines.push_back(line);
    }
    updateFieldUkf(timePoint, rawLines, {}, true);
    lines = processFieldLines(std::move(lines));
    data->setFieldLines(lines);
    if (!log->visualDue("field/det_lines")) return;

    { // log processed lines
        log->setTimeSeconds(timePoint.seconds());
        vector<rerun::LineStrip2D> logLinesOnField = {};
        vector<rerun::LineStrip2D> logLinesOnCam = {};
        vector<string> logLabels = {};
        vector<unsigned int> logColors = {};

        for (const auto& line : lines) {
            logLinesOnField.push_back(rerun::LineStrip2D({
                {line.posToField.x0, -line.posToField.y0},
                {line.posToField.x1, -line.posToField.y1},
            }));
            logLinesOnCam.push_back(rerun::LineStrip2D({
                {line.posOnCam.x0, line.posOnCam.y0},
                {line.posOnCam.x1, line.posOnCam.y1},
            }));
            string label;
            unsigned int color = 0xFFFF00FF;
            if (line.type == LineType::GoalLine) {
                label = "GoalLine";
                color = 0xFF0000FF;
            }
            else if (line.type == LineType::TouchLine) {
                label = "TouchLine";
                color = 0xFF0000FF;
            }
            else if (line.type == LineType::MiddleLine) label = "MiddleLine";
            else if (line.type == LineType::PenaltyArea) label = "PenaltyArea";
            else if (line.type == LineType::GoalArea) label = "GoalArea";
            else if (line.type == LineType::NA) label = "NA";
            else label = "Other"; // should not see this label logged

            label += format(" c = %.1f", line.confidence);

            logLabels.push_back(label);
            logColors.push_back(color);
        };
        log->log(
            "field/det_lines",
            rerun::LineStrips2D(logLinesOnField)
                .with_colors(logColors)
                .with_radii(0.04)
                .with_draw_order(20)
                .with_labels(logLabels)
        );
        log->log(
            "image/det_lines",
            rerun::LineStrips2D(logLinesOnCam)
                .with_colors(logColors)
                .with_radii(1.0)
                .with_draw_order(20)
                .with_labels(logLabels)
        );
    }
}

void Brain::identifyFieldLine(FieldLine& line, const vector<GameObject>& markings,
                              const vector<GameObject>& goalposts, bool checkRestartBall) {
    const auto& observed = line.posToField;
    const auto& fd = config->fieldDimensions;
    int tCrosses = 0, xCrosses = 0, posts = 0;
    for (const auto& mark : markings) {
        if (mark.label != "TCross" && mark.label != "XCross") continue;
        if (fabs(pointPerpDistToLine({mark.posToField.x, mark.posToField.y}, observed)) < 0.2) {
            if (mark.label == "TCross") ++tCrosses;
            else ++xCrosses;
        }
    }
    for (const auto& post : goalposts) {
        if (pointMinDistToLine({post.posToField.x, post.posToField.y}, observed) < 0.2) ++posts;
    }
    const auto& ball = data->ball.posToField;
    const bool ballOnLine = checkRestartBall && fabs(pointPerpDistToLine({ball.x, ball.y}, observed)) < 0.3;
    const bool nearGoalArea = fabs(observed.y0) < fd.goalAreaWidth / 2 + 0.5 &&
                              fabs(observed.y1) < fd.goalAreaWidth / 2 + 0.5;
    const bool nearPenaltyArea = min(fabs(observed.x0), fabs(observed.x1)) >
        fd.length / 2.0 - fd.penaltyAreaLength - 0.5 && observed.x0 * observed.x1 > 0;
    const double length = lineLength(observed);

    const auto& mapLines = config->mapLines;
    double bestConfidence = 0;
    double secondBestConfidence = 0;
    int bestIndex = -1;
    for (int i = 0; i < mapLines.size(); ++i) {
        const auto& mapLine = mapLines[i];
        double confidence = line.dir == mapLine.dir ? probPartOfLine(observed, mapLine.posToField) : 0.0;
        if (mapLine.type == LineType::GoalLine) {
            confidence += 0.3 * tCrosses;
            confidence += 0.5 * posts;
            if (ballOnLine && data->realGameSubState == "CORNER_KICK") confidence += 0.3;
            if (nearGoalArea) confidence -= 0.3;
        } else if (mapLine.type == LineType::MiddleLine) {
            confidence += 0.3 * xCrosses;
            if (ballOnLine && data->realGameSubState == "GOAL_KICK") confidence += 0.3;
        } else if (mapLine.type == LineType::TouchLine) {
            if (ballOnLine && (data->realGameSubState == "GOAL_KICK" ||
                data->realGameSubState == "CORNER_KICK" || data->realGameSubState == "THROW_IN"))
                confidence += 0.3;
            if (nearPenaltyArea) confidence -= 0.3;
        }

        if (length < 0.5) confidence -= 0.5;
        else if (length < 1.0) confidence -= 0.1;

        // Localization depends on the previous best match in map iteration order.
        if (confidence > bestConfidence) {
            secondBestConfidence = bestConfidence;
            bestConfidence = confidence;
            bestIndex = i;
        }
    }

    if (bestConfidence - secondBestConfidence < 0.5) bestConfidence -= 0.5;

    if (bestIndex >= 0) {
        line.type = mapLines[bestIndex].type;
        line.half = mapLines[bestIndex].half;
        line.side = mapLines[bestIndex].side;
        line.confidence = bestConfidence;
        return;
    }

    // else
    line.type = LineType::NA;
    line.half = LineHalf::NA;
    line.side = LineSide::NA;
    line.confidence = 0.0;
    return;
}

void Brain::identifyMarking(GameObject& marking) {
    double minDist = 100;
    double secMinDist = 100;
    int mmIndex = -1;
    for (int i = 0; i < config->mapMarkings.size(); i++) {
       const auto& mm = config->mapMarkings[i];

       if (mm.type != marking.label) continue;

       double dist = norm(marking.posToField.x - mm.x, marking.posToField.y - mm.y);

       if (dist < minDist) {
           secMinDist = minDist;
           minDist = dist;
           mmIndex = i;
       } else if (dist < secMinDist) {
           secMinDist = dist;
       }
    }

    auto fd = config->fieldDimensions;
    if (
        mmIndex >=0 && mmIndex < config->mapMarkings.size()
        && minDist < 1.5 * 14 / fd.length // 1.0 for adultsize
        && secMinDist - minDist > 1.5 * 14 / fd.length // 2.0 for adultsize
        // && marking.confidence > 70
    ) {
        marking.id = mmIndex;
        marking.name = config->mapMarkings[mmIndex].name;
        marking.idConfidence = 1.0;
    } else {
        marking.id = -1;
        marking.name = "NA";
        marking.idConfidence = 0.0;
    }
}


void Brain::identifyGoalpost(GameObject& goalpost) {
    string side = "NA";
    string half = "NA";
    if (goalpost.posToField.x > 0) half = "O";
    else half = "S";

    if (goalpost.posToField.y > 0) side = "L";
    else side = "R";

    goalpost.id = 0;
    goalpost.name = half + side;
    goalpost.idConfidence = 1.0;
    // TODO Refine goalpost identification using nearby landmarks.
}

vector<FieldLine> Brain::processFieldLines(vector<FieldLine> original) {
    // merge lines that are actually the same line
    for (int i = 0; i < original.size(); i++) {
        for (int j = i + 1; j < original.size(); j++) {
            auto line1 = original[i].posToField;
            auto line2 = original[j].posToField;
            if (isSameLine(line1, line2, 0.1, 1.0)) {
                FieldLine mergedLine;
                mergedLine.posToField = mergeLines(line1, line2);
                mergedLine.posToRobot = mergeLines(original[i].posToRobot, original[j].posToRobot);
                mergedLine.posOnCam = mergeLines(original[i].posOnCam, original[j].posOnCam);
                mergedLine.timePoint = original[i].timePoint;

                // replace first line in original with merged line and remove second line
                original[i] = mergedLine;
                original.erase(original.begin() + j);
                j--;
            }
        }
    }

    vector<FieldLine> res;
    res.reserve(original.size());
    for (auto& line : original) {
        auto lineDir = atan2(line.posToField.y1 - line.posToField.y0, line.posToField.x1 - line.posToField.x0);

        if (fabs(toPInPI(lineDir - M_PI)) < 0.1 || fabs(lineDir) < 0.1) line.dir = LineDir::Vertical;
        else if (fabs(toPInPI(lineDir - M_PI/2)) < 0.1 || fabs(toPInPI(lineDir + M_PI/2)) < 0.1) line.dir = LineDir::Horizontal;
        else continue;

        if (lineLength(line.posToField) > 0.2) res.push_back(line);
    }

    if (res.empty()) return res;
    const auto markings = data->getMarkings();
    const auto goalposts = data->getGoalposts();
    const auto state = tree->getEntry<string>("gc_game_sub_state");
    const bool checkRestartBall = (state == "GET_READY" || state == "SET") &&
        (tree->getEntry<bool>("ball_location_known") || tree->getEntry<bool>("tm_ball_pos_reliable"));
    for (auto& line : res) identifyFieldLine(line, markings, goalposts, checkRestartBall);
    return res;
}
