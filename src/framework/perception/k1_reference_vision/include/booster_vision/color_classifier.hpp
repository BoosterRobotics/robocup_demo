#pragma once

#include "booster_vision/base/intrin.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <string>
#include <utility>
#include <vector>

namespace booster_vision {

// GameController IDs, not the order of the teams in the packet. An empty
// palette is used for standalone preview, which has no GameController.
struct JerseyTeams {
    unsigned own = 0, other = 0;

    static JerseyTeams FromGame(const YAML::Node &game, int team_id) {
        const auto teams = game["teams"];
        if (team_id <= 0 || !teams.IsSequence() || teams.size() != 2) return {};
        JerseyTeams result;
        for (const auto &team : teams) {
            const int id = team["teamNumber"].as<int>(-1);
            if (id < 0) return {};
            auto &mask = id == team_id ? result.own : result.other;
            const auto palette = team["trainingJerseys"] ? team["trainingJerseys"] : team;
            for (const char *key : {"fieldPlayerColour", "goalkeeperColour"}) {
                const int color = palette[key].as<int>(-1);
                if (color < 0 || color >= 10) return {};
                mask |= 1u << color;
            }
        }
        return result.own && result.other ? result : JerseyTeams{};
    }
};

class ColorClassifier {
    // K1 JerseyClassifierProvider: 42 samples, 620 mm above ground, +/-50 mm.
    // Deterministic stratification keeps replay and consecutive frames stable.
    static constexpr int samples = 42;
    using Pixels = std::array<cv::Vec3b, samples>;
    using HsvRange = std::pair<cv::Scalar, cv::Scalar>;
    struct ShirtColor {
        std::string name;
        std::vector<HsvRange> ranges;
        bool custom = false;
    };

    // OpenCV HSV: H is 0..179, S and V are 0..255. Dark orange includes brown.
    // Output names are matched to the current GameController palette in team_colors.shirt.
    std::vector<ShirtColor> palette_ = {
        {"blue",   {{{90, 65, 46}, {134, 255, 255}}}},
        {"red",    {{{0, 70, 46}, {6, 255, 255}}, {{165, 70, 46}, {179, 255, 255}}}},
        {"yellow", {{{21, 65, 75}, {36, 255, 255}}}},
        {"black",  {{{0, 0, 0}, {179, 255, 45}}}},
        {"white",  {{{0, 0, 185}, {179, 52, 255}}}},
        {"green",  {{{37, 60, 46}, {89, 255, 255}}}},
        {"orange", {{{7, 70, 165}, {20, 255, 255}}}},
        {"purple", {{{135, 60, 46}, {164, 255, 255}}}},
        {"brown",  {{{7, 70, 46}, {20, 255, 164}}}},
        {"gray",   {{{0, 0, 46}, {179, 52, 184}}}},
    };

    // OpenCV H wraps at 180 rather than ECImage's 256. Use a circular
    // distance among the distinct colors in play. Keep neutral colors on
    // luminance/saturation gates: a gray pixel has no meaningful hue.
    int ColorOf(const cv::Vec3b &pixel, unsigned active) const {
        constexpr int hue[] = {110, 0, 30, -1, -1, 60, 15, 150, 14, -1};
        const int h = pixel[0], s = pixel[1], v = pixel[2];
        int winner = -1, nearest = 18;
        for (int i = 0; i < 10; ++i) {
            if (active && !(active & (1u << i))) continue;
            const auto &color = palette_[i];
            if (color.custom || !active || hue[i] < 0) {
                for (const auto &range : color.ranges) {
                    const auto &lo = range.first, &hi = range.second;
                    if (lo[0] <= h && h <= hi[0] && lo[1] <= s && s <= hi[1] &&
                        lo[2] <= v && v <= hi[2]) return i;
                }
                continue;
            }
            if (v < 46 || s < 60) continue;
            if (i == 8 && (v >= 165 || h > 20 || h < 7)) continue;
            if (i == 6 && v < 165 && (active & (1u << 8))) continue;
            int delta = std::abs(h - hue[i]);
            delta = std::min(delta, 180 - delta);
            // Cyan is commonly worn as blue.
            if (i == 0 && h >= 90) delta = std::min(delta, std::abs(h - 98));
            if (delta < nearest) {
                nearest = delta;
                winner = i;
            } else if (delta == nearest) {
                winner = -1;
            }
        }
        return winner;
    }

    static Pixels TorsoPixels(const cv::Mat &robot) {
        Pixels pixels;
        for (int i = 0; i < samples; ++i) {
            const int row = robot.rows * (5 + (i / 6)) / 20;
            const int col = robot.cols * (7 + 2 * (i % 6)) / 24;
            pixels[i] = robot.at<cv::Vec3b>(row, col);
        }
        return pixels;
    }

    // Independent evidence before matching the GC palette. In particular a
    // red vest must not leave only a few blue/white background pixels voting.
    int TorsoColor(const cv::Mat &robot) const {
        if (robot.cols < 10 || robot.rows < 20 || robot.cols >= robot.rows) return -1;
        auto pixels = TorsoPixels(robot);
        Pixels hsv;
        cv::Mat input(1, samples, CV_8UC3, pixels.data()), output(1, samples, CV_8UC3, hsv.data());
        cv::cvtColor(input, output, cv::COLOR_BGR2HSV);
        std::array<int, 10> votes{};
        int total = 0;
        for (const auto &pixel : hsv) {
            if (pixel[1] < 110 || pixel[2] < 95) continue;
            const int id = ColorOf(pixel, 0);
            if (id < 0 || id == 5) continue; // turf is not independent confirmation
            ++votes[id];
            ++total;
        }
        const auto best = std::max_element(votes.begin(), votes.end());
        return *best >= .25f * samples && *best >= .8f * total ? int(best - votes.begin()) : -1;
    }

    // Looking down at a placed ball can clip the opposing player's chest
    // above row zero. Only inspect a projected lower vest, never the feet.
    std::string ClippedVest(const cv::Mat &image, const cv::Rect &box, const cv::Point2f &ground,
                            const cv::Matx44f &eye, const Intrinsics &camera, JerseyTeams teams) const {
        if (box.y < 0 || box.y > 1 || box.x <= 1 || box.x + box.width >= image.cols - 1 ||
            box.width < 18 || box.height < 50 || box.width >= box.height ||
            !teams.own || !teams.other) return "None";
        Pixels pixels, hsv;
        int count = 0, last_row = image.rows;
        for (int row = 0; row < 7; ++row) {
            const auto p = eye * cv::Vec4f(ground.x, ground.y, .47f + .025f * row, 1.f);
            if (!(p[2] > .01f)) continue;
            const auto uv = camera.Project({p[0], p[1], p[2]});
            if (!(uv.x >= box.x + .25f * box.width && uv.x < box.x + .75f * box.width &&
                  uv.y >= box.y && uv.y < box.y + .30f * box.height)) continue;
            const int y = cvRound(uv.y);
            if (last_row - y < 2) continue;
            last_row = y;
            for (int col = 0; col < 6; ++col)
                pixels[count++] = image.at<cv::Vec3b>(y, cvRound(uv.x + (col - 2.5f) * box.width * .06f));
        }
        if (count < 18) return "None";
        cv::Mat input(1, count, CV_8UC3, pixels.data()), output(1, count, CV_8UC3, hsv.data());
        cv::cvtColor(input, output, cv::COLOR_BGR2HSV);
        int color = -1, votes = 0, rows = 0;
        for (int i = 0; i < count; i += 6) {
            int across = 0;
            for (int j = i; j < i + 6; ++j) {
                if (hsv[j][1] < 110 || hsv[j][2] < 95) continue;
                const int id = ColorOf(hsv[j], 0);
                if (id < 0 || id == 5) continue;
                // Mixed shirts, unassigned colors and ambiguous palettes
                // remain anonymous obstacles, not free lanes.
                if ((color >= 0 && color != id) || !((teams.own ^ teams.other) & (1u << id)))
                    return "None";
                color = id;
                ++across;
            }
            rows += across >= 3;
            votes += across;
        }
        return rows >= 2 && votes >= .4f * count ? palette_[color].name : "None";
    }

    std::string Vote(Pixels &pixels, int count, JerseyTeams teams,
                     int torso = -1, std::string *conflict = nullptr) const {
        if (count < samples / 2) return "None";
        cv::Vec3b hsv[samples];
        cv::Mat input(1, count, CV_8UC3, pixels.data()), output(1, count, CV_8UC3, hsv);
        cv::cvtColor(input, output, cv::COLOR_BGR2HSV);
        const unsigned active = teams.own | teams.other;
        std::array<float, 10> votes{};
        int own_votes = 0;
        for (int n = 0; n < count; ++n) {
            const int id = ColorOf(hsv[n], active);
            if (id < 0) continue;
            ++votes[id];
            if ((teams.own & ~teams.other) & (1u << id)) ++own_votes;
        }
        // White robot panels and green turf are common in a teammate's box.
        // Penalize these opponent colors before computing the winning share.
        for (int id : {4, 5})
            if ((teams.other & ~teams.own) & (1u << id))
                votes[id] = std::max(0.f, votes[id] - 1.5f * own_votes - .2f * count);
        int winner = 0;
        float total = 0.f, second = 0.f;
        for (int i = 0; i < 10; ++i) {
            total += votes[i];
            if (votes[i] > votes[winner]) {
                second = votes[winner];
                winner = i;
            } else if (i != winner) {
                second = std::max(second, votes[i]);
            }
        }
        const float best = votes[winner];
        if (!active)
            return best >= .40f * count && best - second >= .12f * count ? palette_[winner].name : "None";
        if (torso >= 0) {
            if (!((teams.own ^ teams.other) & (1u << torso))) {
                if (conflict) *conflict = palette_[torso].name;
                return "None"; // unassigned or shared: never infer the other team
            }
            if (winner != torso) return "None";
        }
        // Recover a weak projection only if both samples agree. Preserve
        // the majority requirement in overlaps and during close duels.
        const float minimum = torso >= 0 ? .05f : .2f;
        if ((teams.own & teams.other & (1u << winner)) || best <= minimum * count || best <= .6f * total)
            return "None";
        return palette_[winner].name;
    }

public:
    void Init(const YAML::Node &node) {
        for (auto &color : palette_) {
            const auto ranges = node[color.name + "_bounds"];
            if (!ranges)
                continue;
            color.custom = true;
            color.ranges.clear();
            for (const auto &bound : ranges) {
                if (bound.size() == 6) {
                    color.ranges.emplace_back(
                        cv::Scalar(bound[0].as<int>(), bound[1].as<int>(), bound[2].as<int>()),
                        cv::Scalar(bound[3].as<int>(), bound[4].as<int>(), bound[5].as<int>()));
                }
            }
        }
    }

    std::string Classify(const cv::Mat &image, const cv::Rect &box,
                         const cv::Point2f &ground, const cv::Matx44f &base_to_eye,
                         const Intrinsics &camera, JerseyTeams teams,
                         std::string *conflict = nullptr) const {
        if (conflict) conflict->clear();
        if (image.type() != CV_8UC3 || box.width < 6 || box.height < 9 ||
            box.y + box.height >= image.rows - 1) return "None";
        Pixels pixels;
        int count = 0;
        for (int i = 0; i < samples; ++i) {
            const float dx = ((i * 17) % samples + .5f) / samples - .5f;
            const float dy = (i % 7 - 3) / 6.f;
            const float dz = (i / 7 - 2.5f) / 5.f;
            const auto p = base_to_eye * cv::Vec4f(ground.x + .10f * dx, ground.y + .10f * dy,
                                                    .62f + .10f * dz, 1.f);
            if (!(p[2] > .01f)) continue;
            const auto uv = camera.Project({p[0], p[1], p[2]});
            if (!(uv.x >= 0 && uv.y >= 0 && uv.x < image.cols && uv.y < image.rows)) continue;
            const cv::Point pixel(cvRound(uv.x), cvRound(uv.y));
            if (pixel.x < image.cols && pixel.y < image.rows && box.contains(pixel))
                pixels[count++] = image.at<cv::Vec3b>(pixel);
        }
        const bool full = box.x > 1 && box.y > 1 && box.x + box.width < image.cols - 1;
        const int torso = count >= samples / 2 && full && (teams.own | teams.other)
                        ? TorsoColor(image(box)) : -1;
        if (count < samples / 2)
            return ClippedVest(image, box, ground, base_to_eye, camera, teams);
        return Vote(pixels, count, teams, torso, conflict);
    }

    // Standalone crop callers do not have a metric pose.
    std::string Classify(const cv::Mat &robot, JerseyTeams teams = {}) const {
        if (robot.type() != CV_8UC3 || robot.cols < 6 || robot.rows < 9) return "None";
        auto pixels = TorsoPixels(robot);
        return Vote(pixels, samples, teams);
    }
};
} // namespace booster_vision
