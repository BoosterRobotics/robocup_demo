#include "ball_state_estimator.h"
#include <Eigen/Geometry>
#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>
namespace bs = ball_state_estimator;
void check(bool ok, const char *message) {
    if (!ok)
        throw std::runtime_error(message);
}
void checkTrajectory() {
    bs::BallTrajectory trajectory;
    check(!trajectory.startIndex(0., 20., 1000.), "empty trajectory has no usable sample");
    for (const auto velocity : {bs::Vec2{}, bs::Vec2{.02, -.01}, bs::Vec2{-4., 2.}}) {
        bs::Vec2 p{7.1, 4.3}, v = velocity;
        trajectory.reset(p, v, {7., 4.5}, -.3, .02, 60);
        std::vector<bs::Vec2> reference;
        for (int i = 0; i < 60; ++i) {
            reference.push_back({std::clamp(p.x, -7., 7.), std::clamp(p.y, -4.5, 4.5)});
            bs::BallPhysics::propagateWithSpeedFriction(p.x, p.y, v.x, v.y, .02, -.3, 0.);
        }
        // A brief loss reads a single prediction. A newly selected goalkeeper must
        // still be able to query the entire trajectory, including earlier samples in this frame.
        for (int i : {0, 4, 2, 59, 1, 59}) {
            const auto sample = trajectory.sample(i);
            check(sample.x == reference[i].x && sample.y == reference[i].y, "trajectory differs from direct integration");
        }
    }
    check(trajectory.startIndex(1000., 20., 1000.) == 50 &&
          !trajectory.startIndex(1001., 20., 1000.) &&
          trajectory.startIndex(1180., 20., 2000.) == 59 &&
          !trajectory.startIndex(1181., 20., 2000.), "prediction age and horizon limits");
    check(!trajectory.startIndex(-1., 20., 2000.) &&
          !trajectory.startIndex(std::numeric_limits<double>::quiet_NaN(), 20., 2000.), "invalid prediction age");
    trajectory.reset({1., -2.}, {}, {7., 4.5}, -.3, .02, 1);
    check(trajectory.size() == 1 && trajectory.sample(0).x == 1. && !trajectory.startIndex(.1, 20., 1000.),
          "a new observation invalidates the previous path");
    trajectory.clear();
    check(!trajectory.startIndex(0., 20., 2000.), "a reset discards all samples");
}

int main() {
    using ball_state_estimator::captureRejection;
    constexpr int64_t ms=1000000;
    if (captureRejection(920*ms,900*ms,1000*ms,1.) ||
        !captureRejection(900*ms,920*ms,1000*ms,1.) ||
        !captureRejection(1004*ms,920*ms,1000*ms,1.) ||
        !captureRejection(100*ms,0,1200*ms,1.)) return 1;
    try {
        checkTrajectory();
        const Eigen::Matrix2d r = Eigen::Matrix2d::Identity() * .0025;
        bs::BallStateEstimator s;
        check(!s.observe({1., 0.}, r, 10., {}), "near ball must be confirmed");
        check(!s.observe({1., 0.}, r, 10.05, {}), "near ball requires two earlier frames");
        check(s.observe({1., 0.}, r, 10.1, {}), "third near frame accepted");
        const auto first = s.estimate(10.1, {});
        check(!s.observe({9., 0.}, r, 10.1, {}), "duplicate rejected");
        check(!s.observe({9., 0.}, r, 10.09, {}), "out-of-order rejected");
        check((s.estimate(10.1, {}).position - first.position).norm() < 1e-12,
              "invalid time does not corrupt filter");
        check(!s.observe({4., 4.}, r, 10.15, {}), "isolated high confidence outlier rejected");
        check(s.estimate(10.15, {}).lastSeen == 10.1, "outlier must not refresh last seen");
        check(!s.estimate(14.2, {}).valid, "long loss invalidates estimate");
        check(!s.observe({3., 0.}, r, 14.3, {}), "reacquisition needs far confirmation");
        check(s.observe({3., 0.}, r, 14.35, {}), "far reacquired");
        check((s.estimate(14.35, {}).position - Eigen::Vector2d(3., 0.)).norm() < .01,
              "old track reset after loss");
        // Ego translation/rotation must not become ball velocity, including between images.
        bs::BallStateEstimator ego;
        const Eigen::Vector2d fixed(3., .4);
        for (int i = 0; i < 100; ++i) {
            const double t = 20. + i * .05, x = i * .03, yaw = i * .008;
            const Eigen::Vector2d measured = Eigen::Rotation2Dd(-yaw) * (fixed - Eigen::Vector2d(x, 0.));
            ego.observe(measured, r, t, {x, 0., yaw});
        }
        auto e = ego.estimate(25., {3., 0., .8});
        check(e.valid && e.velocity.norm() < .03, "stationary ball stays stationary while robot moves");
        check((e.position - Eigen::Rotation2Dd(-.8) * (fixed - Eigen::Vector2d(3., 0.))).norm() < .02,
              "current-frame odometry prediction");
        check(e.lastSeen < e.time, "prediction does not refresh true observation time");
        // Filter frame remains at image time even after a prediction into the future.
        auto farFuture = ego.estimate(25.5, {3.3, 0., .9});
        check(farFuture.valid, "query prediction");
        check(ego.observe(Eigen::Rotation2Dd(-.8) * (fixed - Eigen::Vector2d(3., 0.)), r, 25., {3., 0., .8}),
              "query must not consume delayed image");
        // Rolling model with BHuman's eight-observation confirmation.
        bs::BallStateEstimator rolling;
        for (int i = 0; i < 80; ++i) {
            double t = i * .025;
            rolling.observe({2. + 2. * t - .15 * t * t, .2}, r, 30. + t, {});
            if (i < 6)
                check(!rolling.estimate(30. + t, {}).rolling, "rolling needs observation count");
        }
        e = rolling.estimate(31.975, {});
        check(e.rolling, "rolling model selected");
        check(std::abs(e.velocity.x() - (2. - .3 * 1.975)) < .15, "rolling velocity follows friction");
        check(e.covariance.determinant() > 0 && e.covariance.allFinite(), "positive finite covariance");
        // Like the native contact provider, an unseen ball can be moved by
        // measured foot motion, without manufacturing a fresh visual percept.
        bs::BallStateEstimator contact;
        const bs::FootSample planted{{.0, 0.}, {0., -.3}, 0.};
        for (int i = 0; i < 20; ++i) {
            auto feet = planted;
            feet.time = 50. + i * .03;
            contact.observe({.20, 0.}, r, feet.time, {}, false, feet);
        }
        auto feet = planted;
        feet.time = 50.60;
        contact.miss(feet.time, {}, feet);
        feet.time = 50.63;
        feet.left.x() = .12;
        contact.miss(feet.time, {.12, 0., 0.}, feet);
        const auto afterContact = contact.estimate(50.63, {.12, 0., 0.});
        check(contact.contacts == 1 && afterContact.rolling && afterContact.velocity.x() > 1.,
              "swept foot geometry redirects an unseen tracked ball");
        check(afterContact.lastSeen < 50.60, "contact prediction does not refresh last seen");
        bs::BallStateEstimator noContact;
        auto oldFoot = planted;
        oldFoot.time = 60.;
        noContact.observe({.20, 0.}, r, oldFoot.time, {}, true, oldFoot);
        auto newFoot = oldFoot;
        newFoot.time += .03;
        newFoot.left.x() = .12;
        noContact.miss(newFoot.time, {}, newFoot);
        check(noContact.contacts == 0, "a recent percept takes precedence over foot geometry");
        bs::BallStateEstimator guesses;
        check(!guesses.observe({.5, 0.}, r, 61.00, {}, false, {}, true),
              "an isolated weak detection does not seed a track");
        guesses.observe({.5, 0.}, r, 61.03, {});
        guesses.observe({.5, 0.}, r, 61.06, {});
        check(guesses.observe({.52, .01}, r, 61.09, {}, false, {}, true),
              "two recent strong observations verify a nearby weak one");
        const auto predicted = rolling.estimate(32.1, {});
        check(predicted.position.x() > e.position.x(), "short dropout propagates ball motion");
        // The position and velocity share a frame; localization is deliberately absent.
        const auto turned = rolling.estimate(31.975, {0., 0., 1.});
        check((turned.velocity - Eigen::Rotation2Dd(-1.) * e.velocity).norm() < 1e-8,
              "velocity rotates with robot");
        bs::BallStateEstimator noise;
        double rawError = 0, filteredError = 0;
        for (int i = 0; i < 100; ++i) {
            const double dx = (i % 2 ? .05 : -.05);
            noise.observe({2. + dx, 0.}, r, 40. + i * .05, {});
            const auto result = noise.estimate(40. + i * .05, {});
            if (i > 20) {
                rawError += dx * dx;
                filteredError += std::pow(result.position.x() - 2., 2);
            }
        }
        check(filteredError < rawError * .5, "static jitter reduced");
        const auto age = noise.estimate(45., {}).lastSeen;
        auto bad = r;
        bad(0, 0) = -1;
        check(!noise.observe({2., 0.}, bad, 45., {}), "invalid covariance rejected");
        check(noise.estimate(45., {}).lastSeen == age, "invalid covariance preserves age");
        check(noise.stationaryCount() <= 10 && noise.rollingCount() <= 10, "hypothesis limits");
        double px = 0, py = 0, vx = 1, vy = 0;
        bs::BallPhysics::propagateWithSpeedFriction(px, py, vx, vy, 10., -.3, 0.);
        check(std::abs(px - 1. / .6) < 1e-8 && vx == 0., "friction stops exactly without overshoot");
        bs::Estimate control;
        control.valid = true; control.position = {.3, 0.};
        control.covariance = Eigen::Matrix2d::Identity() * .0025;
        control.lastSeen = 100.; control.time = 100.2;
        bs::Parameters limits;
        check(bs::controlRejection(control, 100.2, limits) == nullptr, "current estimate usable");
        control.time = 100.8;
        check(bs::controlRejection(control, 100.8, limits) == nullptr, "B-Human keeps recent prediction");
        control.time = 101.0;
        check(bs::controlRejection(control, 101.0, limits) != nullptr, "old observation expires");
        const auto beforeQuery = noise.estimate(44.95, {});
        const auto afterQuery = noise.estimate(45.3, {});
        check(afterQuery.covariance.trace() > beforeQuery.covariance.trace(), "occlusion grows process uncertainty");
        check(afterQuery.lastSeen == beforeQuery.lastSeen, "occlusion does not refresh real observation");
        // Forecast queries must remain reversible, even after rolling stops.
        const auto beforeStop = rolling.estimate(31.975, {});
        rolling.estimate(33.9, {});
        check((rolling.estimate(31.975, {}).position-beforeStop.position).norm() < 1e-10,
              "future query never consumes delayed camera state");
        std::cout << "ball tracking: confirmation, noise, outliers, timing, odometry, rolling, dropout, control eligibility, "
                     "covariance passed\n";
        return 0;
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
