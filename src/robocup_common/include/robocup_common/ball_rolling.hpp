// Shared from the B-Human-derived estimator and walking engine. See LICENSE.bhuman.
#pragma once

#include <Eigen/Core>
#include <algorithm>

namespace robocup_common {
// In the supplied frame: position in metres, velocity in m/s, friction
// negative in m/s². Stop at zero speed instead of reversing. Each caller
// supplies its existing stationary threshold (estimator double / motion float).
template <class Scalar>
void propagateRollingBall(Eigen::Matrix<Scalar, 2, 1>& position,
                          Eigen::Matrix<Scalar, 2, 1>& velocity, double dt,
                          Scalar friction, Scalar stationarySpeed) {
    using Vector = Eigen::Matrix<Scalar, 2, 1>;
    const Scalar speed = velocity.norm();
    if (speed <= stationarySpeed || dt <= 0.) return;
    const double duration = std::min(dt, static_cast<double>(speed / -friction));
    const Vector acceleration = velocity * (friction / speed);
    position += velocity * duration + Scalar(.5) * acceleration * duration * duration;
    velocity = dt >= speed / -friction ? Vector::Zero().eval() : (velocity + acceleration * duration).eval();
}
} // namespace robocup_common
