#pragma once

#include <Eigen/Geometry>

namespace robocup_common::frame2d {
// Right-handed ground plane: robot +x forward, +y left, +yaw counterclockwise.
// Rotate a free vector (e.g. velocity) without adding an origin translation.
template <class Derived>
Eigen::Matrix<typename Derived::Scalar, 2, 1>
rotate(const Eigen::MatrixBase<Derived>& vector, typename Derived::Scalar yaw) {
    using Scalar = typename Derived::Scalar;
    const Eigen::Matrix<Scalar, 2, 1> evaluated = vector;
    return Eigen::Rotation2D<Scalar>(yaw) * evaluated;
}

template <class Scalar>
Eigen::Matrix<Scalar, 2, 2> rotationMatrix(Scalar yaw) {
    return Eigen::Rotation2D<Scalar>(yaw).toRotationMatrix();
}
} // namespace robocup_common::frame2d
