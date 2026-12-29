#include <gtest/gtest.h>
#include "bhuman_motion/core.hpp"
#include "booster_vision/pose_estimator/pose_estimator.h"

TEST(K1Projection, ImuFeetAndMeasuredHeadShareOneGroundFrame) {
    namespace bm = bhuman_motion;
    using namespace booster_vision;
    const Intrinsics intr(213.079803f, 213.079803f, 277.677612f, 231.789886f);
    cv::Mat optical_to_head = (cv::Mat_<float>(4,4) <<
        0,0,1,.0601f, -1,0,0,.0351f, 0,-1,0,.09277f, 0,0,0,1);
    const Eigen::Vector3f ball_ground(.8f, .15f, .09f);
    for (float body_roll : {-.12f, 0.f, .12f})
        for (float body_pitch : {-.1f, 0.f, .1f})
            for (float head_yaw : {-.3f, 0.f, .3f}) {
                bm::Joints q{};
                for (int leg : {10,16}) { q[leg]=-.2f; q[leg+3]=.4f; q[leg+4]=-.25f; }
                q[0]=head_yaw; q[1]=.65f;
                const auto kin = bm::computeKinematics(q, {body_roll,body_pitch,1.3f});
                cv::Mat head(4,4,CV_32F);
                for (int row=0; row<4; ++row)
                    for (int col=0; col<4; ++col) head.at<float>(row,col)=kin.head_to_ground.matrix()(row,col);
                const Pose camera = Pose(head)*Pose(optical_to_head);
                const auto in_camera = camera.inverse()*cv::Point3f(ball_ground.x(),ball_ground.y(),ball_ground.z());
                ASSERT_GT(in_camera.z, 0);
                const auto pixel = intr.Project(in_camera);
                cv::Point3f measured;
                ASSERT_TRUE(TryCalculatePositionByIntersection(camera,pixel,intr,.09f,measured));
                EXPECT_NEAR(measured.x,ball_ground.x(),1e-4);
                EXPECT_NEAR(measured.y,ball_ground.y(),1e-4);
                EXPECT_NEAR(measured.z,.09f,1e-5);
            }
}
