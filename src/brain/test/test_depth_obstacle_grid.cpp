#include "utils/depth_obstacle_grid.h"
#include <opencv2/core.hpp>
#include <Eigen/Geometry>
#include <chrono>
#include <iostream>
#include <random>

namespace depth = depth_obstacles;
void check(bool ok, const char *message) { if (!ok) throw std::runtime_error(message); }

// Independent reference: former whole-image conversion and nested grid loop.
std::vector<int> reference(const cv::Mat &raw, const depth::Parameters &p, const Eigen::Matrix4d &pose) {
    cv::Mat image;
    if (raw.type() == CV_16UC1) raw.convertTo(image, CV_32FC1, 1. / 1000.);
    else image = raw.clone();
    const int nx = static_cast<int>(p.maxX / p.gridSize), ny = static_cast<int>(2*p.maxY / p.gridSize);
    std::vector<int> cells(nx * ny, 0);
    for (int y = 0; y < image.rows; y += p.sampleStep) {
        for (int x = 0; x < image.cols; x += p.sampleStep) {
            const float d = image.at<float>(y, x);
            if (!(d > 0) || !std::isfinite(d)) continue;
            Eigen::Vector4d q = pose * Eigen::Vector4d((x-p.cx)*d/p.fx, (y-p.cy)*d/p.fy, d, 1.);
            if (!(q.z() > p.minHeight && q.x() >= 0 && q.x() < p.maxX && q.y() >= -p.maxY && q.y() < p.maxY)) continue;
            if (q.x() >= -p.exclusionX && q.x() <= p.exclusionX && q.y() >= -p.exclusionY && q.y() <= p.exclusionY) continue;
            if (p.ballKnown && std::abs(q.x()-p.ballX) < p.ballRadius && std::abs(q.y()-p.ballY) < p.ballRadius && q.z() < p.ballHeight) continue;
            const int gx = static_cast<int>(q.x()/p.gridSize), gy = static_cast<int>((q.y()+p.maxY)/p.gridSize);
            if (gx < nx && gy < ny) ++cells[gx*ny+gy];
        }
    }
    return cells;
}

int main() {
    // Exact scale equivalence matters for pixels lying on occupancy boundaries.
    cv::Mat allDepths(1, 65536, CV_16UC1), convertedDepths;
    for (int i = 0; i < allDepths.cols; ++i) allDepths.at<uint16_t>(0, i) = i;
    allDepths.convertTo(convertedDepths, CV_32FC1, 1. / 1000.);
    const uint16_t one = 1;
    const bool hostBigEndian = *reinterpret_cast<const uint8_t *>(&one) == 0;
    depth::ImageView allValues(allDepths.data, allDepths.step, allDepths.cols, 1,
                              allDepths.step, hostBigEndian, depth::Encoding::millimeters16);
    for (int i = 0; i < allDepths.cols; ++i)
        check(allValues.meters(i, 0) == convertedDepths.at<float>(0, i), "16-bit conversion rounding differs");

    constexpr int width = 640, height = 480;
    cv::Mat raw(height, width, CV_16UC1);
    std::mt19937 random(4242);
    for (int y=0; y<height; ++y) for (int x=0; x<width; ++x) raw.at<uint16_t>(y,x) = random()%8000;
    depth::Parameters p{320., 321., 320., 240., .2, 3., 5., .3, .4, .5, .3, .8, 1.2, .1, 16, true};
    Eigen::Matrix4d pose = Eigen::Matrix4d::Identity();
    pose.block<3,3>(0,0) = (Eigen::AngleAxisd(.19,Eigen::Vector3d::UnitZ()) *
                            Eigen::AngleAxisd(-.42,Eigen::Vector3d::UnitY())).toRotationMatrix();
    pose(0,3)=1.; pose(2,3)=.6;
    depth::Grid grid;
    for (bool floating : {false, true}) for (bool padded : {false, true}) for (bool bigEndian : {false, true}) {
        cv::Mat image;
        if (floating) raw.convertTo(image, CV_32FC1, 1./1000.); else image=raw;
        if (floating) {
            image.at<float>(0,0)=std::numeric_limits<float>::quiet_NaN();
            image.at<float>(0,16)=std::numeric_limits<float>::infinity();
            image.at<float>(0,32)=-1.;
        }
        const size_t bytes=floating?4:2, step=width*bytes+(padded?12:0);
        // Encode each scalar explicitly, so tests work on either host byte order.
        std::vector<uint8_t> wire(step*height+1, 0xcc);
        for(int y=0;y<height;++y) for(int x=0;x<width;++x) {
            uint32_t bits=0;
            if(floating) std::memcpy(&bits,image.ptr(y)+x*bytes,4);
            else bits=image.at<uint16_t>(y,x);
            for(size_t b=0;b<bytes;++b) wire[1+y*step+x*bytes+b]=static_cast<uint8_t>(bits>>(8*(bigEndian?bytes-1-b:b)));
        }
        depth::ImageView view(wire.data()+1,wire.size()-1,width,height,step,bigEndian,
                              floating?depth::Encoding::meters32:depth::Encoding::millimeters16);
        for (bool ballKnown : {false,true}) for (double radius : {0.,.3}) {
            p.ballKnown=ballKnown; p.ballRadius=radius;
            grid.fill(view,p,pose,true);
            check(grid.cells()==reference(image,p,pose), "occupancy differs from former calculation");
            check(!grid.points().empty(), "visualization collected on request");
            const auto cells=grid.cells(); const int *allocation=grid.cells().data();
            grid.fill(view,p,pose,false);
            check(grid.cells()==cells && grid.cells().data()==allocation, "grid reset and allocation reuse");
            check(grid.points().empty(), "no point cloud when log not due");
        }
    }
    uint8_t shortBuffer[8]{};
    bool rejected=false;
    try { depth::ImageView bad(shortBuffer,8,4,2,8,false,depth::Encoding::millimeters16); }
    catch(const std::invalid_argument&) { rejected=true; }
    check(rejected,"truncated image rejected");
    rejected=false;
    try { depth::ImageView bad(shortBuffer,8,4,1,4,false,depth::Encoding::millimeters16); }
    catch(const std::invalid_argument&) { rejected=true; }
    check(rejected,"short row rejected");
    depth::ImageView view(raw.data,raw.step*raw.rows,width,height,raw.step,hostBigEndian,depth::Encoding::millimeters16);
    p.sampleStep=0; rejected=false;
    try { grid.fill(view,p,pose,false); } catch(const std::invalid_argument&) { rejected=true; }
    check(rejected,"zero sampling step rejected");
    p.sampleStep=16;
    const double originalMinHeight = p.minHeight;
    p.minHeight = std::numeric_limits<double>::quiet_NaN();
    grid.fill(view,p,pose,false);
    check(std::all_of(grid.cells().begin(), grid.cells().end(), [](int n) { return n == 0; }),
          "invalid height threshold must not admit obstacles");
    p.minHeight = originalMinHeight;
    Eigen::Matrix4d invalidPose = pose;
    invalidPose(0,0) = std::numeric_limits<double>::quiet_NaN();
    rejected=false;
    try { grid.fill(view,p,invalidPose,false); } catch(const std::invalid_argument&) { rejected=true; }
    check(rejected,"non-finite camera transform rejected before sampling");
    p.sampleStep=16; p.maxX=3.07; p.maxY=5.03;
    grid.fill(view,p,pose,false);
    check(grid.cells()==reference(raw,p,pose),"partial edge cells bounded");
    p.gridSize=.3;grid.fill(view,p,pose,false);
    check(grid.cells()==reference(raw,p,pose),"grid reconfigured between frames");

    // Informational microbenchmark; no unstable timing assertion.
    p.gridSize=.2;p.maxX=3.;p.maxY=5.;
    constexpr int iterations=200;
    auto begin=std::chrono::steady_clock::now();size_t checksum=0;
    for(int i=0;i<iterations;++i) { auto cells=reference(raw,p,pose); checksum+=cells[i%cells.size()]; }
    const double oldMs=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-begin).count()/iterations;
    begin=std::chrono::steady_clock::now();
    for(int i=0;i<iterations;++i) { grid.fill(view,p,pose,false); checksum+=grid.cells()[i%grid.cells().size()]; }
    const double newMs=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-begin).count()/iterations;
    std::cout << "PASS: all 65536 depth values, occupancy equivalence, 16/32-bit, padded/endian/unaligned images, exclusions, invalid input, grid reuse\n"
              << "depth 640x480 step=16 mean_ms: former=" << oldMs << " sampled=" << newMs << " checksum=" << checksum << '\n';
}
