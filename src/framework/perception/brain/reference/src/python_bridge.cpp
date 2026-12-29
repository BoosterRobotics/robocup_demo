// C ABI for the unmodified reference perception filters. No robot outputs.
#include "ball_state_estimator.h"
#include "utils/field_pose_ukf.h"
#include <algorithm>
#include <new>

namespace {
using namespace field_localization;
Pose pose(const double* p) { return {p[0],p[1],p[2]}; }
std::vector<Segment> lines(const double* p,int n) {
    std::vector<Segment> out;
    for(int i=0;i<n;++i,p+=4) out.push_back({{p[0],p[1]},{p[2],p[3]}});
    return out;
}
std::vector<Landmark> marks(const double* p,int n) {
    std::vector<Landmark> out;
    for(int i=0;i<n;++i,p+=3) out.push_back({{p[0],p[1]},int(p[2])});
    return out;
}
}
extern "C" {
void* soccer_ball_create(double friction) {
    try {
        ball_state_estimator::Parameters p;
        p.friction=friction;
        return new ball_state_estimator::BallStateEstimator(p);
    } catch (...) { return nullptr; }
}
void soccer_ball_destroy(void* p) { delete static_cast<ball_state_estimator::BallStateEstimator*>(p); }
void soccer_ball_reset(void* p) { static_cast<ball_state_estimator::BallStateEstimator*>(p)->reset(); }
int soccer_ball_observe(void* p,const double* values,int guessed,int kicking) {
    auto& f=*static_cast<ball_state_estimator::BallStateEstimator*>(p);
    Eigen::Matrix2d cov;cov<<values[2],values[3],values[4],values[5];
    std::optional<ball_state_estimator::FootSample> feet;
    if(values[10]>0.) feet=ball_state_estimator::FootSample{
        {values[11],values[12]},{values[13],values[14]},values[10]};
    return f.observe({values[0],values[1]},cov,values[6],
        {values[7],values[8],values[9]},false,feet,guessed,kicking);
}
void soccer_ball_miss(void* p,double time,const double* odom) {
    static_cast<ball_state_estimator::BallStateEstimator*>(p)->miss(time,{odom[0],odom[1],odom[2]});
}
void soccer_ball_miss_feet(void* p,double time,const double* odom,const double* feet) {
    std::optional<ball_state_estimator::FootSample> sample;
    if(feet) sample=ball_state_estimator::FootSample{{feet[0],feet[1]},{feet[2],feet[3]},time};
    static_cast<ball_state_estimator::BallStateEstimator*>(p)->miss(time,{odom[0],odom[1],odom[2]},sample);
}
void soccer_ball_estimate(void* p,double time,const double* odom,double* out) {
    auto& f=*static_cast<ball_state_estimator::BallStateEstimator*>(p);
    const auto e=f.estimate(time,{odom[0],odom[1],odom[2]});
    const double result[]={double(e.valid),double(e.rolling),e.position.x(),e.position.y(),
        e.velocity.x(),e.velocity.y(),e.covariance(0,0),e.covariance(0,1),
        e.covariance(1,0),e.covariance(1,1),e.time,e.lastSeen};
    std::copy(std::begin(result),std::end(result),out);
}
uint64_t soccer_ball_contacts(void* p) {
    return static_cast<ball_state_estimator::BallStateEstimator*>(p)->contacts;
}
const char* soccer_ball_reason(void* p) {
    return static_cast<ball_state_estimator::BallStateEstimator*>(p)->reason().c_str();
}
void* soccer_field_create() { return new(std::nothrow) FieldPoseTracker(); }
void soccer_field_destroy(void* p) { delete static_cast<FieldPoseTracker*>(p); }
void soccer_field_clear(void* p) { static_cast<FieldPoseTracker*>(p)->clear(); }
void soccer_field_seed(void* p,const double* field,const double* odom) {
    static_cast<FieldPoseTracker*>(p)->seed(pose(field),pose(odom));
}
int soccer_field_quality(void* p, double* covariance) {
    bool ambiguous = false;
    if (!static_cast<FieldPoseTracker*>(p)->diagnostics(covariance, ambiguous)) return 0;
    return ambiguous ? 2 : 1;
}
int soccer_field_observe_at(void* p,const double* odom,const double* observedLines,int nl,
    const double* observedMarks,int nm,const double* mapLines,int nml,
    const double* mapMarks,int nmm,double halfLength,double halfWidth,double* out,double exposure) {
    auto& f=*static_cast<FieldPoseTracker*>(p);
    if(!f.initialized() || !f.predict(pose(odom))) return 0;
    const int accepted=f.observe(lines(observedLines,nl),marks(observedMarks,nm),
        lines(mapLines,nml),marks(mapMarks,nmm),halfLength,halfWidth,exposure);
    const auto result=f.poseAt(pose(odom));
    std::copy(result.data(),result.data()+3,out);
    return accepted;
}
// Retain the original entry point for untimed offline callers.
int soccer_field_observe(void* p,const double* odom,const double* observedLines,int nl,
    const double* observedMarks,int nm,const double* mapLines,int nml,
    const double* mapMarks,int nmm,double halfLength,double halfWidth,double* out) {
    return soccer_field_observe_at(p,odom,observedLines,nl,observedMarks,nm,
        mapLines,nml,mapMarks,nmm,halfLength,halfWidth,out,0.);
}
}
