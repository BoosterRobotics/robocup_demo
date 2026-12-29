// Optional ROS2/SDK wire test. Only test topics on loopback, never robot IO.
#include <booster/robot/channel/channel_publisher.hpp>
#include <booster/robot/channel/channel_subscriber.hpp>
#include <booster/idl/b1/Kick.h>
#include <booster/idl/b1/Odometer.h>
#include <booster/idl/rpc/RpcReqMsg.h>
#include <booster/idl/rpc/RpcRespMsg.h>
#include <atomic>
#include <chrono>
#include <thread>

int main() {
  using namespace booster::robot;
  ChannelFactory::Instance()->Init(219, "lo");
  ChannelPublisher<booster_msgs::msg::RpcRespMsg> replies("rt/bhuman_wire_test/status", true);
  ChannelPublisher<booster_interface::msg::Odometer> odom("rt/bhuman_wire_test/odometer");
  replies.InitChannel();
  odom.InitChannel();
  std::atomic<bool> got_request{false}, got_kick{false};
  ChannelSubscriber<booster_msgs::msg::RpcReqMsg> requests("rt/bhuman_wire_test/request", [&](const void* p) {
    const auto& request = *static_cast<const booster_msgs::msg::RpcReqMsg*>(p);
    if (request.uuid() != "wire-test" || request.body() != "{\"start\":true}") return;
    booster_msgs::msg::RpcRespMsg reply;
    reply.uuid(request.uuid()); reply.header(request.header()); reply.body(request.body());
    replies.Write(&reply);
    got_request.store(true);
  }, true);
  ChannelSubscriber<brain::msg::Kick> kicks("rt/bhuman_wire_test/kick", [&](const void* p) {
    const auto& kick = *static_cast<const brain::msg::Kick*>(p);
    if (kick.header().stamp().sec() != 42 || kick.power() != 5. || kick.dir() != .25) return;
    booster_interface::msg::Odometer pose;
    pose.x(static_cast<float>(kick.x())); pose.y(static_cast<float>(kick.y())); pose.theta(static_cast<float>(kick.dir()));
    odom.Write(&pose);
    got_kick.store(true);
  }, true);
  requests.InitChannel();
  kicks.InitChannel();
  // The Python peer owns test completion. Keep echoing to tolerate discovery.
  std::this_thread::sleep_for(std::chrono::seconds(15));
  kicks.CloseChannel(); requests.CloseChannel();
  odom.CloseChannel(); replies.CloseChannel();
  return got_request.load() && got_kick.load() ? 0 : 1;
}
