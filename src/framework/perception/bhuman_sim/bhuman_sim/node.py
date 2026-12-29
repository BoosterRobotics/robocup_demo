"""ROS simulation runner, one process and one native MotionCore per named K1."""
from __future__ import annotations
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import tempfile
import uuid
import yaml
import rclpy
from ament_index_python.packages import get_package_share_directory
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from std_msgs.msg import String
from booster_interface.msg import LowState, LowCmd, MotorCmd
from booster_msgs.msg import RpcReqMsg, RpcRespMsg
from brain.msg import Kick
from .native import NativeCore
from .controller import SimulationController
from .handoff import CustomHandoff


class SimMotionNode(Node):
    def __init__(self, **kwargs):
        super().__init__('bhuman_sim_motion', **kwargs)
        namespace=self.get_namespace().strip('/')
        if not namespace or not self.get_parameter('use_sim_time').value:
            raise ValueError('Simulation motion requires a nonempty robot namespace and use_sim_time=true')
        prefix=Path(os.environ.get('SOCCER_BHUMAN_SIM_PREFIX', str(Path.cwd()/'install_motion_sim')))
        self.declare_parameter('core_library',str(prefix/'lib/libbhuman_motion_sim.so'))
        self.declare_parameter('config_file',str(prefix/'share/bhuman_motion/config/k1.yaml'))
        self.declare_parameter('model_dir',str(prefix/'share/bhuman_motion/models'))
        self.declare_parameter('auto_custom',True)
        self._lock_file=None
        self._motion_config=None
        self.core=None
        self.controller=None
        self._resources_closed=False
        key=hashlib.sha256(f'{os.environ.get("ROS_DOMAIN_ID","0")}:{namespace}'.encode()).hexdigest()[:20]
        try:
            self._lock_file=open(f'/tmp/soccer-bhuman-sim-{key}.lock','a')
            fcntl.flock(self._lock_file,fcntl.LOCK_EX|fcntl.LOCK_NB)
            config_path=self.get_parameter('config_file').value
            self.config=yaml.safe_load(Path(config_path).read_text())
            policy_path = Path(get_package_share_directory('brain')) / 'config/platforms/studio.json'
            deceleration = json.loads(policy_path.read_text()).get('roll_deceleration')
            if deceleration is not None:
                if type(deceleration) not in (int, float) or not .1 <= deceleration <= 1.5:
                    raise ValueError('Invalid Studio roll_deceleration')
                # The native core reopens its YAML on every clock reset. Keep the
                # Studio override private to this node and leave the K1 file intact.
                self.config['timing']['ball_friction'] = -deceleration
                self._motion_config = tempfile.NamedTemporaryFile(mode='w', suffix='.yaml')
                yaml.safe_dump(self.config, self._motion_config)
                self._motion_config.flush()
                config_path = self._motion_config.name
            self.core=NativeCore(self.get_parameter('core_library').value,config_path,
                                 self.get_parameter('model_dir').value)
            self.controller=SimulationController(self.core,self.config)
            sensor_qos=QoSProfile(depth=1,reliability=ReliabilityPolicy.BEST_EFFORT)
            self.joints=self.create_publisher(LowCmd,'joint_ctrl',10)
            self.status_pub=self.create_publisher(RpcRespMsg,'bhuman_motion/status',10)
            self.odom_pub=self.create_publisher(RpcRespMsg,'bhuman_motion/odometry',10)
            # This is the virtual SDK's observed wire name, not /robot1/LocoApiTopicReq.
            self.factory_pub=self.create_publisher(RpcReqMsg,f'/LocoApiTopic/{namespace}Req',10)
            self.create_subscription(RpcRespMsg,f'/LocoApiTopic/{namespace}Resp',self._factory_response,10)
            self.create_subscription(LowState,'low_state',self._sensors,sensor_qos)
            self.create_subscription(String, '/soccer/game_controller', self._referee, 10)
            self.create_subscription(RpcReqMsg,'bhuman_motion/request',self._request,10)
            self.create_subscription(RpcReqMsg,'bhuman_motion/heartbeat',self._heartbeat,32)
            self.create_subscription(RpcReqMsg,'bhuman_motion/ball_observation',self._auxiliary,10)
            self.create_subscription(Kick,'kick_ball',self._kick,10)
            self.pending={}
            self.handoff=CustomHandoff()
            self.last_query=-math.inf
            self.next_status=self.next_odom=0.
            self.last_clock=None
            self.timer=self.create_timer(.002,self._tick)
            self.get_logger().info(f'B-Human simulation ready for /{namespace}; shared native core, CPU ONNX. '
                                   f'Get-up models enabled: {self.controller.recovery_enabled}')
        except Exception:
            self.close_resources()
            self.destroy_node()
            raise

    def now(self):
        return self.get_clock().now().nanoseconds*1e-9

    @staticmethod
    def decode(message):
        header,body=json.loads(message.header),json.loads(message.body)
        if not isinstance(header,dict) or not isinstance(body,dict):
            raise ValueError('RPC header and body must be objects')
        return header,body

    def _sensors(self,message):
        c=self.controller
        now=self.now()
        c.clock(now)
        c.observe(now,[v.q for v in message.motor_state_serial],
                  [v.dq for v in message.motor_state_serial],message.imu_state.rpy,message.imu_state.gyro)

    def _referee(self, message):
        try:
            game = json.loads(message.data)
        except ValueError:
            return
        if isinstance(game, dict) and type(game.get('version')) is int and game['version'] >= 20:
            self.controller.set_match_stopped(self.now(), game.get('stopped'))

    def _heartbeat(self,message):
        try:
            header,body=self.decode(message)
            self.controller.heartbeat(self.now(),header,body)
        except (KeyError,ValueError,TypeError,AttributeError):
            pass

    def _request(self,message):
        try:
            header,body=self.decode(message)
            self.controller.request(self.now(),message.uuid,header,body)
        except (KeyError,ValueError,TypeError,AttributeError):
            pass

    def _auxiliary(self,message):
        try:
            self.controller.auxiliary(self.now(),json.loads(message.body))
        except (KeyError,ValueError,TypeError,AttributeError):
            pass

    def _kick(self,message):
        stamp=message.header.stamp.sec*1_000_000_000+message.header.stamp.nanosec
        self.controller.kick(self.now(),stamp,[message.x,message.y,message.dir,message.power])

    def _rpc(self,now,api,body):
        ident=uuid.uuid4().hex
        self.pending[ident]=(api,now)
        self.factory_pub.publish(RpcReqMsg(uuid=ident,header=json.dumps({'api_id':api,'expect_response':True}),body=json.dumps(body)))
        for key,(_,sent) in list(self.pending.items()):
            if now-sent>2:
                self.pending.pop(key,None)

    def _factory_response(self,message):
        request=self.pending.pop(message.uuid,None)
        if request is None:
            return
        try:
            # Successful mode-switch ACKs have an empty body in Booster Studio.
            header=json.loads(message.header or '{}')
            body=json.loads(message.body or '{}')
            if not isinstance(header,dict) or not isinstance(body,dict):
                return
            now=self.now()
            if header.get('status',0)!=0 or not 0<=now-request[1]<=1:
                return
            if request[0]==2017 and self.handoff.feedback(request[1]):
                # A delayed reply must neither refresh stale feedback nor undo
                # a newer mode query. Use the request time conservatively.
                self.controller.mode_feedback(request[1],int(body['mode']),received_at=now)
        except (KeyError,TypeError,ValueError,AttributeError):
            pass

    def _publish_joints(self,values):
        message=LowCmd()
        message.cmd_type=LowCmd.CMD_TYPE_SERIAL
        message.motor_cmd=[MotorCmd(q=float(values[j]),dq=0.,kp=float(values[22+j]),
                                   kd=float(values[44+j]),tau=float(values[66+j]),weight=1.) for j in range(22)]
        self.joints.publish(message)

    def _handoff(self,now):
        c=self.controller
        if now-self.last_query>=.2:
            self._rpc(now,2017,{})
            self.last_query=now
        hold,mode=self.handoff.update(now,c,self.get_parameter('auto_custom').value)
        if hold:
            self._publish_joints([*c.sensor[1],*self.config['joints']['kp'],*self.config['joints']['kd'],*([0.]*22)])
        if mode is not None:
            self._rpc(now,2000,{'mode':mode})

    def _tick(self):
        now=self.now()
        if now<=0:
            return
        if self.last_clock is not None and now<self.last_clock:
            self.pending.clear()
            self.handoff.reset()
            self.last_query=-math.inf
            self.next_status=self.next_odom=0.
        self.last_clock=now
        c=self.controller
        c.clock(now)
        self._handoff(now)
        try:
            command=c.tick(now)
            if command is not None:
                self._publish_joints(command)
        except Exception as error:
            c.fault=str(error)
            self.get_logger().error(f'B-Human simulation control failed: {error}')
            if c.mode==3 and c.sensor is not None:
                self._publish_joints(c.damping())
        if now>=self.next_status:
            status=c.status(now)
            status['handoff_error']=self.handoff.error
            self.status_pub.publish(RpcRespMsg(body=json.dumps(status,allow_nan=False)))
            self.next_status=now+.1
        if c.sensor_fresh(now) and c.last_observed is not None and now>=self.next_odom:
            pose=self.core.snapshot()[:3]
            self.odom_pub.publish(RpcRespMsg(body=json.dumps(dict(protocol=1,simulation=True,
                runtime_id=c.runtime_id,localization_generation=c.localization_generation,
                stamp_ns=round(c.sensor[0]*1e9),pose=pose,
                head_angles=c.sensor[1][:2],
                odometry_valid=c.odometry_valid(now)),allow_nan=False)))
            self.next_odom=now+.01

    def close_resources(self):
        if self._resources_closed:
            return
        self._resources_closed=True
        if self.controller and self.controller.mode==3 and self.controller.sensor and hasattr(self,'joints'):
            self._publish_joints(self.controller.damping())
        if self.core:
            self.core.close()
        if self._motion_config:
            self._motion_config.close()
        if self._lock_file:
            self._lock_file.close()


def main(args=None):
    rclpy.init(args=args)
    node=None
    try:
        node=SimMotionNode()
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if node:
            node.close_resources()
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
