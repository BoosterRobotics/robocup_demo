// ROS parameter declarations and configuration loading.

#include "brain.h"
#include <algorithm>
#include <cmath>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include "utils/math.h"
#include "utils/misc.h"
#include "utils/print.h"
#include <yaml-cpp/yaml.h>

using namespace std;

Brain::Brain() : rclcpp::Node("brain_node")
{
    // Initialize the transform broadcaster.
    tf_broadcaster_ = std::make_shared<tf2_ros::TransformBroadcaster>(*this);

    // Declare ROS parameters before reading them.
    // Use dotted keys for nested YAML settings.

    declare_parameter<string>("motion.backend", "bhuman");
    declare_parameter<int>("game.team_id", 0);
    declare_parameter<int>("game.player_id", 29);
    declare_parameter<string>("game.field_type", "");
    declare_parameter<bool>("localization.continuous_ukf", false);
    declare_parameter<bool>("strategy.team_play.enable", false);
    declare_parameter<bool>("strategy.team_play.parallel_pass_search", true);
    declare_parameter<bool>("strategy.team_play.allow_goal_kick_shot", false);
    declare_parameter<bool>("strategy.team_play.training_budget_recovery", false);
    const bhuman_play_ball::ShotStability stability;
    declare_parameter<bool>("strategy.team_play.shot_stability.enabled", stability.enabled);
    declare_parameter<double>("strategy.team_play.shot_stability.lock_distance", stability.lockDistance);
    declare_parameter<double>("strategy.team_play.shot_stability.redirect_threshold_deg", stability.redirectThresholdDeg);
    declare_parameter<double>("strategy.team_play.shot_stability.hold_time", stability.holdTime);
    declare_parameter<bool>("strategy.team_play.shot_stability.lock_shot_mode", stability.lockShotMode);
    declare_parameter<bool>("strategy.kickoff_whistle.enable", true);
    declare_parameter<std::string>("strategy.kickoff_whistle.device", "auto");
    declare_parameter<int>("strategy.kickoff_whistle.channels", 6);
    if (get_node_parameters_interface()->get_parameter_overrides().count("strategy.team_play.pass_rollout_deceleration"))
        throw std::invalid_argument("Remove strategy.team_play.pass_rollout_deceleration; use robocup_common/config/ball_physics.yaml");
    declare_parameter<bool>("simulation.use_simulated_carpet", false);
    declare_parameter<double>("simulation.pass_rollout_deceleration", .95);
    declare_parameter<double>("simulation.opening_rollout_deceleration", .75);
    declare_parameter<bool>("obstacle_avoidance.vision_enable", false);
    declare_parameter<bool>("obstacle_avoidance.arm_clearance", false);
    declare_parameter<std::vector<double>>("simulation.field_dimensions", std::vector<double>{});

    declare_parameter<string>("game.player_role", "");
    declare_parameter<string>("game.player_start_pos", "left");
    declare_parameter<bool>("game.treat_person_as_robot", false);
    declare_parameter<int>("game.number_of_players", 2);

    declare_parameter<double>("ball_predictor.step_interval", 100.0);
    declare_parameter<int>("ball_predictor.step_cnt", 50);

    declare_parameter<double>("robot.robot_height", 1.0);
    declare_parameter<double>("robot.odom_factor", 1.0);
    declare_parameter<double>("robot.vx_factor", 0.5);
    declare_parameter<double>("robot.yaw_offset", 0.0);
    declare_parameter<double>("robot.vx_limit", 1.0);
    declare_parameter<double>("robot.vy_limit", 0.4);
    declare_parameter<double>("robot.vtheta_limit", 1.0);

    declare_parameter<double>("strategy.ball_confidence_threshold", 50.0);
    declare_parameter<bool>("strategy.enable_stable_kick", false);
    declare_parameter<double>("strategy.ball_memory_timeout", 3.0);
    declare_parameter<double>("strategy.ball_lost_msecs", 1000.0);
    declare_parameter<double>("strategy.tm_ball_dist_threshold", 3.0);
    declare_parameter<bool>("strategy.limit_near_ball_speed", true);
    declare_parameter<double>("strategy.near_ball_speed_limit", 0.3);
    declare_parameter<double>("strategy.near_ball_range", 4.0);
    declare_parameter<bool>("strategy.soft_kickoff", true);
    declare_parameter<double>("strategy.soft_kickoff_speed", 0.3);
    declare_parameter<double>("strategy.kick_range", 1.0);
    declare_parameter<double>("strategy.kick_theta_range", 0.2);
    declare_parameter<bool>("strategy.abort_kick_when_ball_moved", false);
    declare_parameter<double>("strategy.abort_kick_ball_move_threshold", 0.3);

    declare_parameter<double>("strategy.goalie_visual_kick_cooldown_ms", 600.0);
    declare_parameter<double>("strategy.goalie_visual_kick_max_ball_range", 5.0);
    declare_parameter<double>("strategy.goalie_visual_kick_max_direction_error", 1.2);
    declare_parameter<double>("strategy.goalie_simple_x_kp", 0.9);
    declare_parameter<double>("strategy.goalie_simple_y_kp", 2.2);
    declare_parameter<double>("strategy.goalie_simple_threat_vxf", -0.03);
    declare_parameter<double>("strategy.goalie_simple_predict_min_vxf", 0.06);
    declare_parameter<double>("strategy.goalie_simple_t_goal_max", 8.0);
    declare_parameter<double>("strategy.goalie_simple_t_plane_min", 0.02);
    declare_parameter<double>("strategy.goalie_simple_t_plane_max", 6.0);
    declare_parameter<double>("strategy.goalie_simple_vy_max", 0.8);
    declare_parameter<double>("strategy.goalie_simple_vx_max", 1.2);
    declare_parameter<double>("strategy.goalie_simple_vtheta_kp", 1.4);
    declare_parameter<double>("strategy.goalie_simple_vtheta_limit", 1.5);
    declare_parameter<bool>("strategy.enable_auto_visual_kick", false);
    declare_parameter<double>("strategy.auto_visual_kick_enable_dist_min", 0.2);
    declare_parameter<double>("strategy.auto_visual_kick_enable_dist_max", 4.0);
    declare_parameter<double>("strategy.auto_visual_kick_enable_angle", 0.8);
    declare_parameter<double>("strategy.auto_visual_kick_max_direction_error", 0.35);
    declare_parameter<double>("strategy.auto_visual_kick.real_ball_hold_ms", 1000.0);
    declare_parameter<double>("strategy.auto_visual_kick.current_real_ball_max_age_ms", 650.0);
    declare_parameter<double>("strategy.auto_visual_kick.near_ball_memory_reject_range", 0.45);
    declare_parameter<bool>("strategy.auto_visual_kick.allow_predicted_kick_msg", true);
    declare_parameter<bool>("strategy.auto_visual_kick.allow_memory_kick_msg", true);
    declare_parameter<double>("strategy.auto_visual_kick.kick_msg_real_ball_max_age_ms", 650.0);
    declare_parameter<double>("strategy.auto_visual_kick.no_detection_kick_msg_reject_range", 0.45);
    declare_parameter<double>("strategy.auto_visual_kick.startup_decelerate_ms", 80.0);
    declare_parameter<int>("strategy.auto_visual_kick.max_parallel_count", 1);
    declare_parameter<double>("strategy.auto_visual_kick.yield_my_cost_min", 4.0);
    declare_parameter<double>("strategy.auto_visual_kick.no_progress_timeout_ms", 3500.0);
    declare_parameter<double>("strategy.auto_visual_kick.progress_range_delta", 0.12);
    declare_parameter<double>("strategy.auto_visual_kick.progress_ball_forward_delta", 0.15);
    declare_parameter<double>("strategy.auto_visual_kick.max_total_ms", 14000.0);
    declare_parameter<int>("strategy.auto_visual_kick.max_extra_rounds", 1);
    declare_parameter<bool>("strategy.power_shoot.enable", false);
    declare_parameter<bool>("strategy.power_shoot.use_for_kickoff", false);
    declare_parameter<double>("strategy.power_shoot.xmin", 0.5);
    declare_parameter<double>("strategy.power_shoot.xmax", 1.0);
    declare_parameter<double>("strategy.power_shoot.ymin", -0.5);
    declare_parameter<double>("strategy.power_shoot.ymax", 0.5);
    declare_parameter<bool>("strategy.cooperation.enable_role_switch", true);
    declare_parameter<double>("strategy.cooperation.goalie_comm_fresh_msecs", 2200.0);
    declare_parameter<double>("strategy.cooperation.goalie_comm_stable_msecs", 1000.0);
    declare_parameter<double>("strategy.cooperation.goalie_distance_tie_margin", 0.15);
    declare_parameter<bool>("strategy.cooperation.goalie_fallback_use_gc_goalie", true);
    declare_parameter<bool>("strategy.cooperation.goalie_attack_handoff", true);
    declare_parameter<bool>("strategy.far_set_play_search.enable", true);
    declare_parameter<double>("strategy.far_set_play_search.trigger_x", 0.0);
    declare_parameter<double>("strategy.far_set_play_search.field_target_x_ratio", 0.25);
    declare_parameter<double>("strategy.far_set_play_search.lane_y_ratio", 0.28);
    declare_parameter<double>("strategy.far_set_play_search.max_move_secs", 30.0);
    declare_parameter<double>("strategy.far_set_play_search.vx_limit", 0.7);
    declare_parameter<double>("strategy.far_set_play_search.vy_limit", 0.4);
    declare_parameter<double>("strategy.set_play_stand.corridor_half_width", 0.6);
    declare_parameter<double>("strategy.set_play_stand.corridor_forward_range", 3.0);
    declare_parameter<double>("strategy.set_play_stand.side_margin", 0.2);

    declare_parameter<double>("RLVisionKick.goalie_clearance_power", 2.5);

    declare_parameter<int>("obstacle_avoidance.depth_sample_step", 16);
    declare_parameter<double>("obstacle_avoidance.obstacle_min_height", 0.15);
    declare_parameter<double>("obstacle_avoidance.grid_size", 0.2);
    declare_parameter<double>("obstacle_avoidance.max_x", 0.2);
    declare_parameter<double>("obstacle_avoidance.max_y", 0.2);
    declare_parameter<double>("obstacle_avoidance.exclusion_x", 0.25);
    declare_parameter<double>("obstacle_avoidance.exclusion_y", 0.4);
    declare_parameter<double>("obstacle_avoidance.ball_exclusion_radius", 0.3);
    declare_parameter<double>("obstacle_avoidance.ball_exclusion_height", 0.3);
    declare_parameter<int>("obstacle_avoidance.occupancy_threshold", 5);
    declare_parameter<double>("obstacle_avoidance.collision_threshold", 0.5);
    declare_parameter<double>("obstacle_avoidance.safe_distance", 2.0);
    declare_parameter<double>("obstacle_avoidance.avoid_secs", 3.0);
    declare_parameter<bool>("obstacle_avoidance.enable_freekick_avoid", false);
    declare_parameter<double>("obstacle_avoidance.freekick_start_placing_safe_distance", 0.5);
    declare_parameter<double>("obstacle_avoidance.freekick_start_placing_avoid_secs", 1.5);
    declare_parameter<double>("obstacle_avoidance.obstacle_memory_msecs", 500.0);
    declare_parameter<bool>("obstacle_avoidance.avoid_during_chase", false);
    declare_parameter<double>("obstacle_avoidance.chase_ao_safe_dist", 2.0);
    declare_parameter<bool>("obstacle_avoidance.avoid_during_kick", false);
    declare_parameter<double>("obstacle_avoidance.kick_ao_safe_dist", 1.0);
    declare_parameter<bool>("obstacle_avoidance.always_turn_left", false);

    declare_parameter<int>("locator.min_marker_count", 5);
    declare_parameter<double>("locator.max_residual", 0.3);

    declare_parameter<bool>("enable_com", false);
    declare_parameter<bool>("simulation.loopback_team_com", false);
    declare_parameter<bool>("simulation.single_period_referee", false);
    declare_parameter<bool>("simulation.native_ball_model", false);
    stabilizeDuelDirection_ = declare_parameter<bool>("strategy.stabilize_duel_direction", false);

    declare_parameter<bool>("rerunLog.enable_tcp", false);
    declare_parameter<string>("rerunLog.server_ip", "");
    declare_parameter<bool>("rerunLog.enable_file", false);
    declare_parameter<string>("rerunLog.log_dir", "");
    declare_parameter<double>("rerunLog.max_log_file_mins", 5.0);
    declare_parameter<int>("rerunLog.img_interval", 1);
    declare_parameter<double>("rerunLog.visual_hz", 5.0);
    declare_parameter<double>("rerunLog.timeseries_hz", 5.0);
    declare_parameter<double>("rerunLog.debug_hz", 2.0);
    declare_parameter<double>("rerunLog.image_hz", 2.0);
    declare_parameter<double>("rerunLog.depth_hz", 1.0);

    declare_parameter<bool>("debug.low_frequency_status.enable", false);
    declare_parameter<bool>("debug.low_frequency_status.mode_enable", true);
    declare_parameter<bool>("debug.low_frequency_status.field_ascii_enable", true);
    declare_parameter<double>("debug.low_frequency_status.log_interval_ms", 2000.0);
    declare_parameter<double>("debug.low_frequency_status.mode_query_interval_ms", 2000.0);
    declare_parameter<double>("debug.low_frequency_status.mode_query_timeout_ms", 1000.0);
    declare_parameter<double>("debug.low_frequency_status.field_ascii_interval_ms", 5000.0);
    declare_parameter<double>("debug.low_frequency_status.field_ascii_char_aspect", 2.0);
    declare_parameter<int>("debug.low_frequency_status.field_ascii_width", 45);

    declare_parameter<bool>("sound.enable", false);
    declare_parameter<string>("sound.sound_pack", "espeak");

    declare_parameter<string>("vision.image_topic", "/camera/camera/color/image_raw");
    declare_parameter<string>("vision.depth_image_topic", "/camera/camera/aligned_depth_to_color/image_raw");
    declare_parameter<double>("vision.cam_pixel_width", 1280);
    declare_parameter<double>("vision.cam_pixel_height", 720);
    declare_parameter<double>("vision.cam_fov_x", 90);
    declare_parameter<double>("vision.cam_fov_y", 65);

    declare_parameter<string>("game_control_ip", "0.0.0.0");

    declare_parameter<string>("tree_file_path", "");
    declare_parameter<string>("vision_config_path", "");
    declare_parameter<string>("vision_config_local_path", "");

    declare_parameter<int>("recovery.retry_max_count", 2);
    declare_parameter<string>("recovery.get_up_version", "kV1");

    declare_parameter<string>("RLVisionKick.visual_kick_version", "kV2");
}

void Brain::loadConfig()
{
    get_parameter("game.team_id", config->teamId);
    get_parameter("game.player_id", config->playerId);
    get_parameter("game.field_type", config->fieldType);
    get_parameter("game.player_role", config->playerRole);
    get_parameter("game.player_start_pos", config->playerStartPos);
    get_parameter("game.treat_person_as_robot", config->treatPersonAsRobot);
    get_parameter("game.number_of_players", config->numOfPlayers);

    get_parameter("robot.robot_height", config->robotHeight);
    get_parameter("robot.odom_factor", config->robotOdomFactor);
    get_parameter("robot.vx_factor", config->vxFactor);
    get_parameter("robot.yaw_offset", config->yawOffset);
    get_parameter("robot.vx_limit", config->vxLimit);
    get_parameter("robot.vy_limit", config->vyLimit);
    get_parameter("robot.vtheta_limit", config->vthetaLimit);

    get_parameter("strategy.ball_confidence_threshold", config->ballConfidenceThreshold);
    get_parameter("strategy.enable_stable_kick", config->enableStableKick);
    auto& stability = config->shotStability;
    get_parameter("strategy.team_play.shot_stability.enabled", stability.enabled);
    get_parameter("strategy.team_play.shot_stability.lock_distance", stability.lockDistance);
    get_parameter("strategy.team_play.shot_stability.redirect_threshold_deg", stability.redirectThresholdDeg);
    get_parameter("strategy.team_play.shot_stability.hold_time", stability.holdTime);
    get_parameter("strategy.team_play.shot_stability.lock_shot_mode", stability.lockShotMode);
    if (!stability.valid())
        throw std::invalid_argument("strategy.team_play.shot_stability requires lock_distance in (0, 0.50] m, "
                                    "redirect_threshold_deg in [0, 180] and a positive finite hold_time in seconds");
    get_parameter("strategy.tm_ball_dist_threshold", config->tmBallDistThreshold);
    get_parameter("strategy.limit_near_ball_speed", config->limitNearBallSpeed);
    get_parameter("strategy.near_ball_speed_limit", config->nearBallSpeedLimit);
    get_parameter("strategy.near_ball_range", config->nearBallRange);

    get_parameter("obstacle_avoidance.collision_threshold", config->collisionThreshold);
    get_parameter("obstacle_avoidance.safe_distance", config->safeDistance);
    get_parameter("obstacle_avoidance.avoid_secs", config->avoidSecs);

    get_parameter("locator.min_marker_count", config->pfMinMarkerCnt);
    get_parameter("locator.max_residual", config->pfMaxResidual);

    get_parameter("enable_com", config->enableCom);

    get_parameter("rerunLog.enable_tcp", config->rerunLogEnableTCP);
    get_parameter("rerunLog.server_ip", config->rerunLogServerIP);
    get_parameter("rerunLog.enable_file", config->rerunLogEnableFile);
    get_parameter("rerunLog.log_dir", config->rerunLogLogDir);
    get_parameter("rerunLog.max_log_file_mins", config->rerunLogMaxFileMins);
    get_parameter("rerunLog.img_interval", config->rerunLogImgInterval);
    config->rerunLogImgInterval = std::max(1, config->rerunLogImgInterval);
    get_parameter("rerunLog.visual_hz", config->rerunLogVisualHz);
    get_parameter("rerunLog.timeseries_hz", config->rerunLogTimeseriesHz);
    get_parameter("rerunLog.debug_hz", config->rerunLogDebugHz);
    get_parameter("rerunLog.image_hz", config->rerunLogImageHz);
    get_parameter("rerunLog.depth_hz", config->rerunLogDepthHz);
    for (double hz : {config->rerunLogVisualHz, config->rerunLogTimeseriesHz,
                      config->rerunLogDebugHz, config->rerunLogImageHz, config->rerunLogDepthHz}) {
        if (!std::isfinite(hz)) throw std::invalid_argument("rerunLog rates must be finite; use <= 0 for unlimited logging");
    }

    get_parameter("sound.enable", config->soundEnable);
    get_parameter("sound.sound_pack", config->soundPack);

    get_parameter("recovery.get_up_version", config->recoveryGetUpVersion);
    get_parameter("RLVisionKick.visual_kick_version", config->RLVisionKickVisualKickVersion);

    get_parameter("tree_file_path", config->treeFilePath);

    get_parameter("vision.cam_pixel_width", config->camPixX);
    get_parameter("vision.cam_pixel_height", config->camPixY);
    double camDegX, camDegY;
    get_parameter("vision.cam_fov_x", camDegX);
    get_parameter("vision.cam_fov_y", camDegY);
    config->camAngleX = deg2rad(camDegX);
    config->camAngleY = deg2rad(camDegY);

    // Read camera calibration from the vision configuration.
    string visionConfigPath, visionConfigLocalPath;
    get_parameter("vision_config_path", visionConfigPath);
    get_parameter("vision_config_local_path", visionConfigLocalPath);
    if (!filesystem::exists(visionConfigPath)) {
        // Report the configuration failure and exit.
        RCLCPP_ERROR(get_logger(), "vision_config_path %s not exists", visionConfigPath.c_str());
        exit(1);
    }
    // else
    YAML::Node vConfig = YAML::LoadFile(visionConfigPath);
    if (filesystem::exists(visionConfigLocalPath)) {
        YAML::Node vConfigLocal = YAML::LoadFile(visionConfigLocalPath);
        MergeYAML(vConfig, vConfigLocal);
    }
    configureBallTracking(vConfig);
    config->camfx = vConfig["camera"]["intrin"]["fx"].as<double>();
    config->camfy = vConfig["camera"]["intrin"]["fy"].as<double>();
    config->camcx = vConfig["camera"]["intrin"]["cx"].as<double>();
    config->camcy = vConfig["camera"]["intrin"]["cy"].as<double>();

    auto extrin = vConfig["camera"]["extrin"];
    for (int i = 0; i < 4; ++i) {
        for (int j = 0; j < 4; ++j) {
            config->camToHead(i, j) = extrin[i][j].as<double>();
        }
    }
    prtDebug(format("camfx: %f, camfy: %f, camcx: %f, camcy: %f", config->camfx, config->camfy, config->camcx, config->camcy));
    string str_cam2head = "camToHead: \n";
    for (int i = 0; i < 4; ++i) {
        for (int j = 0; j < 4; ++j) {
            str_cam2head += format("%.3f ", config->camToHead(i, j));
        }
        str_cam2head += "\n";
    }
    prtDebug(str_cam2head);

    config->handle(get_parameter("simulation.field_dimensions").as_double_array());

    ostringstream oss;
    config->print(oss);
    prtDebug(oss.str());
}
