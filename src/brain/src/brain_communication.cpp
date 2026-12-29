#include "brain.h"
#include "brain_communication.h"

#include <array>
#include <cerrno>
#include <cstring>
#include <random>

BrainCommunication::BrainCommunication(Brain *argBrain) : brain(argBrain) {}

BrainCommunication::~BrainCommunication()
{
    clearupGameControllerUnicast();
    clearupTeamCommunication();
}

void BrainCommunication::initCommunication()
{
    initGameControllerUnicast();
    if (brain->config->enableCom)
    {
        cout << RED_CODE << "Communication enabled." << RESET_CODE << endl;
        _team_udp_port = 10000 + brain->config->teamId;
        initTeamCommunication();
    }
    else
        cout << RED_CODE << "Communication disabled." << RESET_CODE << endl;
}

void BrainCommunication::initGameControllerUnicast()
{
    try
    {
        _gc_send_socket = socket(AF_INET, SOCK_DGRAM, 0);
        if (_gc_send_socket < 0)
            throw std::runtime_error(format("gc socket failed: %s", strerror(errno)));

        string gamecontrol_ip = brain->get_parameter("game_control_ip").as_string();
        cout << GREEN_CODE << format("GameControl IP: %s", gamecontrol_ip.c_str())
             << RESET_CODE << endl;
        _gcsaddr.sin_family = AF_INET;
        _gcsaddr.sin_addr.s_addr = inet_addr(gamecontrol_ip.c_str());
        _gcsaddr.sin_port = htons(GAMECONTROLLER_RETURN_PORT);

        _unicast_gamecontrol_flag.store(true);
        _gamecontrol_unicast_thread = std::thread([this](){ unicastToGameController(); });
    }
    catch(const std::exception& e)
    {
        std::cerr << e.what() << '\n';
    }
}

void BrainCommunication::clearupGameControllerUnicast()
{
    _unicast_gamecontrol_flag.store(false);
    if (_gamecontrol_unicast_thread.joinable())
        _gamecontrol_unicast_thread.join();
    if (_gc_send_socket >= 0)
    {
        close(_gc_send_socket);
        _gc_send_socket = -1;
    }
}

void BrainCommunication::unicastToGameController()
{
    while (_unicast_gamecontrol_flag.load())
    {
        // Protocol is unknown until the GameController receiver accepts a packet.
        // This prevents a startup v12/v2 response from being emitted to a v20 referee.
        const uint16_t protocolVersion = _game_controller_protocol_version.load();
        if (protocolVersion == 0)
        {
            this_thread::sleep_for(chrono::milliseconds(GAME_CONTROLLER_PROTOCOL_WAIT_INTERVAL_MS));
            continue;
        }

        if (protocolVersion >= 20)
        {
            {
            std::lock_guard<std::recursive_mutex> lock(brain->brainStateMutex_);
            const bool ballLocationKnown = brain->tree->getEntry<bool>("ball_location_known");
            gc_return_data_v20.teamNum = brain->config->teamId;
            gc_return_data_v20.playerNum = brain->config->playerId;
            gc_return_data_v20.fallen =
                brain->data->recoveryState == RobotRecoveryState::HAS_FALLEN ? 1 : 0;
            gc_return_data_v20.pose[0] = static_cast<float>(brain->data->robotPoseToField.x * 1000.0);
            gc_return_data_v20.pose[1] = static_cast<float>(brain->data->robotPoseToField.y * 1000.0);
            gc_return_data_v20.pose[2] = static_cast<float>(brain->data->robotPoseToField.theta);
            gc_return_data_v20.ballAge = ballLocationKnown
                ? static_cast<float>(brain->msecsSince(brain->data->ball.timePoint) / 1000.0)
                : -1.0F;
            gc_return_data_v20.ball[0] = ballLocationKnown
                ? static_cast<float>(brain->data->ball.posToRobot.x * 1000.0)
                : 0.0F;
            gc_return_data_v20.ball[1] = ballLocationKnown
                ? static_cast<float>(brain->data->ball.posToRobot.y * 1000.0)
                : 0.0F;
            }
            const int ret = sendto(_gc_send_socket, &gc_return_data_v20,
                                   sizeof(gc_return_data_v20), 0,
                                   reinterpret_cast<sockaddr *>(&_gcsaddr), sizeof(_gcsaddr));
            if (ret < 0)
                cout << RED_CODE << format("gc sendto failed: %s", strerror(errno)) << RESET_CODE << endl;
        }
        else
        {
            gc_return_data.team = brain->config->teamId;
            gc_return_data.player = brain->config->playerId;
            gc_return_data.message = GAMECONTROLLER_RETURN_MSG_ALIVE;
            const int ret = sendto(_gc_send_socket, &gc_return_data, sizeof(gc_return_data), 0,
                                   reinterpret_cast<sockaddr *>(&_gcsaddr), sizeof(_gcsaddr));
            if (ret < 0)
                cout << RED_CODE << format("gc sendto failed: %s", strerror(errno)) << RESET_CODE << endl;
        }
        this_thread::sleep_for(chrono::milliseconds(BROADCAST_GAME_CONTROL_INTERVAL_MS));
    }
}

void BrainCommunication::initTeamCommunication()
{
    try
    {
        _team_socket = socket(AF_INET, SOCK_DGRAM, 0);
        if (_team_socket < 0)
            throw std::runtime_error(format("socket failed: %s", strerror(errno)));

        int reuse = 1;
        if (setsockopt(_team_socket, SOL_SOCKET, SO_REUSEADDR, &reuse, sizeof(reuse)) < 0)
            throw std::runtime_error(format("Failed to set SO_REUSEADDR: %s", strerror(errno)));
        int broadcast = 1;
        if (setsockopt(_team_socket, SOL_SOCKET, SO_BROADCAST, &broadcast, sizeof(broadcast)) < 0)
            throw std::runtime_error(format("Failed to set SO_BROADCAST: %s", strerror(errno)));
        timeval receiveTimeout{};
        receiveTimeout.tv_usec = 200000;
        if (setsockopt(_team_socket, SOL_SOCKET, SO_RCVTIMEO,
                       &receiveTimeout, sizeof(receiveTimeout)) < 0)
            throw std::runtime_error(format("Failed to set SO_RCVTIMEO: %s", strerror(errno)));

        sockaddr_in receiveAddr{};
        receiveAddr.sin_family = AF_INET;
        receiveAddr.sin_addr.s_addr = htonl(INADDR_ANY);
        receiveAddr.sin_port = htons(_team_udp_port);
        if (bind(_team_socket, reinterpret_cast<sockaddr *>(&receiveAddr), sizeof(receiveAddr)) < 0)
            throw std::runtime_error(format("bind failed: %s (port=%d)", strerror(errno), _team_udp_port));

        _team_broadcast_addr.sin_family = AF_INET;
        _team_loopback_only = brain->get_parameter("simulation.loopback_team_com").as_bool();
        _team_broadcast_addr.sin_addr.s_addr =
            _team_loopback_only ? inet_addr("127.255.255.255") : INADDR_BROADCAST;
        _team_broadcast_addr.sin_port = htons(_team_udp_port);
        cout << GREEN_CODE << format("Team communication broadcast/listen on UDP port %d", _team_udp_port)
             << RESET_CODE << endl;

        _team_communication_flag.store(true);
        _team_broadcast_thread = std::thread([this](){ broadcastTeamCommunication(); });
        _team_receive_thread = std::thread([this](){ spinTeamCommunicationReceiver(); });
    }
    catch(const std::exception& e)
    {
        _team_communication_flag.store(false);
        if (_team_broadcast_thread.joinable())
            _team_broadcast_thread.join();
        if (_team_receive_thread.joinable())
            _team_receive_thread.join();
        std::cerr << e.what() << '\n';
        brain->log->log("error/communication",
                        rerun::TextLog(format("Failed to initialize team communication: %s", e.what())));
        if (_team_socket >= 0)
        {
            close(_team_socket);
            _team_socket = -1;
        }
    }
}

void BrainCommunication::broadcastTeamCommunication()
{
    auto log = [=](string msg) {
        brain->log->setTimeNow();
        brain->log->log("debug/sendMsg", rerun::TextLog(msg));
    };
    using Clock = std::chrono::steady_clock;
    constexpr auto sendPollInterval = std::chrono::milliseconds(20);
    static_assert(team_radio::packetSize <= 512 && sizeof(TeamCommunicationMsg) <= 512,
                  "team message exceeds the league payload limit");
    TeamCommunicationMsg previous{};
    auto lastSend = Clock::now() - std::chrono::seconds(5);
    const bool adaptive = brain->get_parameter("strategy.team_play.enable").as_bool();
    const bool singlePeriod = brain->get_parameter("simulation.single_period_referee").as_bool();
    team_radio::Budget budget;
    team_radio::BudgetMismatch mismatch;
    const uint32_t session = std::max(1u, std::random_device{}());
    team_world::Status previousStatus;
    std::string lastBudgetMode;
    auto lastBudgetLog = Clock::time_point{};
    size_t lastTeamReceived = 0;
    auto lastTeamSend = lastSend;
    double lastSendSim = -1., lastTeamSendSim = -1.;
    const auto elapsedOn = [](Clock::time_point now, Clock::time_point then, double simNow, double simThen) {
        return simNow >= 0. && simThen >= 0. ? simNow-simThen : std::chrono::duration<double>(now-then).count();
    };
    team_radio::PassRetry passRetry;
    while (_team_communication_flag.load())
    {
        TeamCommunicationMsg msg{};
        int roster = 0, activePlayers = 0;
        team_radio::RefereeBudget referee;
        team_radio::Snapshot snapshot;
        size_t receiveCount = 0, counted = 0;
        bool playing = false, freeKick = false, passAcknowledged = false;
        double sampleTime = 0., simNow = -1.;
        team_world::Status status;
        {
            std::lock_guard<std::recursive_mutex> lock(brain->brainStateMutex_);
            const bool ballLocationKnown = brain->tree->getEntry<bool>("ball_location_known");
            msg.validation = VALIDATION_COMMUNICATION;
            msg.communicationId = _team_communication_msg_id + 1;
            msg.teamId = brain->config->teamId;
            msg.playerId = brain->config->playerId;
            msg.playerRole = brain->tree->getEntry<string>("player_role") == "striker" ? 1 : 2;
            msg.isAlive = brain->data->tmImAlive;
            msg.isLead = brain->data->tmImLead;
            msg.isInVisualKick = adaptive && brain->client->usesBHuman() ?
                brain->client->visualKickExecuting() : brain->data->tmImInVisualKick;
            msg.ballDetected = ballLocationKnown && brain->data->ballDetected;
            msg.ballLocationKnown = ballLocationKnown;
            msg.ballConfidence = ballLocationKnown ? brain->data->ball.confidence : 0.0;
            msg.ballRange = ballLocationKnown ? brain->data->ball.range : 0.0;
            msg.cost = brain->data->tmMyCost;
            msg.ballPosToField = ballLocationKnown ? brain->data->ball.posToField : Point{};
            msg.robotPoseToField = brain->data->robotPoseToField;
            msg.kickDir = brain->data->kickDir;
            msg.thetaRb = ballLocationKnown ? brain->data->robotBallAngleToField : 0.0;
            msg.cmdId = brain->data->tmMyCmdId;
            msg.cmd = brain->data->tmMyCmd;
            msg.intent = brain->data->teamIntent;
            status = brain->data->teamCoordination;
            status.poorLocalization = brain->poorFieldLocalization();
            status.ballDisappeared = ballLocationKnown && brain->ballVisibility_.disappeared();
            status.poseValid = brain->tree->getEntry<bool>("odom_calibrated") &&
                std::isfinite(msg.robotPoseToField.x) && std::isfinite(msg.robotPoseToField.y) &&
                std::isfinite(msg.robotPoseToField.theta);
            if (adaptive && set_play::ownFreeKickContext(status.restart) &&
                brain->data->restartPlan && status.passOriginValid && status.poseValid && msg.isAlive &&
                !msg.intent.offerTo &&
                status.taker != msg.playerId && !brain->data->restartKick) {
                const auto& target = brain->data->restartTarget;
                status.walk = {{target.x, target.y},
                    brain->data->restartMove ? brain->client->commandedWalkSpeed() : 0.};
            } else if (adaptive && !status.restart && status.poseValid && msg.isAlive &&
                       !msg.intent.offerTo && !team_play::inFlight(msg.intent) && team_play::upright(msg.intent) &&
                       brain->data->supportTargetValid && !brain->data->receiveActive &&
                       !brain->data->isKickingOff && !brain->data->isOpponentKickingOff &&
                       brain->tree->getEntry<string>("gc_game_state") == "PLAY" &&
                       !brain->tree->getEntry<bool>("gc_play_stopped")) {
                const auto& target = brain->data->supportTarget;
                status.walk = {{target.x, target.y},
                    brain->data->supportWalk ? brain->client->commandedWalkSpeed() : 0.};
            }
            if (adaptive && !status.poseValid) msg.ballDetected = msg.ballLocationKnown = false;
            if (team_play::supported(msg.intent)) {
                msg.ballPosToField.z = ballLocationKnown ?
                    std::clamp(brain->strategyBallAge(),0.,8.) : 8.;
                msg.kickDir = ballLocationKnown ? brain->data->ballEstVelX : 0.;
                msg.thetaRb = ballLocationKnown ? brain->data->ballEstVelY : 0.;
            }
            if (brain->useSimBallModel_ && brain->simTeamTime_ >= 0.) {
                snapshot.clockKind = 1;
                sampleTime = simNow = brain->simTeamTime_;
                snapshot.sourceMs = static_cast<uint32_t>(std::llround(simNow * 1000.));
            } else {
                const auto sample = Clock::now().time_since_epoch();
                sampleTime = std::chrono::duration<double>(sample).count();
                brain->refereeClock_.stamp(snapshot,
                    std::chrono::duration_cast<std::chrono::nanoseconds>(sample).count());
            }
            referee = brain->data->radioReferee;
            const int count = std::clamp(brain->config->numOfPlayers, 1, HL_MAX_NUM_PLAYERS);
            roster = std::max(count, referee.roster);
            activePlayers = std::count(brain->data->penalty, brain->data->penalty + count, PENALTY_NONE);
            receiveCount = brain->data->teamPacketsReceived;
            counted = receiveCount + brain->data->teamPacketsSent;
            playing = referee.state == team_radio::MatchState::playing && !referee.stopped;
            freeKick = set_play::freeKickPass(status);
            if (!freeKick && msg.intent.offerTo>0 && msg.intent.offerTo<=count) {
                const auto& receiver=brain->data->tmStatus[msg.intent.offerTo-1];
                const double age=brain->teamReportAge(receiver);
                passAcknowledged=receiver.trustedSourceTime && age>=0. && age<1.3 &&
                    team_play::acknowledged(receiver.intent)==msg.intent.token &&
                    (!team_play::inFlight(msg.intent) || team_play::possession(receiver.intent));
            }
        }
        const auto now = Clock::now();
        const double nowSeconds = std::chrono::duration<double>(now.time_since_epoch()).count();
        const bool balanceChanged = referee.packets != budget.report.packets;
        const bool newMatch = referee.matchGeneration != budget.report.matchGeneration;
        const int oldRemaining = budget.remaining;
        budget.update(referee, counted);
        if (newMatch) {
            using Start = team_radio::RefereeBudget::Start;
            const auto reason = referee.matchStart;
            RCLCPP_INFO(brain->get_logger(),
                "team_radio budget_reset player=%d generation=%llu reason=%s confirm_packets=%d "
                "old_remaining=%d new_remaining=%d reported=%d seconds=%d",
                int(msg.playerId), static_cast<unsigned long long>(referee.matchGeneration),
                reason == Start::finished ? "finished" : reason == Start::training ? "training_recovery" : "initial",
                reason == Start::finished ? 1 : 3, oldRemaining, budget.remaining, referee.packets, referee.seconds);
            mismatch = {};
            passRetry = {};
            previous = {};
            previousStatus = {};
            lastBudgetMode.clear();
        }
        if (newMatch || receiveCount != lastTeamReceived || balanceChanged) {
            lastTeamSend = now;
            lastTeamSendSim = simNow;
        }
        lastTeamReceived = receiveCount;
        const double elapsed = elapsedOn(now,lastSend,simNow,lastSendSim);
        const double teamGap = elapsedOn(now,lastTeamSend,simNow,lastTeamSendSim);
        const char* mode = budget.mode(nowSeconds, roster, singlePeriod, simNow);
        const auto alert = mismatch.observe(budget,nowSeconds,simNow);
        if (alert != team_radio::BudgetMismatch::Level::none) {
            const auto pace = budget.cadence(roster,activePlayers,singlePeriod,referee.age(nowSeconds,simNow),teamGap);
            const auto message = format("team_radio budget_mismatch player=%d remaining=%d reported=%d "
                "difference=%d team_gap_ms=%.0f", int(msg.playerId), budget.remaining, referee.packets,
                referee.packets-budget.remaining, pace.teamGap*1000.);
            if (alert == team_radio::BudgetMismatch::Level::error)
                RCLCPP_ERROR(brain->get_logger(), "%s", message.c_str());
            else
                RCLCPP_WARN(brain->get_logger(), "%s", message.c_str());
        }
        if (mode != lastBudgetMode || now-lastBudgetLog >= std::chrono::seconds(30)) {
            const double age = referee.age(nowSeconds, simNow);
            const auto pace = budget.cadence(roster, activePlayers, singlePeriod, age, teamGap);
            RCLCPP_INFO(brain->get_logger(),
                "team_radio budget state=%s remaining=%d reported=%d stop_at=%d ordinary_floor=%d seconds=%d first_half=%d single_period=%d clock=%s target=%.0f team_gap_ms=%.0f heartbeat_ms=%.0f",
                mode, budget.remaining, referee.packets, budget.stopAt(roster, age),
                budget.ordinaryFloor(roster, singlePeriod), referee.seconds, referee.firstHalf, singlePeriod,
                simNow >= 0. ? "sim" : "monotonic", pace.targetBalance, 1000.*pace.teamGap, 1000.*pace.heartbeat);
            lastBudgetMode = mode;
            lastBudgetLog = now;
        }
        // B-Human's whenTimeIsCountingDown mode broadcasts the current
        // passTarget + shootingTo every eligible frame. A free kick never
        // schedules a retry based on an ACK, even if the receiver changes.
        const bool retry = adaptive && !freeKick && playing &&
            passRetry.due(msg.intent, status, sampleTime, passAcknowledged);
        const bool passEvent = team_radio::passEvent(msg.intent, status, previous.intent, previousStatus);
        const bool departure = team_play::inFlight(msg.intent) && !team_play::inFlight(previous.intent);
        // Keep K1's explicit withdrawal/vote events and handshakes outside free kicks.
        const bool urgent = adaptive && (departure || (!freeKick && (passEvent || retry ||
            (msg.intent.readyToken && msg.intent.readyToken != previous.intent.readyToken))) ||
            status.restart != previousStatus.restart ||
            set_play::firstTakerVote(status.restart, status.taker, previousStatus.taker) ||
            (status.restartCommitted && !previousStatus.restartCommitted) ||
            (status.restartTakerReleased && !previousStatus.restartTakerReleased));
        const bool validPose = !adaptive || (status.poseValid && !status.poorLocalization);
        if (!budget.due(nowSeconds, elapsed, teamGap, validPose, urgent, roster, activePlayers,
                        singlePeriod, simNow)) {
            std::this_thread::sleep_for(sendPollInterval);
            continue;
        }
        log(format("ImAlive: %d, ImLead: %d, myCost: %.1f, myCmdId: %d, myCmd: %d",
                    msg.isAlive, msg.isLead, msg.cost, msg.cmdId, msg.cmd));

        if (adaptive) {
            snapshot.session = session; snapshot.sequence = msg.communicationId;
            snapshot.team = msg.teamId; snapshot.player = msg.playerId;
            snapshot.alive = msg.isAlive; snapshot.active = msg.isLead;
            snapshot.keeper = msg.playerRole == 2; snapshot.kicking = msg.isInVisualKick;
            snapshot.pose = {msg.robotPoseToField.x, msg.robotPoseToField.y};
            snapshot.yaw = team_play::angle(msg.robotPoseToField.theta);
            snapshot.ballKnown = msg.ballLocationKnown; snapshot.ballSeen = msg.ballDetected;
            snapshot.ball = {msg.ballPosToField.x, msg.ballPosToField.y};
            snapshot.ballVelocity = {msg.kickDir, msg.thetaRb};
            snapshot.ballAge = msg.ballLocationKnown ? msg.ballPosToField.z : 8.;
            snapshot.ballRange = msg.ballRange; snapshot.confidence = msg.ballConfidence;
            snapshot.timeToBall = msg.cost; snapshot.intent = msg.intent; snapshot.status = status;
        }
        const auto packet = team_radio::encode(snapshot);
        const void* bytes = adaptive ? static_cast<const void*>(packet.data()) : static_cast<const void*>(&msg);
        const size_t size = adaptive ? packet.size() : sizeof(msg);
        {
            // Serialize against referee updates and recheck immediately before
            // sendto; a new low-budget, penalty or FINISHED report wins the race.
            std::lock_guard<std::recursive_mutex> lock(brain->brainStateMutex_);
            if (brain->data->radioReferee.receivedAt != referee.receivedAt ||
                brain->data->radioReferee.awaitingConfirmation()) continue;
            const auto sendTime = Clock::now();
            const double sendSeconds = std::chrono::duration<double>(sendTime.time_since_epoch()).count();
            budget.update(referee, brain->data->teamPacketsReceived + brain->data->teamPacketsSent);
            const double sendSim = brain->useSimBallModel_ ? brain->simTeamTime_ : -1.;
            const double latestTeamGap = brain->data->teamPacketsReceived == receiveCount ?
                elapsedOn(sendTime,lastTeamSend,sendSim,lastTeamSendSim) : 0.;
            if (!budget.due(sendSeconds,elapsedOn(sendTime,lastSend,sendSim,lastSendSim),
                            latestTeamGap,validPose,urgent,roster,activePlayers,singlePeriod,sendSim)) continue;
            const int ret = sendto(_team_socket, bytes, size, MSG_DONTWAIT,
                                   reinterpret_cast<sockaddr *>(&_team_broadcast_addr),
                                   sizeof(_team_broadcast_addr));
            if (adaptive) brain->tracePassRadio(snapshot,true,ret<0?"send_failed":"sent",-1.,retry);
            if (ret < 0)
                cout << RED_CODE << format("team broadcast failed: %s", strerror(errno)) << RESET_CODE << endl;
            else
            {
                const bool passReport = adaptive && (retry || passEvent);
                if (freeKick) passRetry = {};
                else passRetry.sentReport(msg.intent,status,sampleTime,retry);
                previous = msg;
                previousStatus = status;
                lastSend = sendTime;
                lastTeamSend = sendTime;
                lastSendSim = lastTeamSendSim = sendSim;
                ++_team_communication_msg_id;
                ++brain->data->teamPacketsSent;
                budget.update(referee, brain->data->teamPacketsReceived + brain->data->teamPacketsSent);
                if (passReport)
                    RCLCPP_INFO(brain->get_logger(),
                        "team_radio pass_tx seq=%u receiver=%u token=%u armed=%d flight=%d budget=%d retry=%d target=(%.3f,%.3f)",
                        msg.communicationId,unsigned(msg.intent.offerTo),unsigned(msg.intent.token),
                        status.passArmed,team_play::inFlight(msg.intent),budget.remaining,retry,
                        team_play::target(msg.intent).x,team_play::target(msg.intent).y);
                brain->data->sentTeamPose = msg.robotPoseToField;
                brain->data->sentTeamIntent = msg.intent;
                brain->data->sentTeamLead = msg.isLead;
                brain->data->sentTeamCoordination = status;
                // Store the quantized view that teammates actually receive.
                if (adaptive) {
                    team_radio::decode(packet.data(), packet.size(), snapshot);
                    brain->data->sentTeamPose = {snapshot.pose.x, snapshot.pose.y, snapshot.yaw};
                    brain->data->sentBall = {msg.playerId, snapshot.ball, snapshot.ballVelocity,
                        snapshot.ballAge, 0., snapshot.ballRange, snapshot.confidence, snapshot.status.poorLocalization};
                    brain->data->sentBallKnown = snapshot.alive && snapshot.status.poseValid && snapshot.ballKnown;
                    brain->data->sentBallTime = sampleTime;
                }
                brain->data->sendId = msg.communicationId;
                brain->data->sendTime = brain->get_clock()->now();
            }
        }
        std::this_thread::sleep_for(sendPollInterval);
    }
}

void BrainCommunication::spinTeamCommunicationReceiver()
{
    auto log = [=](string msg) {
        brain->log->setTimeNow();
        brain->log->log("debug/receiveMsg", rerun::TextLog(msg));
    };
    sockaddr_in addr{};
    socklen_t addrLen = sizeof(addr);
    TeamCommunicationMsg msg{};
    std::array<unsigned char, 256> packet{};
    // Wire deduplication and budget accounting include unsynchronized
    // datagrams. They must never advance a teammate's accepted pass sequence.
    std::array<team_radio::Sequence, HL_MAX_NUM_PLAYERS> seen{};
    std::array<team_radio::RemoteClock, HL_MAX_NUM_PLAYERS> clocks{};

    while (_team_communication_flag.load())
    {
        msg = TeamCommunicationMsg{};
        packet.fill(0);
        addrLen = sizeof(addr);
        const ssize_t len = recvfrom(_team_socket, packet.data(), packet.size(), 0,
                                     reinterpret_cast<sockaddr *>(&addr), &addrLen);
        if (len < 0)
        {
            if (!_team_communication_flag.load())
                break;
            if (errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR)
                continue;
            cout << RED_CODE << format("receiving UDP message failed: %s", strerror(errno))
                 << RESET_CODE << endl;
            continue;
        }
        const auto receivedAt=std::chrono::steady_clock::now();
        if (_team_loopback_only && (ntohl(addr.sin_addr.s_addr) >> 24) != 127)
            continue;
        if (len != static_cast<ssize_t>(TEAM_COMMUNICATION_LEGACY_SIZE) &&
            len != static_cast<ssize_t>(sizeof(TeamCommunicationMsg)) &&
            len != static_cast<ssize_t>(sizeof(TeamCommunicationMsgInsertedV1)) &&
            len != static_cast<ssize_t>(team_radio::packetSize) &&
            len != static_cast<ssize_t>(team_radio::v4PacketSize) &&
            len != static_cast<ssize_t>(team_radio::previousPacketSize))
            continue;

        int validation = 0;
        std::memcpy(&validation, packet.data(), sizeof(validation));
        team_radio::Snapshot snapshot;
        const bool modern = team_radio::decode(packet.data(), len, snapshot);
        if (modern) {
            msg.communicationId = 0;
            msg.teamId = snapshot.team; msg.playerId = snapshot.player;
            msg.playerRole = snapshot.keeper ? 2 : 1;
            msg.isAlive = snapshot.alive; msg.isLead = snapshot.active;
            msg.isInVisualKick = snapshot.kicking;
            msg.ballLocationKnown = snapshot.ballKnown; msg.ballDetected = snapshot.ballSeen;
            msg.ballConfidence = snapshot.confidence; msg.ballRange = snapshot.ballRange;
            msg.cost = snapshot.timeToBall;
            msg.ballPosToField = {snapshot.ball.x, snapshot.ball.y, snapshot.ballAge};
            msg.robotPoseToField = {snapshot.pose.x, snapshot.pose.y, snapshot.yaw};
            msg.kickDir = snapshot.ballVelocity.x; msg.thetaRb = snapshot.ballVelocity.y;
            msg.intent = snapshot.intent;
        }
        else if (len == static_cast<ssize_t>(TEAM_COMMUNICATION_LEGACY_SIZE) &&
            validation == VALIDATION_COMMUNICATION_LEGACY)
        {
            TeamCommunicationMsgLegacy legacy{};
            std::memcpy(&legacy, packet.data(), sizeof(legacy));
            msg.validation = VALIDATION_COMMUNICATION;
            msg.communicationId = legacy.communicationId;
            msg.teamId = legacy.teamId;
            msg.playerId = legacy.playerId;
            msg.playerRole = legacy.playerRole;
            msg.isAlive = legacy.isAlive;
            msg.isLead = legacy.isLead;
            msg.ballDetected = legacy.ballDetected;
            msg.ballLocationKnown = legacy.ballLocationKnown;
            msg.ballConfidence = legacy.ballConfidence;
            msg.ballRange = legacy.ballRange;
            msg.cost = legacy.cost;
            msg.ballPosToField = legacy.ballPosToField;
            msg.robotPoseToField = legacy.robotPoseToField;
            msg.kickDir = legacy.kickDir;
            msg.thetaRb = legacy.thetaRb;
            msg.cmdId = legacy.cmdId;
            msg.cmd = legacy.cmd;
            msg.isInVisualKick = false;
        }
        else if (len == static_cast<ssize_t>(sizeof(TeamCommunicationMsg)) &&
                 validation == VALIDATION_COMMUNICATION)
            std::memcpy(&msg, packet.data(), sizeof(msg));
        else if (len == static_cast<ssize_t>(sizeof(TeamCommunicationMsgInsertedV1)) &&
                 validation == VALIDATION_COMMUNICATION_LEGACY)
        {
            TeamCommunicationMsgInsertedV1 inserted{};
            std::memcpy(&inserted, packet.data(), sizeof(inserted));
            msg.validation = VALIDATION_COMMUNICATION;
            msg.communicationId = inserted.communicationId;
            msg.teamId = inserted.teamId;
            msg.playerId = inserted.playerId;
            msg.playerRole = inserted.playerRole;
            msg.isAlive = inserted.isAlive;
            msg.isLead = inserted.isLead;
            msg.ballDetected = inserted.ballDetected;
            msg.ballLocationKnown = inserted.ballLocationKnown;
            msg.ballConfidence = inserted.ballConfidence;
            msg.ballRange = inserted.ballRange;
            msg.cost = inserted.cost;
            msg.ballPosToField = inserted.ballPosToField;
            msg.robotPoseToField = inserted.robotPoseToField;
            msg.kickDir = inserted.kickDir;
            msg.thetaRb = inserted.thetaRb;
            msg.cmdId = inserted.cmdId;
            msg.cmd = inserted.cmd;
            msg.isInVisualKick = inserted.isInVisualKick;
        }
        else
            continue;

        if (msg.teamId != brain->config->teamId)
            continue;
        const auto& field = brain->config->fieldDimensions;
        if (modern && snapshot.status.poseValid && (std::abs(snapshot.pose.x)>field.length*.5+2. ||
            std::abs(snapshot.pose.y)>field.width*.5+2.))
            continue;
        // A noisy velocity must not discard the teammate's role and
        // pass announcement. Drop only its ball observation.
        if (modern && snapshot.ballKnown && std::hypot(snapshot.ballVelocity.x,snapshot.ballVelocity.y)>8.)
            msg.ballLocationKnown=msg.ballDetected=false;
        if (!std::isfinite(msg.robotPoseToField.x) || !std::isfinite(msg.robotPoseToField.y) ||
            !std::isfinite(msg.robotPoseToField.theta) || !std::isfinite(msg.cost) ||
            !std::isfinite(msg.ballRange) || !std::isfinite(msg.ballPosToField.x) ||
            !std::isfinite(msg.ballPosToField.y)) continue;
        std::lock_guard<std::recursive_mutex> lock(brain->brainStateMutex_);
        brain->data->tmIP = inet_ntoa(addr.sin_addr);
        if (msg.playerId == brain->config->playerId) continue;

        const int tmIdx = msg.playerId - 1;
        if (tmIdx < 0 || tmIdx >= std::min(brain->config->numOfPlayers, HL_MAX_NUM_PLAYERS) ||
            (modern && msg.intent.offerTo > brain->config->numOfPlayers) ||
            brain->data->penalty[tmIdx] == SUBSTITUTE)
            continue;
        log(format("TMID: %d, alive: %d, lead: %d, cost: %.1f, CmdId: %d, Cmd: %d",
                    msg.playerId, msg.isAlive, msg.isLead, msg.cost, msg.cmdId, msg.cmd));
        TMStatus &tmStatus = brain->data->tmStatus[tmIdx];
        double dt=tmStatus.receivedAt==std::chrono::steady_clock::time_point{}?
            100.:std::chrono::duration<double>(receivedAt-tmStatus.receivedAt).count();
        const bool newSession = modern && snapshot.session != tmStatus.radioSequence.session;
        const auto arrived = brain->get_clock()->now();
        const double simNow=brain->useSimBallModel_?brain->simTeamTime_:-1.;
        if (modern) {
            if (!seen[tmIdx].accept(snapshot.session, snapshot.sequence)) {
                brain->tracePassRadio(snapshot,false,"old_sequence",-1.);
                continue;
            }
        } else if ((tmStatus.modernRadio && dt < 5.) ||
                   (msg.communicationId <= tmStatus.communicationSequence && dt < 1.8)) continue;
        if (brain->data->radioReferee.counted()) ++brain->data->teamPacketsReceived;
        const auto timing=modern?team_radio::reportTime(snapshot,brain->refereeClock_,
            std::chrono::duration_cast<std::chrono::nanoseconds>(receivedAt.time_since_epoch()).count(),
            simNow, &clocks[tmIdx]):team_radio::ReportTime{};
        const double ageOnArrival=timing.age;
        const double simSourceTime=timing.trusted && snapshot.clockKind==1?snapshot.sourceMs*.001:-1.;
        const char* clock=timing.clock;
        if (ageOnArrival < 0.) {
            if (modern) brain->tracePassRadio(snapshot,false,"stale",ageOnArrival);
            RCLCPP_INFO_THROTTLE(brain->get_logger(), *brain->get_clock(), 1000,
                "team_radio drop_stale player=%d seq=%u clock=%s", msg.playerId, snapshot.sequence, clock);
            continue;
        }
        if (modern && len == static_cast<ssize_t>(team_radio::packetSize) && !timing.trusted) {
            // TeamMessageHandler::dropUnsynchronizedMessages. Do not let
            // unsynchronized poses renew a previously valid tactical track.
            brain->tracePassRadio(snapshot,false,"unsynchronized",-1.);
            RCLCPP_INFO_THROTTLE(brain->get_logger(), *brain->get_clock(), 1000,
                "team_radio drop_unsynchronized player=%d seq=%u ref=%u offset_ms=%u",
                msg.playerId, snapshot.sequence, unsigned(snapshot.refereePacket),
                unsigned(snapshot.referenceOffsetMs));
            continue;
        }
        if (modern && team_radio::holdTrustedReport(timing,tmStatus.trustedSourceTime,
                !newSession,brain->teamReportAge(tmStatus))) {
            brain->tracePassRadio(snapshot,false,"kept_previous",-1.);
            // Keep a still-fresh sync point across one missing GC reference,
            // without extending its expiry (legacy RDT4 only).
            continue;
        }
        if (modern) tmStatus.radioSequence = seen[tmIdx];
        if (modern) brain->tracePassRadio(snapshot,false,timing.trusted?"trusted":"pose_only",
                                         timing.trusted?ageOnArrival:-1.);
        if (simSourceTime>=0. && tmStatus.simSourceTime>=0.) dt=simSourceTime-tmStatus.simSourceTime;
        else if (timing.trusted && tmStatus.trustedSourceTime) dt+=tmStatus.ageOnArrival-ageOnArrival;
        const bool hadPose = tmStatus.coordination.poseValid;
        if (modern && timing.trusted && snapshot.intent.offerTo==brain->config->playerId &&
            (tmStatus.intent.offerTo!=snapshot.intent.offerTo ||
             tmStatus.intent.token!=snapshot.intent.token ||
             tmStatus.intent.targetX!=snapshot.intent.targetX || tmStatus.intent.targetY!=snapshot.intent.targetY ||
             team_play::inFlight(tmStatus.intent)!=team_play::inFlight(snapshot.intent) ||
             tmStatus.coordination.passArmed!=snapshot.status.passArmed)) {
            RCLCPP_INFO(brain->get_logger(),"team_radio pass_rx sender=%d seq=%u token=%u armed=%d flight=%d ball_known=%d age_ms=%.1f clock=%s target=(%.3f,%.3f)",
                msg.playerId,snapshot.sequence,unsigned(snapshot.intent.token),snapshot.status.passArmed,
                team_play::inFlight(snapshot.intent),msg.ballLocationKnown,ageOnArrival*1000.,clock,
                team_play::target(snapshot.intent).x,team_play::target(snapshot.intent).y);
        }
        tmStatus.modernRadio = modern;
        tmStatus.poseSequence = modern ? snapshot.sequence : 0;
        tmStatus.coordination = modern ? snapshot.status : team_world::Status{};
        if (!modern) tmStatus.coordination.poseValid = true;
        const team_play::Point measured{msg.robotPoseToField.x,msg.robotPoseToField.y};
        const auto oldVelocity=tmStatus.walkingVelocity;
        auto predicted=tmStatus.trackedPosition;
        predicted.x+=oldVelocity.x*std::clamp(dt,0.,.5);
        predicted.y+=oldVelocity.y*std::clamp(dt,0.,.5);
        tmStatus.trackedPosition=measured;
        tmStatus.walkingVelocity={};
        if (!newSession && timing.trusted && tmStatus.trustedSourceTime && hadPose &&
            tmStatus.coordination.poseValid && tmStatus.isAlive && msg.isAlive &&
            dt>0. && dt<2. && team_play::distance(measured,predicted)<.60) {
            // Keep a fallback velocity for reports without a walking target.
            tmStatus.trackedPosition={.75*measured.x+.25*predicted.x,.75*measured.y+.25*predicted.y};
            tmStatus.walkingVelocity=oldVelocity;
            if (dt>.12) {
                const double dx=measured.x-tmStatus.robotPoseToField.x;
                const double dy=measured.y-tmStatus.robotPoseToField.y;
                tmStatus.walkingVelocity=std::hypot(dx,dy)<1.25*dt ?
                    team_play::Point{.55*dx/dt+.45*oldVelocity.x,.55*dy/dt+.45*oldVelocity.y} :
                    team_play::Point{};
            }
        }
        tmStatus.communicationSequence = msg.communicationId;
        tmStatus.intent = team_play::supported(msg.intent) ? msg.intent : team_play::Intent{};
        if (modern && !timing.trusted) {
            // Pose/availability can still help formation. Never grant a ball
            // role, a pass, a receive ACK, or referee context on arrival time.
            tmStatus.intent.offerTo=tmStatus.intent.token=tmStatus.intent.readyToken=0;
            tmStatus.intent.tactic&=~team_play::flightBit;
            tmStatus.coordination.passArmed=tmStatus.coordination.passFinalStep=false;
            tmStatus.coordination.passOriginValid=tmStatus.coordination.restartCommitted=false;
            tmStatus.coordination.restartTakerReleased=false;
            tmStatus.coordination.restart=tmStatus.coordination.taker=tmStatus.coordination.outlet=0;
            tmStatus.coordination.walk = {};
            msg.ballLocationKnown=msg.ballDetected=msg.isLead=msg.isInVisualKick=false;
        }
        tmStatus.ballAge = team_play::supported(msg.intent) && std::isfinite(msg.ballPosToField.z) ?
            std::clamp(msg.ballPosToField.z,0.,8.) : msg.ballDetected ? 0. : 8.;
        tmStatus.ballVelocity = team_play::supported(msg.intent) && std::isfinite(msg.kickDir) &&
            std::isfinite(msg.thetaRb) && std::hypot(msg.kickDir,msg.thetaRb) <= 8. ?
            team_play::Point{msg.kickDir,msg.thetaRb} : team_play::Point{};
        tmStatus.role = msg.playerRole == 1 ? "striker" : "goal_keeper";
        tmStatus.isAlive = msg.isAlive;
        tmStatus.ballDetected = msg.ballDetected;
        tmStatus.ballLocationKnown = msg.ballLocationKnown;
        tmStatus.ballConfidence = msg.ballConfidence;
        tmStatus.ballRange = msg.ballRange;
        tmStatus.cost = msg.cost;
        tmStatus.isLead = msg.isLead;
        tmStatus.isInVisualKick = msg.isInVisualKick;
        tmStatus.ballPosToField = msg.ballPosToField;
        tmStatus.ballPosToField.z = 0.;
        tmStatus.robotPoseToField = msg.robotPoseToField;
        tmStatus.kickDir = msg.kickDir;
        tmStatus.thetaRb = msg.thetaRb;
        tmStatus.timeLastCom = arrived;
        tmStatus.ageOnArrival = ageOnArrival;
        tmStatus.trustedSourceTime = timing.trusted;
        tmStatus.receivedAt = receivedAt;
        tmStatus.simSourceTime = simSourceTime;
        tmStatus.cmd = msg.cmd;
        tmStatus.cmdId = msg.cmdId;
        if (msg.cmdId > brain->data->tmCmdId)
        {
            brain->data->tmCmdId = msg.cmdId;
            brain->data->tmReceivedCmd = msg.cmd;
            brain->data->tmLastCmdChangeTime = brain->get_clock()->now();
            log(format("Received new command from teammate %d: %d", msg.playerId, msg.cmd));
        }
    }
}

void BrainCommunication::clearupTeamCommunication()
{
    _team_communication_flag.store(false);
    if (_team_broadcast_thread.joinable())
        _team_broadcast_thread.join();
    if (_team_receive_thread.joinable())
        _team_receive_thread.join();
    if (_team_socket >= 0)
    {
        close(_team_socket);
        _team_socket = -1;
    }
}
