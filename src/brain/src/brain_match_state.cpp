// Referee messages and restart state exposed to the behavior tree.

#include "brain.h"
#include <chrono>
#include "utils/math.h"
#include "utils/misc.h"
#include "utils/print.h"

using namespace std;

void Brain::gameControlCallback(const game_controller_interface::msg::GameControlData &msg)
{
    const auto refereeArrival=std::chrono::steady_clock::now();
    std::lock_guard<std::recursive_mutex> stateLock(brainStateMutex_);

    // Find our team in the incoming packet.
    game_controller_interface::msg::TeamInfo myTeamInfo;
    game_controller_interface::msg::TeamInfo oppoTeamInfo;
    if (msg.teams[0].team_number == config->teamId)
    {
        myTeamInfo = msg.teams[0];
        oppoTeamInfo = msg.teams[1];
    }
    else if (msg.teams[1].team_number == config->teamId)
    {
        myTeamInfo = msg.teams[1];
        oppoTeamInfo = msg.teams[0];
    }
    else
    {
        // Ignore packets that do not include our team.
        prtErr(format("received invalid game controller message team0 %d, team1 %d, teamId %d",
            msg.teams[0].team_number, msg.teams[1].team_number, config->teamId));
        return;
    }

    if (myTeamInfo.players.size() < HL_MAX_NUM_PLAYERS || oppoTeamInfo.players.size() < HL_MAX_NUM_PLAYERS) {
        prtErr("received truncated GameController roster");
        return;
    }
    // Decode the primary game state.
    vector<string> gameStateMap = {
        "INITIAL", // Prepare off the field.
        "READY",   // Enter the field and move to starting positions.
        "SET",     // Hold still until the GameController starts play.
        "PLAY",    // Normal play.
        "END"      // Match over.
    };
    if (msg.state >= gameStateMap.size()) {
        prtErr(format("received invalid game controller state %d", msg.state));
        return;
    }
    communication->setGameControllerProtocolVersion(msg.version);
    tree->setEntry<bool>("gc_play_stopped", msg.stopped);
    tree->setEntry<int>("gc_set_play", static_cast<int>(msg.set_play));
    tree->setEntry<int>("gc_protocol_version", static_cast<int>(msg.version));
    tree->setEntry<int>("gc_secondary_time", static_cast<int>(msg.secondary_time));
    string gameState = gameStateMap[static_cast<int>(msg.state)];
    tree->setEntry<string>("gc_game_state", gameState);
    bool isKickOffSide = (msg.kick_off_team == config->teamId); // Our team takes the kickoff.
    tree->setEntry<bool>("gc_is_kickoff_side", isKickOffSide);

    // Decode the secondary game state.
    auto& defense=opponentRestart_;
    const bool overtime=msg.version>=20 && msg.game_phase==GAME_PHASE_OVERTIME;
    const bool shootout=msg.version>=20 && msg.game_phase==GAME_PHASE_PENALTYSHOOT;
    // A v20 packet may clear setPlay before the assigned team. Keep the
    // defending phase until BALL_FREE without changing the raw gc_set_play.
    const bool pendingFree=gameState=="PLAY" && (msg.game_phase==GAME_PHASE_NORMAL || overtime) &&
        msg.set_play==0 && defense.awaitingFreeTeam(msg.version>=20,msg.kick_off_team);
    string gameSubStateType;
    data->isDirectShoot=false;
    if (pendingFree) {
        gameSubStateType="FREE_KICK";
    } else switch (static_cast<int>(msg.secondary_state)) {
        case 0:
            gameSubStateType = "NONE";
            data->realGameSubState = "NONE";
            break;
        case 3:
            gameSubStateType = "TIMEOUT"; // Team and referee timeouts.
            data->realGameSubState = "TIMEOUT";
            break;
        // Treat other restarts as free kicks.
        case 4:
            // gameSubStateType = "DIRECT_FREEKICK";
            gameSubStateType = "FREE_KICK";
            data->realGameSubState = "DIRECT_FREEKICK";
            data->isDirectShoot = true;
            break;
        case 5:
            // gameSubStateType = "INDIRECT_FREEKICK";
            gameSubStateType = "FREE_KICK";
            data->realGameSubState = "INDIRECT_FREEKICK";
            break;
        case 6:
            // gameSubStateType = "PENALTY_KICK";
            gameSubStateType = "FREE_KICK";
            data->realGameSubState = "PENALTY_KICK";
            data->isDirectShoot = true;
            break;
        case 7:
            // gameSubStateType = "CORNER_KICK";
            gameSubStateType = "FREE_KICK";
            data->realGameSubState = "CORNER_KICK";
            break;
        case 8:
            // gameSubStateType = "GOAL_KICK";
            gameSubStateType = "FREE_KICK";
            data->realGameSubState = "GOAL_KICK";
            data->isDirectShoot = get_parameter("strategy.team_play.allow_goal_kick_shot").as_bool();
            break;
        case 9:
            // gameSubStateType = "THROW_IN";
            gameSubStateType = "FREE_KICK";
            data->realGameSubState = "THROW_IN";
            break;
        default:
            gameSubStateType = "FREE_KICK";
            data->realGameSubState = "UNKNOWN_SET_PLAY";
            break;
    }
    const bool coordinatedRestart = get_parameter("strategy.team_play.enable").as_bool();
    if (pendingFree)
        data->restartKind=defense.kind;
    else if (shootout || gameSubStateType=="TIMEOUT")
        data->restartKind=set_play::Kind::none;
    else
        data->restartKind=set_play::decode(msg.set_play,msg.secondary_state,msg.version>=20);
    const bool freeKick = set_play::isFreeKick(data->restartKind);
    const bool dedicatedRestart = coordinatedRestart && freeKick;
    if (freeKick) gameSubStateType = "FREE_KICK";
    if (coordinatedRestart && !dedicatedRestart &&
        data->restartKind!=set_play::Kind::penalty) data->isFreekickKickingOff=false;
    vector<string> gameSubStateMap = {"STOP", "GET_READY", "SET"};                               // Stop, move into position, then hold.
    string gameSubState;
    if (shootout || (overtime && !freeKick)) {
        gameSubStateType = "NONE";
        data->realGameSubState = shootout ? "PENALTYSHOOT" : "OVERTIME";
    }
    const bool isSubStateKickOffSide = !pendingFree && (
        msg.version >= 20
        ? static_cast<int>(msg.kick_off_team) == config->teamId
        : static_cast<int>(msg.secondary_state_info[0]) == config->teamId);

    if (msg.version >= 20) {
        if (gameSubStateType == "FREE_KICK") {
            if (msg.stopped) {
                gameSubState = "STOP";
            } else if (dedicatedRestart) {
                gameSubState = isSubStateKickOffSide ? "PLAY" : "GET_READY";
            } else if (isSubStateKickOffSide) {
                // Resume ordinary attacking play for our restart.
                gameSubStateType = "NONE";
                gameSubState = "PLAY";
                data->isFreekickKickingOff = true;
                data->freekickKickoffStartTime = get_clock()->now();
            } else {
                // During their restart, search and defend until Ball Free permits kicking.
                gameSubState = "GET_READY";
            }
        } else {
            gameSubState = msg.stopped ? "STOP" : "PLAY";
        }
    } else {
        const auto legacySubState = static_cast<unsigned char>(msg.secondary_state_info[1]);
        gameSubState = legacySubState < gameSubStateMap.size()
            ? gameSubStateMap[legacySubState]
            : "STOP";
    }
    tree->setEntry<string>("gc_game_sub_state_type", gameSubStateType);
    tree->setEntry<string>("gc_game_sub_state", gameSubState);
    tree->setEntry<bool>("gc_is_sub_state_kickoff_side", isSubStateKickOffSide);
    const bool penaltyKickActive = gameState == "PLAY" &&
        (data->realGameSubState == "PENALTY_KICK" ||
         data->realGameSubState == "PENALTYSHOOT");
    tree->setEntry<bool>("penalty_kick_active", penaltyKickActive);
    tree->setEntry<bool>("penalty_kick_defending",
        penaltyKickActive && !isSubStateKickOffSide);

    int setPlaySearchDirection = 0;
    const bool farSetPlaySearchEnabled =
        get_parameter("strategy.far_set_play_search.enable").as_bool();
    const bool isActiveSetPlay =
        msg.version >= 20
        && msg.set_play != 0;
    if (farSetPlaySearchEnabled && isActiveSetPlay) {
        if (data->realGameSubState == "GOAL_KICK") {
            // Search the defending half of the team taking the goal kick.
            setPlaySearchDirection =
                isSubStateKickOffSide ? -1 : 1;
        } else if (data->realGameSubState == "CORNER_KICK") {
            // Search the attacking half of the team taking the corner.
            setPlaySearchDirection =
                isSubStateKickOffSide ? 1 : -1;
        }
    }
    tree->setEntry<int>(
        "gc_opponent_set_play_search_direction",
        setPlaySearchDirection);

    // cout << "game state: " << gameState << " game sub state type: " << gameSubStateType << endl;
    data->goalkeeperPlayerId = static_cast<int>(myTeamInfo.goalkeeper);
    const std::array<int,2> ownColors{myTeamInfo.field_player_colour,myTeamInfo.goalkeeper_colour};
    const std::array<int,2> otherColors{oppoTeamInfo.field_player_colour,oppoTeamInfo.goalkeeper_colour};
    if (ownColors!=data->teamShirtColors || otherColors!=data->opponentShirtColors) {
        RCLCPP_INFO(get_logger(),"team_shirt_colors own_field=%d own_keeper=%d rival_field=%d rival_keeper=%d",
                    ownColors[0],ownColors[1],otherColors[0],otherColors[1]);
        data->teamShirtColors=ownColors;
        data->opponentShirtColors=otherColors;
    }

    // GameController v20 moved MOTION_IN_SET from 3 to 2 (3 now means MOTION_IN_STOP).
    const int motionInSetCode=msg.version>=20 ? 2 : PENALTY_SPL_ILLEGAL_MOTION_IN_SET;
    bool motionInSet=false;
    int liveCount = 0;
    int oppoLiveCount = 0;
    // Penalty arrays use player ID minus one. Penalized players must remain still.
    for (int i = 0; i < HL_MAX_NUM_PLAYERS; i++) {
        data->penalty[i] = static_cast<int>(myTeamInfo.players[i].penalty);

        if (static_cast<int>(myTeamInfo.players[i].red_card_count) > 0) {
            data->penalty[i] = PENALTY_SUBSTITUTE;
        }

        if (data->penalty[i] == PENALTY_NONE) liveCount++;
        data->oppoPenalty[i] = static_cast<int>(oppoTeamInfo.players[i].penalty);

        if (static_cast<int>(oppoTeamInfo.players[i].red_card_count) > 0) {
            data->oppoPenalty[i] = PENALTY_SUBSTITUTE;
        }

        if (data->oppoPenalty[i] == PENALTY_NONE) oppoLiveCount++;
        motionInSet |= data->penalty[i]==motionInSetCode || data->oppoPenalty[i]==motionInSetCode;
    }
    data->liveCount = liveCount;
    data->oppoLiveCount = oppoLiveCount;

    // cout << "penalty: " << data->penalty[0] << " " << data->penalty[1] << " " << data->penalty[2] << " " << data->penalty[3] << endl;
    // cout << "oppo penalty: " << data->oppoPenalty[0] << " " << data->oppoPenalty[1] << " " << data->oppoPenalty[2] << " " << data->oppoPenalty[3] << endl;
    data->timeLastGamecontrolMsg = get_clock()->now(); // valid state/team/player packet
    const auto packet = static_cast<uint8_t>(msg.packet_number);
    refereeClock_.observe(packet,std::chrono::duration_cast<std::chrono::nanoseconds>(
        refereeArrival.time_since_epoch()).count());
    bool lastIsUnderPenalty = tree->getEntry<bool>("gc_is_under_penalty");
    bool isUnderPenalty = (data->penalty[config->playerId - 1] != PENALTY_NONE); // Local penalty status.
    tree->setEntry<bool>("gc_is_under_penalty", isUnderPenalty);
    if (isUnderPenalty || shootout || gameState == "INITIAL" || gameState == "END") {
        opponentModel_.clear();
        teammatePoseFilters_ = {};
        visualTracks_.clear();
    }
    if (isUnderPenalty || msg.stopped || (gameState != "PLAY" && gameState != "SET"))
        teamBallModel_.reset(worldTime());
    if (isUnderPenalty && !lastIsUnderPenalty) tree->setEntry<bool>("odom_calibrated", false); // Relocalize on reentry.

    // Capture each valid GC transition even if stop and release are delivered
    // before the next behavior tick or heartbeat. Only the tick can re-grant.
    if (client->usesBHuman()) {
        const bool allowed = !msg.stopped && gameState != "END" && gameSubStateType != "TIMEOUT";
        client->setReentryContext(data->timeLastGamecontrolMsg.nanoseconds(), isUnderPenalty, allowed,
                                  tree->getEntry<bool>("odom_calibrated"),
                                  msg.stopped && gameState != "END" && gameSubStateType != "TIMEOUT");
        if (!allowed || isUnderPenalty) client->setRecoveryAllowed(false);
    }

    // log game state
    log->setTimeNow();
    log->logToScreen(
        "tick/gamecontrol",
        format("Player: %d  Role: %s PrimaryStriker: %s GameState: %s  SubStateType: %s  SubState: %s UnderPenalty: %d isKickoff: %d isSubStateKickoff: %d SetPlaySearchDir: %d",
            config->playerId, tree->getEntry<string>("player_role").c_str(), isPrimaryStriker() ? "Yes" : "No", gameState.c_str(), gameSubStateType.c_str(), gameSubState.c_str(), isUnderPenalty, isKickOffSide, isSubStateKickOffSide, setPlaySearchDirection
            ),
        0xFFFFFFFF,
        30.0
    );

    // Celebrate a goal by waving.
    data->score = static_cast<int>(myTeamInfo.score);
    data->oppoScore = static_cast<int>(oppoTeamInfo.score);
    data->teamSecondsRemaining = static_cast<int>(msg.secs_remaining);
    if (msg.version >= 20 && msg.game_phase <= GAME_PHASE_TIMEOUT && msg.first_half <= 1 &&
        msg.players_per_team <= HL_MAX_NUM_PLAYERS) {
        team_radio::RefereeBudget report;
        report.receivedAt = std::chrono::duration<double>(refereeArrival.time_since_epoch()).count();
        report.simulationReceivedAt = useSimBallModel_ ? simTeamTime_ : -1.;
        report.countedAtReceipt = data->teamPacketsReceived + data->teamPacketsSent;
        report.packets = myTeamInfo.message_budget;
        report.seconds = msg.secs_remaining;
        report.roster = msg.players_per_team;
        report.packetNumber = msg.packet_number;
        report.state = static_cast<team_radio::MatchState>(msg.state);
        report.phase = static_cast<team_radio::MatchPhase>(msg.game_phase);
        report.firstHalf = msg.first_half != 0;
        report.penalized = isUnderPenalty;
        report.stopped = msg.stopped;
        report.scoreless = myTeamInfo.score == 0 && oppoTeamInfo.score == 0;
        data->radioReferee.accept(report, get_parameter("strategy.team_play.training_budget_recovery").as_bool());
    }
    data->teamFirstHalf = msg.first_half;
    const bool regulation=msg.version>=20 ? msg.game_phase==GAME_PHASE_NORMAL :
        msg.secondary_state!=STATE2_PENALTYSHOOT && msg.secondary_state!=STATE2_OVERTIME;
    const bool normalKickoff=!pendingFree && msg.secondary_state==STATE2_NORMAL && msg.set_play==0;
    using State=opening_pass::Opening::State;
    const auto raw=static_cast<State>(msg.state);
    const bool opponent=msg.kick_off_team==oppoTeamInfo.team_number;
    const bool predicted=openingWhistle_.referee(raw,msg.first_half,
        regulation && normalKickoff,
        !msg.stopped && !isUnderPenalty && !motionInSet && (opponent || isKickOffSide) &&
        get_parameter("strategy.kickoff_whistle.enable").as_bool(),isKickOffSide);
    if (predicted) {
        tree->setEntry<string>("gc_game_state","PLAY");
        tree->setEntry<string>("gc_game_sub_state","PLAY");
    }
    // Always consume raw referee edges, even STOP -> PLAY between two ticks.
    // STOP invalidates motion evidence, not the set-play restriction.
    if (msg.stopped || isUnderPenalty || !normalKickoff || raw==State::ready || raw==State::initial || raw==State::finished)
        data->isKickingOff=false;
    const double now=restartClock();
    if (raw==State::play && freeKick && !isSubStateKickOffSide) {
        const bool live=!msg.stopped && !isUnderPenalty && gameSubState!="STOP" && gameSubState!="SET";
        defense.enter(data->restartKind,live,now);
        data->isFreekickKickingOff=data->isDirectShoot=false;
    } else if (msg.stopped || isUnderPenalty || gameSubStateType=="TIMEOUT" ||
        (raw!=State::play && raw!=State::set && raw!=State::ready)) {
        defense={};
    } else if (normalKickoff && regulation && opponent && (raw==State::ready || raw==State::set)) {
        defense.enter(set_play::Kind::none,predicted,now);
    } else if (raw==State::play && defense.setPlay() && (normalKickoff || (overtime && msg.set_play==0))) {
        RCLCPP_INFO(get_logger(),"opponent_restart ball_free kind=%s elapsed=%.2f",
                    set_play::name(defense.kind),now-defense.since);
        defense.ballFree();
    } else if (raw==State::play && normalKickoff) {
        const bool centre=defense.active && defense.kind==set_play::Kind::none;
        if (opponent && (msg.version>=20 ? msg.secondary_time>0 : centre))
            defense.enter(set_play::Kind::none,true,now);
        else defense.ballFree();
    } else defense={};
    applyOpponentRelease();
    const bool preparedOwnPass=openingKickoff_.preparing(isKickOffSide) &&
        data->kickoffTaker>0 && openingPass_.receiver>0;
    if (openingKickoff_.referee(predicted ? State::play : raw,
                                regulation,normalKickoff,msg.first_half,isKickOffSide,
                                data->score,data->oppoScore,msg.stopped)) {
        openingPass_={};
        incomingPass_={};
        kickoffAimValid_=false;
        data->kickoffTaker=0;
        data->kickoffTargetValid=data->openingPassTakerPose=false;
    }
    if (!openingKickoff_.playing() || msg.stopped || isUnderPenalty)
        openingPass_.scan={};
    // A robot can miss every SET packet while its teammate sees SET. Enter
    // the already prepared own kickoff on its first legal PLAY as well.
    // Repeated PLAY packets (including BALL_FREE) must not restart the clock.
    if (preparedOwnPass && openingKickoff_.playing() && !isUnderPenalty && !predicted)
        startOwnKickoff(data->timeLastGamecontrolMsg);
}

bool Brain::isFreekickStartPlacing() {
    return (tree->getEntry<string>("gc_game_sub_state_type") == "FREE_KICK" && tree->getEntry<string>("gc_game_state") == "PLAY" && tree->getEntry<string>("gc_game_sub_state") == "GET_READY");
}

unsigned Brain::kickoffWhistleEpoch() {
    std::lock_guard<std::recursive_mutex> lock(brainStateMutex_);
    if (!openingWhistle_.listening || !get_parameter("strategy.kickoff_whistle.enable").as_bool())
        return 0;
    const double age=msecsSince(data->timeLastGamecontrolMsg);
    return age>=0. && age<1500. ? openingWhistle_.epoch : 0;
}

void Brain::kickoffWhistle(unsigned epoch) {
    std::lock_guard<std::recursive_mutex> lock(brainStateMutex_);
    if (!epoch || epoch!=kickoffWhistleEpoch() || tree->getEntry<string>("gc_game_state")!="SET" ||
        tree->getEntry<bool>("gc_is_under_penalty") || tree->getEntry<bool>("gc_play_stopped") ||
        !openingWhistle_.hear()) return;
    const bool own=openingWhistle_.own;
    tree->setEntry<string>("gc_game_state","PLAY");
    tree->setEntry<string>("gc_game_sub_state","PLAY");
    openingKickoff_.referee(opening_pass::Opening::State::play,true,true,data->teamFirstHalf,
                            own,data->score,data->oppoScore,false);
    if (own) startOwnKickoff(get_clock()->now());
    else {
        opponentRestart_.enter(set_play::Kind::none,true,restartClock());
        applyOpponentRelease();
    }
    RCLCPP_INFO(get_logger(),"team_kickoff whistle SET -> PLAY own=%d",own);
}
