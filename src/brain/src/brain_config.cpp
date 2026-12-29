#include "brain_config.h"
#include <algorithm>
#include <cctype>
#include <cmath>
#include <stdexcept>

namespace
{
void validateVersion(const string& key, const string& version)
{
    string lower = version;
    std::transform(lower.begin(), lower.end(), lower.begin(),
        [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    if (lower != "kv1" && lower != "v1" && lower != "kv2" && lower != "v2") {
        throw invalid_argument("[Error] " + key + " must be one of [kV1, kV2]. Got: " + version);
    }
}
} // namespace

void BrainConfig::calcMapLines()
{
    const auto& fd = fieldDimensions;
    const double x = fd.length / 2;
    const double y = fd.width / 2;
    mapLines.clear();
    mapLines.reserve(17);

    const auto addLine = [&](Line pos, LineHalf half, LineSide side, LineDir dir, LineType type) {
        FieldLine line;
        line.posToField = pos;
        line.half = half;
        line.side = side;
        line.dir = dir;
        line.type = type;
        mapLines.push_back(line);
    };
    // Keep line order and orientation stable. Add boundaries and the halfway line first,
    // then the opponent's boxes and our own.
    addLine({ x, -y,  x, y}, LineHalf::Opponent, LineSide::NA, LineDir::Horizontal, LineType::GoalLine);
    addLine({-x, -y, -x, y}, LineHalf::Self, LineSide::NA, LineDir::Horizontal, LineType::GoalLine);
    addLine({-x,  y, x,  y}, LineHalf::NA, LineSide::Left, LineDir::Vertical, LineType::TouchLine);
    addLine({-x, -y, x, -y}, LineHalf::NA, LineSide::Right, LineDir::Vertical, LineType::TouchLine);
    addLine({0, -y, 0, y}, LineHalf::NA, LineSide::NA, LineDir::Horizontal, LineType::MiddleLine);

    const auto addArea = [&](LineHalf half, LineType type, double length, double width) {
        const double goal = half == LineHalf::Opponent ? x : -x;
        const double front = half == LineHalf::Opponent ? goal - length : goal + length;
        const double edge = width / 2;
        addLine({goal, -edge, front, -edge}, half, LineSide::Left, LineDir::Vertical, type);
        addLine({goal,  edge, front,  edge}, half, LineSide::Right, LineDir::Vertical, type);
        addLine({front, -edge, front, edge}, half, LineSide::NA, LineDir::Horizontal, type);
    };
    for (const auto half : {LineHalf::Opponent, LineHalf::Self}) {
        addArea(half, LineType::GoalArea, fd.goalAreaLength, fd.goalAreaWidth);
        addArea(half, LineType::PenaltyArea, fd.penaltyAreaLength, fd.penaltyAreaWidth);
    }
}

void BrainConfig::calcMapMarkings()
{
    const auto& fd = fieldDimensions;
    const double halfLength = fd.length / 2;
    const double halfWidth = fd.width / 2;
    const string halves[] = {"S", "O"};
    const string sides[] = {"L", "R"};
    mapMarkings.clear();
    mapMarkings.reserve(26);

    // For each corner, record the boundary intersection, two T junctions on the goal line
    // and two L corners at the front of the boxes.
    for (const auto& half : halves) {
        const double xSign = half == "S" ? -1.0 : 1.0;
        const double goalLineX = xSign * halfLength;
        const double penaltyX = xSign * (halfLength - fd.penaltyAreaLength);
        const double goalX = xSign * (halfLength - fd.goalAreaLength);
        for (const auto& side : sides) {
            const double ySign = side == "L" ? 1.0 : -1.0;
            const double penaltyY = ySign * fd.penaltyAreaWidth / 2;
            const double goalY = ySign * fd.goalAreaWidth / 2;
            const string corner = half + side;
            mapMarkings.push_back({goalLineX, ySign * halfWidth, "LCross", "L" + corner + "B"});
            mapMarkings.push_back({goalLineX, penaltyY, "TCross", "T" + corner + "P"});
            mapMarkings.push_back({goalLineX, goalY, "TCross", "T" + corner + "G"});
            mapMarkings.push_back({penaltyX, penaltyY, "LCross", "L" + corner + "P"});
            mapMarkings.push_back({goalX, goalY, "LCross", "L" + corner + "G"});
        }
    }

    // Four points on the halfway line
    for (const auto& side : sides) {
        const double ySign = side == "L" ? 1.0 : -1.0;
        mapMarkings.push_back({0, ySign * halfWidth, "TCross", "TM" + side + "B"});
        mapMarkings.push_back({0, ySign * fd.circleRadius, "XCross", "XM" + side + "C"});
    }

    // Both penalty marks
    for (const auto& half : halves) {
        const double xSign = half == "S" ? -1.0 : 1.0;
        mapMarkings.push_back({xSign * (halfLength - fd.penaltyDist), 0, "PenaltyPoint", "P" + half + "MP"});
    }
}

void BrainConfig::handle(const vector<double>& simulationField)
{
    // playerStartPos[left, right]
    if (playerStartPos != "left" && playerStartPos != "right")
    {
        throw invalid_argument("palyer_start_pos must be one of [left, right]. Got: " + playerStartPos);
    }

    // playerRole [striker, goal_keeper]
    if (playerRole != "striker" && playerRole != "goal_keeper")
    {
        throw invalid_argument("player_role must be one of [striker, goal_keeper]. Got: " + playerRole);
    }

    // playerId
    if (playerId < 1 || playerId > HL_MAX_NUM_PLAYERS)
    {
        throw invalid_argument("[Error] player_id must be one of [1, .. 11]. Got: " + to_string(playerId));
    }

    // fieldType [adult_size, kid_size]
    if (fieldType == "adult_size")
    {
        fieldDimensions = FD_ADULTSIZE;
    }
    else if (fieldType == "kid_size")
    {
        fieldDimensions = FD_KIDSIZE;
    }
    else if (fieldType == "robo_league")
    {
        fieldDimensions = FD_ROBOLEAGUE;
    }
    else
    {
        throw invalid_argument("[Error] fieldType must be one of [adult_size, kid_size, robo_league]. Got: " + fieldType);
    }

    validateVersion("recovery.get_up_version", recoveryGetUpVersion);
    validateVersion("RLVisionKick.visual_kick_version", RLVisionKickVisualKickVersion);

    // Simulation may override the field dimensions. Build the shared map once after applying overrides.
    if (!simulationField.empty()) {
        const auto& field = simulationField;
        if (field.size() != 9 || !std::all_of(field.begin(), field.end(),
                [](double value) { return std::isfinite(value) && value > 0.; })) {
            throw std::invalid_argument("simulation.field_dimensions requires nine positive finite values in metres");
        }
        fieldDimensions = {field[0], field[1], field[2], field[3], field[4],
                           field[5], field[6], field[7], field[8]};
    }

    calcMapLines();
    calcMapMarkings();
}

void BrainConfig::print(ostream &os)
{
    os << "Configs:" << endl;
    os << "----------------------------------------" << endl;
    os << "Game:" << endl;
    os << "    teamId = " << teamId << endl;
    os << "    playerId = " << playerId << endl;
    os << "    fieldType = " << fieldType << endl;
    os << "    playerRole = " << playerRole << endl;
    os << "    playerStartPos = " << playerStartPos << endl;
    os << "    treatPersonAsRobot = " << treatPersonAsRobot << endl;
    os << "    numOfPlayers = " << numOfPlayers << endl;
    os << "----------------------------------------" << endl;
    os << "Robot:" << endl;
    os << "    robotHeight = " << robotHeight << endl;
    os << "    robotOdomFactor = " << robotOdomFactor << endl;
    os << "    vxFactor = " << vxFactor << endl;
    os << "    yawOffset = " << yawOffset << endl;
    os << "    vxLimit = " << vxLimit << endl;
    os << "    vyLimit = " << vyLimit << endl;
    os << "    vthetaLimit = " << vthetaLimit << endl;
    os << "----------------------------------------" << endl;
    os << "Strategy:" << endl;
    os << "    ballConfidenceThreshold = " << ballConfidenceThreshold << endl;

    os << "----------------------------------------" << endl;
    os << "Locator:" << endl;
    os << "    pfMinMarkerCnt = " << pfMinMarkerCnt << endl;
    os << "    pfMaxResidual = " << pfMaxResidual << endl;
    os << "----------------------------------------" << endl;
    os << "Communication:" << endl;
    os << "    enableCom = " << enableCom << endl;
    os << "----------------------------------------" << endl;
    os << "RerunLog:" << endl;
    os << "    enableTCP = " << rerunLogEnableTCP << endl;
    os << "    serverIP = " << rerunLogServerIP << endl;
    os << "    enableFile = " << rerunLogEnableFile << endl;
    os << "    logDir = " << rerunLogLogDir << endl;
    os << "    maxFileMinutes = " << rerunLogMaxFileMins << endl;
    os << "    imgInterval = " << rerunLogImgInterval << endl;
    os << "    visualHz = " << rerunLogVisualHz << endl;
    os << "    timeseriesHz = " << rerunLogTimeseriesHz << endl;
    os << "    debugHz = " << rerunLogDebugHz << endl;
    os << "    imageHz = " << rerunLogImageHz << endl;
    os << "    depthHz = " << rerunLogDepthHz << endl;
    os << "----------------------------------------" << endl;
    os << "Sound:" << endl;
    os << "    enable = " << soundEnable << endl;
    os << "    soundPack = " << soundPack << endl;
    os << "----------------------------------------" << endl;
    os << "Recovery:" << endl;
    os << "    getUpVersion = " << recoveryGetUpVersion << endl;
    os << "----------------------------------------" << endl;
    os << "RLVisionKick:" << endl;
    os << "    visualKickVersion = " << RLVisionKickVisualKickVersion << endl;
    os << "----------------------------------------" << endl;
}
