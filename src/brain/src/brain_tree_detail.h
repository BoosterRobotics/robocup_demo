#pragma once

class Brain;

// Shared gates for strategy and action nodes; implementations stay private to
// the behavior-tree modules that own the relevant session or position logic.
namespace brain_tree_detail
{
bool kickoffTacticalPhase(Brain *brain);
int kickoffGroupRank(Brain *brain);

bool coordinatedWalkingKick(Brain *brain);
bool walkingKickDuelBlock(Brain *brain);
bool walkingKickCanStart(Brain *brain);
bool visualKickBallUsable(Brain *brain, bool goalieKick);
bool visualKickNearUsableBall(Brain *brain, double maxRange = 1.0);
} // namespace brain_tree_detail
