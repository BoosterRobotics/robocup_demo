#pragma once
#include <atomic>
class Brain;
void runKickoffAudio(Brain& brain,const std::atomic<bool>& stopping);
