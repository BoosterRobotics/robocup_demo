#include "utils/velocity_limits.h"
#include <cmath>
#include <iostream>

int main()
{
    using namespace velocity_limits;
    for (double sign : {-1.0, 1.0}) {
        double x = sign * 2.0, y = sign * 1.5, yaw = sign * 1.8;
        apply(x, y, yaw, kSetPlay);
        if (std::abs(x - sign * 0.7) > 1e-9 || std::abs(y - sign * 0.43) > 1e-9 ||
            std::abs(yaw - sign * 0.88) > 1e-9) return 1;
        x = sign * 2.0; y = sign * 1.5; yaw = sign * 1.8;
        apply(x, y, yaw, kAvoidance);
        if (std::abs(x - sign * 0.5) > 1e-9 || std::abs(y - sign * 0.4) > 1e-9 ||
            std::abs(yaw - sign * 1.0) > 1e-9) return 1;
        // A slow adjustment or stop must never be accelerated by a context cap.
        x = sign * 0.1; y = sign * 0.05; yaw = 0.0;
        apply(x, y, yaw, kSetPlay);
        apply(x, y, yaw, kAvoidance);
        if (x != sign * 0.1 || y != sign * 0.05 || yaw != 0.0) return 1;
    }
    std::cout << "Set-play/avoidance caps remain slow with increased normal-play limits\n";
    return 0;
}
