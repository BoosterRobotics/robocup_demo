// Studio aims between the visible posts when there is no defender in the way.
#include "utils/play_ball/shot.h"

#include <cassert>
#include <cmath>

int main() {
  using namespace bhuman_play_ball;
  const Field pitch{7., 4.5, 2.6, 1., 2., .75};
  for (const auto ball : {Point{3.96, 3.52}, Point{3.96, -3.52}, Point{-1.97, 2.08}, Point{0., 0.}}) {
    const auto [low, high] = goalAngles(ball, pitch);
    const double middle = .5 * (low + high);
    const auto aim = shot(ball, pitch, {}, true);
    assert(aim.strong && std::abs(bearing(ball, aim.target) - middle) < 1e-9);
    const auto restart = shot(ball, pitch, {}, true, nullptr, true);
    const auto center = bearing(ball, {pitch.x, 0.});
    assert(std::abs(bearing(ball, restart.target) - .5 * (center + middle)) < 1e-9);
  }
  const Point ball{4., 0.};
  const auto screened = shot(ball, pitch, {{{6., .15}}}, true);
  assert(screened.target.y < -.2 && screened.target.y > -pitch.goalWidth * .5);
}
