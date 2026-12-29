#pragma once

#include <array>
#include <fcntl.h>
#include <string>
#include <string_view>
#include <sys/file.h>
#include <unistd.h>

namespace bhuman_motion {
// Supervisor atomically removes the token to revoke consent. A handoff holds
// the shared lock until its outputs stop and any firmware transition resolves.
class StrategyRun {
 public:
  explicit StrategyRun(const std::string& directory) {
    if (directory.empty()) return;
    token_file_ = directory + "/strategy.run";
    lock_file_ = directory + "/strategy-motion.lock";
  }
  ~StrategyRun() { release(); }
  StrategyRun(const StrategyRun&) = delete;
  StrategyRun& operator=(const StrategyRun&) = delete;
  bool configured() const { return !token_file_.empty(); }
  bool matches(std::string_view token) const {
    if (!configured() || token.size() != 32 || token.find_first_not_of("0123456789abcdef") != token.npos)
      return false;
    const int fd = ::open(token_file_.c_str(), O_RDONLY | O_CLOEXEC | O_NOFOLLOW | O_NONBLOCK);
    if (fd < 0) return false;
    std::array<char, 34> content{};
    const auto size = ::read(fd, content.data(), content.size());
    ::close(fd);
    return size == 33 && content[32] == '\n' && std::string_view(content.data(), 32) == token;
  }
  bool reserve(std::string_view token) {
    if (fd_ >= 0 || !configured()) return false;
    fd_ = ::open(lock_file_.c_str(), O_CREAT | O_RDWR | O_CLOEXEC | O_NOFOLLOW, 0660);
    if (fd_ >= 0 && ::flock(fd_, LOCK_SH | LOCK_NB) == 0 && matches(token)) return true;
    release();
    return false;
  }
  void release() { if (fd_ >= 0) ::close(fd_); fd_ = -1; }
 private:
  int fd_ = -1;
  std::string token_file_, lock_file_;
};
} // namespace bhuman_motion
