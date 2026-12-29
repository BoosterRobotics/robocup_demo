#pragma once

#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <string>
#include <system_error>

#include <sys/stat.h>
#include <unistd.h>
#include <yaml-cpp/yaml.h>

namespace booster_vision::calibration {

// Publish a complete file on the destination filesystem. A failed write,
// flush or rename must leave the previous configuration intact.
inline std::error_code WriteFile(const std::filesystem::path &path, const std::string &contents) {
    struct stat previous {};
    mode_t mode = 0644;
    if (::lstat(path.c_str(), &previous) == 0) {
        if (!S_ISREG(previous.st_mode))
            return std::make_error_code(std::errc::invalid_argument);
        mode = previous.st_mode & 0777;
    } else if (errno != ENOENT) {
        return {errno, std::generic_category()};
    }

    std::string tmp = path.string() + ".XXXXXX";
    const int fd = ::mkstemp(tmp.data());
    if (fd < 0)
        return {errno, std::generic_category()};

    std::error_code error;
    size_t offset = 0;
    while (offset < contents.size()) {
        const auto written = ::write(fd, contents.data() + offset, contents.size() - offset);
        if (written < 0 && errno == EINTR)
            continue;
        if (written <= 0) {
            error = {written == 0 ? EIO : errno, std::generic_category()};
            break;
        }
        offset += static_cast<size_t>(written);
    }
    if (!error && (::fchmod(fd, mode) != 0 || ::fsync(fd) != 0))
        error = {errno, std::generic_category()};
    if (::close(fd) != 0 && !error)
        error = {errno, std::generic_category()};
    if (!error && ::rename(tmp.c_str(), path.c_str()) != 0)
        error = {errno, std::generic_category()};
    if (error)
        ::unlink(tmp.c_str());
    return error;
}

inline bool SaveYaml(const std::filesystem::path &path, const YAML::Node &config,
                     const char *permission_fallback = nullptr) {
    const std::string contents = YAML::Dump(config);
    std::error_code error;
    if (!path.parent_path().empty())
        std::filesystem::create_directories(path.parent_path(), error);
    if (!error)
        error = WriteFile(path, contents);
    if (!error) {
        std::cout << "Saved " << path << std::endl;
        return true;
    }
    if (error == std::errc::permission_denied && permission_fallback && *permission_fallback) {
        const auto fallback_error = WriteFile(permission_fallback, contents);
        if (!fallback_error) {
            std::cout << "The launcher will request sudo access to install " << path << std::endl;
            return true;
        }
        std::cerr << "Could not stage the calibration. " << fallback_error.message() << std::endl;
    }
    std::cerr << "Could not write " << path << ". " << error.message() << std::endl;
    return false;
}

} // namespace booster_vision::calibration
