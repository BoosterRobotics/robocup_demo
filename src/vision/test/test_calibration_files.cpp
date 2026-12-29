#include <gtest/gtest.h>

#include "../src/calibration/calibration_files.hpp"

namespace {
namespace fs = std::filesystem;
using booster_vision::calibration::SaveYaml;

class CalibrationFiles : public testing::Test {
protected:
    fs::path root;
    YAML::Node config = YAML::Load("camera: {yaw: 0.5}");

    void SetUp() override {
        auto pattern = (fs::temp_directory_path() / "calibration test.XXXXXX").string();
        ASSERT_NE(::mkdtemp(pattern.data()), nullptr);
        root = pattern;
    }

    void TearDown() override {
        if (!root.empty())
            fs::remove_all(root);
    }
};

TEST_F(CalibrationFiles, ReplacesCompleteFileAndPreservesMode) {
    const auto path = root / "session" / "vision.yaml";
    const auto fallback = root / "unused.yaml";
    ASSERT_TRUE(SaveYaml(path, YAML::Load("previous: true")));
    fs::permissions(path, fs::perms::owner_read | fs::perms::owner_write);
    fs::create_hard_link(path, root / "previous.yaml");
    ASSERT_TRUE(SaveYaml(path, config, fallback.c_str()));
    EXPECT_EQ(YAML::LoadFile(path.string())["camera"]["yaw"].as<double>(), 0.5);
    EXPECT_TRUE(YAML::LoadFile((root / "previous.yaml").string())["previous"].as<bool>());
    EXPECT_EQ(fs::status(path).permissions(), fs::perms::owner_read | fs::perms::owner_write);
    EXPECT_FALSE(fs::exists(fallback));
}

TEST_F(CalibrationFiles, RejectsInvalidDestinationsWithoutRequestingInstallation) {
    const auto path = root / "vision.yaml";
    const auto fallback = root / "unused.yaml";
    fs::create_symlink(root / "missing", path);
    EXPECT_FALSE(SaveYaml(path, config, fallback.c_str()));
    EXPECT_FALSE(SaveYaml(root, config, fallback.c_str()));
    EXPECT_FALSE(fs::exists(fallback));
    EXPECT_TRUE(fs::is_symlink(path));
    EXPECT_FALSE(fs::exists(root / "missing"));
}

TEST_F(CalibrationFiles, OnlyLauncherCanRecoverFromPermissionError) {
    if (::geteuid() == 0)
        GTEST_SKIP() << "Directory permissions do not restrict the root user.";
    const auto path = root / "protected" / "vision.yaml";
    const auto fallback = root / "staged.yaml";
    ASSERT_TRUE(SaveYaml(path, YAML::Load("previous: true")));
    fs::permissions(path.parent_path(), fs::perms::owner_read | fs::perms::owner_exec);
    EXPECT_FALSE(SaveYaml(path, config));
    EXPECT_TRUE(SaveYaml(path, config, fallback.c_str()));
    EXPECT_FALSE(SaveYaml(path, config, (root / "missing" / "vision.yaml").c_str()));
    fs::permissions(path.parent_path(), fs::perms::owner_all);
    EXPECT_EQ(YAML::LoadFile(fallback.string())["camera"]["yaw"].as<double>(), 0.5);
    EXPECT_TRUE(YAML::LoadFile(path.string())["previous"].as<bool>());
}
} // namespace
