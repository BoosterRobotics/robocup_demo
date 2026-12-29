/**
 * @file locator.h
 * @brief Localize the robot from observed field landmarks using a particle filter.
 */
#pragma once

#include <Eigen/Core>
#include <cstdlib> // for srand and rand
#include <ctime>   // for time
#include <limits>
#include <cmath>
#include <chrono>
#include <rerun.hpp>

#include "types.h"

// #define EPSILON 1e-5

using namespace std;
namespace chr = std::chrono;

// Bounds on candidate poses.
struct PoseBox2D
{
	double xmin;
	double xmax;
	double ymin;
	double ymax;
	double thetamin;
	double thetamax;
};

// Field landmark
struct FieldMarker
{
	char type;		   // L, T or X intersection, or P for a penalty mark.
	double x, y;	   // Position in meters.
	double confidence; // Detection confidence.
};

// Localization result
struct LocateResult
{
	bool success = false;
	int code = -1;		 // -1 pending, 0 success, 1 no particles, 2 high residual, 3 no convergence, 4 too few markers, 5 low weights.
	double residual = 0; // Mean residual.
	Pose2D pose;
	int msecs = 0; // Localization time in milliseconds.
};

/**
 * @class Locator
 * @brief Estimate the robot pose using particle filtering.
 *
 */
class Locator
{
public:
	// Filter settings
	double convergeTolerance = 0.2;	 // Require the spread of x, y and heading to fall below this bound.
	double residualTolerance = 0.4;	 // Maximum mean residual per marker.
	double maxIteration = 20;		 // Iteration limit.
	double muOffset = 2.0;			 // Estimate the mean as min(residuals) - muOffset * std(residuals).
	double numShrinkRatio = 0.85;	 // Fraction of particles retained after resampling.
	double offsetShrinkRatio = 0.8;	 // Scale factor for each resampling offset.
	int minMarkerCnt = 3;		 // Minimum landmark count.
	double enableLog = false;		 // Enable diagnostic logging.
	string logIP = "127.0.0.1:9876"; // Log receiver address.

	// Particle filter state
	const rerun::RecordingStream log = rerun::RecordingStream("locator", "locator");
	vector<FieldMarker> fieldMarkers;
	FieldDimensions fieldDimensions;
	Eigen::ArrayXXd hypos;				  // One row per particle, storing x, y, yaw, residual, probability and cumulative probability.
	PoseBox2D constraints;				  // Search bounds.
	double offsetX, offsetY, offsetTheta; // Maximum absolute perturbation of each coordinate during resampling.
	Pose2D bestPose;					  // Best pose in this search.
	double bestResidual;				  // Lowest residual in this search.

	void init(FieldDimensions fd, int minMarkerCnt = 4, double residualTolerance = 0.4, double muOffsetParam = 2.0, bool enableLog = false, string logIP = "127.0.0.1:9876");

	/**
	 * @brief Generate reference landmarks in field coordinates.
	 *
	 * @param fd Field dimensions.
	 *
	 */
	void calcFieldMarkers(FieldDimensions fd);

	/**
	 * @brief Estimate the robot pose in field coordinates.
	 *
	 * @param markers_r Observed landmarks in robot coordinates.
	 * @param constraints Prior pose bounds. Tighter bounds reduce the search space.
	 *
	 * @return Pose, residual, elapsed time and status code.
	 */
	LocateResult locateRobot(const vector<FieldMarker>& markers_r, PoseBox2D constraints, int numParticles = 200, double offsetX = 2.0, double offsetY = 2.0, double offsetTheta = M_PI / 4);

	/**
	 * @brief Sample the initial particle population within the pose bounds.
	 *
	 * @param num Initial particle count.
	 *
	 * @return Zero on success.
	 *
	 */
	int genInitialParticles(int num = 200);

	/**
	 * @brief Resample particles according to their weights.
	 *
	 * @return Zero on success.
	 */
	int genParticles();

	/**
	 * @brief Transform an observed landmark into field coordinates.
	 *
	 * @param marker Landmark in robot coordinates.
	 * @param pose Robot pose in field coordinates.
	 *
	 * @return The transformed landmark.
	 *
	 */
	FieldMarker markerToFieldFrame(FieldMarker marker, Pose2D pose);

	/**
	 * @brief Find the distance to the nearest matching reference landmark.
	 *
	 * @param marker FieldMarker
	 *
	 * @return Minimum distance in meters.
	 *
	 */
	double minDist(FieldMarker marker);

	/**
	 * @brief Compute the displacement from an observation to the nearest matching reference.
	 *
	 * @param marker FieldMarker
	 *
	 * @return Signed offsets {dx, dy}, calculated as map position minus observed position.
	 *
	 */
	vector<double> getOffset(FieldMarker marker);

	/**
	 * @brief Measure how closely the observations match the field map.
	 *
	 * @param markers_r Observed landmarks in robot coordinates.
	 * @param pose Candidate pose used to project observations onto the field.
	 *
	 * @return Fit residual.
	 *
	 */
	double residual(const vector<FieldMarker>& markers_r, Pose2D pose);

	/**
	 * @brief Check whether the candidate poses have converged.
	 *
	 * @return bool
	 */
	bool isConverged();

	/**
	 * @brief Compute normalized particle weights and their cumulative distribution.
	 *
	 * @return Zero on success.
	 */
	int calcProbs(const vector<FieldMarker>& markers_r);

	/**
	 * @brief Refine x and y using the observed landmarks after convergence.
	 *
	 * @return Adjusted field pose.
	 */
	Pose2D finalAdjust(const vector<FieldMarker>& markers_r, Pose2D pose);

	/**
	 * @brief Evaluate a Gaussian probability density.
	 *
	 * @param r Observed value.
	 * @param mu Mean.
	 * @param sigma Standard deviation.
	 *
	 * @return Probability density.
	 *
	 */
	inline double probDesity(double r, double mu, double sigma)
	{
		if (sigma < 1e-5)
			return 0.0;
		return 1 / sqrt(2 * M_PI * sigma * sigma) * exp(-(r - mu) * (r - mu) / (2 * sigma * sigma));
	};

	/**
	 * @brief Log particles(hypos) to rerun
	 *
	 */
	void logParticles();

private:
	struct PreparedMarkers;
	int scoreParticles(const PreparedMarkers& markers);
};
