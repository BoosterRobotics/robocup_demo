/**
 * @file posPredictor.h
 * @brief Predict future positions from time-stamped observations of a moving object.
 */
#pragma once
#include <Eigen/Dense>
#include <tuple>
#include <cmath>
#include <vector>
#include <rclcpp/rclcpp.hpp>
#include <chrono>
#include <mutex>
#include <array>
#include <utils/math.h>
#include <opencv2/opencv.hpp> 
#include <fstream>

using namespace std;

class PosPredictor
{
public:
    PosPredictor(rclcpp::Clock::SharedPtr clock, double maxMemSecs=10, int minDataSize=5, int maxDataSize=200, int speedWindow=5, double stopSpeed=0.1, double speedCliff=0.3, double defaultAcc=-0.4, double defaultProcessNoise=1e-2, double measurementNoiseRatio=0.2) 
        : _clock(clock), _maxMemSecs(maxMemSecs), _minDataSize(minDataSize), _maxDataSize(maxDataSize), _speedWindow(speedWindow), _stopSpeed(stopSpeed), _speedCliff(speedCliff), _defaultAcc(defaultAcc), _defaultProcessNoise(defaultProcessNoise), _measurementNoiseRatio(measurementNoiseRatio) {
        // Initialize the Kalman filter.
        _kf = cv::KalmanFilter(4, 2, 0);  // State (x, y, vx, vy) and observations (x, y).
        
        // Initial state transition matrix A.
        _kf.transitionMatrix = (cv::Mat_<float>(4, 4) << 
            1, 0, 0, 0,
            0, 1, 0, 0,
            0, 0, 1, 0,
            0, 0, 0, 1);
            
        cv::setIdentity(_kf.measurementMatrix);  // Observation matrix H.
        cv::setIdentity(_kf.processNoiseCov, cv::Scalar::all(_defaultProcessNoise));  // Process noise Q.
        cv::setIdentity(_kf.measurementNoiseCov, cv::Scalar::all(_measurementNoiseRatio));  // Measurement noise R.
        cv::setIdentity(_kf.errorCovPost, cv::Scalar::all(1));  // Posterior error covariance P.
    }

    void add(rclcpp::Time t, double x, double y, double dist) {
        lock_guard<mutex> lock(_mutex);

        // Record the raw sample.
        _t.push_back(t);
        _x.push_back(x);
        _y.push_back(y);

        // Estimate velocity over a sliding window.
        int n = _t.size();
        int i0 = n - _speedWindow;
        double vx, vy, s;
        if (i0 >= 0) {
            double dt = (t - _t[i0]).seconds();
            double dx = x - _x[i0];
            double dy = y - _y[i0];
            vx = dt > 0 ? dx / dt : 0;
            vy = dt > 0 ? dy / dt : 0;
            s = dt > 0 ? sqrt(vx * vx + vy * vy) : 0;
        } else {
            vx = 0;
            vy = 0;
            s = 0;
        }
        _vx.push_back(vx);
        _vy.push_back(vy);
        _s.push_back(s);
        _curSmoothS = _curSmoothS * 0.8 + s * 0.2;
        _smoothS.push_back(_curSmoothS);
        // Run the filter after adding raw data and before evicting old samples.
        _runKalman(dist);

        // Discard expired samples.
        _removeOldData();
    }

    // Legacy predictor.
    vector<array<double, 2>> predict(double intervalMSecs, int steps, double &s0, double &acc, double &theta, int &dataLen, bool useFiltered=false) {
        lock_guard<mutex> lock(_mutex);
        // _removeOldData();
        if (_t.size() == 0) return {};

        auto params = _getSpeed(useFiltered);
        s0 = params[0];
        theta = params[1];
        dataLen = static_cast<int>(params[2]);
        acc = _defaultAcc;

        double x0 = useFiltered ? _filteredX.back() : _x.back();
        double y0 = useFiltered ? _filteredY.back() : _y.back();
        auto t0 = _t.back();
        auto secsTillStop = acc < 0 ? -s0 / acc : 1000000;
        auto ts = t0 + rclcpp::Duration::from_seconds(secsTillStop); // Estimated stop time.

        vector<array<double, 2>> predictions;
        auto now = _clock->now();
        for (int i = 0; i < steps; i++) {
            auto t = now + rclcpp::Duration::from_seconds(intervalMSecs * i / 1000.0);
            // auto t = t0 + rclcpp::Duration::from_seconds(intervalMSecs * i / 1000.0);

            double dt = t > ts ? (ts - t0).seconds() : (t - t0).seconds();
            double s1 = s0 + acc * dt;
            double s = (s0 + s1) / 2;

            double dx = s * cos(theta) * dt;
            double dy = s * sin(theta) * dt;
            array<double, 2> pos = {x0 + dx, y0 + dy};
            predictions.push_back(pos);

            // cout << "t: " << t.nanoseconds() << " t0: " << t0.nanoseconds() << " dt: " << dt << "s0: " << s0 << "s1: " << s1 << "s: " << s << "dx: " << dx << "dy: " << dy << endl;
        }

        return predictions;
    }

    // Predict from the current motion segment.
    tuple<vector<array<double, 2>>, bool, string> predict_filtered(double intervalMSecs, int steps, double acc, int minDataLen=3) {
        lock_guard<mutex> lock(_mutex);
        // _removeOldData();
        if (_t.size() == 0) return {{}, false, "no data"};

        auto params = _getSpeed(true);
        auto s0 = params[0];
        auto theta = params[1];
        auto dataLen = static_cast<int>(params[2]);
        if (dataLen < minDataLen) return {{}, false, "data len < min data len"};

        double x0 = _filteredX.back();
        double y0 = _filteredY.back();
        auto t0 = _t.back();
        auto secsTillStop = acc < 0 ? -s0 / acc : 1000000;
        auto ts = t0 + rclcpp::Duration::from_seconds(secsTillStop); // Estimated stop time.

        vector<array<double, 2>> predictions;
        for (int i = 0; i < steps; i++) {
            auto t = t0 + rclcpp::Duration::from_seconds(intervalMSecs * i / 1000.0);

            double dt = t > ts ? (ts - t0).seconds() : (t - t0).seconds();
            double s1 = s0 + acc * dt;
            double s = (s0 + s1) / 2;

            double dx = s * cos(theta) * dt;
            double dy = s * sin(theta) * dt;
            array<double, 2> pos = {x0 + dx, y0 + dy};
            predictions.push_back(pos);

            // cout << "t: " << t.nanoseconds() << " t0: " << t0.nanoseconds() << " dt: " << dt << "s0: " << s0 << "s1: " << s1 << "s: " << s << "dx: " << dx << "dy: " << dy << endl;
        }

        return make_tuple(predictions, true, "");
    }

    /**
    * @brief Extrapolate motion along a fitted line with constant acceleration.
    * @param intervalMSecs Time between predictions in milliseconds.
    * @param steps Number of positions to return.
    * @param acc Assumed acceleration.
    * @param trainDataLen Number of recent samples to fit.
    * @param rSquareValve Minimum coefficient of determination.
    * @param sameDirValve Maximum direction change in radians.
    * @return Predicted (x, y) pairs, success flag and diagnostic message.
    */
    tuple<vector<array<double, 2>>, bool, string> predict_linear(double intervalMSecs, int steps, double acc=-0.4, int trainDataLen=5, double rSquareValve=0.9, double sameDirValve=M_PI/2.0) {
        lock_guard<mutex> lock(_mutex);
        if (_t.size() < trainDataLen || _x.size() < trainDataLen || _y.size() < trainDataLen) {
            return make_tuple(vector<array<double, 2>>(), false, format("Insufficient data for linear prediction, need at least %d data points", trainDataLen));
        }
        vector<double> x(_x.end() - trainDataLen, _x.end());
        vector<double> y(_y.end() - trainDataLen, _y.end());
        vector<rclcpp::Time> t(_t.end() - trainDataLen, _t.end());
        
        auto [a, b, rSquare, errMsg] = linear_fit(x, y);
        if (rSquare < rSquareValve) {
            return make_tuple(vector<array<double, 2>>(), false, format("rsquare too small: r^2 = %.2f, need: %.2f", rSquare, rSquareValve));
        }
        if (!isSameDir(x, y, sameDirValve)) {
            return make_tuple(vector<array<double, 2>>(), false, "move direction is not consistent");
        }

        // The accepted samples are consistent with straight-line deceleration.
        auto x0 = x[0];
        auto y0 = y[0];
        auto t0 = t[0];
        auto x1 = x.back();
        auto y1 = y.back();
        auto t1 = t.back();

        auto dx = x1 - x0;
        auto dy = y1 - y0;
        auto dt = (t1 - t0).seconds();
        auto speed = sqrt(dx * dx + dy * dy) / (dt + 1e-8);
        speed += acc * dt / 2; // Convert average speed to speed at the last observation.
        auto theta = atan2(dy, dx);

        vector<array<double,2>> res;
        for (int i = 0; i < steps; i++) {
            auto dt2 = intervalMSecs * i / 1000.0;
            auto s2 = speed + dt2 * acc;
            auto dist = s2 > 0 ? (speed + s2) / 2.0 * dt2 : (speed / 2.0) * (speed /fabs(acc) + 1e-8);
            auto x2 = x1 + cos(theta) * dist;
            auto y2 = y1 + sin(theta) * dist;
            res.push_back({x2, y2});
        }
        return make_tuple(res, true, format("rsquare: %.2f, speed: %.2f, theta: %.2f", rSquare, speed, theta));
    }

    void getData(vector<rclcpp::Time> &t, vector<double> &x, vector<double> &y) {
        lock_guard<mutex> lock(_mutex);
        t = _t;
        x = _x;
        y = _y;
    }

    void getData(vector<rclcpp::Time> &t, vector<double> &x, vector<double> &y, vector<double> &s, vector<double> &smoothS, vector<double> &xf, vector<double> &yf, vector<double> &vxf, vector<double> &vyf, vector<double> &sf) {
        lock_guard<mutex> lock(_mutex);
        t = _t;
        x = _x;
        y = _y;
        s = _s;
        smoothS = _smoothS;
        xf = _filteredX;
        yf = _filteredY;
        vxf = _filteredVx;
        vyf = _filteredVy;
        sf = _filteredS;
    }

    void getLastData(rclcpp::Time &t, double &x, double &y, double &s, double &smoothS, double &xf, double &yf, double &vxf, double &vyf, double &sf) {
        lock_guard<mutex> lock(_mutex);
        t = _t.back();
        x = _x.back();
        y = _y.back();
        s = _s.back();
        smoothS = _smoothS.back();
        xf = _filteredX.back();
        yf = _filteredY.back();
        vxf = _filteredVx.back();
        vyf = _filteredVy.back();
        sf = _filteredS.back();
    }

    // Fit y as a linear function of x and report the coefficient of determination.
    tuple<double, double, double, string> linear_fit(const vector<double>& x, const vector<double>& y) {
        int n = x.size();
        
        if (n < 2) {
            return make_tuple(0., 0., 0., "Linear regression requires at least two data points");
        }
        
        if (x.size() != y.size()) {
            return make_tuple(0., 0., 0., "x and y must have the same length");
        }
        
        // Identical x values make the design matrix singular.
        double x_min = *min_element(x.begin(), x.end());
        double x_max = *max_element(x.begin(), x.end());
        if (abs(x_max - x_min) < 1e-10) {
            return make_tuple(0., 0., 0., "Cannot fit a line when all x values are identical");
        }
        
        // Construct the design matrix A = [1, x].
        Eigen::MatrixXd A(n, 2);
        Eigen::VectorXd b(n);
        
        for (int i = 0; i < n; i++) {
            A(i, 0) = 1.0;
            A(i, 1) = x[i];
            b(i) = y[i];
        }
        
        // Solve using QR decomposition for numerical stability.
        Eigen::VectorXd coeffs = A.colPivHouseholderQr().solve(b);
        
        double intercept = coeffs(0);
        double slope = coeffs(1);
        
        // Guard against zero variance when calculating R squared.
        Eigen::VectorXd y_pred = A * coeffs;
        
        double y_mean = 0.0;
        for (double val : y) {
            y_mean += val;
        }
        y_mean /= n;
        
        double tss = 0.0, rss = 0.0;
        for (int i = 0; i < n; i++) {
            tss += (y[i] - y_mean) * (y[i] - y_mean);
            rss += (y[i] - y_pred(i)) * (y[i] - y_pred(i));
        }
        
        double r_square;
        if (abs(tss) < 1e-10) {
            // A constant model fits identical y values exactly.
            r_square = 1.0;
        } else {
            r_square = 1.0 - (rss / tss);
            // Clamp rounding errors to the valid range.
            r_square = max(0.0, min(1.0, r_square));
        }
        
        return make_tuple(slope, intercept, r_square, "");
    }

    // Check whether successive displacements point in a consistent direction.
    bool isSameDir(const vector<double>& x, vector<double>& y, double threshold = M_PI) {
        int n = x.size();
        if (y.size() != n) return false;
        if (n < 3) return false;

        vector<double> dirs = {};
        for (int i = 0; i < n - 1; i++) {
            double dx = x[i + 1] - x[i];
            double dy = y[i + 1] - y[i];
            double dir = atan2(dy, dx);
            dirs.push_back(dir);
        }
        for (int i = 0; i < dirs.size() - 1; i++) {
            auto delta = toPInPI(dirs[i] - dirs[i + 1]);
            if (abs(delta) > threshold) {
                return false;
            }
        }

        return true;
    }

private:
    rclcpp::Clock::SharedPtr _clock;
    mutex _mutex;  // Protect the sample history and filter state.
    
    double _maxMemSecs; // History retention in seconds.
    int _minDataSize; // Minimum sample count for prediction.
    int _maxDataSize; // Maximum sample count for prediction.
    int _speedWindow; // Frames between observations used to estimate speed.
    double _stopSpeed; // Speeds below this threshold count as stopped.
    double _speedCliff; // A speed drop above this threshold marks the start of a segment when scanning backward.
    double _defaultAcc; // Fallback when the fitted acceleration is implausible.

    vector<rclcpp::Time> _t;
    vector<double> _x;
    vector<double> _y;
    vector<double> _vx;
    vector<double> _vy;
    vector<double> _s; // Raw speed.
    vector<double> _smoothS; // Smoothed speed.
    double _curSmoothS = 0; // Running estimate used for smoothing.
    
    // Kalman filter state
    cv::KalmanFilter _kf;
    double _suddenChangeSpeedValve = 1.0; // Speed change that triggers a filter reset.
    int _lastSuddenChangeIndex = 0; // Index of the most recent reset.
    vector<double> _filteredX;
    vector<double> _filteredY;
    vector<double> _filteredVx;
    vector<double> _filteredVy;
    vector<double> _filteredS;
    double _defaultProcessNoise; // Default process noise.
    double _measurementNoiseRatio; // Measurement noise per unit distance.

    // Record filtered position, velocity and speed.
    void _runKalman(double dist) {
        if (_t.empty()) return;
        
        auto x = _x.back();
        auto y = _y.back();

        if (_t.size() == 1) {
            _filteredX.push_back(x);
            _filteredY.push_back(y);
            _filteredVx.push_back(0);
            _filteredVy.push_back(0);
            _filteredS.push_back(0);
            return;
        }

        cv::Mat measurement = (cv::Mat_<float>(2, 1) << x, y);

        if ( // A sudden speed change starts a new segment and resets the filter.
            _s.size() > 4 && 
            (
                fabs(_s.back() - _s[_s.size() - 2]) > _suddenChangeSpeedValve
                || fabs(_s.back() - _s[_s.size() - 3]) > _suddenChangeSpeedValve
                || fabs(_s.back() - _s[_s.size() - 4]) > _suddenChangeSpeedValve
                )
            ) {
            _kf.statePost = (cv::Mat_<float>(4, 1) << x, y, _vx.back(), _vy.back());
            // _kf.statePost = (cv::Mat_<float>(4, 1) << x, y, 0, 0);
            cv::setIdentity(_kf.errorCovPost, cv::Scalar::all(1));
            _lastSuddenChangeIndex = _t.size() - 1;
        }
        
        float dt = (_t.back() - _t[_t.size() - 2]).seconds();
        
        // Update the transition matrix for the elapsed time.
        _kf.transitionMatrix = (cv::Mat_<float>(4, 4) << 
            1, 0, dt, 0,
            0, 1, 0, dt,
            0, 0, 1, 0,
            0, 0, 0, 1);
        double speedNoise = (_t.size() - _lastSuddenChangeIndex) > 10 ? dist * _measurementNoiseRatio : dist * _measurementNoiseRatio * 0.15;
        _kf.measurementNoiseCov = (cv::Mat_<float>(2, 2) << dist * _measurementNoiseRatio, 0, 0, speedNoise);

        
        // Prediction advances the internal filter state.
        _kf.predict();
        
        // Correct the prediction using the latest observation.
        cv::Mat estimated = _kf.correct(measurement);
        
        _filteredX.push_back(estimated.at<float>(0));
        _filteredY.push_back(estimated.at<float>(1));
        _filteredVx.push_back(estimated.at<float>(2));
        _filteredVy.push_back(estimated.at<float>(3));
        _filteredS.push_back(sqrt(estimated.at<float>(2) * estimated.at<float>(2) + estimated.at<float>(3) * estimated.at<float>(3)));
    }

    // Scan backward for the start of uniform deceleration.
    int _getSegStartIndex(bool useFiltered=false) {
        int n = _t.size();
        if (n == 0) return -1;
        if (useFiltered) {
            // cout << "_t.size(): " << _t.size() << ", _filteredS.size(): " << _filteredS.size() << endl;
            ofstream debugFile("debug.log", ios::app);
            debugFile << "n: " << n << endl;
            double curSpeed = _filteredS.back();
            int i;
            int startIndex = n - 1; 
            for (i = n - 2; i >= 0 && i >= n - _maxDataSize; i--) {
                // debugFile << "i: " << i << ", _filteredS[i]: " << _filteredS[i] << ", curSpeed: " << curSpeed << endl;
                if (_filteredS[i] < curSpeed - 1e-6)  break;
                //else
                curSpeed = _filteredS[i];
                startIndex = i;
            }
            debugFile.close();
            return startIndex;
        }
        
        // else
        double maxSpeed = 0;
        int startIndex = n - 1;
        for (int i = startIndex; i >= 0 && i >= n - _maxDataSize; i--) {
            if (_smoothS[i] > maxSpeed) {
                maxSpeed = _smoothS[i];
                startIndex = i;
            } else if (_smoothS[i] < maxSpeed - _speedCliff) {
                break;
            }
        }
        return startIndex;
    }

    // Return speed, heading and sample count. Zero speed indicates no deceleration segment.
    vector<double> _getSpeed(bool useFiltered=false) {
        int n = _t.size();
        if (n == 0) return {0.0, 0.0, -1};

        int startIndex = _getSegStartIndex(useFiltered);
        if (n - startIndex < max(2, _minDataSize)) return {0.0, 0.0, -2};

        auto vec_x = useFiltered ? vector<double>(_filteredX.begin() + startIndex, _filteredX.end()) : vector<double>(_x.begin() + startIndex, _x.end());
        auto vec_y = useFiltered ? vector<double>(_filteredY.begin() + startIndex, _filteredY.end()) : vector<double>(_y.begin() + startIndex, _y.end());

        double x0 = useFiltered ? _filteredX[startIndex] : _x[startIndex];
        double x1= useFiltered ? _filteredX.back() : _x.back();
        if (fabs(x1 - x0) < 1e-6) return {0.0, 0.0, -3}; // Avoid a degenerate fit.

        // Fit a line to the current segment.
        auto fitRes = linearFit(vec_x, vec_y);
        double a = fitRes[0];
        double b = fitRes[1];
        double y0 = a * x0 + b;
        double y1 = a * x1 + b;
        double theta = atan2(y1 - y0, x1 - x0); // Heading may be unstable when x1 and x0 nearly coincide.

        double s = useFiltered ? _filteredS.back() : _smoothS.back();

        return {s, theta, 0. + n - startIndex};
    }

    // Legacy fit for speed, acceleration and heading.
    vector<double> _fitParams(bool useFiltered=false) {
        int n = _t.size();
        if (n == 0) return {0.0, _defaultAcc, 0.0};

        int startIndex = _getSegStartIndex(useFiltered);
        if (startIndex == -1) return {0.0, _defaultAcc, 0.0};
        
        if (n - startIndex < min(2, _minDataSize)) return {useFiltered ? _filteredS.back() : _s.back(), _defaultAcc, 0.0};

        double y0 = useFiltered ? _filteredY[startIndex] : _y[startIndex];
        double x0 = useFiltered ? _filteredX[startIndex] : _x[startIndex];
        double y1 = useFiltered ? _filteredY.back() : _y.back();
        double x1 = useFiltered ? _filteredX.back() : _x.back();

        double theta = atan2(y1 - y0, x1 - x0);

        vector<double> t_vector;
        t_vector.reserve(n - startIndex);
        rclcpp::Time endTime = _t.back();
        for (int i = startIndex; i < n; i++) {
            double timeDiff = (_t[i] - endTime).seconds();
            t_vector.push_back(timeDiff);
        }
        vector<double> s_vector(_s.begin() + startIndex, _s.end());

        auto params = linearFit(t_vector, s_vector);
        double a = params[0];
        double s0 = params[1];
        // double s0 = _s.back();

        return {s0, a, theta};
    }

    void _removeOldData() {
        auto curTime = _clock->now();
        // Find the first sample still inside the history window.
        size_t firstValidPos = 0;
        while (firstValidPos < _t.size() && 
               curTime - _t[firstValidPos] > rclcpp::Duration::from_seconds(_maxMemSecs)) {
            firstValidPos++;
        }
        
        // Remove expired samples in one pass.
        if (firstValidPos > 0) {
            _t.erase(_t.begin(), _t.begin() + firstValidPos);
            _x.erase(_x.begin(), _x.begin() + firstValidPos);
            _y.erase(_y.begin(), _y.begin() + firstValidPos);
            _vx.erase(_vx.begin(), _vx.begin() + firstValidPos);
            _vy.erase(_vy.begin(), _vy.begin() + firstValidPos);
            _s.erase(_s.begin(), _s.begin() + firstValidPos);
            _smoothS.erase(_smoothS.begin(), _smoothS.begin() + firstValidPos);
            _filteredX.erase(_filteredX.begin(), _filteredX.begin() + firstValidPos);
            _filteredY.erase(_filteredY.begin(), _filteredY.begin() + firstValidPos);
            _filteredVx.erase(_filteredVx.begin(), _filteredVx.begin() + firstValidPos);
            _filteredVy.erase(_filteredVy.begin(), _filteredVy.begin() + firstValidPos);
            _filteredS.erase(_filteredS.begin(), _filteredS.begin() + firstValidPos);
        }
    }
};

