#include "last.h"//轴的问题：先按照一个分量取负吧
#include"DistanceKalman.h"
#include <cmath>
#include <cstdio>
#include <fstream>
#include <array>
#include <algorithm>
#include <utility>
//值需要一定帧数来矫正，最开始的数据是不符的


int main() {
    //数据
    std::vector<cv::Point2f>imagePoints;
    std::vector<cv::Point3f> objectPoints = {
        {-0.0675f, -0.028f, 0},
        { 0.0675f, -0.028f, 0},
        { 0.0675f,  0.028f, 0},
        {-0.0675f,  0.028f, 0}
    };

    cv::Mat cameraMatrix = (cv::Mat_<double>(3, 3) <<
        1781.053454, 0, 510.5751561,
        0, 1781.686873, 472.9735763,
        0, 0, 1);
    cv::Mat distCoeffs = (cv::Mat_<double>(1, 5) <<
        -0.04420740074, -0.1081537096,
        -0.0006506219039, 0.0002357380215, 0.466737247);
    //1,接入视频
    cv::VideoCapture cap("outpost/outpost.avi");
    if (!cap.isOpened()) {
        std::cerr << "error" << std::endl;
        return -1;
    }

    std::vector<std::vector<cv::Point>> contours;
    std::vector<cv::RotatedRect>light_bars;
    cv::Mat frame;
    int frame_id = 0;
    cv::Mat rvec, tvec;
    double fps = cap.get(cv::CAP_PROP_FPS);
    if (!std::isfinite(fps) || fps <= 1.0) fps = 119.997728;
    double currentTime;
    cv::VideoWriter writer;
    bool writer_ready = false;


    //---------新变量区------------//
    std::vector<cv::Point3f>pts;
    cv::Point3f axis;
    cv::Point3f e0, e90;   // 绕旋转轴的零角方向与正向方向，由 buildAxisFrame 计算
    cv::Point3f C;
    double R = 0.275;
    std::vector<cv::Point3f> points;
    cv::Point3f stateCenter, stateAxis;
    bool stateGeometryLocked = false;
    // 只保留最近约 5 秒的三维观测，避免每帧拟合越来越慢。
    constexpr std::size_t geometryWindow = 600;
    // 映射确认前保留全部启动观测，不用滑窗覆盖早期相位信息。
    constexpr std::size_t mappingWindow = 4000;
    std::string plate_id;
    
    //求角速度的变量区
    double previousRaw = 0.0;
    double previousContinuous = 0.0;
    bool angleInitialized = false;
    std::vector<double> omegaTimes;
    std::vector<double> omegaThetas;
    double omega_axis = 0.0;
    double fittedTheta = 0.0;
    bool angularFitValid = false;
    std::vector<std::pair<double, double>> omegaHistory;
    // RMSE 映射判断
    std::vector<AngularObservation> observations;
    int mappingChoice = 0;  
    bool mappingFixed = false;
    double rmse1 = 0.0;
    double rmse2 = 0.0;
    int lastMappingEvalFrame = -1000;

    //滤波（参数需调）
    DistanceKalman filter_minus(0.01, 0.05);
    DistanceKalman filter_middle(0.01, 0.05);
    DistanceKalman filter_plus(0.01, 0.05);
    
    double distance_raw = 0.0;
    double distance_filtered = 0.0;
    bool distanceFilterValid = false;
    std::array<std::vector<cv::Point2d>, 3> rawCurve, filteredCurve;
    std::ofstream distanceCsv("distance_filter.csv");
    if (!distanceCsv.is_open()) {
        std::cerr << "Cannot open distance_filter.csv" << std::endl;
        return -1;
    }
    distanceCsv << "frame_id,time_s,plate_id,valid,distance_raw_m,distance_filtered_m\n";


    while (true) {
        cap >> frame;
        if (frame.empty()) break;
        currentTime = frame_id / fps;
        distanceFilterValid = false;

        // 拿到第一帧真实尺寸后再打开 writer；open 失败必须报出来，不能静默继续
        if (!writer_ready) {
            writer_ready = writer.open("output.avi",
                cv::VideoWriter::fourcc('M', 'J', 'P', 'G'),
                fps, frame.size());
            if (!writer_ready) {
                std::cerr << "VideoWriter open failed" << std::endl;
                return -1;
            }
        }

        contours = Findcontours(frame);
        light_bars = detector(frame, contours);
        imagePoints = detectPoints(frame, light_bars);



        cv::Mat frame1 = frame.clone();

        //提取灯条
        for (const auto& light_bars1 : light_bars) {
            cv::Point2f corner[4];light_bars1.points(corner);
            for (int i = 0;i < 4;i++) {
                cv::line(frame1, corner[i], corner[(i + 1) % 4], cv::Scalar(0, 0, 255), 2);
            }
        }
        if (imagePoints.size() == 4) {
            //提取装甲板
            for (int i = 0;i < 4;i++) {
                cv::line(frame1, imagePoints[i], imagePoints[(i + 1) % 4], cv::Scalar(0, 255, 0), 2);
            }
            //画出中心点,角点编号
            double sumx = 0;
            double sumy = 0;
            cv::Point2f center;
            for (const auto& imagePoint : imagePoints) {
                sumx += imagePoint.x;
                sumy += imagePoint.y;
            }
            center.x = sumx / 4;
            center.y = sumy / 4;
            cv::circle(frame1, center, 4, cv::Scalar(0, 255, 0), -1);
            cv::putText(frame1, "0", imagePoints[0], cv::FONT_HERSHEY_SIMPLEX, 0.6, cv::Scalar(255, 255, 255), 2);
            cv::putText(frame1, "1", imagePoints[1], cv::FONT_HERSHEY_SIMPLEX, 0.6, cv::Scalar(255, 255, 255), 2);
            cv::putText(frame1, "2", imagePoints[2], cv::FONT_HERSHEY_SIMPLEX, 0.6, cv::Scalar(255, 255, 255), 2);
            cv::putText(frame1, "3", imagePoints[3], cv::FONT_HERSHEY_SIMPLEX, 0.6, cv::Scalar(255, 255, 255), 2);

            bool success = cv::solvePnP(objectPoints, imagePoints, cameraMatrix,
                distCoeffs, rvec, tvec, false,
                cv::SOLVEPNP_IPPE);
            if (success && passesReprojectionCheck(objectPoints, imagePoints, cameraMatrix,
                                                   distCoeffs, rvec, tvec)) {
                cv::Point3f pt(tvec.at<double>(0, 0), tvec.at<double>(1, 0), tvec.at<double>(2, 0));
                pts.push_back(pt);
                if (pts.size() > geometryWindow)
                    pts.erase(pts.begin());
                if (pts.size() >= 6) {
                    cv::Point3f axis_new = fitRotationAxis(pts);
                    const double newAxisLen = std::sqrt(axis_new.x * axis_new.x + axis_new.y * axis_new.y + axis_new.z * axis_new.z);
                    if (newAxisLen > 1e-6) {
                        //新的轴向量与之前的轴向量反向
                        if (axis.x * axis_new.x + axis.y * axis_new.y + axis.z * axis_new.z < 0.0f) {
                            axis_new.x = -axis_new.x;
                            axis_new.y = -axis_new.y;
                            axis_new.z = -axis_new.z;
                        }
                        //这tm是来防初始值的时候
                        if (std::sqrt(axis.x * axis.x + axis.y * axis.y + axis.z * axis.z) < 1e-6) {
                            axis = axis_new;
                        }
                        else {
                            axis.x = 0.9f * axis.x + 0.1f * axis_new.x;
                            axis.y = 0.9f * axis.y + 0.1f * axis_new.y;
                            axis.z = 0.9f * axis.z + 0.1f * axis_new.z;
                            const double axisLen = std::sqrt(axis.x * axis.x + axis.y * axis.y + axis.z * axis.z);
                            if (axisLen > 1e-9) {
                                axis.x = static_cast<float>(axis.x / axisLen);
                                axis.y = static_cast<float>(axis.y / axisLen);
                                axis.z = static_cast<float>(axis.z / axisLen);
                            }
                        }
                    }
                }

                // findCenter 会把本帧 pt 加入 points，因此先移除最旧的一点。
                if (points.size() >= geometryWindow)
                    points.erase(points.begin());
                C = findCenter(points, R, pt, axis);

                // 映射确定后锁定同一几何参考系，避免逐帧微调轴/圆心被误认为角度变化。
                if (stateGeometryLocked) {
                    C = stateCenter;
                    axis = stateAxis;
                }

                plate_id = findPlate_id(tvec, C, axis);

                //卡尔曼滤波
                distanceFilterValid = false;
                distance_raw = std::sqrt(pt.x * pt.x +pt.y * pt.y +pt.z * pt.z);
                if (std::isfinite(distance_raw) && distance_raw > 0.0)
                {
                    if (plate_id == "minus")
                    {
                        distance_filtered = filter_minus.update(distance_raw);
                        distanceFilterValid = true;
                        rawCurve[0].emplace_back(currentTime, distance_raw);
                        filteredCurve[0].emplace_back(currentTime, distance_filtered);
                    }
                    else if (plate_id == "middle")
                    {
                        distance_filtered = filter_middle.update(distance_raw);
                        distanceFilterValid = true;
                        rawCurve[1].emplace_back(currentTime, distance_raw);
                        filteredCurve[1].emplace_back(currentTime, distance_filtered);
                    }
                    else if (plate_id == "plus")
                    {
                        distance_filtered = filter_plus.update(distance_raw);
                        distanceFilterValid = true;
                        rawCurve[2].emplace_back(currentTime, distance_raw);
                        filteredCurve[2].emplace_back(currentTime, distance_filtered);
                    }
                }
                // 1. 建立旋转轴参考系
                buildAxisFrame(axis, e0, e90);

                // 2. 计算径向角
                double phi;
                double an = std::sqrt(axis.x * axis.x + axis.y * axis.y + axis.z * axis.z);
                double en = std::sqrt(e0.x * e0.x + e0.y * e0.y + e0.z * e0.z);
                bool   phiOk = getRadialAngle(tvec, C, e0, e90, phi);//求径向角是否成功

                if (an > 0.99 && en > 0.99 && phiOk)
                {
                    // 3. 只接受三个已知层级
                    if (plate_id == "minus" ||
                        plate_id == "middle" ||
                        plate_id == "plus")
                    {
                        // 4. 保存观测数据
                        if (!mappingFixed)//初始时
                        {
                            AngularObservation obs;

                            obs.time = currentTime;
                            obs.phi = phi;
                            obs.position = pt;
                            obs.plate_id = plate_id;

                            observations.push_back(obs);
                            if (observations.size() > mappingWindow)
                                observations.erase(observations.begin());
                        }

                        // 5. 判断是否具备映射初始化条件
                        if (!mappingFixed && frame_id - lastMappingEvalFrame >= 120) {
                            lastMappingEvalFrame = frame_id;
                            // 统一用当前几何重新关联历史点，避免旧轴/旧圆心造成板号漂移。
                            for (auto& oldObs : observations) {
                                cv::Mat oldTvec = (cv::Mat_<double>(3, 1) << oldObs.position.x, oldObs.position.y, oldObs.position.z);
                                oldObs.plate_id = findPlate_id(oldTvec, C, axis);
                            }
                        }
                        if (!mappingFixed &&
                            frame_id - lastMappingEvalFrame == 0 &&
                            hasEnoughMappingData(observations))
                        {
                            cv::Point3f center1, axis1, center2, axis2;
                            std::size_t count1 = 0, count2 = 0;
                            double medianResidual1 = 0.0, medianResidual2 = 0.0;
                            bool valid1 = calculateMappingRMSE(
                                observations, C, axis, 1, rmse1, &count1, &center1, &axis1, &medianResidual1);

                            bool valid2 = calculateMappingRMSE(
                                observations, C, axis, -1, rmse2, &count2, &center2, &axis2, &medianResidual2);

                            if (valid1 && valid2)
                            {
                                if (rmse1 < rmse2 &&
                                    rmse1 <= 0.9 * rmse2)
                                {
                                    mappingChoice = 1;
                                    mappingFixed = true;
                                    stateCenter = C = center1;
                                    stateAxis = axis = axis1;
                                }
                                else if (rmse2 < rmse1 &&
                                    rmse2 <= 0.9 * rmse1)
                                {
                                    mappingChoice = -1;
                                    mappingFixed = true;
                                    stateCenter = C = center2;
                                    stateAxis = axis = axis2;
                                }

                                if (mappingFixed) {
                                    stateGeometryLocked = true;
                                    buildAxisFrame(axis, e0, e90);
                                    plate_id = findPlate_id(tvec, C, axis);
                                    phiOk = getRadialAngle(tvec, C, e0, e90, phi);
                                    std::cout << "phase mapping locked: " << mappingChoice
                                        << ", RMSE(+/-)=" << rmse1 << "/" << rmse2
                                        << " m, median residual(+/-)=" << medianResidual1 << "/" << medianResidual2
                                        << " m, observations=" << count1 << "/" << count2 << std::endl;
                                }

                                if (mappingFixed)
                                {
                                    // 映射确定后，重新初始化角速度数据
                                    previousRaw = 0.0;
                                    previousContinuous = 0.0;
                                    angleInitialized = false;

                                    omegaTimes.clear();
                                    omegaThetas.clear();
                                    angularFitValid = false;
                                }
                            }
                        }

                        // 6. 映射确定后，开始计算角速度
                        if (mappingFixed && phiOk &&
                            (plate_id == "minus" || plate_id == "middle" || plate_id == "plus"))
                        {
                            double theta;

                            if (getThetaFromPlateId(
                                phi, plate_id, mappingChoice, theta))
                            {
                                if (updateOmega(
                                    currentTime,
                                    theta,
                                    previousRaw,
                                    previousContinuous,
                                    angleInitialized,
                                    omegaTimes,
                                    omegaThetas,
                                    omega_axis,
                                    180,
                                    &fittedTheta))
                                {
                                    angularFitValid = true;
                                    omegaHistory.emplace_back(currentTime, omega_axis);
                                }
                            }
                        }
                    }
                }
            }
        }
        //标注区
        put_frame_id(frame1, frame_id, currentTime);
        put_axis(frame1, axis);
        put_circleCenter(frame1, C);
        put_plate_id(frame1, plate_id);
        // 显示距离滤波结果
        if (distanceFilterValid)
        {
            char distanceText[160];

            std::snprintf(
                distanceText,
                sizeof(distanceText),
                "Raw: %.3f m  Filtered: %.3f m",
                distance_raw,
                distance_filtered
            );

            putTextBg(
                frame1,
                distanceText,
                cv::Point(20, 182)
            );
        }
        else
        {
            putTextBg(
                frame1,
                "Distance: invalid",
                cv::Point(20, 182),
                0.6,
                cv::Scalar(0, 0, 255)
            );
        }
        //csv
        distanceCsv << frame_id << ',' << currentTime << ',' << plate_id << ','
                    << (distanceFilterValid ? 1 : 0) << ',';
        if (distanceFilterValid)
            distanceCsv << distance_raw << ',' << distance_filtered;
        else
            distanceCsv << ",";
        distanceCsv << '\n';
        if (angularFitValid) {
            // 没有新观测时，继续用最近窗口的直线模型预测到当前视频时刻。
            if (!omegaTimes.empty() && omegaTimes.size() == omegaThetas.size()) {
                double meanTime = 0.0, meanTheta = 0.0;
                for (std::size_t i = 0; i < omegaTimes.size(); ++i) {
                    meanTime += omegaTimes[i];
                    meanTheta += omegaThetas[i];
                }
                meanTime /= omegaTimes.size();
                meanTheta /= omegaThetas.size();
                fittedTheta = meanTheta + omega_axis * (currentTime - meanTime);
            }
            char fitText[160];
            std::snprintf(fitText, sizeof(fitText),
                "theta_fit: %.4f rad  omega: %.4f rad/s", fittedTheta, omega_axis);
            putTextBg(frame1, fitText, cv::Point(20, 150));
        }

        
        

        writer.write(frame1);
        cv::imshow("video", frame1);
        if (cv::waitKey(30) == 27)break;
        ++frame_id;
    }
    cap.release();
    distanceCsv.close();
    std::cout << "decoded_frames=" << frame_id << ", mapping_fixed=" << mappingFixed
        << ", mapping_observations=" << observations.size() << std::endl;
    if (!mappingFixed && !observations.empty()) {
        const bool enough = hasEnoughMappingData(observations);
        std::size_t n1 = 0, n2 = 0;
        const bool ok1 = calculateMappingRMSE(observations, C, axis, 1, rmse1, &n1);
        const bool ok2 = calculateMappingRMSE(observations, C, axis, -1, rmse2, &n2);
        std::cout << "final_mapping_check: enough_data=" << enough
            << ", RMSE(+/-)=" << (ok1 ? rmse1 : -1.0) << "/" << (ok2 ? rmse2 : -1.0)
            << " m, observations=" << n1 << "/" << n2 << std::endl;
        if (ok1 && ok2) {
            const double ratio = std::min(rmse1, rmse2) / std::max(rmse1, rmse2);
            std::cout << "best_to_worst_RMSE_ratio=" << ratio << " (must be <= 0.9)" << std::endl;
        }
    }
    if (!omegaHistory.empty()) {
        std::vector<double> allOmega;
        double duration = 0.0;
        for (const auto& sample : omegaHistory) { allOmega.push_back(sample.second); duration = std::max(duration, sample.first); }
        std::sort(allOmega.begin(), allOmega.end());
        const size_t lo = static_cast<size_t>(0.1 * (allOmega.size() - 1));
        const size_t hi = static_cast<size_t>(0.9 * (allOmega.size() - 1));
        std::cout << "omega_samples=" << omegaHistory.size() << ", p10=" << allOmega[lo]
            << ", median=" << allOmega[allOmega.size() / 2]
            << ", p90=" << allOmega[hi] << " rad/s" << std::endl;
        for (int second = 0; second <= static_cast<int>(duration); ++second) {
            std::vector<double> bin;
            for (const auto& sample : omegaHistory)
                if (sample.first >= second && sample.first < second + 1.0) bin.push_back(sample.second);
            if (bin.empty()) continue;
            std::sort(bin.begin(), bin.end());
            std::cout << "omega_1s[" << second << "]: n=" << bin.size()
                << ", median=" << bin[bin.size() / 2]
                << ", p10=" << bin[static_cast<size_t>(0.1 * (bin.size() - 1))]
                << ", p90=" << bin[static_cast<size_t>(0.9 * (bin.size() - 1))] << std::endl;
        }
    } else {
        std::cout << "omega_samples=0 (mapping was not initialized)" << std::endl;
    }
    // 输出 middle 板的原始距离与滤波距离曲线。
    if (!rawCurve[1].empty()) {
        const int width = 1000, height = 600, left = 80, right = 30, top = 40, bottom = 60;
        cv::Mat chart(height, width, CV_8UC3, cv::Scalar(255, 255, 255));
        double minY = rawCurve[1][0].y, maxY = minY;
        for (const auto& p : rawCurve[1]) { minY = std::min(minY, p.y); maxY = std::max(maxY, p.y); }
        for (const auto& p : filteredCurve[1]) { minY = std::min(minY, p.y); maxY = std::max(maxY, p.y); }
        double minX = rawCurve[1].front().x, maxX = rawCurve[1].back().x;
        if (maxX <= minX) maxX = minX + 1.0;
        if (maxY - minY < 1e-6) { minY -= 0.01; maxY += 0.01; }
        else { double pad = (maxY - minY) * 0.08; minY -= pad; maxY += pad; }
        auto pixel = [&](const cv::Point2d& p) {
            return cv::Point(cvRound(left + (p.x-minX)/(maxX-minX)*(width-left-right)),
                cvRound(height-bottom - (p.y-minY)/(maxY-minY)*(height-top-bottom)));
        };
        cv::line(chart, {left, top}, {left, height-bottom}, cv::Scalar(0,0,0), 1);
        cv::line(chart, {left, height-bottom}, {width-right, height-bottom}, cv::Scalar(0,0,0), 1);
        for (size_t i=1;i<rawCurve[1].size();++i) cv::line(chart,pixel(rawCurve[1][i-1]),pixel(rawCurve[1][i]),cv::Scalar(220,100,30),2);
        for (size_t i=1;i<filteredCurve[1].size();++i) cv::line(chart,pixel(filteredCurve[1][i-1]),pixel(filteredCurve[1][i]),cv::Scalar(30,30,220),2);
        cv::putText(chart,"Middle plate distance (m): raw orange, filtered red",{left,25},cv::FONT_HERSHEY_SIMPLEX,0.55,cv::Scalar(0,0,0),1);
        cv::imwrite("middle_distance_curve.png", chart);
    }
    writer.release();
    cv::destroyAllWindows();
    return 0;
}
