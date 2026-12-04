#include "last.h"//轴的问题：先按照一个分量取负吧
#include <cmath>
#include <cstdio>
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
    // RMSE 映射判断
    std::vector<AngularObservation> observations;

    int mappingChoice = 0;  // 0 表示尚未确定
    bool mappingFixed = false;

    double rmse1 = 0.0;
    double rmse2 = 0.0;

    while (true) {
        cap >> frame;
        if (frame.empty()) break;
        currentTime = frame_id / fps;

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

                C = findCenter(points, R, pt, axis);

                plate_id = findPlate_id(tvec, C, axis);

                // 1. 建立旋转轴参考系（不重要）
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
                        }

                        // 5. 判断是否具备映射初始化条件
                        if (!mappingFixed &&
                            hasEnoughMappingData(observations))
                        {
                            bool valid1 = calculateMappingRMSE(
                                observations, C, axis, 1, rmse1);

                            bool valid2 = calculateMappingRMSE(
                                observations, C, axis, -1, rmse2);

                            if (valid1 && valid2)
                            {
                                if (rmse1 < rmse2 &&
                                    rmse1 <= 0.9 * rmse2)
                                {
                                    mappingChoice = 1;
                                    mappingFixed = true;
                                }
                                else if (rmse2 < rmse1 &&
                                    rmse2 <= 0.9 * rmse1)
                                {
                                    mappingChoice = -1;
                                    mappingFixed = true;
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
                        if (mappingFixed)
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
                                    30,
                                    &fittedTheta))
                                {
                                    angularFitValid = true;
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
    writer.release();
    cv::destroyAllWindows();
    return 0;
}
