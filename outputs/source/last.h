#pragma once

#include <iostream>
#include <cstddef>
#include <string>
#include <vector>
#include <opencv2/opencv.hpp>
// 保存一帧的角度观测
struct AngularObservation
{
    double time;
    double phi;
    cv::Point3f position;
    std::string plate_id;
};

std::vector<std::vector<cv::Point>> Findcontours(cv::Mat image);

std::vector<cv::RotatedRect> detector(cv::Mat image, std::vector<std::vector<cv::Point>> contours);

std::vector<cv::Point2f> detectPoints(cv::Mat image, std::vector<cv::RotatedRect> light_bars);
std::vector<std::vector<cv::Point2f>> detectAllPoints(const std::vector<cv::RotatedRect>& light_bars);

bool passesReprojectionCheck(const std::vector<cv::Point3f>& objectPoints,
                             const std::vector<cv::Point2f>& imagePoints,
                             const cv::Mat& cameraMatrix, const cv::Mat& distCoeffs,
                             const cv::Mat& rvec, const cv::Mat& tvec);

void putTextBg(cv::Mat& img, const std::string& s, cv::Point org,
    double fs = 0.6,
    cv::Scalar color = cv::Scalar(0, 255, 0),
    int thick = 1, int pad = 4);

void put_frame_id(cv::Mat frame1, int frame_id, double currentTime);
cv::Point3f fitRotationAxis(std::vector<cv::Point3f>& pts);//找旋转轴
void put_axis(cv::Mat frame1, cv::Point3f axis);
void buildAxisFrame(const cv::Point3f& a, cv::Point3f& e0, cv::Point3f& e90);
//圆心并打印
cv::Point3f findCenter(std::vector<cv::Point3f>& points, double R,
    const cv::Point3f& pt, const cv::Point3f& axis);
void put_circleCenter(cv::Mat frame1, cv::Point3f circleCenter);
//层级并打印
std::string findPlate_id(cv::Mat tvec, cv::Point3f C, cv::Point3f axis);
void  put_plate_id(cv::Mat frame1, std::string plate_id);
//计算径向角
double dot3f(const cv::Point3f& a, const cv::Point3f& b);
bool getRadialAngle(
    const cv::Mat& tvec,
    const cv::Point3f& C,
    const cv::Point3f& e0,
    const cv::Point3f& e90,
    double& phi);
bool getThetaFromPlateId(
    double phi,
    const std::string& plate_id,
    int mappingChoice,
    double& theta);
bool unwrapAngle(
    double currentAngle,
    double& previousRaw,
    double& previousContinuous,
    bool& initialized);//保证数值连续
bool fitOmega(
    const std::vector<double>& times,
    const std::vector<double>& thetas,
    double& omega);
bool updateOmega(
    double currentTime,
    double currentTheta,
    double& previousRaw,
    double& previousContinuous,
    bool& angleInitialized,
    std::vector<double>& times,
    std::vector<double>& thetas,
    double& omega,
    int windowSize = 30,
    double* fittedTheta = nullptr);


// 判断初始化数据是否充足
bool hasEnoughMappingData(
    const std::vector<AngularObservation>& observations);

// 计算指定相位映射下的三维位置模型 RMSE
bool calculateMappingRMSE(
    const std::vector<AngularObservation>& observations,
    const cv::Point3f& center,
    const cv::Point3f& axis,
    int mappingChoice,
    double& rmse,
    std::size_t* observationCount = nullptr,
    cv::Point3f* fittedCenter = nullptr,
    cv::Point3f* fittedAxis = nullptr,
    double* medianPositionResidual = nullptr);
