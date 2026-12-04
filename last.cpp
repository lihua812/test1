#include "last.h"
#include<string>
#include <cmath>
#include<cstdio>
#include <algorithm>
#include <limits>//e0,e90是单位向量吗？
//0.得到处理的图
std::vector<std::vector<cv::Point>> Findcontours(cv::Mat image) {
    cv::Mat blurred, hsv, mask;
    cv::GaussianBlur(image, blurred, cv::Size(3, 3), 0);
    cv::cvtColor(blurred, hsv, cv::COLOR_BGR2HSV);

    const cv::Scalar lower(10, 140, 150);
    const cv::Scalar upper(40, 200, 255);
    cv::inRange(hsv, lower, upper, mask);


    cv::Mat kernel = cv::getStructuringElement(cv::MORPH_RECT, cv::Size(3, 3));
    cv::Mat opened;
    cv::morphologyEx(mask, opened, cv::MORPH_CLOSE, kernel);

    cv::Mat kernel2 = cv::getStructuringElement(cv::MORPH_ELLIPSE, cv::Size(5, 5));
    cv::Mat opened2;
    cv::morphologyEx(opened, opened2, cv::MORPH_DILATE, kernel2);

    std::vector<std::vector<cv::Point>> contours;
    cv::findContours(opened2, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);

    return contours;
}
//1.提取装甲板
std::vector<cv::RotatedRect> detector(cv::Mat image, std::vector<std::vector<cv::Point>>contours) {
    std::vector<cv::RotatedRect> light_bars;

    for (const auto& contour : contours) {
        double area = cv::contourArea(contour);
        if (area < 100) continue;

        cv::RotatedRect rotated = cv::minAreaRect(contour);



        if (rotated.size.width > rotated.size.height) {
            std::swap(rotated.size.width, rotated.size.height);
            rotated.angle += 90.0f;
        }

        const float bar_len = rotated.size.height;
        const float bar_w = rotated.size.width;


        if (bar_len < 10.0f) continue;
        if (bar_len / bar_w < 2.0f) continue;
        if (bar_w < 3.0f) continue;


        light_bars.push_back(rotated);
    }

    return light_bars;

}
//2.提取角点
std::vector<cv::Point2f> detectPoints(cv::Mat image, std::vector<cv::RotatedRect>light_bars) {
    std::vector<cv::Point2f>imagePoints;
    bool found = false;   // 标记是否已找到一组合法装甲板，保证 imagePoints 恰好 4 个点
    for (size_t i = 0; i < light_bars.size() && !found; ++i) {
        for (size_t j = i + 1; j < light_bars.size(); ++j) {
            //筛选装甲板灯条
            cv::RotatedRect bar1 = light_bars[i];
            cv::RotatedRect bar2 = light_bars[j];


            if (bar1.center.x > bar2.center.x) std::swap(bar1, bar2);

            float len1 = bar1.size.height;
            float len2 = bar2.size.height;
            float dx = std::abs(bar2.center.x - bar1.center.x);
            float dy = std::abs(bar2.center.y - bar1.center.y);



            const float avgLen = (len1 + len2) / 2.0f;


            if (dy > avgLen * 0.45f) continue;
            if (std::abs(len1 - len2) > avgLen * 0.6f) continue;
            if (dx < avgLen * 0.6f || dx > avgLen * 4.0f) continue;

            cv::Point2f pts1[4], pts2[4];
            bar1.points(pts1);
            bar2.points(pts2);

            std::vector<cv::Point2f> all_points;
            for (int k = 0; k < 4; k++) {
                all_points.push_back(pts1[k]);
                all_points.push_back(pts2[k]);
            }


            cv::RotatedRect armor_rect = cv::minAreaRect(all_points);
            //排序得到角点
            cv::Point2f armor_pts[4];
            armor_rect.points(armor_pts);

            cv::Point2f imagePoint1, imagePoint2, imagePoint3, imagePoint4;
            double sumx = 0, sumy = 0;

            for (int i = 0;i < 4;i++) {
                sumx += armor_pts[i].x;
                sumy += armor_pts[i].y;
            }
            double pointCenterx = sumx / 4;
            double pointCentery = sumy / 4;

            for (int i = 0;i < 4;i++) {
                if (armor_pts[i].x < pointCenterx && armor_pts[i].y < pointCentery) {
                    imagePoint1.x = armor_pts[i].x;
                    imagePoint1.y = armor_pts[i].y;
                }
                if (armor_pts[i].x > pointCenterx && armor_pts[i].y < pointCentery) {
                    imagePoint2.x = armor_pts[i].x;
                    imagePoint2.y = armor_pts[i].y;
                }
                if (armor_pts[i].x > pointCenterx && armor_pts[i].y > pointCentery) {
                    imagePoint3.x = armor_pts[i].x;
                    imagePoint3.y = armor_pts[i].y;
                }
                if (armor_pts[i].x < pointCenterx && armor_pts[i].y > pointCentery) {
                    imagePoint4.x = armor_pts[i].x;
                    imagePoint4.y = armor_pts[i].y;
                }

            }
            imagePoints.push_back(imagePoint1);
            imagePoints.push_back(imagePoint2);
            imagePoints.push_back(imagePoint3);
            imagePoints.push_back(imagePoint4);

            found = true;   // 一帧只取第一组合法装甲板，保证 imagePoints 恰为 4 个点
            break;          // 跳出内层循环；外层的 && !found 让外层也随之结束

        }
    }
    return imagePoints;
}
// 用四个角点的平均重投影误差筛选 PnP 位姿。
bool passesReprojectionCheck(const std::vector<cv::Point3f>& objectPoints,
                             const std::vector<cv::Point2f>& imagePoints,
                             const cv::Mat& cameraMatrix, const cv::Mat& distCoeffs,
                             const cv::Mat& rvec, const cv::Mat& tvec) {
    constexpr double maxMeanReprojectionErrorPx = 2.0;
    if (!cv::checkRange(rvec) || !cv::checkRange(tvec) || tvec.at<double>(2) <= 0.0)
        return false;

    std::vector<cv::Point2f> projected;
    cv::projectPoints(objectPoints, rvec, tvec, cameraMatrix, distCoeffs, projected);

    double totalErrorPx = 0.0;
    for (std::size_t i = 0; i < imagePoints.size(); ++i)
        totalErrorPx += cv::norm(projected[i] - imagePoints[i]);

    const double meanErrorPx = totalErrorPx / imagePoints.size();
    return std::isfinite(meanErrorPx) && meanErrorPx <= maxMeanReprojectionErrorPx;
}

//3.标注的一个简单函数
void putTextBg(cv::Mat& img, const std::string& s, cv::Point org,
    double fs,
    cv::Scalar color,
    int thick, int pad)
{
    int baseline = 0;
    cv::Size ts = cv::getTextSize(s, cv::FONT_HERSHEY_SIMPLEX, fs, thick, &baseline);//【此函数返回值为size.width,size.height,】
    //s文字，FONT  字体（不用管），fs字号缩放，thick字体线宽，基线到最底部笔画的距离
    cv::rectangle(img,
        cv::Point(org.x, org.y - ts.height - pad),//给定的org ，左上角
        cv::Point(org.x + ts.width + pad, org.y + baseline),//右上角
        cv::Scalar(0, 0, 0), cv::FILLED);
    cv::putText(img, s, cv::Point(org.x + pad / 2, org.y),
        cv::FONT_HERSHEY_SIMPLEX, fs, color, thick, cv::LINE_AA);
}

//4.1标注时间与帧数
void put_frame_id(cv::Mat frame1, int frame_id,double currentTime) {
    char buf[120];
    std::vector<std::string>lines;
    std::snprintf(buf, sizeof(buf), "frame_id:%d time:%lf s", frame_id, currentTime);
    lines.emplace_back(buf);


    int x0 = 20, y0 = 34;
    putTextBg(frame1, lines[0], cv::Point(x0, y0));

}

double dot3f(const cv::Point3f& a, const cv::Point3f& b)// 计算点积
{
    return a.x * b.x + a.y * b.y + a.z * b.z;
}

//6.求前哨战旋转轴后打印（方向问题）
cv::Point3f fitRotationAxis(std::vector<cv::Point3f>& pts) {
    if (pts.size() < 4) return cv::Point3f();

    cv::Mat samples(static_cast<int>(pts.size()), 3, CV_64F);
    for (int i = 0; i < samples.rows; ++i) {
        samples.at<double>(i, 0) = pts[static_cast<size_t>(i)].x;
        samples.at<double>(i, 1) = pts[static_cast<size_t>(i)].y;
        samples.at<double>(i, 2) = pts[static_cast<size_t>(i)].z;
    }

    cv::PCA pca(samples, cv::Mat(), cv::PCA::DATA_AS_ROW);
    if (pca.eigenvectors.rows < 3 || pca.eigenvalues.total() < 3)
        return cv::Point3f();

    // 最小特征值对应的特征向量是旋转轴方向。
    const double radialVariance = pca.eigenvalues.at<double>(1);
    if (!std::isfinite(radialVariance) || radialVariance < 1e-8)
        return cv::Point3f();

    cv::Point3f axis(
        static_cast<float>(pca.eigenvectors.at<double>(2, 0)),
        static_cast<float>(pca.eigenvectors.at<double>(2, 1)),
        static_cast<float>(pca.eigenvectors.at<double>(2, 2)));
    const double length = std::sqrt(dot3f(axis, axis));
    if (!std::isfinite(length) || length < 1e-9)
        return cv::Point3f();
    axis.x = static_cast<float>(axis.x / length);
    axis.y = static_cast<float>(axis.y / length);
    axis.z = static_cast<float>(axis.z / length);

    // 确定方向
    double first = 0.0;
    if (std::abs(axis.y) > 1e-6) first = axis.y;
    else if (std::abs(axis.x) > 1e-6) first = axis.x;
    else if (std::abs(axis.z) > 1e-6) first = axis.z;
    if (first > 0.0) {
        axis.x = -axis.x;
        axis.y = -axis.y;
        axis.z = -axis.z;
    }
    return axis;
}
void put_axis(cv::Mat frame1, cv::Point3f axis) {
    char buf[120];
    std::vector<std::string>lines;
    
    std::snprintf(buf, sizeof(buf), "axis.x:%lf axis.y:%lf axis.z:%lf", axis.x, axis.y, axis.z);
    lines.emplace_back(buf);


    int x0 = 20, y0 = 58;
    putTextBg(frame1, lines[0], cv::Point(x0, y0));

}
//7.建立零角参考系：把相机正X方向投影到垂直于轴的平面
void buildAxisFrame(const cv::Point3f& a, cv::Point3f& e0, cv::Point3f& e90) {
    // 把参考方向投影到垂直于 a 的平面：e0 = u - (u·a)a
    // 数学上等价于去掉 u 沿 a 的分量，剩下的就是平面内分量，天然垂直于 a
    cv::Point3f ex(1, 0, 0);
    double d = ex.x * a.x + ex.y * a.y + ex.z * a.z;
    cv::Point3f proj(ex.x - d * a.x, ex.y - d * a.y, ex.z - d * a.z);
    double len = std::sqrt(proj.x * proj.x + proj.y * proj.y + proj.z * proj.z);

    // 正X方向与轴几乎平行时投影退化，改用正Z方向；相机不可能同时平行于 X 和 Z
    if (len < 1e-6) {
        cv::Point3f ez(0, 0, 1);
        d = ez.x * a.x + ez.y * a.y + ez.z * a.z;
        proj = cv::Point3f(ez.x - d * a.x, ez.y - d * a.y, ez.z - d * a.z);
        len = std::sqrt(proj.x * proj.x + proj.y * proj.y + proj.z * proj.z);
    }

    // 两个参考方向都退化说明传入的轴为零向量，输出零向量由调用方判断
    if (len < 1e-6) {
        e0 = cv::Point3f();
        e90 = cv::Point3f();
        return;
    }

    e0 = cv::Point3f(proj.x / len, proj.y / len, proj.z / len);

    // e90 = a × e0：a 与 e0 均为单位向量且互相垂直，叉乘结果自动是单位向量
    // 方向由右手定则确定，即「从 e0 转向 e90」为绕 a 的正向
    e90 = cv::Point3f(
        a.y * e0.z - a.z * e0.y,
        a.z * e0.x - a.x * e0.z,
        a.x * e0.y - a.y * e0.x
    );
}
// 给投影到旋转平面的点拟合一个圆，返回圆心在平面内的两个坐标。
static cv::Point2d fitCircleCenter2D(const std::vector<cv::Point2d>& points, double radius)
{
    // 圆方程展开后为 2*x*cx + 2*y*cy + k = x*x + y*y。
    // 把所有点的方程交给 cv::solve，先得到圆心的初始估计。
    cv::Mat equations(static_cast<int>(points.size()), 3, CV_64F);
    cv::Mat values(static_cast<int>(points.size()), 1, CV_64F);
    double centerX = 0.0, centerY = 0.0;
    for (int i = 0; i < equations.rows; ++i) {
        const auto& point = points[static_cast<std::size_t>(i)];
        equations.at<double>(i, 0) = 2.0 * point.x;
        equations.at<double>(i, 1) = 2.0 * point.y;
        equations.at<double>(i, 2) = 1.0;
        values.at<double>(i, 0) = point.x * point.x + point.y * point.y;
        centerX += point.x;
        centerY += point.y;
    }
    // 点数不足或方程无法求解时，用平均位置作为初值。
    centerX /= points.size();
    centerY /= points.size();
    // 学习笔记（旧行号）：我能直接求，我为什么还要344，345行呢
    // 上面的平均值是备用结果，求解成功时才用拟合圆心覆盖它。
    cv::Mat solution; // 解方程
    if (points.size() >= 3 && cv::solve(equations, values, solution, cv::DECOMP_SVD) &&
        solution.total() >= 2 && std::isfinite(solution.at<double>(0, 0)) &&
        std::isfinite(solution.at<double>(1, 0))) {
        centerX = solution.at<double>(0, 0);
        centerY = solution.at<double>(1, 0);
    }
    // 学习笔记：改善圆心 R>0.0需要吗
    // 本题半径为 0.275 m；这个判断也让传入无效半径时能返回初始估计。
    if (!(radius > 0.0) || points.size() < 3)
        return cv::Point2d(centerX, centerY);

    // 已知半径 radius，再移动圆心，让“点到圆心的距离”尽量接近 radius。
    // 以下是两个未知量的加权最小二乘迭代，最多调整 20 次。
    for (int iteration = 0; iteration < 20; ++iteration) {
        double sumXX = 0.0, sumXY = 0.0, sumYY = 0.0;
        double sumErrorX = 0.0, sumErrorY = 0.0;
        for (const auto& point : points) {
            const double dx = centerX - point.x;
            const double dy = centerY - point.y;
            const double distance = std::sqrt(dx * dx + dy * dy);
            if (distance < 1e-9) continue;
            const double error = distance - radius;
            // 偏离圆周超过 3 cm 的点降低权重，减小异常点对圆心的影响。
            const double weight = std::abs(error) <= 0.03 ? 1.0 : 0.03 / std::abs(error);
            const double slopeX = dx / distance;
            const double slopeY = dy / distance;
            sumXX += weight * slopeX * slopeX;
            sumXY += weight * slopeX * slopeY;
            sumYY += weight * slopeY * slopeY;
            sumErrorX += weight * slopeX * error;
            sumErrorY += weight * slopeY * error;
        }
        // 求解两个方程，得到本次圆心应移动的 stepX、stepY。
        // sumXX*stepX + sumXY*stepY = -sumErrorX
        // sumXY*stepX + sumYY*stepY = -sumErrorY
        const double determinant = sumXX * sumYY - sumXY * sumXY;
        if (std::abs(determinant) < 1e-12) break;
        const double stepX = (-sumYY * sumErrorX + sumXY * sumErrorY) / determinant;
        const double stepY = (sumXY * sumErrorX - sumXX * sumErrorY) / determinant;
        centerX += stepX;
        centerY += stepY;
        if (stepX * stepX + stepY * stepY < 1e-14) break;
    }
    return cv::Point2d(centerX, centerY);
}

// 拟合中间层沿旋转轴的位置。三块板相对中间层的偏移为 -0.102、0、+0.102 m。
static double fitMiddleLayerPosition(const std::vector<double>& axialPositions)
{
    const double layerOffsets[3] = { -0.102, 0.0, 0.102 };
    std::vector<double> sortedPositions = axialPositions;
    std::sort(sortedPositions.begin(), sortedPositions.end());
    const double medianPosition = sortedPositions[sortedPositions.size() / 2];
    double centerPosition = medianPosition;
    double bestCost = std::numeric_limits<double>::infinity();

    // 假设一个点来自某一层，则“该点的位置 - 该层偏移”就是中间层的候选位置。
    // 逐个尝试这些候选，选出让所有点最接近三个层级的那个。
    for (double position : axialPositions) {
        for (double layerOffset : layerOffsets) {
            const double candidate = position - layerOffset;
            double cost = 0.0;
            for (double observed : axialPositions) {
                const double relativePosition = observed - candidate;
                double nearestError = relativePosition;
                for (double offset : layerOffsets) {
                    if (std::abs(relativePosition - offset) < std::abs(nearestError))
                        nearestError = relativePosition - offset;
                }
                // 误差超过 1.5 cm 时，让代价缓慢增长，减小异常点的影响。
                const double error = std::abs(nearestError);
                cost += error <= 0.015 ? error * error : 0.015 * (2.0 * error - 0.015);
            }
            // 只看到一层时可能有多个等价结果，优先选靠近中位位置的结果。
            cost += 1e-10 * std::abs(candidate - medianPosition);
            if (cost < bestCost) {
                bestCost = cost;
                centerPosition = candidate;
            }
        }
    }

    // 根据当前中间层位置给每个点分层，减去层级偏移后取平均，再更新位置。
    for (int iteration = 0; iteration < 10; ++iteration) {
        double sum = 0.0;
        for (double observed : axialPositions) {
            double bestOffset = layerOffsets[0];
            double bestError = std::abs(observed - centerPosition - bestOffset);
            for (int i = 1; i < 3; ++i) {
                const double error = std::abs(observed - centerPosition - layerOffsets[i]);
                if (error < bestError) {
                    bestError = error;
                    bestOffset = layerOffsets[i];
                }
            }
            sum += observed - bestOffset;
        }
        const double updated = sum / axialPositions.size();
        if (std::abs(updated - centerPosition) < 1e-8) break;
        centerPosition = updated;
    }
    return centerPosition;
}

// 圆心由两部分确定：旋转平面内的圆心坐标，以及中间层沿轴的位置。
cv::Point3f findCenter(std::vector<cv::Point3f>& points, double R,
    const cv::Point3f& pt, const cv::Point3f& axis)
{
    // 1. 保存本帧的三维点。旋转轴尚未求出时，暂时返回这些点的平均位置。
    points.push_back(pt);
    const double axisLength = std::sqrt(dot3f(axis, axis));
    if (!std::isfinite(axisLength) || axisLength < 1e-6) {
        cv::Point3f mean;
        for (const auto& point : points) mean += point;
        return mean * (1.0f / static_cast<float>(points.size()));
    }

    // 2. 建立三个单位方向。e0、e90 在旋转平面内，axisUnit 沿旋转轴。
    const cv::Point3f axisUnit(
        static_cast<float>(axis.x / axisLength),
        static_cast<float>(axis.y / axisLength),
        static_cast<float>(axis.z / axisLength));
    cv::Point3f e0, e90;
    buildAxisFrame(axisUnit, e0, e90);
    if (std::sqrt(dot3f(e0, e0)) < 1e-6 || std::sqrt(dot3f(e90, e90)) < 1e-6)
        return points.back();

    // 坐标系转换：点积得到三维点在这三个方向上的坐标。
    std::vector<cv::Point2d> planePoints;
    std::vector<double> axialPositions;
    planePoints.reserve(points.size());
    axialPositions.reserve(points.size());
    for (const auto& point : points) {
        const double x = dot3f(point, e0);
        const double y = dot3f(point, e90);
        const double height = dot3f(point, axisUnit);
        if (std::isfinite(x) && std::isfinite(y) && std::isfinite(height)) {
            planePoints.emplace_back(x, y);
            axialPositions.push_back(height);
        }
    }
    if (planePoints.empty()) return points.back();

    // 3. 平面内拟合圆心，轴向拟合中间层位置。
    const cv::Point2d center2D = fitCircleCenter2D(planePoints, R);
    const double centerHeight = fitMiddleLayerPosition(axialPositions);

    // 4. 把三个方向上的坐标还原成相机坐标系中的三维圆心。
    return cv::Point3f(
        static_cast<float>(center2D.x * e0.x + center2D.y * e90.x + centerHeight * axisUnit.x),
        static_cast<float>(center2D.x * e0.y + center2D.y * e90.y + centerHeight * axisUnit.y),
        static_cast<float>(center2D.x * e0.z + center2D.y * e90.z + centerHeight * axisUnit.z));
}

void put_circleCenter(cv::Mat frame1, cv::Point3f C) {
    char buf[120];
    std::vector<std::string>lines;
    std::snprintf(buf, sizeof(buf), "Cx:%lf Cy:%lf Cz:%lf",C.x, C.y, C.z);
    lines.emplace_back(buf);
    int x0 = 20, y0 = 86;
    putTextBg(frame1, lines[0], cv::Point(x0, y0));

}
//9.求a的投影并分层打印
std::string findPlate_id(cv::Mat tvec, cv::Point3f C, cv::Point3f axis) {
    cv::Point3f sub;
    double a;
    sub.x = tvec.at<double>(0) - C.x;
    sub.y = tvec.at<double>(1) - C.y;
    sub.z = tvec.at<double>(2) - C.z;
    a = sub.x * axis.x + sub.y * axis.y + sub.z * axis.z;
    //依据投影a区分层级
    if (abs(a + 0.102) < abs(a) && abs(a + 0.102) < abs(a - 0.102))return  "minus";
    else if (abs(a) < abs(a + 0.102) && abs(a) < abs(a - 0.102))return "middle";
    else if (abs(a - 0.102) < abs(a + 0.102) && abs(a - 0.102) < abs(a))return "plus";
    else  return  "unknown";
}
void  put_plate_id(cv::Mat frame1, std::string plate_id) {
    char buf[120];
    std::vector<std::string>lines;
    std::snprintf(buf, sizeof(buf), "plate_id:%s", plate_id.c_str());
    lines.emplace_back(buf);
    int x0 = 20, y0 = 118;
    putTextBg(frame1, lines[0], cv::Point(x0, y0));
}

//---------------------求角速度------------------------//
// 根据 PnP 的 tvec 计算径向角 phi
bool getRadialAngle(
    const cv::Mat& tvec,
    const cv::Point3f& C,
    const cv::Point3f& e0,
    const cv::Point3f& e90,
    double& phi)
{
    
    if (tvec.empty() || tvec.total() != 3 || tvec.channels() != 1)
        return false;
    cv::Mat tvec64;
    tvec.convertTo(tvec64, CV_64F);
    cv::Mat t = tvec64.reshape(1, 1);
    double tx = t.at<double>(0, 0);
    double ty = t.at<double>(0, 1);
    double tz = t.at<double>(0, 2);

    // 4. 计算相对旋转中心的位置
    cv::Point3f v(
        tx - C.x,
        ty - C.y,
        tz - C.z
    );

    // 5. 计算投影
    double x = dot3f(v, e0);
    double y = dot3f(v, e90);

    
    if (!std::isfinite(x) || !std::isfinite(y))
        return false;
    if (x * x + y * y < 1e-12)
        return false;

    // 7. 计算径向角
    phi = std::atan2(y, x);

    return true;
}

// 根据 plate_id 修正相位，得到统一旋转角
bool getThetaFromPlateId(
    double phi,
    const std::string& plate_id,
    int mappingChoice,
    double& theta)
{
    const double PI = std::acos(-1.0);

    // 检查映射选择
    if (mappingChoice != 1 && mappingChoice != -1)
        return false;

    double delta = 0.0;

    if (plate_id == "middle")
    {
        delta = 0.0;
    }
    else if (plate_id == "minus")
    {
        delta = mappingChoice * 2.0 * PI / 3.0;
    }
    else if (plate_id == "plus")
    {
        delta = -mappingChoice * 2.0 * PI / 3.0;
    }
    else
    {
        return false;
    }

    // 统一转换到中间层级
    theta = phi - delta;

    return true;
}
bool unwrapAngle(
    double currentAngle,
    double& previousRaw,
    double& previousContinuous,
    bool& initialized)
{
    const double PI = std::acos(-1.0);
    const double TWO_PI = 2.0 * PI;

    // 检查角度是否合法
    if (!std::isfinite(currentAngle))
        return false;

    // 第一次获取角度
    if (!initialized)
    {
        previousRaw = currentAngle;
        previousContinuous = currentAngle;
        initialized = true;
        return true;
    }

    // 计算当前角度与上一次原始角度的差
    double diff = currentAngle - previousRaw;

    // 将角度差限制在 [-PI, PI]
    while (diff >= PI)
        diff -= TWO_PI;

    while (diff < -PI)
        diff += TWO_PI;

    // 更新连续角度
    previousContinuous += diff;

    // 保存当前原始角度
    previousRaw = currentAngle;

    return true;
}
// 判断是否满足映射初始化条件 时间 转角 帧数
bool hasEnoughMappingData(
    const std::vector<AngularObservation>& observations)
{
    const double PI = std::acos(-1.0);
    int count[3] = { 0, 0, 0 };
    double previousRaw[3] = { 0, 0, 0 };
    double previousContinuous[3] = { 0, 0, 0 };
    bool initialized[3] = { false, false, false };
    double minAngle[3] = { 1e100, 1e100, 1e100 };
    double maxAngle[3] = { -1e100, -1e100, -1e100 };

    double minTime = 1e100;
    double maxTime = -1e100;

    for (const auto& obs : observations)
    {
        int index = -1;
        //利用数组进行对应
        if (obs.plate_id == "minus") index = 0;
        else if (obs.plate_id == "middle") index = 1;
        else if (obs.plate_id == "plus") index = 2;

        if (index < 0) continue;

        if (!unwrapAngle(
            obs.phi,
            previousRaw[index],
            previousContinuous[index],
            initialized[index]))
            continue;

        double continuous = previousContinuous[index];

        count[index]++;

        minAngle[index] = std::min(minAngle[index], continuous);
        maxAngle[index] = std::max(maxAngle[index], continuous);

        minTime = std::min(minTime, obs.time);
        maxTime = std::max(maxTime, obs.time);
    }

    for (int i = 0; i < 3; i++)
    {
        if (count[i] < 10)
            return false;

        if (maxAngle[i] - minAngle[i] < PI / 2.0)
            return false;
    }

    if (maxTime - minTime < 0.5)
        return false;

    return true;
}



// 计算某一种映射下的位置模型 RMSE。
bool calculateMappingRMSE(
    const std::vector<AngularObservation>& observations,
    const cv::Point3f& center,
    const cv::Point3f& axis,
    int mappingChoice,
    double& rmse,
    std::size_t* observationCount)
{
    if (observations.size() < 2)
        return false;

    cv::Point3f normalizedAxis = axis;
    const double axisLength = std::sqrt(dot3f(normalizedAxis, normalizedAxis));
    if (!std::isfinite(axisLength) || axisLength < 1e-9)
        return false;
    normalizedAxis.x = static_cast<float>(normalizedAxis.x / axisLength);
    normalizedAxis.y = static_cast<float>(normalizedAxis.y / axisLength);
    normalizedAxis.z = static_cast<float>(normalizedAxis.z / axisLength);
    cv::Point3f e0, e90;
    buildAxisFrame(normalizedAxis, e0, e90);

    std::vector<double> times;
    std::vector<double> thetas;
    std::vector<const AngularObservation*> used;

    double previousRaw = 0.0;
    double previousContinuous = 0.0;
    bool initialized = false;

    // 1. 用本次圆心和轴重算径向角，再按候选映射统一到 middle 相位。
    for (const auto& obs : observations)
    {
        const cv::Point3f radial(
            obs.position.x - center.x,
            obs.position.y - center.y,
            obs.position.z - center.z);
        const double x = dot3f(radial, e0);
        const double y = dot3f(radial, e90);
        if (!std::isfinite(x) || !std::isfinite(y) || x * x + y * y < 1e-12)
            continue;
        const double phi = std::atan2(y, x);

        double theta;

        if (!getThetaFromPlateId(
            phi,
            obs.plate_id,
            mappingChoice,
            theta))
            continue;

        if (!unwrapAngle(
            theta,
            previousRaw,
            previousContinuous,
            initialized))
            continue;

        times.push_back(obs.time);
        thetas.push_back(previousContinuous);
        used.push_back(&obs);
    }

    if (times.size() < 2 || used.size() != times.size())
        return false;

    // 2. theta(t) = theta0 + omega * (t - t0) 的最小二乘拟合。
    double omega = 0.0;
    if (!fitOmega(times, thetas, omega))
        return false;

    // 3. 以窗口首时刻作为 t0，求 theta0。
    double meanTime = 0.0;
    double meanTheta = 0.0;

    for (size_t i = 0; i < times.size(); i++)
    {
        meanTime += times[i];
        meanTheta += thetas[i];
    }

    meanTime /= times.size();
    meanTheta /= thetas.size();

    const double t0 = times.front();
    const double theta0 = meanTheta - omega * (meanTime - t0);

    // 4. 按题目三维模型预测每个候选的中心位置并计算位置 RMSE。
    const double pi = std::acos(-1.0);
    double sumSquaredPositionError = 0.0;

    for (size_t i = 0; i < times.size(); i++)
    {
        const auto& obs = *used[i];
        const double predictedTheta = theta0 + omega * (times[i] - t0);
        double delta = 0.0;
        if (obs.plate_id == "minus") delta = mappingChoice * 2.0 * pi / 3.0;
        else if (obs.plate_id == "plus") delta = -mappingChoice * 2.0 * pi / 3.0;
        else if (obs.plate_id != "middle") continue;

        const double angle = predictedTheta + delta;
        const double h = obs.plate_id == "minus" ? -0.102
            : (obs.plate_id == "plus" ? 0.102 : 0.0);
        const cv::Point3f predictedPosition(
            static_cast<float>(center.x + h * normalizedAxis.x + 0.275 *
                (e0.x * std::cos(angle) + e90.x * std::sin(angle))),
            static_cast<float>(center.y + h * normalizedAxis.y + 0.275 *
                (e0.y * std::cos(angle) + e90.y * std::sin(angle))),
            static_cast<float>(center.z + h * normalizedAxis.z + 0.275 *
                (e0.z * std::cos(angle) + e90.z * std::sin(angle))));
        const double dx = obs.position.x - predictedPosition.x;
        const double dy = obs.position.y - predictedPosition.y;
        const double dz = obs.position.z - predictedPosition.z;
        sumSquaredPositionError += dx * dx + dy * dy + dz * dz;

    }

    rmse = std::sqrt(sumSquaredPositionError / times.size());
    if (observationCount) *observationCount = times.size();
    return std::isfinite(rmse);
}
//最小二乘求角速度
bool fitOmega(
    const std::vector<double>& times,
    const std::vector<double>& thetas,
    double& omega)
{
    if (times.size() < 2 || times.size() != thetas.size())
        return false;

    const size_t N = times.size();

    double meanT = 0.0;
    double meanTheta = 0.0;

    for (size_t i = 0; i < N; i++)
    {
        if (!std::isfinite(times[i]) || !std::isfinite(thetas[i]))
            return false;
        meanT += times[i];
        meanTheta += thetas[i];
    }

    meanT /= N;
    meanTheta /= N;
    double numerator = 0.0;
    double denominator = 0.0;

    for (size_t i = 0; i < N; i++)
    {
        numerator += (times[i] - meanT)
            * (thetas[i] - meanTheta);

        denominator += (times[i] - meanT)
            * (times[i] - meanT);
    }
    if (denominator < 1e-12)
        return false;
    omega = numerator / denominator;
    return std::isfinite(omega);
}
// 更新角速度：展开角度 + 保存数据 + 最小二乘拟合
bool updateOmega(
    double currentTime,
    double currentTheta,
    double& previousRaw,
    double& previousContinuous,
    bool& angleInitialized,
    std::vector<double>& times,
    std::vector<double>& thetas,
    double& omega,
    int windowSize,
    double* fittedTheta)
{
    // 1. 检查输入
    if (!std::isfinite(currentTime) ||
        !std::isfinite(currentTheta) ||
        windowSize < 2)
        return false;

    // 时间戳必须严格递增，避免重复帧或乱序帧污染回归窗口。
    if (!times.empty() && currentTime <= times.back())
        return false;

    // 2. 展开角度，避免 +PI 和 -PI 跳变
    if (!unwrapAngle(
        currentTheta,
        previousRaw,
        previousContinuous,
        angleInitialized))
        return false;

    // 3. 保存当前时间和连续角度
    times.push_back(currentTime);
    thetas.push_back(previousContinuous);

    // 4. 只保留最近 windowSize 个数据
    while (times.size() > windowSize) {
        times.erase(times.begin());
        thetas.erase(thetas.begin());
    }

    // 5. 数据不足，暂时无法拟合
    if (times.size() < 2)
        return false;

    // 6. 最小二乘计算角速度，并可返回本帧时刻的拟合角。
    if (!fitOmega(times, thetas, omega))
        return false;
    if (fittedTheta) {
        double meanTime = 0.0;
        double meanTheta = 0.0;
        for (size_t i = 0; i < times.size(); ++i) {
            meanTime += times[i];
            meanTheta += thetas[i];
        }
        meanTime /= times.size();
        meanTheta /= thetas.size();
        *fittedTheta = meanTheta + omega * (currentTime - meanTime);
    }
    return true;
}
