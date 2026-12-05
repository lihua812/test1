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

// Enumerate every plausible light-bar pair. The caller assigns candidate_id after
// sorting by the arithmetic center, so contour discovery order is not observable.
std::vector<std::vector<cv::Point2f>> detectAllPoints(const std::vector<cv::RotatedRect>& light_bars) {
    std::vector<std::vector<cv::Point2f>> result;
    for (size_t i = 0; i < light_bars.size(); ++i) {
        for (size_t j = i + 1; j < light_bars.size(); ++j) {
            cv::RotatedRect left = light_bars[i], right = light_bars[j];
            if (left.center.x > right.center.x) std::swap(left, right);
            const float length = (left.size.height + right.size.height) * 0.5f;
            const float dx = std::abs(right.center.x - left.center.x);
            const float dy = std::abs(right.center.y - left.center.y);
            if (dy > length * 0.45f ||
                std::abs(left.size.height - right.size.height) > length * 0.6f ||
                dx < length * 0.6f || dx > length * 4.0f) continue;
            cv::Point2f a[4], b[4];
            left.points(a); right.points(b);
            std::vector<cv::Point2f> eight;
            for (int k = 0; k < 4; ++k) { eight.push_back(a[k]); eight.push_back(b[k]); }
            cv::Point2f corners[4];
            cv::minAreaRect(eight).points(corners);
            std::sort(corners, corners + 4, [](const cv::Point2f& p, const cv::Point2f& q) {
                return p.y == q.y ? p.x < q.x : p.y < q.y;
            });
            if (corners[0].x > corners[1].x) std::swap(corners[0], corners[1]);
            if (corners[2].x > corners[3].x) std::swap(corners[2], corners[3]);
            result.push_back({corners[0], corners[1], corners[3], corners[2]});
        }
    }
    std::stable_sort(result.begin(), result.end(), [](const auto& a, const auto& b) {
        const cv::Point2f ca = (a[0] + a[1] + a[2] + a[3]) * 0.25f;
        const cv::Point2f cb = (b[0] + b[1] + b[2] + b[3]) * 0.25f;
        return ca.x == cb.x ? ca.y < cb.y : ca.x < cb.x;
    });
    return result;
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
    
    cv::Point3f ex(1, 0, 0);
    double d = ex.x * a.x + ex.y * a.y + ex.z * a.z;
    cv::Point3f proj(ex.x - d * a.x, ex.y - d * a.y, ex.z - d * a.z);
    double len = std::sqrt(proj.x * proj.x + proj.y * proj.y + proj.z * proj.z);

   
    if (len < 1e-6) {
        cv::Point3f ez(0, 0, 1);
        d = ez.x * a.x + ez.y * a.y + ez.z * a.z;
        proj = cv::Point3f(ez.x - d * a.x, ez.y - d * a.y, ez.z - d * a.z);
        len = std::sqrt(proj.x * proj.x + proj.y * proj.y + proj.z * proj.z);
    }

    
    if (len < 1e-6) {
        e0 = cv::Point3f();
        e90 = cv::Point3f();
        return;
    }

    e0 = cv::Point3f(proj.x / len, proj.y / len, proj.z / len);

    // e90 = a × e0
    e90 = cv::Point3f(
        a.y * e0.z - a.z * e0.y,
        a.z * e0.x - a.x * e0.z,
        a.x * e0.y - a.y * e0.x
    );
}

static cv::Point2d fitCircleCenter2D(const std::vector<cv::Point2d>& points, double R)
{
    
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
    
    centerX /= points.size();
    centerY /= points.size();
    
    cv::Mat solution; // 解方程
    if (points.size() >= 3 && cv::solve(equations, values, solution, cv::DECOMP_SVD) &&
        solution.total() >= 2 && std::isfinite(solution.at<double>(0, 0)) &&
        std::isfinite(solution.at<double>(1, 0))) {
        centerX = solution.at<double>(0, 0);
        centerY = solution.at<double>(1, 0);
    }
    
    if (!(R > 0.0) || points.size() < 3)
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
            const double error = distance - R;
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
   
    points.push_back(pt);
    const double axisLength = std::sqrt(dot3f(axis, axis));
    if (!std::isfinite(axisLength) || axisLength < 1e-6) {
        cv::Point3f mean;
        for (const auto& point : points) mean += point;
        return mean * (1.0f / static_cast<float>(points.size()));
    }

    
    const cv::Point3f axisUnit(
        static_cast<float>(axis.x / axisLength),
        static_cast<float>(axis.y / axisLength),
        static_cast<float>(axis.z / axisLength));
    cv::Point3f e0, e90;
    buildAxisFrame(axisUnit, e0, e90);
    if (std::sqrt(dot3f(e0, e0)) < 1e-6 || std::sqrt(dot3f(e90, e90)) < 1e-6)
        return points.back();

    // 坐标系转换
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
    const double errors[3] = { std::abs(a + 0.102), std::abs(a), std::abs(a - 0.102) };
    const int best = static_cast<int>(std::min_element(errors, errors + 3) - errors);
    // 不把偏离所有已知层级过远的点硬塞进某一板号。
    if (errors[best] > 0.05) return "unknown";
    return best == 0 ? "minus" : (best == 1 ? "middle" : "plus");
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
    std::size_t* observationCount,
    cv::Point3f* fittedCenter,
    cv::Point3f* fittedAxis,
    double* medianPositionResidual)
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

    std::vector<double> times, thetas;
    std::vector<const AngularObservation*> used;
    double previousRaw = 0.0, previousContinuous = 0.0;
    bool initialized = false;
    const double hByPlate[3] = { -0.102, 0.0, 0.102 };
    auto layerIndex = [](const std::string& id) { return id == "minus" ? 0 : (id == "middle" ? 1 : (id == "plus" ? 2 : -1)); };
    auto phaseDelta = [mappingChoice](int layer) {
        const double d = mappingChoice * 2.0 * std::acos(-1.0) / 3.0;
        return layer == 0 ? d : (layer == 2 ? -d : 0.0);
    };

    // 用候选相位映射生成初始角序列，得到联合优化的 theta0、omega 初值。
    for (const auto& obs : observations)
    {
        const int layer = layerIndex(obs.plate_id);
        if (layer < 0) continue;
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

        theta = phi - phaseDelta(layer);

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

    // 初始 theta(t) = theta0 + omega * (t - t0) 线性拟合。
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

    // 联合优化 C(3)、轴的两个切向自由度、theta0、omega，共 7 个自由度。
    cv::Vec3d optC(center.x, center.y, center.z);
    cv::Vec3d optA(normalizedAxis.x, normalizedAxis.y, normalizedAxis.z);
    double optTheta = theta0, optOmega = omega;
    auto makeBasis = [](const cv::Vec3d& input, cv::Vec3d& a, cv::Vec3d& x, cv::Vec3d& y) {
        a = input * (1.0 / std::max(1e-12, cv::norm(input)));
        x = cv::Vec3d(1, 0, 0) - a * a[0];
        if (cv::norm(x) < 1e-6) x = cv::Vec3d(0, 0, 1) - a * a[2];
        x *= 1.0 / std::max(1e-12, cv::norm(x));
        y = a.cross(x); y *= 1.0 / std::max(1e-12, cv::norm(y));
    };
    auto predict = [&](const cv::Vec3d& c, const cv::Vec3d& axisValue, double thetaValue, double omegaValue, size_t k) {
        cv::Vec3d a, x, y; makeBasis(axisValue, a, x, y);
        const int li = layerIndex(used[k]->plate_id);
        const double angle = thetaValue + omegaValue * (times[k] - t0) + phaseDelta(li);
        return c + hByPlate[li] * a + 0.275 * (x * std::cos(angle) + y * std::sin(angle));
    };
    auto cost = [&](const cv::Vec3d& c, const cv::Vec3d& axisValue, double thetaValue, double omegaValue) {
        double total = 0.0;
        for (size_t k = 0; k < used.size(); ++k) {
            const cv::Vec3d p(used[k]->position.x, used[k]->position.y, used[k]->position.z);
            const cv::Vec3d r = predict(c, axisValue, thetaValue, omegaValue, k) - p;
            total += r.dot(r);
        }
        return total;
    };
    cv::Vec3d b1(1, 0, 0), b2;
    double currentCost = cost(optC, optA, optTheta, optOmega), lambda = 1e-3;
    const double step[7] = { 1e-5, 1e-5, 1e-5, 1e-5, 1e-5, 1e-5, 1e-6 };
    for (int iteration = 0; iteration < 20; ++iteration) {
        b1 = cv::Vec3d(1, 0, 0) - optA * optA[0];
        if (cv::norm(b1) < 1e-6) b1 = cv::Vec3d(0, 0, 1) - optA * optA[2];
        b1 *= 1.0 / std::max(1e-12, cv::norm(b1));
        b2 = optA.cross(b1); b2 *= 1.0 / std::max(1e-12, cv::norm(b2));
        cv::Mat H = cv::Mat::zeros(7, 7, CV_64F), g = cv::Mat::zeros(7, 1, CV_64F);
        for (size_t k = 0; k < used.size(); ++k) {
            const cv::Vec3d p(used[k]->position.x, used[k]->position.y, used[k]->position.z);
            const cv::Vec3d p0 = predict(optC, optA, optTheta, optOmega, k), r = p0 - p;
            double J[3][7] = {};
            for (int j = 0; j < 7; ++j) {
                cv::Vec3d c = optC, a = optA; double th = optTheta, om = optOmega;
                if (j < 3) c[j] += step[j];
                else if (j == 3) a = optA + step[j] * b1;
                else if (j == 4) a = optA + step[j] * b2;
                else if (j == 5) th += step[j];
                else om += step[j];
                const cv::Vec3d d = (predict(c, a, th, om, k) - p0) * (1.0 / step[j]);
                for (int q = 0; q < 3; ++q) J[q][j] = d[q];
            }
            for (int i = 0; i < 7; ++i) {
                for (int q = 0; q < 3; ++q) g.at<double>(i, 0) -= J[q][i] * r[q];
                for (int j = 0; j < 7; ++j) for (int q = 0; q < 3; ++q)
                    H.at<double>(i, j) += J[q][i] * J[q][j];
            }
        }
        for (int i = 0; i < 7; ++i) H.at<double>(i, i) += lambda * std::max(1.0, H.at<double>(i, i));
        cv::Mat d;
        if (!cv::solve(H, g, d, cv::DECOMP_SVD)) break;
        const cv::Vec3d nextC = optC + cv::Vec3d(d.at<double>(0), d.at<double>(1), d.at<double>(2));
        cv::Vec3d nextA = optA + d.at<double>(3) * b1 + d.at<double>(4) * b2;
        nextA *= 1.0 / std::max(1e-12, cv::norm(nextA));
        const double nextTheta = optTheta + d.at<double>(5), nextOmega = optOmega + d.at<double>(6);
        const double nextCost = cost(nextC, nextA, nextTheta, nextOmega);
        if (nextCost < currentCost) {
            optC = nextC; optA = nextA; optTheta = nextTheta; optOmega = nextOmega;
            currentCost = nextCost; lambda = std::max(1e-9, lambda * 0.3);
            if (cv::norm(d) < 1e-7) break;
        } else lambda = std::min(1e9, lambda * 10.0);
    }
    rmse = std::sqrt(currentCost / used.size());
    if (medianPositionResidual) {
        std::vector<double> residuals;
        residuals.reserve(used.size());
        for (size_t k = 0; k < used.size(); ++k) {
            const cv::Vec3d p(used[k]->position.x, used[k]->position.y, used[k]->position.z);
            residuals.push_back(cv::norm(predict(optC, optA, optTheta, optOmega, k) - p));
        }
        std::nth_element(residuals.begin(), residuals.begin() + residuals.size() / 2, residuals.end());
        *medianPositionResidual = residuals[residuals.size() / 2];
    }
    if (observationCount) *observationCount = used.size();
    if (fittedCenter) *fittedCenter = cv::Point3f(static_cast<float>(optC[0]), static_cast<float>(optC[1]), static_cast<float>(optC[2]));
    if (fittedAxis) *fittedAxis = cv::Point3f(static_cast<float>(optA[0]), static_cast<float>(optA[1]), static_cast<float>(optA[2]));
    return std::isfinite(rmse) && std::isfinite(optOmega);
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
    for (size_t i = 0; i < N; ++i)
        if (!std::isfinite(times[i]) || !std::isfinite(thetas[i])) return false;

    // 先普通最小二乘初始化，再用 Huber IRLS 降低偶发角度跳点对斜率的影响。
    std::vector<double> weights(N, 1.0);
    double intercept = 0.0;
    for (int iteration = 0; iteration < 5; ++iteration) {
        double sw = 0.0, mt = 0.0, my = 0.0;
        for (size_t i = 0; i < N; ++i) { sw += weights[i]; mt += weights[i] * times[i]; my += weights[i] * thetas[i]; }
        if (sw <= 0.0) return false;
        mt /= sw; my /= sw;
        double numerator = 0.0, denominator = 0.0;
        for (size_t i = 0; i < N; ++i) {
            numerator += weights[i] * (times[i] - mt) * (thetas[i] - my);
            denominator += weights[i] * (times[i] - mt) * (times[i] - mt);
        }
        if (denominator < 1e-12) return false;
        omega = numerator / denominator;
        intercept = my - omega * mt;
        std::vector<double> absResiduals;
        absResiduals.reserve(N);
        for (size_t i = 0; i < N; ++i) absResiduals.push_back(std::abs(thetas[i] - (intercept + omega * times[i])));
        std::nth_element(absResiduals.begin(), absResiduals.begin() + absResiduals.size() / 2, absResiduals.end());
        const double sigma = 1.4826 * absResiduals[absResiduals.size() / 2];
        const double cutoff = std::max(0.005, 1.5 * sigma);
        for (size_t i = 0; i < N; ++i) {
            const double residual = std::abs(thetas[i] - (intercept + omega * times[i]));
            weights[i] = residual <= cutoff || residual < 1e-12 ? 1.0 : cutoff / residual;
        }
    }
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

    // 2. 按上一角速度预测本次角度所在的 2π 分支，避免观测间隔变大时选错分支。
    const double twoPi = 2.0 * std::acos(-1.0);
    if (!angleInitialized) {
        previousRaw = currentTheta;
        previousContinuous = currentTheta;
        angleInitialized = true;
    } else {
        double diff = currentTheta - previousRaw;
        while (diff >= std::acos(-1.0)) diff -= twoPi;
        while (diff < -std::acos(-1.0)) diff += twoPi;
        const double dt = times.empty() ? 0.0 : currentTime - times.back();
        const double predictedDelta = (times.size() >= 2 && dt > 0.0 && std::isfinite(omega)) ? omega * dt : 0.0;
        diff += twoPi * std::round((predictedDelta - diff) / twoPi);
        previousContinuous += diff;
        previousRaw = currentTheta;
    }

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
