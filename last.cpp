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

//4.1标注时间与帧数(时间对不对呢）
void put_frame_id(cv::Mat frame1, int frame_id,double currentTime) {
    char buf[120];
    std::vector<std::string>lines;
    std::snprintf(buf, sizeof(buf), "frame_id:%d time:%lf s", frame_id, currentTime);
    lines.emplace_back(buf);


    int x0 = 20, y0 = 34;
    putTextBg(frame1, lines[0], cv::Point(x0, y0));

}

// 计算点积
double dot3f(const cv::Point3f& a, const cv::Point3f& b)
{
    return a.x * b.x + a.y * b.y + a.z * b.z;
}

//6.求前哨战旋转轴后打印（方向问题）
cv::Point3f fitRotationAxis(std::vector<cv::Point3f>& pts) {
    // 旋转轴是三维轨迹的低方差方向。PCA 比直接累加相邻位置的叉乘
    // 更适合圆心不在相机光心、且观测会在三层装甲板之间切换的情况。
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

    // 固定整体方向：按 y、x、z 的顺序令首个有效分量为负。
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
//8.找圆心并打印圆心
cv::Point3f findCenter(std::vector<cv::Point3f>& points, double R,
    const cv::Point3f& pt, const cv::Point3f& axis)
{
    points.push_back(pt);
    if (points.empty()) return cv::Point3f();

    const double axisLength = std::sqrt(dot3f(axis, axis));
    if (!std::isfinite(axisLength) || axisLength < 1e-6) {
        cv::Point3f mean;
        for (const auto& p : points) mean += p;
        return mean * (1.0f / static_cast<float>(points.size()));
    }

    const cv::Point3f a(
        static_cast<float>(axis.x / axisLength),
        static_cast<float>(axis.y / axisLength),
        static_cast<float>(axis.z / axisLength));
    cv::Point3f e0, e90;
    buildAxisFrame(a, e0, e90);
    if (std::sqrt(dot3f(e0, e0)) < 1e-6 || std::sqrt(dot3f(e90, e90)) < 1e-6)
        return points.back();

    std::vector<cv::Point2d> radial;
    std::vector<double> axial;
    radial.reserve(points.size());
    axial.reserve(points.size());
    for (const auto& p : points) {
        cv::Point3f p64(p.x, p.y, p.z);
        const double u = dot3f(p64, e0);
        const double v = dot3f(p64, e90);
        const double s = dot3f(p64, a);
        if (std::isfinite(u) && std::isfinite(v) && std::isfinite(s)) {
            radial.emplace_back(u, v);
            axial.push_back(s);
        }
    }
    if (radial.empty()) return points.back();

    // 先用代数圆拟合提供初值，再以题目给定半径做非线性最小二乘。
    cv::Mat A(static_cast<int>(radial.size()), 3, CV_64F);
    cv::Mat b(static_cast<int>(radial.size()), 1, CV_64F);
    double c0 = 0.0, c90 = 0.0;
    for (int i = 0; i < A.rows; ++i) {
        const auto& q = radial[static_cast<size_t>(i)];
        A.at<double>(i, 0) = 2.0 * q.x;
        A.at<double>(i, 1) = 2.0 * q.y;
        A.at<double>(i, 2) = 1.0;
        b.at<double>(i, 0) = q.x * q.x + q.y * q.y;
        c0 += q.x;
        c90 += q.y;
    }
    c0 /= radial.size();
    c90 /= radial.size();

    cv::Mat solution;
    if (radial.size() >= 3 && cv::solve(A, b, solution, cv::DECOMP_SVD) &&
        solution.total() >= 2 && std::isfinite(solution.at<double>(0, 0)) &&
        std::isfinite(solution.at<double>(1, 0))) {
        c0 = solution.at<double>(0, 0);
        c90 = solution.at<double>(1, 0);
    }

    if (R > 0.0 && radial.size() >= 3) {
        for (int iter = 0; iter < 20; ++iter) {
            double h00 = 0.0, h01 = 0.0, h11 = 0.0;
            double g0 = 0.0, g1 = 0.0;
            for (const auto& q : radial) {
                const double dx = c0 - q.x;
                const double dy = c90 - q.y;
                const double distance = std::sqrt(dx * dx + dy * dy);
                if (distance < 1e-9) continue;
                const double residual = distance - R;
                const double weight = std::abs(residual) <= 0.03 ? 1.0 : 0.03 / std::abs(residual);
                const double j0 = dx / distance;
                const double j1 = dy / distance;
                h00 += weight * j0 * j0;
                h01 += weight * j0 * j1;
                h11 += weight * j1 * j1;
                g0 += weight * j0 * residual;
                g1 += weight * j1 * residual;
            }
            const double det = h00 * h11 - h01 * h01;
            if (std::abs(det) < 1e-12) break;
            const double step0 = (-h11 * g0 + h01 * g1) / det;
            const double step1 = (h01 * g0 - h00 * g1) / det;
            c0 += step0;
            c90 += step1;
            if (step0 * step0 + step1 * step1 < 1e-14) break;
        }
    }

    // 轴向坐标拟合 C·a + h_i，h_i 属于 {-0.102, 0, +0.102}。
    // 这样多层观测不会把圆心沿轴方向拉到某一块板的平面上。
    const double levels[3] = { -0.102, 0.0, 0.102 };
    std::vector<double> sortedAxial = axial;
    std::sort(sortedAxial.begin(), sortedAxial.end());
    const double medianAxial = sortedAxial[sortedAxial.size() / 2];
    double centerAxial = medianAxial;
    double bestCost = std::numeric_limits<double>::infinity();
    for (double s : axial) {
        for (double h : levels) {
            const double candidate = s - h;
            double cost = 0.0;
            for (double observed : axial) {
                const double residual = observed - candidate;
                double nearest = residual;
                for (double level : levels) {
                    if (std::abs(residual - level) < std::abs(nearest))
                        nearest = residual - level;
                }
                const double magnitude = std::abs(nearest);
                cost += magnitude <= 0.015 ? magnitude * magnitude
                    : 0.015 * (2.0 * magnitude - 0.015);
            }
            // 数据只有单层时存在三个等价解，优先取中位轴向坐标作为初始值。
            cost += 1e-10 * std::abs(candidate - medianAxial);
            if (cost < bestCost) {
                bestCost = cost;
                centerAxial = candidate;
            }
        }
    }
    for (int iter = 0; iter < 10; ++iter) {
        double sum = 0.0;
        for (double observed : axial) {
            double bestLevel = levels[0];
            double bestError = std::abs(observed - centerAxial - bestLevel);
            for (int i = 1; i < 3; ++i) {
                const double error = std::abs(observed - centerAxial - levels[i]);
                if (error < bestError) {
                    bestError = error;
                    bestLevel = levels[i];
                }
            }
            sum += observed - bestLevel;
        }
        const double updated = sum / axial.size();
        if (std::abs(updated - centerAxial) < 1e-8) break;
        centerAxial = updated;
    }

    const cv::Point3f center(
        static_cast<float>(c0 * e0.x + c90 * e90.x + centerAxial * a.x),
        static_cast<float>(c0 * e0.y + c90 * e90.y + centerAxial * a.y),
        static_cast<float>(c0 * e0.z + c90 * e90.z + centerAxial * a.z));
    return center;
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
