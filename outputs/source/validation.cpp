#include "last.h"
#include "DistanceKalman.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <string>
#include <vector>

namespace fs = std::filesystem;
namespace {
constexpr double pi = 3.14159265358979323846;
constexpr double radius = 0.275;
constexpr double maxReprojection = 2.0;
constexpr size_t geometryWindow = 600;
constexpr size_t mappingWindow = 4000;

struct Candidate {
    int id = 0;
    std::vector<cv::Point2f> corners;
    cv::Point2f center;
    cv::Point3f position;
    double error = std::numeric_limits<double>::quiet_NaN();
    double raw = std::numeric_limits<double>::quiet_NaN();
    double filtered = std::numeric_limits<double>::quiet_NaN();
    bool pnp = false, quality = false, state = false, distance = false;
    std::string plate = "unknown", reason;
};

std::string number(double v) {
    if (!std::isfinite(v)) return "";
    char buf[64]; std::snprintf(buf, sizeof(buf), "%.9f", v);
    return buf;
}
std::string point(const cv::Point3f& p) {
    return number(p.x) + "," + number(p.y) + "," + number(p.z);
}
int plateIndex(const std::string& id) {
    if (id == "minus") return 0;
    if (id == "middle") return 1;
    if (id == "plus") return 2;
    return -1;
}
double phaseOffset(int id, int mapping) {
    return id == 0 ? mapping * 2.0 * pi / 3.0 :
           id == 2 ? -mapping * 2.0 * pi / 3.0 : 0.0;
}
cv::Point3f modelPoint(const cv::Point3f& C, const cv::Point3f& a,
                       double theta, int layer, int mapping) {
    cv::Point3f e0, e90; buildAxisFrame(a, e0, e90);
    const double angle = theta + phaseOffset(layer, mapping);
    const float h = layer == 0 ? -0.102f : layer == 2 ? 0.102f : 0.0f;
    return C + a * h + radius * (e0 * static_cast<float>(std::cos(angle)) +
                                  e90 * static_cast<float>(std::sin(angle)));
}
bool better(const Candidate& a, const Candidate& b) {
    return a.error < b.error || (a.error == b.error && a.id < b.id);
}
void writeCandidate(std::ofstream& out, int frame, double t, const Candidate& c) {
    out << frame << ',' << number(t) << ',' << c.id;
    for (const auto& q : c.corners) out << ',' << number(q.x) << ',' << number(q.y);
    out << ',' << number(c.center.x) << ',' << number(c.center.y)
        << ',' << c.plate << ',' << (c.pnp ? 1 : 0) << ',';
    if (c.pnp) out << point(c.position) << ',' << number(c.error);
    else out << ",,,";
    out << ',' << (c.state ? 1 : 0) << ',' << (c.distance ? 1 : 0) << ',';
    if (c.pnp) out << number(c.raw);
    out << ',';
    if (c.distance) out << number(c.filtered);
    out << ',' << c.reason << '\n';
}

int filterTest(const fs::path& output) {
    fs::create_directories(output);
    std::ofstream csv(output / "filter_test.csv");
    csv << "n,time_s,reference_m,observed_m,filtered_m\n";
    DistanceKalman filter(0.001, 0.05);
    std::array<double, 601> observed{}, filtered{}, reference{};
    for (int n = 0; n <= 600; ++n) {
        const double t = n / 100.0;
        reference[n] = n < 200 ? 2.5 : 3.0;
        observed[n] = reference[n] + 0.02 * std::sin(6 * pi * t) +
                      0.01 * std::sin(34 * pi * t) + (n == 150 ? 0.40 : 0.0);
        // The filter receives only the current observation. The reference is used below for metrics.
        filtered[n] = filter.update(observed[n]);
        csv << n << ',' << number(t) << ',' << number(reference[n]) << ','
            << number(observed[n]) << ',' << number(filtered[n]) << '\n';
    }
    auto mae = [&](const auto& values, int start) {
        double sum = 0;
        for (int n = start; n < start + 100; ++n)
            sum += std::abs(values[n] - reference[n]);
        return sum / 100;
    };
    int reached = -1;
    for (int n = 200; n <= 598; ++n) {
        if (std::abs(filtered[n] - 3.0) <= 0.05 &&
            std::abs(filtered[n+1] - 3.0) <= 0.05 &&
            std::abs(filtered[n+2] - 3.0) <= 0.05) { reached = n; break; }
    }
    std::ofstream summary(output / "filter_metrics.txt");
    summary << std::setprecision(9)
        << "Q=0.001 R=0.05; initialized from first observation\n"
        << "mae_0_99_raw=" << mae(observed, 0) << " filtered=" << mae(filtered, 0) << '\n'
        << "mae_300_399_raw=" << mae(observed, 300) << " filtered=" << mae(filtered, 300) << '\n'
        << "outlier_150_raw=" << std::abs(observed[150]-reference[150])
        << " filtered=" << std::abs(filtered[150]-reference[150]) << '\n'
        << "step_delay_s=" << (reached < 0 ? -1.0 : (reached-200)/100.0) << '\n';
    return csv && summary ? 0 : 1;
}

int videoRun(const fs::path& input, const fs::path& output, bool maskEnabled) {
    fs::create_directories(output);
    cv::VideoCapture cap(input.string());
    if (!cap.isOpened()) { std::cerr << "Cannot open video: " << input << '\n'; return 1; }
    double fps = cap.get(cv::CAP_PROP_FPS);
    if (!std::isfinite(fps) || fps <= 1) fps = 119.997728;
    const std::vector<cv::Point3f> objectPoints = {
        {-0.0675f,-0.028f,0}, {0.0675f,-0.028f,0},
        {0.0675f,0.028f,0}, {-0.0675f,0.028f,0}
    };
    const cv::Mat K = (cv::Mat_<double>(3,3) <<
        1781.053454,0,510.5751561, 0,1781.686873,472.9735763, 0,0,1);
    const cv::Mat D = (cv::Mat_<double>(1,5) <<
        -0.04420740074,-0.1081537096,-0.0006506219039,0.0002357380215,0.466737247);
    std::ofstream obsCsv(output / "observations.csv");
    std::ofstream stateCsv(output / "states.csv");
    std::ofstream residualCsv(output / "residuals.csv");
    if (!obsCsv || !stateCsv || !residualCsv) { std::cerr << "Cannot create CSV files\n"; return 1; }
    obsCsv << "frame_id,time_s,candidate_id,corner0_u_px,corner0_v_px,corner1_u_px,corner1_v_px,corner2_u_px,corner2_v_px,corner3_u_px,corner3_v_px,center_u_px,center_v_px,plate_id,pnp_valid,tvec_x_m,tvec_y_m,tvec_z_m,reprojection_error_px,used_for_state,used_for_distance_filter,distance_raw_m,distance_filtered_m,reason\n";
    stateCsv << "frame_id,time_s,state_status,segment_id,primary_plate_id,rotation_center_x_m,rotation_center_y_m,rotation_center_z_m,axis_x,axis_y,axis_z,theta_rad,omega_rad_s\n";
    residualCsv << "frame_id,time_s,candidate_id,plate_id,residual_m\n";
    obsCsv << std::fixed << std::setprecision(9);
    stateCsv << std::fixed << std::setprecision(9);

    std::vector<cv::Point3f> geometry, circlePoints;
    std::vector<AngularObservation> mappingObservations;
    cv::Point3f axis, center, e0, e90;
    cv::Point3f frozenAxis, frozenCenter;
    bool mappingFixed = false, angleInitialized = false;
    int mappingChoice = 0, lastMappingEval = -1000;
    double rmsePlus = 0, rmseMinus = 0;
    size_t countPlus = 0, countMinus = 0;
    double medianPlus = 0, medianMinus = 0;
    double previousRaw = 0, previousContinuous = 0, omega = 0, theta = 0;
    std::vector<double> omegaTimes, omegaThetas;
    std::array<DistanceKalman,3> filters = {
        DistanceKalman(0.01,0.05), DistanceKalman(0.01,0.05), DistanceKalman(0.01,0.05)
    };
    int frames = 0, validFrames = 0, maskedFrames = 0, firstValid = -1;
    int lastValidFrame = -1;
    std::string lastValidPlate;
    bool exampleSaved = false;
    cv::Mat frame;
    while (cap.read(frame)) {
        const int frameId = frames++;
        const double t = frameId / fps;
        const bool masked = maskEnabled && 1200 <= frameId && frameId < 1260;
        if (masked) ++maskedFrames;
        std::vector<Candidate> candidates;
        if (!masked) {
            auto bars = detector(frame, Findcontours(frame));
            for (auto& corners : detectAllPoints(bars)) {
                Candidate c;
                c.id = static_cast<int>(candidates.size());
                c.corners = std::move(corners);
                for (const auto& p : c.corners) c.center += p * 0.25f;
                cv::Mat rvec, tvec;
                try {
                    c.pnp = cv::solvePnP(objectPoints, c.corners, K, D, rvec, tvec,
                                         false, cv::SOLVEPNP_IPPE) &&
                            cv::checkRange(rvec) && cv::checkRange(tvec) &&
                            tvec.at<double>(2) > 0;
                    if (c.pnp) {
                        c.position = cv::Point3f(static_cast<float>(tvec.at<double>(0)),
                            static_cast<float>(tvec.at<double>(1)), static_cast<float>(tvec.at<double>(2)));
                        std::vector<cv::Point2f> projected;
                        cv::projectPoints(objectPoints, rvec, tvec, K, D, projected);
                        c.error = 0;
                        for (size_t k = 0; k < 4; ++k) c.error += cv::norm(projected[k]-c.corners[k]);
                        c.error /= 4;
                        c.pnp = std::isfinite(c.error);
                        if (c.pnp) {
                            c.raw = cv::norm(c.position);
                            c.quality = c.error <= maxReprojection;
                        }
                    }
                } catch (const cv::Exception&) { c.pnp = false; }
                c.reason = !c.pnp ? "pnp_failed" : !c.quality ? "reprojection_error" : "";
                candidates.push_back(std::move(c));
            }
        }
        int bestGeometry = -1;
        for (size_t i = 0; i < candidates.size(); ++i)
            if (candidates[i].quality &&
                (bestGeometry < 0 || better(candidates[i], candidates[bestGeometry])))
                bestGeometry = static_cast<int>(i);
        if (!mappingFixed && bestGeometry >= 0) {
            const cv::Point3f pt = candidates[bestGeometry].position;
            geometry.push_back(pt);
            if (geometry.size() > geometryWindow) geometry.erase(geometry.begin());
            if (geometry.size() >= 6) {
                cv::Point3f newAxis = fitRotationAxis(geometry);
                if (cv::norm(newAxis) > 0.99) {
                    if (cv::norm(axis) > 0.99 && dot3f(axis,newAxis) < 0) newAxis *= -1;
                    axis = cv::norm(axis) < 0.99 ? newAxis : axis * 0.9f + newAxis * 0.1f;
                    axis *= static_cast<float>(1.0 / cv::norm(axis));
                }
            }
            if (circlePoints.size() >= geometryWindow) circlePoints.erase(circlePoints.begin());
            center = findCenter(circlePoints, radius, pt, axis);
        }
        if (mappingFixed) { axis = frozenAxis; center = frozenCenter; }
        buildAxisFrame(axis, e0, e90);
        std::array<int,3> selected{-1,-1,-1};
        int qualityCount = 0;
        for (size_t i = 0; i < candidates.size(); ++i) {
            Candidate& c = candidates[i];
            if (!c.quality) continue;
            ++qualityCount;
            if (cv::norm(axis) < 0.99) { c.reason = "axis_uninitialized"; continue; }
            cv::Mat p = (cv::Mat_<double>(3,1) << c.position.x,c.position.y,c.position.z);
            c.plate = findPlate_id(p, center, axis);
            const int layer = plateIndex(c.plate);
            if (layer < 0) { c.reason = "plate_unknown"; continue; }
            if (selected[layer] < 0 || better(c,candidates[selected[layer]]))
                selected[layer] = static_cast<int>(i);
        }
        for (int layer = 0; layer < 3; ++layer) {
            const int idx = selected[layer];
            if (idx < 0) continue;
            Candidate& c = candidates[idx];
            c.distance = true;
            c.filtered = filters[layer].update(c.raw);
            if (!mappingFixed) {
                double phi;
                cv::Mat p = (cv::Mat_<double>(3,1) << c.position.x,c.position.y,c.position.z);
                if (getRadialAngle(p,center,e0,e90,phi)) {
                    mappingObservations.push_back({t,phi,c.position,c.plate});
                    c.state = true;
                    if (mappingObservations.size() > mappingWindow)
                        mappingObservations.erase(mappingObservations.begin());
                }
            }
        }
        if (!mappingFixed && bestGeometry >= 0 && frameId-lastMappingEval >= 120) {
            lastMappingEval = frameId;
            for (auto& old : mappingObservations) {
                cv::Mat p = (cv::Mat_<double>(3,1) << old.position.x,old.position.y,old.position.z);
                old.plate_id = findPlate_id(p,center,axis);
                double currentPhi;
                if (getRadialAngle(p,center,e0,e90,currentPhi)) old.phi = currentPhi;
            }
            // A longer causal startup set makes the two fitted mappings separate
            // reliably; the minimum per-layer/span conditions remain mandatory.
            if (mappingObservations.size() >= 600 && hasEnoughMappingData(mappingObservations)) {
                cv::Point3f C1,a1,C2,a2;
                bool ok1 = calculateMappingRMSE(mappingObservations,center,axis,1,rmsePlus,
                    &countPlus,&C1,&a1,&medianPlus);
                bool ok2 = calculateMappingRMSE(mappingObservations,center,axis,-1,rmseMinus,
                    &countMinus,&C2,&a2,&medianMinus);
                if (ok1 && ok2 && rmsePlus < rmseMinus && rmsePlus <= 0.9*rmseMinus) {
                    mappingChoice = 1; frozenCenter = C1; frozenAxis = a1; mappingFixed = true;
                } else if (ok1 && ok2 && rmseMinus < rmsePlus && rmseMinus <= 0.9*rmsePlus) {
                    mappingChoice = -1; frozenCenter = C2; frozenAxis = a2; mappingFixed = true;
                }
                if (mappingFixed) {
                    center = frozenCenter; axis = frozenAxis; buildAxisFrame(axis,e0,e90);
                    angleInitialized = false; omegaTimes.clear(); omegaThetas.clear();
                    std::cout << "mapping locked at frame " << frameId << " choice=" << mappingChoice
                              << " RMSE=" << rmsePlus << "/" << rmseMinus << '\n';
                }
            }
        }
        int primary = -1;
        for (int layer=0; layer<3; ++layer) {
            int idx=selected[layer];
            if (idx >= 0 && (primary < 0 || better(candidates[idx],candidates[primary]))) primary=idx;
        }
        bool stateValid = false;
        if (mappingFixed && primary >= 0 && !masked) {
            Candidate& c = candidates[primary];
            cv::Mat p = (cv::Mat_<double>(3,1) << c.position.x,c.position.y,c.position.z);
            double phi, rawTheta;
            if (getRadialAngle(p,center,e0,e90,phi) &&
                getThetaFromPlateId(phi,c.plate,mappingChoice,rawTheta)) {
                if (!angleInitialized) {
                    rawTheta = std::remainder(rawTheta,2.0*pi);
                    if (rawTheta >= pi) rawTheta -= 2.0*pi;
                }
                double fitted=0;
                stateValid = updateOmega(t,rawTheta,previousRaw,previousContinuous,
                    angleInitialized,omegaTimes,omegaThetas,omega,180,&fitted);
                if (stateValid && std::isfinite(omega) && std::isfinite(fitted)) {
                    theta=fitted;
                    c.state=true;
                } else stateValid=false;
            }
        }
        if (mappingFixed) {
            for (auto& c : candidates) if (&c != (primary < 0 ? nullptr : &candidates[primary])) c.state=false;
        }
        std::string status = masked ? "masked" : qualityCount == 0 ? "no_observation" :
            primary < 0 ? "association_uncertain" : !stateValid ? "initializing" : "valid";
        stateCsv << frameId << ',' << number(t) << ',' << status;
        if (stateValid) {
            ++validFrames;
            if (firstValid < 0) firstValid=frameId;
            stateCsv << ",0," << candidates[primary].plate << ',' << point(center) << ','
                     << point(axis) << ',' << number(theta) << ',' << number(omega);
            for (const auto& c : candidates) if (c.state) {
                const int layer = plateIndex(c.plate);
                const double residual = cv::norm(c.position - modelPoint(center,axis,theta,layer,mappingChoice));
                residualCsv << frameId << ',' << number(t) << ',' << c.id << ','
                            << c.plate << ',' << number(residual) << '\n';
            }
            // Save an honest observed transition example, including its visibility gap.
            if (!exampleSaved && frameId >= 2000 && lastValidFrame >= 0 &&
                frameId-lastValidFrame <= 35 &&
                lastValidPlate != candidates[primary].plate) {
                cv::Mat marked=frame.clone();
                const auto& c=candidates[primary];
                for (int k=0;k<4;++k) {
                    cv::line(marked,c.corners[k],c.corners[(k+1)%4],cv::Scalar(0,255,0),2);
                    cv::putText(marked,std::to_string(k),c.corners[k],cv::FONT_HERSHEY_SIMPLEX,
                        0.6,cv::Scalar(255,255,255),2);
                }
                const cv::Point3f model=modelPoint(center,axis,theta,
                    plateIndex(c.plate),mappingChoice);
                std::vector<cv::Point2f> projected;
                cv::projectPoints(std::vector<cv::Point3f>{model},cv::Mat::zeros(3,1,CV_64F),
                    cv::Mat::zeros(3,1,CV_64F),K,D,projected);
                cv::drawMarker(marked,projected[0],cv::Scalar(0,0,255),cv::MARKER_CROSS,24,2);
                cv::putText(marked,"model P_i",projected[0]+cv::Point2f(12,-12),
                    cv::FONT_HERSHEY_SIMPLEX,0.6,cv::Scalar(0,0,255),2);
                cv::putText(marked,"frame "+std::to_string(frameId)+" "+lastValidPlate+" -> "+c.plate+
                    " gap "+std::to_string(frameId-lastValidFrame)+" frames",
                    cv::Point(20,40),cv::FONT_HERSHEY_SIMPLEX,0.8,cv::Scalar(255,255,255),2);
                exampleSaved=cv::imwrite((output/"transition_example.png").string(),marked);
            }
            lastValidFrame=frameId;
            lastValidPlate=candidates[primary].plate;
        } else stateCsv << ",,,,,,,,,,";
        stateCsv << '\n';
        for (auto& c : candidates) {
            if (c.quality && plateIndex(c.plate)>=0 && !c.state && !c.distance && c.reason.empty())
                c.reason="duplicate_or_not_selected";
            writeCandidate(obsCsv,frameId,t,c);
        }
        if (frameId % 1000 == 0) std::cout << "processed " << frameId << '\n';
    }
    std::ofstream summary(output/"run_summary.txt");
    summary << std::setprecision(9) << "decoded_frames=" << frames << '\n'
        << "valid_frames=" << validFrames << '\n'
        << "valid_ratio=" << (frames ? double(validFrames)/frames : 0) << '\n'
        << "fps=" << fps << '\n' << "masked_frames=" << maskedFrames << '\n'
        << "first_valid_frame=" << firstValid << '\n'
        << "mapping_choice=" << mappingChoice << '\n'
        << "RMSE_plus_m=" << rmsePlus << " observations=" << countPlus
        << " median_m=" << medianPlus << '\n'
        << "RMSE_minus_m=" << rmseMinus << " observations=" << countMinus
        << " median_m=" << medianMinus << '\n';
    return obsCsv && stateCsv && residualCsv && summary ? 0 : 1;
}
}

int main(int argc, char** argv) {
    fs::path input, output;
    bool masked=false, test=false;
    for (int i=1;i<argc;++i) {
        const std::string arg=argv[i];
        if (arg=="--input" && i+1<argc) input=argv[++i];
        else if (arg=="--out" && i+1<argc) output=argv[++i];
        else if (arg=="--mask") masked=true;
        else if (arg=="--filter-test") test=true;
        else { std::cerr << "Unknown or incomplete argument: " << arg << '\n'; return 2; }
    }
    if (output.empty() || (!test && input.empty())) {
        std::cerr << "Usage: OutpostValidation --input outpost.avi --out DIR [--mask]\n"
                     "       OutpostValidation --filter-test --out DIR\n";
        return 2;
    }
    try { return test ? filterTest(output) : videoRun(input,output,masked); }
    catch (const std::exception& e) { std::cerr << e.what() << '\n'; return 1; }
}
