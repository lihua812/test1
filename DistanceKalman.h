#pragma once

class DistanceKalman{
private:
	double x;
	double p;
	double Q;
	double R;

	bool initialzed;

public:
	DistanceKalman(double q, double r) {
		Q = q;
		R = r;
		x = 0.0;
		p = 0.0;
		initialzed = false;

	}
	double update(double measured_distance) {
		if (!initialzed) {
			x = measured_distance;
			p = R;

			initialzed = true;
			return x;
		}
		//1.
		double x_predict = x;
		double p_predict = p + Q;
		//2.计算卡尔曼增益
		double K = p_predict / (p_predict + R);
		//3.计算
		x = x_predict + K * (measured_distance - x_predict);
		p = (1.0 - K) * p_predict;
		return x;
	}
	void reset() {
		x = 0.0;
		p = 0.0;
		initialzed = false;
	}
};