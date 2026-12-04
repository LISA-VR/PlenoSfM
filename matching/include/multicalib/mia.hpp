#pragma once

#include "opencv2/core.hpp"
#include "opencv2/imgproc.hpp"

#include <iostream>
#include <stdexcept>
#include <string>
#include <sstream>
#include <vector>
#include <math.h>
#include <cmath>

struct Intrinsics{
	float pix; 
	float F; 
	float M; 
	float s;
	cv::Point2f center_ml;
};
class MIA
{
public:
    MIA(float rotation, float diameter, cv::Point2f center);
    cv::Point2f hex_to_pix(cv::Point2f qr);
    cv::Point2f pix_to_hex(cv::Point2f xy);
    cv::Point2f get_mla_center_hex(cv::Point2f pix);
    cv::Point2f get_mla_center_pix(cv::Point2f pix);
    std::vector<cv::Point2f> get_directions_hex(int max_dist);
    std::vector<cv::Point2f> get_neighbors_mla_center_hex(cv::Point2f pix, int max_dist);
    std::vector<cv::Point2f> get_all_neighbors_matches_hex(cv::Point2f pix, float disparity, int max_dist);
    std::vector<cv::Point2f> get_neighbors_matches_hex(cv::Point2f pix, float disparity, int max_dist);
    std::vector<cv::Point2f> get_neighbors_matches_pix(cv::Point2f pix, float disparity, int max_dist);
    cv::Point2f get_central_point(cv::Point2f pix, float disparity);
    std::stringstream to_stream();
    float get_diameter();

private:
    float rotation;
    float diameter;
    cv::Point2f center;
    float side;
};