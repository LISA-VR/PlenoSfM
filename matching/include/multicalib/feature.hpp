#pragma once

#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>

#include <iostream>
#include <stdexcept>
#include <string>
#include <sstream>
#include <vector>
#include <math.h>
#include <cmath>

#include <multicalib/mia.hpp>

class Feature
{
public:
    Feature(cv::KeyPoint kp, float disparity, MIA mia);
    Feature(cv::KeyPoint kp, float disparity, cv::Point2f pt_i, MIA mia,Intrinsics intr, std::vector<int> resolutions);
    Feature();
    void add(Feature &feature);
    cv::Point2d getCentralPoint();
    cv::Point2d getColorPoint();
    float getDisparity();
    int getSize();
    void print();
    std::stringstream to_stream(int point3d_idx);
    std::stringstream all_to_stream(int point3d_idx);

private:
    std::vector<cv::KeyPoint> keypoints;
    std::vector<cv::Point2f> virtual_observations;
    cv::Point2d centralpoint;
    cv::Point2d colorpoint;
    float disparity;
};