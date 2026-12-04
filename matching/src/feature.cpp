#include <multicalib/feature.hpp>

Feature::Feature(cv::KeyPoint kp, float disparity, MIA mia) : keypoints({kp}),
															  disparity(disparity),
															  centralpoint(mia.get_central_point(kp.pt, disparity)),
															  colorpoint(mia.get_central_point(kp.pt, disparity)),
															  virtual_observations(mia.get_neighbors_matches_pix(centralpoint, disparity, 1))
{
}

Feature::Feature(cv::KeyPoint kp, float disparity, cv::Point2f pt, MIA mia,Intrinsics intr,std::vector<int> resolutions):
		disparity(disparity),
		colorpoint(pt)
{
	
	//std::cout << "new keypoint feature" << std::endl;
	//std::cout << kp.pt << std::endl;
	//std::cout << resolutions[0] << std::endl;
	float virtual_depth = -mia.get_diameter()/disparity*intr.s;
	float depth = 1.0/(1.0/intr.F-1.0/(intr.F+intr.M-virtual_depth));
	cv::Point3f pt3d((pt.x-resolutions[0]/4)*depth/(intr.F/1.5)*intr.pix,(pt.y-resolutions[1]/4)*depth/(intr.F/1.9)*intr.pix,depth);
	
	cv::Point3f virtual_pt3d = pt3d*(intr.F+intr.M-virtual_depth)/depth;
	virtual_pt3d.z = virtual_depth;
	//std::cout << virtual_depth << std::endl;
    cv::Point2f center = mia.get_mla_center_pix(cv::Point2f(virtual_pt3d.x/intr.pix+resolutions[0]/2,virtual_pt3d.y/intr.pix+resolutions[1]/2));
    cv::Point2f pt_pleno = -intr.s/virtual_depth*(cv::Point2f(virtual_pt3d.x/intr.pix+resolutions[0]/2,virtual_pt3d.y/intr.pix+resolutions[1]/2)-center)+center;
	//std::cout << pt_pleno << std::endl;
	keypoints = {kp};
	keypoints[0].pt = pt_pleno;
	centralpoint = pt_pleno;
	virtual_observations = mia.get_neighbors_matches_pix(centralpoint, disparity, 1);
}

Feature::Feature() : keypoints({}),
					 disparity(0.0),
					 centralpoint(cv::Point2f(-1, -1)),
					 colorpoint(cv::Point2f(-1, -1)),
					 virtual_observations({})
{
}

cv::Point2d Feature::getCentralPoint()
{
	return centralpoint;
}
cv::Point2d Feature::getColorPoint()
{
	return colorpoint;
}

float Feature::getDisparity()
{
	return disparity;
}

void Feature::add(Feature &feature)
{
	if (keypoints.size() > 0)
	{
		for (auto kp2 : feature.keypoints)
		{
			bool newkp = true;
			for (auto kp1 : keypoints)
			{
				if (kp1.pt == kp2.pt)
					newkp = false;
			}
			if (newkp)
				keypoints.push_back(kp2);
		}
		disparity = std::max(disparity, feature.disparity);
	}
	else
	{
		keypoints = feature.keypoints;
		disparity = feature.disparity;
		centralpoint = feature.centralpoint;
	}
}

int Feature::getSize()
{
	return keypoints.size();
}

void Feature::print()
{
	std::cout << keypoints.size() << std::endl;
	std::cout << centralpoint.x << " " << centralpoint.y << " " << disparity << " " << std::endl;
	for (int i = 0; i < keypoints.size(); i++)
	{
		std::cout << keypoints[i].pt.x << " " << keypoints[i].pt.y << std::endl;
	}
}


std::stringstream Feature::to_stream(int point3d_idx){
    std::stringstream fea_stream;
	for (int i = 0; i < keypoints.size(); i++)
	{
		fea_stream << keypoints[i].pt.x << " " << keypoints[i].pt.y << " " << disparity << " " << point3d_idx << " ";
	}
	return fea_stream;
}

std::stringstream Feature::all_to_stream(int point3d_idx){
    std::stringstream fea_stream;
	if (disparity < 2)
		return fea_stream;
	for (int i = 0; i < virtual_observations.size(); i++)
	{
		fea_stream << virtual_observations[i].x << " " << virtual_observations[i].y << " " << disparity << " " << point3d_idx << " ";
	}
	return fea_stream;
}