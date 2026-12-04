#include <multicalib/mia.hpp>

MIA::MIA(float rotation, float diameter, cv::Point2f center)
	: rotation(rotation),
	  diameter(diameter),
	  center(center),
	  side(diameter / sqrt(3.0))
{
}

cv::Point2f MIA::hex_to_pix(cv::Point2f qr)
{
	// right, top right
	float cx = center.x;
	float cy = center.y;
	float q = qr.x;
	float r = qr.y;
	float x = diameter * (q + r / 2.0);
	float y = diameter * r * sqrt(3) / 2.0;
	cv::Point2f ll_c = cv::Point2f(cx + (cos(rotation) * x - sin(rotation) * y), cy - (cos(rotation) * y + sin(rotation) * x));
	return ll_c;
}

cv::Point2f MIA::pix_to_hex(cv::Point2f xy)
{ // right, top right
	float cx = center.x;
	float cy = center.y;
	float x = xy.x - cx;
	float y = -xy.y + cy;
	float xr = cos(rotation) * x + sin(rotation) * y;
	float yr = -sin(rotation) * x + cos(rotation) * y;
	cv::Point2f qr = cv::Point2f((sqrt(3.0) / 3.0 * xr - 1.0 / 3.0 * yr) / side, (2.0 / 3.0 * yr) / side);
	return qr;
}

cv::Point2f MIA::get_mla_center_hex(cv::Point2f pix)
{
	cv::Point2f qr = pix_to_hex(pix);
	cv::Point3f qrs = cv::Point3f(qr.x, qr.y, -qr.x - qr.y);
	cv::Point3f qrs_round = cv::Point3f(std::round(qrs.x), std::round(qrs.y), std::round(qrs.z));
	cv::Point3f qrs_diff = cv::Point3f(abs((qrs_round - qrs).x), abs((qrs_round - qrs).y), abs((qrs_round - qrs).z));
	qrs_round.x = ((qrs_diff.x > qrs_diff.y) && (qrs_diff.x > qrs_diff.z)) ? (-qrs_round.y - qrs_round.z) : qrs_round.x;
	qrs_round.y = ((qrs_diff.y > qrs_diff.x) && (qrs_diff.y > qrs_diff.z)) ? (-qrs_round.x - qrs_round.z) : qrs_round.y;
	qrs_round.z = ((qrs_diff.z > qrs_diff.x) && (qrs_diff.z > qrs_diff.y)) ? (-qrs_round.x - qrs_round.y) : qrs_round.z;

	return cv::Point2f(qrs_round.x, qrs_round.y);
}

cv::Point2f MIA::get_mla_center_pix(cv::Point2f pix)
{
	return hex_to_pix(get_mla_center_hex(pix));
}

std::vector<cv::Point2f> MIA::get_directions_hex(int max_dist)
{
	std::vector<cv::Point2f> hex;
	std::vector<cv::Point2f> dirs = {
		cv::Point2f(1, 0),	// r
		cv::Point2f(1, -1), // br
		cv::Point2f(0, -1), // bl
		cv::Point2f(-1, 0), // l
		cv::Point2f(-1, 1), // tl
		cv::Point2f(0, 1)	// tr
	};
	
	hex.push_back(cv::Point2f(0, 0));

	for (int radius = 1; radius < max_dist+1; radius++)
	{
		for (int n_plenoptic_shift = 1 + 3 * radius * (radius - 1); n_plenoptic_shift < 1 + 3 * radius * (radius + 1); n_plenoptic_shift++)
		{
			hex.push_back(-radius * dirs[1] +
						  std::min(radius, std::max(n_plenoptic_shift - ((1 + 3 * radius * (radius - 1)) + radius * 0), 0)) * dirs[0] +
						  std::min(radius, std::max(n_plenoptic_shift - ((1 + 3 * radius * (radius - 1)) + radius * 1), 0)) * dirs[1] +
						  std::min(radius, std::max(n_plenoptic_shift - ((1 + 3 * radius * (radius - 1)) + radius * 2), 0)) * dirs[2] +
						  std::min(radius, std::max(n_plenoptic_shift - ((1 + 3 * radius * (radius - 1)) + radius * 3), 0)) * dirs[3] +
						  std::min(radius, std::max(n_plenoptic_shift - ((1 + 3 * radius * (radius - 1)) + radius * 4), 0)) * dirs[4] +
						  std::min(radius, std::max(n_plenoptic_shift - ((1 + 3 * radius * (radius - 1)) + radius * 5), 0)) * dirs[5]);
		}
	}

	// std::cout<<hex<<std::endl;
	// std::cout<<hex.size()<<std::endl;
	return hex;
}

std::vector<cv::Point2f> MIA::get_neighbors_mla_center_hex(cv::Point2f pix, int max_dist)
{
	cv::Point2f center_hex = get_mla_center_hex(pix);
	std::vector<cv::Point2f> directions = get_directions_hex(max_dist);
	std::vector<cv::Point2f> neighbors_mla_center_hex;

	for (auto dir : directions)
	{
		neighbors_mla_center_hex.push_back(center_hex + dir);
	}

	return neighbors_mla_center_hex;
}

std::vector<cv::Point2f> MIA::get_all_neighbors_matches_hex(cv::Point2f pix, float disparity, int max_dist)
{
	cv::Point2f hex = pix_to_hex(pix);
	std::vector<cv::Point2f> directions = get_directions_hex(max_dist);
	std::vector<cv::Point2f> neighbors_matches_hex;

	for (int i = 0; i < directions.size(); ++i)
	{
		cv::Point2f hex_match = hex + ((diameter - disparity) / diameter) * directions[i];
		neighbors_matches_hex.push_back(hex_match);
	}

	return neighbors_matches_hex;
}

std::vector<cv::Point2f> MIA::get_neighbors_matches_hex(cv::Point2f pix, float disparity, int max_dist)
{
	std::vector<cv::Point2f> neighbors_mla_center_hex = get_neighbors_mla_center_hex(pix, max_dist);
	std::vector<cv::Point2f> all_neighbors_matches_hex = get_all_neighbors_matches_hex(pix, disparity, max_dist);
	std::vector<cv::Point2f> neighbors_matches_hex;

	for (int i = 0; i < neighbors_mla_center_hex.size(); ++i)
	{
		cv::Point2f dist = hex_to_pix(all_neighbors_matches_hex[i]) - hex_to_pix(neighbors_mla_center_hex[i]);
		if (dist.x * dist.x + dist.y * dist.y < diameter * diameter / 4.0)
		{
			neighbors_matches_hex.push_back(all_neighbors_matches_hex[i]);
		}
	}

	return neighbors_matches_hex;
}

std::vector<cv::Point2f> MIA::get_neighbors_matches_pix(cv::Point2f pix, float disparity, int max_dist)
{
	std::vector<cv::Point2f> neighbors_matches_hex = get_neighbors_matches_hex(pix, disparity, max_dist);
	std::vector<cv::Point2f> neighbors_matches_pix;

	for (auto hex : neighbors_matches_hex)
	{
		neighbors_matches_pix.push_back(hex_to_pix(hex));
	}

	return neighbors_matches_pix;
}

cv::Point2f MIA::get_central_point(cv::Point2f pix, float disparity)
{
	std::vector<cv::Point2f> neighbors_matches_hex = get_all_neighbors_matches_hex(pix, disparity, 4);
	std::vector<cv::Point2f> neighbors_mla_center_hex = get_neighbors_mla_center_hex(pix, 4);
	cv::Point2f central_feature;
	float max_dist = diameter * diameter / 4.0;

	for (int i = 0; i < neighbors_mla_center_hex.size(); ++i)
	{
		cv::Point2f dist = hex_to_pix(neighbors_matches_hex[i]) - hex_to_pix(neighbors_mla_center_hex[i]);
		if (dist.x * dist.x + dist.y * dist.y < max_dist)
		{
			max_dist = dist.x * dist.x + dist.y * dist.y;
			central_feature = neighbors_matches_hex[i];
		}
	}

	central_feature = hex_to_pix(central_feature);
	// std::cout << "centralized feature: " << central_feature << std::endl;
	// std::cout << "with ml center: " << get_mla_center_pix(central_feature) << std::endl;
	return central_feature;
}

std::stringstream MIA::to_stream(){
    std::stringstream mia_stream;
	mia_stream << center.x << " " << center.y  << " " << rotation << " " << diameter;
	return mia_stream;
}

float MIA::get_diameter(){
	return diameter;
}