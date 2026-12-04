/*
Feature matching between plenoptic 2.0 images, in the micro-image domain (Sec. 3.4 of the paper).

SIFT (or ORB) features are detected inside the micro-lens mask of every image and matched between pairs of images.
In each pair, the best matches are kept in a 3 x 3 tiling of the image, with a disparity between -md and -Md in both
images. Each match is converted to the representative pixel of its feature (the projection closest to the centre of
its micro-lens, Sec. 3.4.3), redundant features and matches can be merged (-cf, -cm), and the result is written in the
text files read by plenosfm.py.

This is the CPU version of the original code: the CUDA and SURF paths and the interactive matching are removed.

usage: calib -c cameras.txt -i images.txt -oc cameras_matched.txt -oi images_matched.txt -op points3D_matched.txt
             [-k SIFT|ORB] [-s n] [-md 4] [-Md 70] [-nmatches 100] [-cf] [-cm] [-pinhole] [-raytrix] [--show]
*/
#include <opencv2/core.hpp>
#include <opencv2/highgui.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/features2d.hpp>

#include <iostream>
#include <fstream>
#include <iomanip>
#include <stdexcept>
#include <string>
#include <filesystem>
#include <math.h>
#include <cmath>
#include <numbers>
#include <algorithm>

#include <multicalib/mia.hpp>
#include <multicalib/feature.hpp>

struct Match{
	std::vector<int> images;
	std::vector<int> features;
};

struct Match_and_features{
	std::vector<std::vector<Feature>> features; 
	std::vector<Match> matches;
};

Match_and_features clean_features(std::vector<std::vector<Feature>> &features, std::vector<Match> &pleno_matches)
{
	std::vector<std::vector<Feature>> cleaned_features(features.size());
	std::vector<Match> cleaned_pleno_matches;
	std::vector<std::vector<int>> merged(features.size());
	for (int cam = 0; cam < features.size(); ++cam)
	{
		// int merged_feature_idx = 0;
		for (int i = 0; i < features[cam].size(); ++i)
			merged[cam].push_back(-1);
		for (int i = 0; i < features[cam].size(); ++i)
		{
			if (merged[cam][i] < 0)
			{
				Feature f = features[cam][i];
				cv::Point2f p1c = f.getCentralPoint();
				float d1 = f.getDisparity();
				if (p1c.x > -0.5)
				{
					for (int j = i + 1; j < features[cam].size(); ++j)
					{
						if (merged[cam][j] < 0)
						{
							cv::Point2f p2c = features[cam][j].getCentralPoint();
							float d2 = features[cam][j].getDisparity();
							cv::Point2f diff_pt = p1c - p2c;
							float diff_di = (d2 - d1) * (d2 - d1);
							if (diff_pt.x * diff_pt.x + diff_pt.y * diff_pt.y < 0.8 && diff_di < 1.0)
							{
								f.add(features[cam][j]);
								// std::cout << f.getSize();
								merged[cam][j] = cleaned_features[cam].size();
							}
						}
					}
				}
				merged[cam][i] = cleaned_features[cam].size();
				cleaned_features[cam].push_back(f);
				// merged_feature_idx++;
			}
		}
	}
	for (int i = 0; i < pleno_matches.size(); ++i)
	{
		auto m = pleno_matches[i];
		for (int img = 0; img < m.images.size(); ++ img)
		{
			m.features[img] = merged[m.images[img]][m.features[img]];
		}
		cleaned_pleno_matches.push_back(m);
	}
	return Match_and_features{cleaned_features, cleaned_pleno_matches};
}
bool contains(std::vector<Match>& v, Match m)
{
	for (auto m_ref:v)
	{
		if(m.images.size() == m_ref.images.size()){
			bool identical = true;
			for (int fea_idx = 0; fea_idx < m_ref.images.size();fea_idx++)
			{ 
				if(m.images[fea_idx] != m_ref.images[fea_idx] || m.features[fea_idx] != m_ref.features[fea_idx]){
					identical = false;
					break;
				}
			}
			if (identical) 
			{
				return true;
			}
		}
	}
	return false;
}
bool add_matches_of_feature(int img_idx, int pt_idx, std::vector<Match> &pleno_matches, std::vector<Match> &matches_of_f)
{
	bool added = false;
	for(int m = 0; m < pleno_matches.size(); ++m)
	{
		for (int fea_idx = 0; fea_idx < pleno_matches[m].images.size();fea_idx++)
		{
			if (pleno_matches[m].images[fea_idx] == img_idx && pleno_matches[m].features[fea_idx] == pt_idx && !contains(matches_of_f, pleno_matches[m]))
			{
				matches_of_f.push_back(pleno_matches[m]);
				added = true;
			}
		}		
	}
	return added;
}
Match_and_features clean_matches(std::vector<std::vector<Feature>> &features, std::vector<Match> &pleno_matches){
	std::vector<Match> cleaned_pleno_matches;
	std::vector<std::vector<bool>> visited_features;
	//unrepertoried 2D observation
	for (int cam = 0; cam < features.size(); ++cam)
	{
		std::vector<bool> visited_f_cam;
		for (int pt = 0; pt < features[cam].size();++pt)
		{
			visited_f_cam.push_back(false);
		}
		visited_features.push_back(visited_f_cam);
	}
	//merging corresponding matches
	for (int cam = 0; cam < features.size(); ++cam)
	{
		for (int pt = 0; pt < features[cam].size();++pt)
		{
			//select an unvisited 2D point
			if(!visited_features[cam][pt])
			{
				//find all its matches
				visited_features[cam][pt] = true;
				std::vector<Match> matches_of_f;
				add_matches_of_feature(cam,pt,pleno_matches,matches_of_f);
				//add the matches of its matches
				for (int m_idx = 0; m_idx < matches_of_f.size(); ++m_idx)
				{
					Match m = matches_of_f[m_idx];
					for (int fea_idx = 0; fea_idx < m.images.size();fea_idx++)
					{
						if(!visited_features[m.images[fea_idx]][m.features[fea_idx]])
						{
							visited_features[m.images[fea_idx]][m.features[fea_idx]] = true;
							add_matches_of_feature(m.images[fea_idx],m.features[fea_idx],pleno_matches,matches_of_f);
						}
					}
				}
				//merge all the found match to a single 3D point
				std::vector<std::vector<bool>> visited_features_this_point3D;
				for (int cam2 = 0; cam2 < features.size(); ++cam2)
				{
					std::vector<bool> visited_f_cam2;
					for (int pt2 = 0; pt2 < features[cam2].size();++pt2)
					{
						visited_f_cam2.push_back(false);
					}
					visited_features_this_point3D.push_back(visited_f_cam2);
				}
				Match merged_match;
				for (auto m:matches_of_f)
				{
					for (int fea_idx = 0; fea_idx < m.images.size();fea_idx++)
					{
						//std::cout << fea_idx << std::endl;
						if(!visited_features_this_point3D[m.images[fea_idx]][m.features[fea_idx]])
						{
							visited_features_this_point3D[m.images[fea_idx]][m.features[fea_idx]] = true;
							merged_match.images.push_back(m.images[fea_idx]);
							merged_match.features.push_back(m.features[fea_idx]);
						}
					}
				}
				cleaned_pleno_matches.push_back(merged_match);
			}
		}
	}

	return Match_and_features(features,cleaned_pleno_matches);
};


enum class Detector {
	ORB = 0,
	SIFT = 2
};

void parse_args(int argc, 
				char *argv[], 
				std::string& camera_name,
				std::string& image_name,
				std::string& output_camera_name,
				std::string& output_image_name,
				std::string& output_points_name,
				int& sequential,
				float& Md,
				float& md,
				bool& cleaning_features, 
				bool& cleaning_matches,
				bool& show,
				bool& pinhole,
				bool& raytrix,
				Detector& keypoints_method,
				int& nmatches)
{
	for (int i = 1; i < argc; ++i)
	{
		if ((strcmp(argv[i], "--camera") == 0) || (strcmp(argv[i], "-c") == 0))
		{
			camera_name = argv[i + 1];
			i++;
		}
		else if ((strcmp(argv[i], "--images") == 0) || (strcmp(argv[i], "-i") == 0))
		{
			image_name = (argv[i + 1]);
			i++;
		}
		else if ((strcmp(argv[i], "--oimages") == 0) || (strcmp(argv[i], "-oi") == 0))
		{
			output_image_name = (argv[i + 1]);
			i++;
		}
		else if ((strcmp(argv[i], "--ocamera") == 0) || (strcmp(argv[i], "-oc") == 0))
		{
			output_camera_name = (argv[i + 1]);
			i++;
		}
		else if ((strcmp(argv[i], "--opoints") == 0) || (strcmp(argv[i], "-op") == 0))
		{
			output_points_name = (argv[i + 1]);
			i++;
		}
		else if ((strcmp(argv[i], "--keypoint") == 0) || (strcmp(argv[i], "-k") == 0))
		{	
			if (strcmp(argv[i+1], "ORB") == 0)
				keypoints_method = Detector::ORB;
			i++;
		}
		else if ((strcmp(argv[i], "--sequential") == 0) || (strcmp(argv[i], "-s") == 0))
		{	
			sequential = std::stoi(argv[i + 1]);
			i++;
		}
		else if ((strcmp(argv[i], "-Md") == 0))
		{	
			Md = std::stof(argv[i + 1]);
			i++;
		}
		else if ((strcmp(argv[i], "-md") == 0))
		{	
			md = std::stof(argv[i + 1]);
			i++;
		}
		else if ((strcmp(argv[i], "-cf") == 0))
		{	
			cleaning_features = true;
		}
		else if ((strcmp(argv[i], "-cm") == 0))
		{	
			cleaning_matches = true;
		}
		else if ((strcmp(argv[i], "--show") == 0))
		{
			show = true;
		}
		else if ((strcmp(argv[i], "-raytrix") == 0))
		{
			raytrix = true;
		}
		else if ((strcmp(argv[i], "-pinhole") == 0))
		{
			pinhole = true;
		}
		else if ((strcmp(argv[i], "-nmatches") == 0))
		{	
			nmatches = std::stoi(argv[i + 1]);
			i++;
		}
		
	}
	std::cout << "input camera file: " << camera_name << std::endl <<
				 "input images file: " << image_name << std::endl;
}
void parse_MIA(std::string camera_name,
				std::vector<MIA>& mia,
				std::vector<Intrinsics>& intr,
				std::vector<int>& resolutions)
{
   	std::ifstream camera_file(camera_name); //open a file to perform read operation using file object
	if (camera_file.is_open()){ //checking whether the file is open
     	std::string tp;
	 	getline(camera_file, tp);
     	while(tp[0] == "#"[0])
	 		getline(camera_file, tp);
		std::stringstream  line_stream(tp);
     	while(line_stream && tp.size()> 8)
	 	{
			int camera_idx;
			std::string camera_type;
			int width, height;
			float mla_cx, mla_cy, rotation, diameter, pix, F, M, s, ml_cx, ml_cy;
			line_stream >> camera_idx >> camera_type >> width >> height >> mla_cx >> mla_cy >> rotation >> diameter >> pix >> F >> M >> s >> ml_cx >> ml_cy;
			mia.push_back(MIA(rotation, diameter, cv::Point2f(mla_cx,mla_cy)));
			intr.push_back(Intrinsics(pix,F,M,s,cv::Point2f(ml_cx,ml_cy)));
			resolutions.push_back(width);
			resolutions.push_back(height);
			if(getline(camera_file, tp))
				line_stream = std::stringstream(tp);
			else break;
	  	}
	    camera_file.close();
	}
	std::cout << "MIA number: " << mia.size() << std::endl;
}
void parse_images(std::string image_name,
					std::vector<std::string>& color_files,
					std::vector<std::string>& disp_files,
					std::vector<std::string>& mask_files,
					std::vector<int>& cameras_indices,
					std::vector<float>& max_disparities){
   	std::ifstream image_file(image_name); //open a file to perform read operation using file object
   	if (image_file.is_open()){ //checking whether the file is open
     	std::string tp;
	 	getline(image_file, tp);
     	while(tp[0] == "#"[0])
	 		getline(image_file, tp);
		std::stringstream  line_stream(tp);
     	while(line_stream && tp.size()> 8)
	 	{
			int image_idx, camera_idx;
			float rx, ry, rz, tx, ty, tz, max_disp;
			std::string color, disparity, mask;
			line_stream >> image_idx >> rx >> ry >> rz >> tx >> ty >> tz >> camera_idx >> color >> disparity >> mask >> max_disp;
			std::cout << image_idx << " " << rx << " " << ry << " " << rz << " " << tx << " " << ty << " " << tz << " " << camera_idx << " " << color << " " << disparity << " " << mask << " " << max_disp <<std::endl;
			color_files.push_back(color);
			disp_files.push_back(disparity);
			mask_files.push_back(mask);
			max_disparities.push_back(max_disp);
			cameras_indices.push_back(camera_idx-1);
			getline(image_file, tp);
			if(getline(image_file, tp))
				line_stream = std::stringstream(tp);
			else break;
	  	}
	    image_file.close();
	}
	std::cout << "Images number: " << color_files.size() << std::endl; 
}
void load_masks(std::vector<std::string>& mask_files,
				std::vector<cv::Mat>& masks_cpu){
	for(auto mask_name: mask_files){
		std::cout << mask_name << std::endl;
		cv::Mat mask = cv::imread(mask_name, cv::IMREAD_GRAYSCALE);
		if (mask.empty())
			throw std::runtime_error("cannot read " + mask_name);
		masks_cpu.push_back(mask);
	}
}
void load_color(std::vector<std::string>& color_files,
				Detector& keypoints_method,
				std::vector<std::vector<cv::KeyPoint>>& cpu_keypoints,
				std::vector<cv::Mat>& cpu_descriptors,
				std::vector<cv::Mat>& cpu_pleno,
				std::vector<cv::Mat>& masks_cpu,
				bool pinhole)
{
	cv::Ptr<cv::Feature2D> detector;
	switch (keypoints_method){
		case (Detector::ORB):
			detector = cv::ORB::create(500, 1.2f, 8, 31, 0, 2, cv::ORB::HARRIS_SCORE, 31, 20);
			break;
		default:
			detector = cv::SIFT::create();
			break;
	}
	int color_idx = 0;

	for (auto entry: color_files)
	{
		std::cout << entry << std::endl;
		cv::Mat img = cv::imread(entry, cv::IMREAD_COLOR);
		if (img.empty())
			throw std::runtime_error("cannot read " + entry);
		cpu_pleno.push_back(img);
		std::vector<cv::KeyPoint> keypoints_i;
		cv::Mat descriptors_i;
		if (pinhole)
			detector->detectAndCompute(img, cv::noArray(), keypoints_i, descriptors_i);
		else
			detector->detectAndCompute(img, masks_cpu[color_idx], keypoints_i, descriptors_i);
		std::cout << keypoints_i.size() << " keypoints" << std::endl;
		cpu_keypoints.push_back(keypoints_i);
		cpu_descriptors.push_back(descriptors_i);
		++color_idx;
	}
}
void load_disparities(std::vector<std::string>& disp_files,
						std::vector<cv::Mat>& disparities,
						std::vector<float>& max_disparities,
						cv::Size size,
						float diameter,
						bool raytrix){
	int disparity_idx = 0;
	for (auto entry: disp_files)
	{
		std::cout << entry << std::endl;
		cv::Mat img = cv::imread(entry, cv::IMREAD_GRAYSCALE);
		if (img.empty())
			throw std::runtime_error("cannot read " + entry);
		img.convertTo(img, CV_32F, max_disparities[disparity_idx] / 255.0);
		cv::resize(img, img, size);
		//cv::GaussianBlur(img, img, cv::Size(3, 3), 3);
		if (raytrix)
			img = diameter - img;
		disparities.push_back(img);
		disparity_idx ++;
	}
}

int main(int argc, char *argv[])
{
	if (argc == 1)
	{
		std::cout << "usage: calib --camera/-c <cameras.txt>" << std::endl <<
				 	 "--images/-i <images.txt>" << std::endl <<
				 	 "--ocamera/-oc <cameras.txt>" << std::endl <<
				 	 "--oimages/-oi <images.txt>" << std::endl <<
				 	 "--opoints/-op <points.txt>" << std::endl <<
				 	 "--keypoint/-k ORB/SIFT (default)" << std::endl <<
				 	 "--sequential/-s i (default -1, match all images, otherwise, match with the i following neighbours)" << std::endl <<
				 	 "-Md max accepted disparity (default 70)" << std::endl <<
				 	 "-md min accepted disparity (default 4)" << std::endl <<
				 	 "-cf (clean features)" << std::endl <<
				 	 "-cm (clean matches)" << std::endl <<
					 "-pinhole (search space=pinhole)" << std::endl <<
					 "-raytrix (the disparity maps hold the matching distance: disparity = diameter - map)" << std::endl <<
					 "-nmatches (matches kept per image pair, default 100)" << std::endl <<
					 "--show (display the matches)" << std::endl;
		return 0;
	}
	try
	{
	std::cout << "=======Step 1: parsing args======" << std::endl; 
	std::string camera_name;
	std::string image_name;
	std::string output_camera_name;
	std::string output_image_name;
	std::string output_points_name;
	int sequential = -1;
	float Md = 70;
	float md = 4;
	bool cleaning_features = false, cleaning_matches = false;
	bool show = false;
	bool pinhole = false;
	bool raytrix = false;
	Detector keypoints_method = Detector::SIFT;
	int match_number_per_image = 100;
	parse_args(argc, argv, 
				camera_name, image_name, 
				output_camera_name, output_image_name, output_points_name, 
				sequential, 
				Md, md, 
				cleaning_features, cleaning_matches, show,
				pinhole, 
				raytrix,
				keypoints_method,
				match_number_per_image);
	if (camera_name.empty() || image_name.empty() || output_camera_name.empty() || output_image_name.empty() || output_points_name.empty())
		throw std::runtime_error("-c, -i, -oc, -oi and -op are required");

	std::cout << "=======Step 2: parsing MIAs======" << std::endl;
	//read micro-images properties
	std::vector<MIA> mia;
	std::vector<Intrinsics> intr;
	std::vector<int> resolutions;
   	parse_MIA(camera_name,mia,intr,resolutions);
	std::cout << "=======Step 3: parsing images======" << std::endl;

	//read images properties
	std::vector<std::string> color_files;
	std::vector<std::string> disp_files;
	std::vector<std::string> mask_files;
	std::vector<int> cameras_indices;
	std::vector<float> max_disparities;
	parse_images(image_name, color_files, disp_files, mask_files, cameras_indices, max_disparities);
	if (mia.empty() || color_files.size() < 2)
		throw std::runtime_error("need one camera and at least two images");

	std::cout << "=======Step 4: loading masks======" << std::endl;
	std::vector<cv::Mat> masks_cpu;
	if (pinhole)
		std::cout<<"no mask to load"<<std::endl;
	else 
		load_masks(mask_files,masks_cpu);

	std::cout << "=======Step 5: loading color images======" << std::endl;
	std::vector<std::vector<cv::KeyPoint>> cpu_keypoints;
	std::vector<cv::Mat> cpu_descriptors;
	std::vector<cv::Mat> cpu_pleno;
	load_color(color_files, keypoints_method, 
				cpu_keypoints, cpu_descriptors, 
				cpu_pleno, masks_cpu, pinhole);
	const int n_images = (int)cpu_pleno.size();

	std::cout << "=======Step 6: loading disparity images======" << std::endl;
	std::vector<cv::Mat> disparities;
	load_disparities(disp_files,disparities,max_disparities,cpu_pleno[0].size(),mia[0].get_diameter(),raytrix);

	std::cout << "=======Step 7: matching images======" << std::endl;
	cv::BFMatcher matcher(keypoints_method == Detector::ORB ? cv::NORM_HAMMING : cv::NORM_L2);

	// the pairs of images to match: all of them, or each image with its `sequential` following neighbours
	std::vector<std::pair<int, int>> pairs;
	for (int i = 0; i < n_images; ++i)
	{
		int j_max = n_images;
		if (sequential > -1)
			j_max = std::min(i + 1 + sequential, n_images);
		for (int j = i + 1; j < j_max; ++j)
			pairs.push_back({i, j});
	}

	std::vector<std::vector<cv::DMatch>> all_matches;
	for (auto [i, j] : pairs)
	{
		std::vector<cv::DMatch> matches;
		if (!cpu_descriptors[i].empty() && !cpu_descriptors[j].empty())
			matcher.match(cpu_descriptors[i], cpu_descriptors[j], matches);
		std::sort(matches.begin(), matches.end(), [](cv::DMatch const &a, cv::DMatch const &b) {return a.distance < b.distance;});
		std::cout << "Initial number of matches: " << matches.size() << std::endl;
		all_matches.push_back(matches);
	}

	int tiling = 3; //tries to uniformely selects good matched points in image subdivided in tiling*tiling subimages
	cv::Mat weights = cv::getGaussianKernel(tiling,-1); //weightin to select feature rather in the middle of the image
	
	std::cout << "Selecting good matches with disparity between " << md << " and " << Md << std::endl;

	std::vector<std::vector<cv::DMatch>> all_good_matches;
	for (size_t c = 0; c < pairs.size(); ++c)
	{
		auto [i, j] = pairs[c];
		std::vector<cv::DMatch> goodmatches;
		std::vector<char> matchmask;
		for (int tx = 0; tx < tiling; ++tx)
		{
			for (int ty = 0; ty < tiling; ++ty)
			{
				int match_idx = 0;
				for (auto m : all_matches[c])
				{
					cv::Point2f pt_i = cpu_keypoints[i][m.queryIdx].pt;
					if (pt_i.x > tx*disparities[i].cols/tiling &&
					    pt_i.x < (tx+1)*disparities[i].cols/tiling &&
						pt_i.y > ty*disparities[i].rows/tiling &&
					    pt_i.y < (ty+1)*disparities[i].rows/tiling)
					{
						cv::Point2f pt_j = cpu_keypoints[j][m.trainIdx].pt;
						if (match_idx < match_number_per_image*weights.at<double>(tx)*weights.at<double>(ty) 
							&& disparities[i].at<float>(int(pt_i.y), int(pt_i.x))>md 
							&& disparities[j].at<float>(int(pt_j.y), int(pt_j.x))>md 
							&& disparities[i].at<float>(int(pt_i.y), int(pt_i.x))<Md
							&& disparities[j].at<float>(int(pt_j.y), int(pt_j.x))<Md
							&& pt_i.x>1
							&& pt_i.y>1
							&& pt_j.x>1
							&& pt_j.y>1
							)
						{
							goodmatches.push_back(m);
							matchmask.push_back(true);
							match_idx++;
						}
					}
				}
			}
		}
		std::cout << "images " << i+1 << "-" << j+1 << ": reduced to " << goodmatches.size() << " matches";
		if (!goodmatches.empty())
			std::cout << " with maximum distance of " << goodmatches.back().distance;
		std::cout << std::endl;

		if (show)
		{
			//-- Draw matches
			cv::Mat img_matches;
			cv::drawMatches(cpu_pleno[i], cpu_keypoints[i], cpu_pleno[j], cpu_keypoints[j], goodmatches, img_matches, cv::Scalar::all(-1), cv::Scalar::all(-1), matchmask);
			cv::resize(img_matches, img_matches, cv::Size(int(img_matches.cols / 3), int(img_matches.rows / 3)));
			cv::imshow("Matches", img_matches);
			cv::waitKey(0);
		}
		all_good_matches.push_back(goodmatches);
	}

	std::cout << "=======Step 8: plenoptic matching======" << std::endl;
	std::vector<std::vector<Feature>> pleno_features(n_images);
	std::vector<Match> pleno_matches;

	for (size_t c = 0; c < pairs.size(); ++c)
	{
		auto [i, j] = pairs[c];
		for (auto m : all_good_matches[c])
		{
			cv::Point2f pt_i = cpu_keypoints[i][m.queryIdx].pt;
			cv::Point2f pt_j = cpu_keypoints[j][m.trainIdx].pt;
			Feature feature_i;
			Feature feature_j;
			if(pinhole)
			{				
				feature_i = Feature(cpu_keypoints[i][m.queryIdx], disparities[i].at<float>(int(pt_i.y), int(pt_i.x)),pt_i, mia[cameras_indices[i]], intr[cameras_indices[i]], {resolutions[2*cameras_indices[i]],resolutions[2*cameras_indices[i]+1]});
				feature_j = Feature(cpu_keypoints[j][m.trainIdx], disparities[j].at<float>(int(pt_j.y), int(pt_j.x)),pt_j, mia[cameras_indices[j]], intr[cameras_indices[j]], {resolutions[2*cameras_indices[j]],resolutions[2*cameras_indices[j]+1]});
			}
			else
			{	
				feature_i = Feature(cpu_keypoints[i][m.queryIdx], disparities[i].at<float>(int(pt_i.y), int(pt_i.x)), mia[cameras_indices[i]]);
				feature_j = Feature(cpu_keypoints[j][m.trainIdx], disparities[j].at<float>(int(pt_j.y), int(pt_j.x)), mia[cameras_indices[j]]);
			}
			pleno_matches.push_back(Match{{i, j}, {(int)pleno_features[i].size(), (int)pleno_features[j].size()}});
			pleno_features[i].push_back(feature_i);
			pleno_features[j].push_back(feature_j);
		}
	}

	std::cout << "=======Step 9: cleaning================" << std::endl;

	std::vector<std::vector<Feature>> cleaned_features = pleno_features;
	std::vector<Match> cleaned_matches = pleno_matches;

	if (cleaning_features)
	{
		std::cout << "=======Step 9a: cleaning redundant features======" << std::endl;
		Match_and_features cleaned_f = clean_features(pleno_features, pleno_matches);
		cleaned_features = cleaned_f.features;
		cleaned_matches  = cleaned_f.matches;
	}
	if (cleaning_matches)
	{
		std::cout << "=======Step 9b: cleaning redundant matches======" << std::endl;
		Match_and_features cleaned_m = clean_matches(cleaned_features,cleaned_matches);
		cleaned_features = cleaned_m.features;
		cleaned_matches  = cleaned_m.matches;
	}

	std::cout << "=======Step 10: writing output camera======" << std::endl;

	std::ofstream o_cam(output_camera_name);

	o_cam << "# Camera list with one line of data per camera:" << std::endl <<
			"# CAMERA_ID, MODEL, WIDTH, HEIGHT, PARAMS[]: mla center x, mla center y, mla rotation, mla diameter, pix, F, M, s, ml center x, ml center y" <<std::endl <<
			"# Number of cameras: " << mia.size() << std::endl;
	for (int i = 0; i<mia.size();++i){
		o_cam << i+1 << " PLENOPTIC " 
			 << resolutions[2*i] << " "
			 << resolutions[2*i+1] << " "
			 << mia[i].to_stream().str() << " "
			 << intr[i].pix << " "
			 << intr[i].F << " "
			 << intr[i].M << " "
			 << intr[i].s << " "
			 << intr[i].center_ml.x << " "
			 << intr[i].center_ml.y << " " << std::endl;
	}

	std::cout << "========================output images======" << std::endl;
	int n_feature = 0;
	for (int i = 0; i<cleaned_features.size();++i)
		n_feature+=cleaned_features[i].size();
	std::ofstream o_img(output_image_name);

	o_img << "# Image list with two lines of data per image:" << std::endl <<
			 "# IMAGE_ID, QW, QX, QY, QZ, TX, TY, TZ, CAMERA_ID, NAME, NAME_DISPARITY, NAME_MASK, MAX_DISPARITY" << std::endl <<
			 "# POINTS2D[] as (X, Y, DISP, POINT3D_ID)" << std::endl <<
			 "# Number of images: " << n_images << ", mean observations per image: " << n_feature/n_images << std::endl;
	for (int i = 0; i<cleaned_features.size();++i){
		o_img << i+1 << " 0 0 0 0 0 0 " 
			 << cameras_indices[i]+1 << " "
			 << color_files[i] << " "
			 << disp_files[i] << " "
			 << mask_files[i] << " "
			 << max_disparities[i] << std::endl;
		for (int j = 0; j<cleaned_matches.size();++j){
			auto m = cleaned_matches[j];
			for	(int img = 0; img<cleaned_matches[j].images.size(); ++img)
				if (m.images[img] == i){
					o_img << cleaned_features[i][m.features[img]].to_stream(j+1).str();
				}
		}
		o_img << std::endl;
	}

	std::cout << "========================output points======" << std::endl;
	std::ofstream o_pts(output_points_name);

	o_pts << "# 3D point list with one line of data per point:" << std::endl <<
		     "# POINT3D_ID, X, Y, Z, B, G, R" << std::endl <<
			 "# Number of points: " << cleaned_matches.size() << std::endl;
	for (int i = 0; i < cleaned_matches.size(); ++i) {
		auto m = cleaned_matches[i];
		cv::Point2f color_pt = cleaned_features[m.images[0]][m.features[0]].getColorPoint();
		if (color_pt.x > 0 &&
			color_pt.x < cpu_pleno[m.images[0]].cols &&
			color_pt.y > 0 &&
			color_pt.y < cpu_pleno[m.images[0]].rows) {
			cv::Vec3b color = cpu_pleno[m.images[0]].at<cv::Vec3b>((int)color_pt.y, (int)color_pt.x);
			o_pts << i + 1 << " 0 0 0 "
				<< (int)color[0] << " " << (int)color[1] << " " << (int)color[2] << std::endl;
		}
		else {
			o_pts << i + 1 << " 0 0 0 0 0 0" << std::endl;
		}
	}
	std::cout << cleaned_matches.size() << " points written to " << output_points_name << std::endl;
	}
	catch (std::exception &e)
	{
		std::cerr << e.what() << std::endl;
		return 1;
	}
	return 0;
}
