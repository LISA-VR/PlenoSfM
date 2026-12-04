"""PlenoSfM: initialization and bundle adjustment of plenoptic 2.0 cameras in the micro-image domain (Sec. 3.5 and 3.6).

Reads the matches written by plenosfm_match (cameras.txt, images.txt, points3D.txt), places the first image at the
origin, registers the others from the disparity of their observations, then alternates outlier removal and bundle
adjustment on the plenoptic reprojection error. Every 10 iterations, <out>/<iteration>/ receives the model:
cameras.txt, images.txt, points3D.txt and cameras.json (RVS camera format).

Usage: python plenosfm.py -c cameras.txt -i images.txt -p points3D.txt -o out/ [--alpha 20] [--distortion] [--pitch]
"""
import math
import argparse
import numpy as np
from scipy.sparse import lil_matrix
import time
from scipy.optimize import least_squares
import json
import os

with_pitch = False
with_distortion = False
with_pp = True

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("-c", "--cameras",
                        help="path to camera file .txt", type=str, required=True)
    parser.add_argument("-i", "--images",
                        help="path to images file .txt", type=str, required=True)
    parser.add_argument("-p", "--points",
                        help="path to points3d file .txt", type=str, required=True)
    parser.add_argument("-o", "--out",
                        help="path to output folder", type=str, required=True)
    parser.add_argument("--pitch",
                        help="consider MLA - MLI diameters", action="store_true", required=False)
    parser.add_argument("--distortion",
                        help="consider distortion", action="store_true", required=False)
    parser.add_argument("--pp",
                        help="deactivate principle point", action="store_true", required=False)
    parser.add_argument("--alpha",
                        help="weight of the disparity error", type=float, default=1.0, required=False)
    parser.add_argument("--fixed_alpha",
                        help="fix the disparity error", action="store_true", required=False)
    parser.add_argument("--iterations",
                        help="number of outlier removal + bundle adjustment iterations", type=int, default=301, required=False)
    args = parser.parse_args()
    return args


def hex_to_pix(qr,mia):
    try:
        cx = np.array([mia[m]["center"][0] for m in range(mia.shape[0])])
        cy = np.array([mia[m]["center"][1] for m in range(mia.shape[0])])
        rotation = np.array([mia[m]["rotation"] for m in range(mia.shape[0])])
        diameter = np.array([mia[m]["diameter"] for m in range(mia.shape[0])])
    except:
        cx = mia["center"][0]
        cy = mia["center"][1]        
        rotation = mia["rotation"]
        diameter = mia["diameter"]
    q = qr[...,0]
    r = qr[...,1]
    x = diameter*(q+r/2.0)
    y = diameter*r*np.sqrt(3)/2.0
    ll_c=np.array([cx+(np.cos(rotation)*x-np.sin(rotation)*y),cy-(np.cos(rotation)*y+np.sin(rotation)*x)]).transpose()
    return ll_c

def pix_to_hex(xy,mia):
    try:
        cx = np.array([mia[m]["center"][0] for m in range(mia.shape[0])])
        cy = np.array([mia[m]["center"][1] for m in range(mia.shape[0])])
        rotation = np.array([mia[m]["rotation"] for m in range(mia.shape[0])])
        side = np.array([mia[m]["side"] for m in range(mia.shape[0])])
    except:
        cx = mia["center"][0]
        cy = mia["center"][1]        
        rotation = mia["rotation"]
        side = mia["side"]
    x = xy[...,0]-cx
    y = -xy[...,1]+cy
    xr =  np.cos(rotation)*x+np.sin(rotation)*y
    yr = -np.sin(rotation)*x+np.cos(rotation)*y
    qr = np.vstack([(np.sqrt(3.0)/3.0 * xr - 1.0/3.0 * yr) / side, (2.0/3.0 * yr) / side]).transpose()
    return qr

def get_mla_center_hex(pix,mia):
    hex = (pix_to_hex(pix,mia))
    qrs = np.array([hex[...,0],hex[...,1],-hex[...,0]-hex[...,1]]).transpose() 
    qrs_round = np.round(qrs)
    qrs_diff = np.abs(qrs_round-qrs)
    qrs_round[...,0][(qrs_diff[...,0]>qrs_diff[...,1]) & (qrs_diff[...,0]>qrs_diff[...,2])]=(-qrs_round[...,1]-qrs_round[...,2])[(qrs_diff[...,0]>qrs_diff[...,1]) & (qrs_diff[...,0]>qrs_diff[...,2])]
    qrs_round[...,1][(qrs_diff[...,1]>qrs_diff[...,0]) & (qrs_diff[...,1]>qrs_diff[...,2])]=(-qrs_round[...,0]-qrs_round[...,2])[(qrs_diff[...,1]>qrs_diff[...,0]) & (qrs_diff[...,1]>qrs_diff[...,2])]
    qrs_round[...,2][(qrs_diff[...,2]>qrs_diff[...,0]) & (qrs_diff[...,2]>qrs_diff[...,1])]=(-qrs_round[...,0]-qrs_round[...,1])[(qrs_diff[...,2]>qrs_diff[...,0]) & (qrs_diff[...,2]>qrs_diff[...,1])]
    
    #qrs_round = np.clip(qrs_round,-5,5)
    return qrs_round

def parse_files(args,optimized_intr_parameters):
    n_intr_param_optimized = np.count_nonzero(optimized_intr_parameters)
    n_cameras, camera_intr, mia                                                      = parse_cameras(args.cameras)    
    n_3dpoints, points_3d, colors                                                    = parse_points3D(args.points)    
    n_images, n_observations, intr_indices, extr_indices, point3d_indices, points_2d = parse_images(args.images, mia)   
    centers_2d = hex_to_pix(get_mla_center_hex(points_2d,mia[intr_indices]),mia[intr_indices])
    
    camera_intr_optimized = camera_intr[:,optimized_intr_parameters]
    camera_intr_fixed = camera_intr[:,np.invert(optimized_intr_parameters)]
    
    
    params_bundle = n_intr_param_optimized, optimized_intr_parameters, n_cameras, n_images, n_3dpoints, n_observations
    params_indices = intr_indices, extr_indices, point3d_indices
    params_fixed = camera_intr_fixed, points_2d, centers_2d, mia
    params_optimized = camera_intr_optimized, np.zeros([(n_images), 6]), points_3d
    
    return params_optimized, params_fixed, params_bundle, params_indices, colors

def parse_cameras(cameras_file):
    camera_indices = []
    camera_intr = []
    mia = []
    with open(cameras_file, mode='r') as file:
        filelines = file.readlines()
    for line in filelines:
        if line.strip() and line[0] != "#":
            params = line.split()
            idx = int(params[0])-1
            width, height = map(int, params[2:4])
            mia_cx, mia_cy, rotation, diameter, pix, F, M, s, ml_cx, ml_cy = map(float, params[4:])
            camera_intr.append([F, M, s, ml_cx, ml_cy, 0,0,0,0,0])
            mia.append({"rotation":rotation,
                        "center":np.array([mia_cx-width/2.0, mia_cy-height/2.0]),
                        "diameter":diameter,
                        "side":diameter/np.sqrt(3.0),
                        "pix": pix,
                        "shape":np.array([width,height])})
            camera_indices.append(idx)
    camera_indices = np.array(camera_indices)
    camera_intr = np.array(camera_intr)
    mia = np.array(mia)
    return camera_indices.shape[0], camera_intr[camera_indices], mia[camera_indices]

def parse_points3D(points3D_file):
    point_indices = []
    points_3d = []
    colors = []
    with open(points3D_file, mode='r') as file:
        filelines = file.readlines()
    for line in filelines:
        if line.strip() and line[0] != "#":
            params = line.split()
            idx = int(params[0])-1
            X, Y, Z = map(float, params[1:4])
            B, G, R = map(int, params[4:])
            points_3d.append([X, Y, Z])
            colors.append([B, G, R])
            point_indices.append(idx)
    point_indices = np.array(point_indices)
    points_3d = np.array(points_3d)
    colors = np.array(colors)
    return point_indices.shape[0], points_3d[point_indices], colors[point_indices]

def parse_images(image_file,mia):
    image_indices = []
    intr_indices_cam = []
    points_2d = []
    camera_extr = []
    point3d_indices = []
    intr_indices = []
    extr_indices = []
    with open(image_file, mode='r') as file:
        filelines = file.readlines()
    i0 = 0
    for i,line in enumerate(filelines):
        if line.strip() and line[0] != "#":
            i0 = i
            break
    for line in filelines[i0::2]:
        params = line.split()
        idx = int(params[0])-1
        intr_idx = int(params[7])-1
        RX, RY, RZ = map(float, params[1:4])
        TX, TY, TZ = map(float, params[4:7])
        camera_extr.append([RX, RY, RZ, TX, TY, TZ])
        image_indices.append(idx)
        intr_indices_cam.append(intr_idx)
    for img_idx,line in enumerate(filelines[i0+1::2]):
        params = np.array(line.split())
        params = params.reshape((-1,4))
        for obs_idx in range(params.shape[0]):
            PX, PY, disp = map(float, params[obs_idx,:3])
            PX = PX - mia[intr_indices_cam[img_idx]]["shape"][0]/2.0
            PY = PY - mia[intr_indices_cam[img_idx]]["shape"][1]/2.0
            if disp == 0.0:
                disp = 7.0
            #disp = disp*15/14.4
            pt3d_idx = int(params[obs_idx,3])-1
            points_2d.append([PX, PY, disp])
            extr_indices.append(image_indices[img_idx])
            intr_indices.append(intr_indices_cam[img_idx])
            point3d_indices.append(pt3d_idx)
    image_indices = np.array(image_indices)
    points_2d = np.array(points_2d)
    extr_indices = np.array(extr_indices)
    intr_indices = np.array(intr_indices)
    point3d_indices = np.array(point3d_indices)
    return image_indices.shape[0], extr_indices.shape[0], intr_indices, extr_indices, point3d_indices, points_2d

def get_sM(params_optimized):
    return params_optimized[0][0,1], params_optimized[0][0,0]

def dump_3Dmodel(folder,params_optimized, params_fixed, params_bundle, params_indices,colors,pix_error):
    n_intr_param_optimized, optimized_intr_parameters, n_cameras, n_images, n_3dpoints, n_observations = params_bundle
    intr_indices, extr_indices, point3d_indices = params_indices
    camera_intr_fixed, points_2d, centers_2d, mia = params_fixed
    camera_intr_optimized, camera_extr, points_3d = params_optimized
    camera_intr = get_camera_parameters_from_intr(camera_intr_optimized,camera_intr_fixed,params_bundle)
    create_folder(folder)
    write_cams  (folder,n_cameras, camera_intr, mia)
    write_points(folder, n_3dpoints, points_3d, colors,pix_error,point3d_indices,extr_indices)
    write_images(folder, n_images, n_observations, intr_indices, extr_indices, point3d_indices, camera_extr, points_2d)
    write_json(folder, n_images, camera_intr, camera_extr, intr_indices, extr_indices, mia)
def write_cams  (outcameras,n_cameras, camera_intr, mia):
    txt = ("# Camera list with one line of data per camera:\n"
           "# CAMERA_ID, MODEL, WIDTH, HEIGHT, PARAMS[]: mla center x, mla center y, mla rotation, mla diameter, pix, F, M, s, ml center x, ml center y\n"
           "# Number of cameras: " +str(n_cameras)+"\n")
    txt_pleno = txt
    for i in range(n_cameras):
        width, height = mia[i]["shape"][0],mia[i]["shape"][1]
        mia_cx, mia_cy= mia[i]["center"][0]+width/2, mia[i]["center"][1]+height/2
        rotation, diameter, pix = mia[i]["rotation"], mia[i]["diameter"], mia[i]["pix"]
        F, M, s, ml_cx, ml_cy = camera_intr[i,0], camera_intr[i,1],camera_intr[i,2], camera_intr[i,3],camera_intr[i,4]
        k1, k2, k3, p1, p2 = camera_intr[i,5], camera_intr[i,6],camera_intr[i,7], camera_intr[i,8],camera_intr[i,9]
        txt_pleno = txt_pleno + str(i) + " PLENOPTIC " + str(i) + " " + str(width) + " " + str(height) + " " + str(mia_cx) + " " + str(mia_cy) + " " + str(rotation) + " " + str(diameter) + " " + str(pix) + " " + str(F) + " " + str(M) + " " + str(s) + " " + str(ml_cx) + " " + str(ml_cy)  + " " + str(k1)  + " " + str(k2)  + " " + str(k3)  + " " + str(p1)  + " " + str(p2) + "\n"
        txt = txt + str(i+1) + " SIMPLE_PINHOLE " + str(width) + " " + str(height) + " " +str(F/pix) + " " + str(width/2+ml_cx/pix) + " " + str(height/2+ml_cy/pix) + "\n"
    with open(outcameras+"/cameras.txt", mode='w') as file: 
        file.write(txt)
    with open(outcameras+"/cameras_pleno.txt", mode='w') as file_pleno: 
        file_pleno.write(txt_pleno)
def write_points(outpoints, n_3dpoints, points_3d, colors, error, pts3d_indices, cameras_indices):
    txt = ("# 3D point list with one line of data per point:\n"
           "# POINT3D_ID, X, Y, Z, R, G, B, ERROR, TRACK[] as (IMAGE_ID, POINT2D_IDX)\n"
           "# Number of points: "+ str(n_3dpoints)+"\n")
    for i in range(n_3dpoints):
        X,Y,Z = points_3d[i,0], points_3d[i,1], points_3d[i,2]
        B,G,R = colors[i,0], colors[i,1], colors[i,2]
        error_total = error[pts3d_indices==i]
        camera_seeing_point = cameras_indices[pts3d_indices==i]
        points_2d_indices = np.arange(cameras_indices.shape[0])[pts3d_indices==i]
        list_points_2d = "".join(" "+str(camera_seeing_point[cidx])+ " " +str(points_2d_indices[cidx]) for cidx in range(camera_seeing_point.shape[0]))
        if camera_seeing_point.shape[0]>0:
            txt = txt + str(i+1) + " " + str(X) + " " + str(Y) + " " + str(Z) + " " + str(R) + " " + str(G) + " " + str(B) + " " + str(np.mean(error_total)) + list_points_2d+ " \n"
        #else:
        #    txt = txt + str(i+1) + " " + str(X) + " " + str(Y) + " " + str(Z) + " " + str(R) + " " + str(G) + " " + str(B) + " 0.0 \n"
    with open(outpoints+"/points3D.txt", mode='w') as file:
        file.write(txt)
def write_images(outimages, n_images, n_observations, intr_indices, extr_indices, point3d_indices, camera_extr, points_2d):
    txt = ("# Image list with two lines of data per image:\n"
           "# IMAGE_ID, QW, QX, QY, QZ, TX, TY, TZ, CAMERA_ID, NAME:\n"
           "# POINTS2D[] as (X, Y, POINT3D_ID)"+
           "# Number of images:" + str(n_images) +", mean observations per image: "+str(n_observations/n_images)+"\n")
    for i in range(n_images):
        if intr_indices[extr_indices==i].shape[0] == 0:
            print("image " + str(i) + " has been discarded !!")
        else:
            Reuler = camera_extr[i,0:3]
            #Reuler[1] = 0
            #Reuler[2] = 0
            R = EulerAnglesToRotationMatrix(Reuler)
            permute = np.array([ [1, 0 , 0], [0, 1, 0], [0, 0, 1] ] )
            R = ( np.transpose(permute).dot( (R )).dot( (permute) ) )
            QW, QX, QY, QZ = RotMat2Quaternions(R)
            T = -permute.dot(camera_extr[i,3:])
            T = R.T.dot(T)
            TX,TY,TZ = T[0], T[1], T[2]
            txt = txt + str(i+1) + " " + str(QW) + " " + str(QX) + " " + str(QY) + " " + str(QZ) + " " + str(TX) + " " + str(TY) + " " + str(TZ) + " " + str(intr_indices[extr_indices==i][0]+1) + " camera_"+ str(i) +" \n"
            for j in range(n_observations):
                if (extr_indices[j]==i):
                    X,Y = points_2d[j,0], points_2d[j,1]
                    pt_idx = point3d_indices[j]+1
                    txt = txt + str(X ) + " " + str(Y) + " " + str(pt_idx) + " "
            txt = txt + "\n"
            
            #QW, QX, QY, QZ = [1,0,0,0]
            #T = -permute.dot(camera_extr[i,3:])
            #TX,TY,TZ = T[0], T[1], T[2]
            #txt = txt + str(n_images+i+1) + " " + str(QW) + " " + str(QX) + " " + str(QY) + " " + str(QZ) + " " + str(TX) + " " + str(TY) + " " + str(TZ) + " " + str(intr_indices[extr_indices==i][0]+1) + " camera_"+ str(i) +" \n"
            #txt = txt + "\n"
    with open(outimages+"/images.txt", mode='w') as file:
        file.write(txt)

def write_json(outjson, n_images, camera_intr, camera_extr, intr_indices, extr_indices, mia):
    metadata = {
		    'Version': '3.0', 
		    'Content_name': 'plenoptic_dataset',
		    'Fps': 1,
		    'Frames_number': 1,
		    'Informative': {
		        'Converted_by': 'optimization.py',
		        'Original_units': 'mm', 
		        'New_units': 'mm' },
		    'cameras': {}
		    }
    permute = np.array([ [1, 0 , 0], [0, 1, 0], [0, 0, 1] ] )
    permuteRVS = np.array([ [0, 0, 1], [-1, 0, 0], [0, -1, 0] ] )
    cameras = []      
    for i in range(n_images):
        if intr_indices[extr_indices==i].shape[0] == 0:
            print("image " + str(i) + " has been discarded !!")
        else:
            intr_idx = intr_indices[extr_indices==i][0]
            Reuler = camera_extr[i,0:3]
            R = EulerAnglesToRotationMatrix(Reuler)
            permute = np.array([ [1, 0 , 0], [0, 1, 0], [0, 0, 1] ] )
            R = ( np.transpose(permute).dot( (R )).dot( (permute) ) )
            QW, QX, QY, QZ = RotMat2Quaternions(R)
            T = -permute.dot(camera_extr[i,3:])
            T = R.T.dot(T)
            TX,TY,TZ = T[0], T[1], T[2]
            
            Name               = "Cam_"+str(i).zfill(3)
            Name_pinhole       = "Cam_pinhole_"+str(i).zfill(3)
            w = int(mia[intr_idx]["shape"][0])
            h = int(mia[intr_idx]["shape"][1])
            mia_cx, mia_cy= mia[intr_idx]["center"][0]+w/2, mia[intr_idx]["center"][1]+h/2
            rotation, diameter, pix, F, M, s, ml_cx, ml_cy = mia[intr_idx]["rotation"], mia[intr_idx]["diameter"], mia[intr_idx]["pix"], camera_intr[intr_idx,0], camera_intr[intr_idx,1],camera_intr[intr_idx,2], camera_intr[intr_idx,3],camera_intr[intr_idx,4]
            
            Resolution         = [int(w),int(h)]
            Principle_point    = [w/2.0+ml_cx/pix,h/2.0+ml_cy/pix]
            PlenopticDiameter  = diameter
            PlenopticCenter    = [mia_cx,mia_cy]
            PlenopticPixelSize = pix
            PlenopticConfig    = 0
            if rotation > 0.5:
                PlenopticConfig = 1
            PlenopticF         = F
            PlenopticD         = F+M
            PlenopticS         = s

            R   = (QuaternionToRotationMatrix2([QW, QX, QY, QZ]) )
            R33 = ( (permuteRVS).dot( (R[0:3,0:3]) ).dot( np.transpose(permuteRVS) ) ) #todo check transpose
            EulerAngles = RotationMatrixToEulerAngles(R33)*180/math.pi
            Position = [ TX,TY,TZ,1]
            Position = -R.dot(Position)
            Position = permuteRVS.dot(np.array([Position[0],Position[1],Position[2]]))

            cam = {   'Name': Name,
                'Position': Position.tolist(), 
                'Rotation': EulerAngles.tolist(),
                'Depthmap': 1,
                'Background': 0,
                'Depth_range': [0,2000],
                'Resolution': Resolution,
                'Projection': 'Plenoptic',
                'Focal': [PlenopticF/pix,PlenopticF/pix],
                'Principle_point': Principle_point,
                'plenopticDiameter': PlenopticDiameter,
                'plenopticCenter': PlenopticCenter,
                'plenopticPixelSize': PlenopticPixelSize,
                'plenopticConfig': PlenopticConfig,
                'plenopticF': PlenopticF,
                'plenopticD': PlenopticD,
                'plenopticS': PlenopticS 
            }
            cam_pinhole = {   'Name': Name_pinhole,
                'Position': Position.tolist(), 
                'Rotation': EulerAngles.tolist(),
                'Depthmap': 1,
                'Background': 0,
                'Depth_range': [0,2000],
                'Resolution': [w/2,h/2],
                'Projection': 'Perspective',
                'Focal': [F/pix,F/pix],
                'Principle_point': [w/4,h/4]
            }

            cameras.append(cam)
            cameras.append(cam_pinhole)
    
    metadata['cameras'] = cameras
    with open(outjson+"/cameras.json", 'w') as outfile:
	    json.dump(metadata, outfile, indent=4)

def create_folder(name):
    try:
        os.mkdir(name)
        print(f"Directory '{name}' created successfully.")
    except FileExistsError:
        print(f"Directory '{name}' already exists.")
    except PermissionError:
        print(f"Permission denied: Unable to create '{name}'.")
    except Exception as e:
        print(f"An error occurred: {e}")
        

def rotz(yaw):
    cos = np.cos(yaw)
    sin = np.sin(yaw)
    try:
        matrix = np.zeros((yaw.shape[0],3,3))
    except:
        matrix = np.zeros((3,3))
    matrix[...,:2,0] = np.transpose(np.vstack((cos,sin)))
    matrix[...,:2,1] = np.transpose(np.vstack((-sin,cos)))
    matrix[...,2,2] = 1
    return matrix
    
def roty(pitch):
    cos = np.cos(pitch)
    sin = np.sin(pitch)
    try:
        matrix = np.zeros((pitch.shape[0],3,3))
    except:
        matrix = np.zeros((3,3))
    matrix[...,::2,0] = np.transpose(np.vstack((cos,-sin)))
    matrix[...,::2,2] = np.transpose(np.vstack((sin,cos)))
    matrix[...,1,1] = 1
    return matrix
    
def rotx(roll):
    cos = np.cos(roll)
    sin = np.sin(roll)
    try:
        matrix = np.zeros((roll.shape[0],3,3))
    except:
        matrix = np.zeros((3,3))
    matrix[...,1:,1] = np.transpose(np.vstack((cos,sin)))
    matrix[...,1:,2] = np.transpose(np.vstack((-sin,cos)))
    matrix[...,0,0] = 1
    return matrix

def RotMat2Quaternions(R):
	w = np.sqrt(1.0+R[0][0]+R[1][1]+R[2][2])/2.0
	q = (
	   w,
	   (-R[2][1]+R[1][2])/(4.0*w),
	   (-R[0][2]+R[2][0])/(4.0*w),
	   (-R[1][0]+R[0][1])/(4.0*w)
    )
	return q

def QuaternionToRotationMatrix2(q):
	q = q/ np.linalg.norm(q)
	R = np.transpose(np.array([[2*(q[0]*q[0]+q[1]*q[1])-1, 2*(q[1]*q[2]-q[0]*q[3]),   2*(q[1]*q[3]+q[0]*q[2]),   0],
		      [2*(q[1]*q[2]+q[0]*q[3]),   2*(q[0]*q[0]+q[2]*q[2])-1, 2*(q[2]*q[3]-q[0]*q[1]),   0],
		      [2*(q[1]*q[3]-q[0]*q[2]),   2*(q[2]*q[3]+q[0]*q[1]),   2*(q[0]*q[0]+q[3]*q[3])-1, 0],
		[0,0,0,1]]))
	return R

def EulerAnglesToRotationMatrix( EulerAngles ):
    yaw, pitch, roll = rotz(EulerAngles[...,0]),roty(EulerAngles[...,1]),rotx(EulerAngles[...,2])
    R = np.einsum("...bc,...cd->...bd",yaw,pitch)
    R = np.einsum("...bc,...cd->...bd",R,roll)
    #R = rotz(yaw).dot( roty(pitch) ).dot ( rotx(roll) )
    return R

def AllmostZero(v):
	eps = 1e-7
	return abs(v) < eps
	
def RotationMatrixToEulerAngles(R):
	yaw   = 0.0
	pitch = 0.0
	roll  = 0.0
    
	if AllmostZero( R[0,0] ) and AllmostZero( R[1,0] ) :
		yaw = np.arctan2( R[1,2], R[0,2] )
		if R[2,0] < 0.0:
			pitch = np.pi/2
		else:
			pitch = -np.pi/2
		roll = 0.0
	else:
		yaw = np.arctan2( R[1,0], R[0,0] )
		if AllmostZero( R[0,0] ) :
			pitch = np.arctan2( -R[2,0], R[1,0] / np.sin(yaw) )
		else:
			pitch = np.arctan2( -R[2,0], R[0,0] / np.cos(yaw) )
        
		roll = np.arctan2( R[2,1], R[2,2] )
    
	euler = np.array( [yaw, pitch, roll] )
    
	return euler
	return np.rad2deg(euler)

def camera_to_world(point3d,R,t,debug=False):
    if debug:
        print(t)
    return np.einsum("...bc,...c->...b",R,point3d)+t

def world_to_camera(point3d,R,t):
    return np.einsum("...cb,...c->...b",R,point3d-t)

def project_through_cam(points_3d,camera,centers_2d,mia):
    F = camera[...,0]
    M = camera[...,1]
    s = camera[...,2]
    ox = camera[...,3]
    oy = camera[...,4]
    distortion = camera[...,5:10]
    factor = 1.0
    if with_pitch:
        factor = (F+M)/(F+M+s)
    pix = np.array([mia[m]["pix"] for m in range(mia.shape[0])])
    diameter = np.array([mia[m]["diameter"] for m in range(mia.shape[0])])
    K_M = np.zeros([camera.shape[0],4,4])
    K_M[...,0,0] = F
    K_M[...,1,1] = F
    K_M[...,2,2] = F
    K_M[...,3,3] = F
    K_M[...,3,2] = -1
    points_3d_hom = np.hstack([points_3d,np.ones((points_3d.shape[0],1))])
    #projection through main lens, axes stay the same (right, bottom, forward from ml)
    point3d_ml = np.einsum("abc,ac->ab",K_M,points_3d_hom)
    hom = point3d_ml[:,3]
    hom[hom==0] = 0.00001
    hom = 1.0/hom
    #homogenous point
    point3d_mlhom = np.einsum("ab,a->ab",point3d_ml,hom)
    point3d_mlhom[...,3] = 1
    if with_distortion:
        R2 = point3d_mlhom[:,0]**2+point3d_mlhom[:,1]**2
        point3d_mlhom_ux=(point3d_mlhom[:,0]*(1+distortion[...,0]*R2+distortion[...,1]*(R2**2)+distortion[...,2]*(R2**3))
            +2*distortion[...,3]*point3d_mlhom[:,0]*point3d_mlhom[:,1]
            +distortion[...,4]*(R2+point3d_mlhom[:,0]*point3d_mlhom[:,0]))
        point3d_mlhom_uy=(point3d_mlhom[:,1]*(1+distortion[...,0]*R2+distortion[...,1]*(R2**2)+distortion[...,2]*(R2**3))
            +2*distortion[...,3]*point3d_mlhom[:,0]*point3d_mlhom[:,1]
            +distortion[...,4]*(R2+point3d_mlhom[:,1]*point3d_mlhom[:,1]))
        point3d_mlhom[...,0] = point3d_mlhom_ux
        point3d_mlhom[...,1] = point3d_mlhom_uy
    cx = centers_2d[...,0] #left 
    cy = centers_2d[...,1] #up (as image is upside down)
    T_m = np.zeros((cx.shape[0],3,4))
    T_m[...,0,0] = -1
    T_m[...,1,1] = -1 
    T_m[...,2,2] = -1
    T_m[...,0,3] = (-cx*pix+ox)*factor
    T_m[...,1,3] = (-cy*pix+oy)*factor
    T_m[...,2,3] = -F-M
    translated_point3d_ml = np.einsum("abc,ac->ab",T_m,point3d_mlhom)
    K_m = np.zeros((cx.shape[0],3,3))
    K_m[...,0,0] = s/pix
    K_m[...,1,1] = s/pix
    K_m[...,2,2] = 1
    K_m[...,0,2] = (cx-ox/pix)*factor+ox/pix
    K_m[...,1,2] = (cy-oy/pix)*factor+oy/pix
    point2d = np.einsum("abc,ac->ab",K_m,translated_point3d_ml)
    point2d_hom = np.einsum("ab,a->ab",point2d,1.0/point2d[...,2])
    disparity = s*diameter/translated_point3d_ml[...,2]
    point2d_hom[...,2] = disparity 
    invisible_points_idx = points_3d[...,2] < 0
    point2d_hom[invisible_points_idx] = np.einsum("a,b->ba",np.array([1000,1000,0]),points_3d[...,2][invisible_points_idx]-1)
    return point2d_hom#[...,:2]
    
def project(points_3d,camera_intr,camera_extr,centers_2d,mia):
    R = EulerAnglesToRotationMatrix(camera_extr[...,:3])
    #print(np.linalg.det(R))
    t = camera_extr[...,3:]
    points_3d_cam = world_to_camera(points_3d,R,t)
    pix = project_through_cam(points_3d_cam,camera_intr,centers_2d,mia)
    return pix

def deproject(point_2d,camera_intr,camera_extr,mia):
    R = EulerAnglesToRotationMatrix(camera_extr[...,:3])
    t = camera_extr[...,3:]
    points_3d_cam = deproject_through_cam(point_2d,camera_intr,mia)
    points_3d = camera_to_world(points_3d_cam,R,t)
    return points_3d
    
def deproject_through_cam(point_2d, camera, mia):
    F = camera[...,0]
    M = camera[...,1]
    s = camera[...,2]
    ox = camera[...,3]
    oy = camera[...,4]
    
    pix      = np.array([a["pix"] for a in mia])
    diameter = np.array([a["diameter"] for a in mia])
    mia_center = hex_to_pix(get_mla_center_hex(point_2d,mia),mia)
   
    factor = 1.0
    if with_pitch:
        factor = (F+M)/(F+M+s)
    cx = mia_center[...,0]*factor
    cy = mia_center[...,1]*factor
    
    disparity = point_2d[...,2]    
    
    depth_ml = s*diameter/disparity
    x_ml = pix/s*(depth_ml*(point_2d[...,0]-cx))
    y_ml = pix/s*(depth_ml*(point_2d[...,1]-cy))
    
    x = (x_ml + (cx)*pix - ox)
    y = (y_ml + (cy)*pix - oy)
    z = F+M+depth_ml
    #as it is used for initialization, no distortion implemented
    K_M = np.zeros([camera.shape[0],4,4])
    K_M[...,0,0] = F
    K_M[...,1,1] = F
    K_M[...,2,2] = F
    K_M[...,3,3] = F
    K_M[...,3,2] = -1
    w = np.ones(x.shape)
    point_3d_ml = np.array([x,y,z,w]).transpose().reshape(-1,4)
    point_3d_hom = np.einsum("abc,ac->ab",K_M,point_3d_ml)
    point_3d = np.einsum("ab,a->ab",point_3d_hom,1.0/point_3d_hom[...,3])
    return -point_3d[...,:3]

def get_bounds(params_bundle,factor = 1):
    n_intr_param_optimized, optimized_intr_parameters, n_cameras, n_images, n_3dpoints, n_observations =  params_bundle
    camera_intr_low = np.tile(np.array([  0,-10.0,0.1,-1,-1,-0.3,-0.1,-0.1,-0.1,-0.1]),n_cameras).reshape(n_cameras,-1)#F,M,s,tx,ty,k1,k2,k3,p1,p2
    camera_intr_hig = np.tile(np.array([100, 10.0,3.0, 1, 1, 0.3, 0.1, 0.1, 0.1, 0.1]),n_cameras).reshape(n_cameras,-1)#F,M,s,tx,ty,k1,k2,k3,p1,p2  
    camera_extr_low = np.tile(np.array([-2.0*math.pi/1.0,-2.0*math.pi/1.0,-2.0*math.pi/1.0,-1000*factor,-1000*factor,-1000*factor]),n_images)#R,t
    camera_extr_hig = np.tile(np.array([2.0*math.pi/1.0,2.0*math.pi/1.0,2.0*math.pi/1.0,1000*factor,1000*factor,3000*factor]),n_images)#R,t
    points_3d_low = np.tile(np.array([-1000*factor,-1000*factor,000-factor]),n_3dpoints)
    points_3d_hig = np.tile(np.array([1000*factor,  1000*factor,2000*factor]),n_3dpoints)
    
    bound_low = np.hstack((camera_intr_low[:,optimized_intr_parameters].ravel(), camera_extr_low.ravel(), points_3d_low.ravel()))
    bound_hig = np.hstack((camera_intr_hig[:,optimized_intr_parameters].ravel(), camera_extr_hig.ravel(), points_3d_hig.ravel()))
    return bound_low, bound_hig

def ransac(data,model,n,k,t,d,debug=False,return_all=False):
    """fit model parameters to data using the RANSAC algorithm
    
This implementation written from pseudocode found at
http://en.wikipedia.org/w/index.php?title=RANSAC&oldid=116358182

{{{
Given:
    data - a set of observed data points
    model - a model that can be fitted to data points
    n - the minimum number of data values required to fit the model
    k - the maximum number of iterations allowed in the algorithm
    t - a threshold value for determining when a data point fits a model
    d - the number of close data values required to assert that a model fits well to data
Return:
    bestfit - model parameters which best fit the data (or nil if no good model is found)
iterations = 0
bestfit = nil
besterr = something really large
while iterations < k {
    maybeinliers = n randomly selected values from data
    maybemodel = model parameters fitted to maybeinliers
    alsoinliers = empty set
    for every point in data not in maybeinliers {
        if point fits maybemodel with an error smaller than t
             add point to alsoinliers
    }
    if the number of elements in alsoinliers is > d {
        % this implies that we may have found a good model
        % now test how good it is
        bettermodel = model parameters fitted to all points in maybeinliers and alsoinliers
        thiserr = a measure of how well model fits these points
        if thiserr < besterr {
            bestfit = bettermodel
            besterr = thiserr
        }
    }
    increment iterations
}
return bestfit
}}}
"""
    iterations = 0
    bestfit = None
    besterr = np.inf
    best_inlier_idxs = None
    while iterations < k:
        maybe_idxs, test_idxs = random_partition(n,data.shape[0])
        maybeinliers = data[maybe_idxs,:]
        test_points = data[test_idxs]
        maybemodel = model.fit(maybeinliers)
        test_err = model.get_error( test_points, maybemodel)
        #also_idxs = test_idxs[test_err < np.max(test_err)/5.0] # select indices of rows with accepted points
        #if also_idxs.shape[0] < d:
        also_idxs = test_idxs[test_err < t] # select indices of rows with accepted points 
        also_idxs_large = test_idxs[test_err < max(2*t,400)] # select indices of rows with accepted points 
        alsoinliers = data[also_idxs,:]
        if debug:
            print ('threshold',t)
            print ('test_err.min()',test_err.min())
            print ('test_err.max()',test_err.max())
            print ('np.mean(test_err)',np.mean(test_err))
            print ('iteration %d:len(alsoinliers) = %d'%(
                iterations,len(alsoinliers)))
        if len(alsoinliers) > d:
            betterdata = np.concatenate( (maybeinliers, alsoinliers) )
            bettermodel = model.fit(betterdata)
            better_errs = model.get_error( betterdata, bettermodel)
            thiserr = np.mean( better_errs )
            if thiserr < besterr:
                bestfit = bettermodel
                besterr = thiserr
                best_inlier_idxs = np.concatenate( (maybe_idxs, also_idxs_large) )
        iterations+=1
    if bestfit is None:
        raise ValueError("did not meet fit acceptance criteria")
    if return_all:
        return bestfit, {'inliers':best_inlier_idxs}
    else:
        return bestfit

def random_partition(n,n_data):
    """return n random rows of data (and also the other len(data)-n rows)"""
    all_idxs = np.arange( n_data )
    np.random.shuffle(all_idxs)
    idxs1 = all_idxs[:n]
    idxs2 = all_idxs[n:]
    return idxs1, idxs2
    
class rigid_transform:
    def __init__(self):
        return
    def fit(self, data):
        A = data[:,:3].T
        B = data[:,3:6].T
        return rigid_transform_3D(A, B)
    def get_error( self, data, model):
        A = data[:,:3].T
        B = data[:,3:6].T
        R,t = model
        B_fit = camera_to_world(A.T,R,t.T)
        err_per_point = np.sum((B.T-B_fit)**2,axis=1) # sum squared error per row
        return err_per_point

def rigid_transform_3D(A, B):
    assert A.shape == B.shape
    num_rows, num_cols = A.shape
    if num_rows != 3:
        raise Exception(f"matrix A is not 3xN, it is {num_rows}x{num_cols}")

    num_rows, num_cols = B.shape
    if num_rows != 3:
        raise Exception(f"matrix B is not 3xN, it is {num_rows}x{num_cols}")

    # find mean column wise
    centroid_A = np.mean(A, axis=1)
    centroid_B = np.mean(B, axis=1)

    # ensure centroids are 3x1
    centroid_A = centroid_A.reshape(-1, 1)
    centroid_B = centroid_B.reshape(-1, 1)

    # subtract mean
    Am = A - centroid_A
    Bm = B - centroid_B

    H = Am @ np.transpose(Bm)

    # find rotation
    U, S, Vt = np.linalg.svd(H)
    R = np.zeros([3,3])
    R[0,0] = 1
    R[1,1] = 1
    R[2,2] = 1
    
    R = (Vt.T @ U.T)
    # special reflection case
    if np.linalg.det(R) < 0:
        #print("det(R) < R, reflection detected!, correcting for it ...")
        Vt[2,:] *= -1
        R = (Vt.T @ U.T)

    t = -R @ centroid_A + centroid_B
    
    return R, t

def find_extr(points_2d, points_3d,camera_intr,mia):
    points_3d_cam = deproject_through_cam(points_2d, camera_intr, mia)
    model = rigid_transform()
    t_min = 3
    success = False
    while not success:
        try:
            ransac_fit, ransac_data = ransac(np.hstack([points_3d_cam,points_3d]),model,
                                     np.max([3,int(points_3d.shape[0]/10)]), 10, t_min, int(points_3d.shape[0]/2), # misc. parameters
                                     debug=False,return_all=True)
            success = True
            print(t_min)
        except:
            t_min = 2*t_min
            success = False
    R,t = ransac_fit
    inliers_indices = ransac_data["inliers"]
    Reuler = RotationMatrixToEulerAngles(R)
    t = t.reshape(3)
    return np.array([Reuler[0],Reuler[1],Reuler[2],t[0],t[1],t[2]]),inliers_indices


def ravel_for_bundle(params_optimized):
    camera_intr_optimized, camera_extr, points_3d = params_optimized
    x0 = np.hstack((camera_intr_optimized.ravel(), camera_extr.ravel(), points_3d.ravel()))
    return x0
def unravel_post_bundle(x,params_bundle):
    n_intr_param_optimized, optimized_intr_parameters, n_cameras, n_images, n_3dpoints, n_observations = params_bundle
    
    camera_intr = x[:n_intr_param_optimized*n_cameras].reshape((n_cameras, n_intr_param_optimized))
    camera_extr = x[n_intr_param_optimized*n_cameras:n_intr_param_optimized*n_cameras+(n_images) * 6].reshape((n_images, 6))
    points_3d   = x[n_intr_param_optimized*n_cameras+(n_images) * 6:].reshape((n_3dpoints, 3))
        
    return camera_intr, camera_extr, points_3d

def get_camera_parameters_from_intr(camera_intr_optimized,camera_intr_fixed,params_bundle):
    n_intr_param_optimized, optimized_intr_parameters, n_cameras, n_images, n_3dpoints, n_observations = params_bundle
    n_intr_param = optimized_intr_parameters.shape[0]
    camera_intr = np.zeros((n_cameras,n_intr_param))
    camera_intr[:,optimized_intr_parameters] = camera_intr_optimized
    camera_intr[:,np.invert(optimized_intr_parameters)] = camera_intr_fixed
    return camera_intr
def get_camera_parameters_from_optimization(x,other_intr,params_bundle):
    n_intr_param_optimized, optimized_intr_parameters, n_cameras, n_images, n_3dpoints, n_observations = params_bundle
    camera_intr_optimized = x[0:n_intr_param_optimized*n_cameras].reshape((n_cameras,n_intr_param_optimized))
    return get_camera_parameters_from_intr(camera_intr_optimized,other_intr,params_bundle)
    
def print_params_bundle(params_bundle):
    n_intr_param_optimized, optimized_intr_parameters, n_cameras, n_images, n_3dpoints, n_observations = params_bundle
    n = n_intr_param_optimized * n_cameras + 6 * n_images + 3 * n_3dpoints #intrinsics, extrinsics, points
    m = 3 * n_observations     #pixels 

    print("n_camera: {}".format(n_cameras))
    print("n_images: {}".format(n_images))
    print("n_3dpoints: {}".format(n_3dpoints))
    print("Total number of parameters: {}".format(n))
    print("Total number of residuals: {}".format(m))

def print_position(x,text,n_intr_param_optimized):
    for c in range((3)):
        X = x[n_intr_param_optimized+6*c+3]
        Y = x[n_intr_param_optimized+6*c+4]
        Z = x[n_intr_param_optimized+6*c+5]
        RX = x[n_intr_param_optimized+6*c+0]
        RY = x[n_intr_param_optimized+6*c+1]
        RZ = x[n_intr_param_optimized+6*c+2]
        print(text+f" position: {X=:.2f} {Y=:.2f} {Z=:.2f} {RX=:.2f} {RY=:.2f} {RZ=:.2f}")
        
def print_intrinsics(text,params_optimized,params_fixed,params_bundle):
    camera_intr_optimized, camera_extr, points_3d = params_optimized
    camera_intr_fixed, points_2d, centers_2d, mia = params_fixed
    camera_intr = get_camera_parameters_from_intr(camera_intr_optimized,camera_intr_fixed,params_bundle)
    print(text+" F: {}".format(camera_intr[0,0]))
    print(text+" M: {}".format(camera_intr[0,1]))
    print(text+" s: {}".format(camera_intr[0,2]))
    print(text+" tx,ty: {} {}".format(camera_intr[0,3],camera_intr[0,4]))
    print(text+" dist: {} {} {}".format(camera_intr[0,5],camera_intr[0,6],camera_intr[0,7],camera_intr[0,8],camera_intr[0,9]))
        
    
def residual(params, params_bundle, params_indices, params_fixed,alpha_disp_error=1,print_debug=False):
    """Compute residuals.
    
    `params` contains camera parameters and 3-D coordinates.
    """
    n_intr_param_optimized, optimized_intr_parameters, n_cameras, n_images, n_points, n_observations = params_bundle
    intr_indices, extr_indices, point3d_indices = params_indices
    camera_intr_fixed, points_2d, centers_2d, mia = params_fixed
    
    camera_intr = get_camera_parameters_from_optimization(params, camera_intr_fixed, params_bundle)
    
    camera_extr = params[n_intr_param_optimized*n_cameras:n_intr_param_optimized*n_cameras+(n_images) * 6].reshape((n_images, 6))
    points_3d = params[n_intr_param_optimized*n_cameras+(n_images) * 6:].reshape((n_points, 3))
    points_proj = project(points_3d[point3d_indices], camera_intr[intr_indices], camera_extr[extr_indices], centers_2d, mia[intr_indices])
    if print_debug:
        print(points_proj[10])
        print(points_2d[10])
    residuals = points_proj - points_2d
    residuals[...,2] = residuals[...,2]*alpha_disp_error
    return residuals.ravel()

def bundle_adjustment_sparsity(params_bundle,params_indices,optimize_intr=True,optimize_extr=True,optimize_pts=True):
    n_intr_param, optimized_intr_parameters, n_cameras, n_images, n_points, n_observations = params_bundle
    intr_indices, extr_indices, point3d_indices = params_indices
    
    n = n_intr_param * n_cameras + 6 * (n_images) + 3 * n_points #intrinsics, extrinsics, points
    m = 3 * n_observations    #pixels + disparity
    A = lil_matrix((m, n), dtype=int)

    i = np.arange(n_observations)
    if optimize_extr:
        for s in range(6):
            A[3 * i    , n_intr_param * n_cameras + (extr_indices) * 6 + s] = 1
            A[3 * i + 1, n_intr_param * n_cameras + (extr_indices) * 6 + s] = 1
            A[3 * i + 2, n_intr_param * n_cameras + (extr_indices) * 6 + s] = 1
    if optimize_intr:
        for s in range(n_intr_param):
            A[3 * i    , intr_indices * n_intr_param + s] = 1
            A[3 * i + 1, intr_indices * n_intr_param + s] = 1
            A[3 * i + 2, intr_indices * n_intr_param + s] = 1
    if optimize_pts:
        for s in range(3):
            A[3 * i    , n_intr_param * n_cameras + (n_images) * 6 + point3d_indices * 3 + s] = 1
            A[3 * i + 1, n_intr_param * n_cameras + (n_images) * 6 + point3d_indices * 3 + s] = 1
            A[3 * i + 2, n_intr_param * n_cameras + (n_images) * 6 + point3d_indices * 3 + s] = 1

    return A

def append_log(log_file, time, reproj, disperr, s, M):
    with open(log_file, "a") as myfile:
        myfile.write(str(time) + " ; "+str(reproj) + " ; "+str(disperr) + " ; "+str(s) + " ; "+str(M) +"\n")
       
def bundle_adjust(x0, params_bundle, params_indices, params_fixed,alpha,loss="linear",optimize_intr=True,optimize_extr=True,optimize_pts=True):
    A = bundle_adjustment_sparsity(params_bundle, params_indices,optimize_intr,optimize_extr,optimize_pts)  
    bound_low,bound_hig = get_bounds(params_bundle)
    x0 = np.clip(x0, bound_low, bound_hig)  # the RANSAC initialization can land just outside the bounds
    res = least_squares(residual,x0, jac_sparsity=A, verbose=2, max_nfev=int(30.0),#*np.sqrt(trial)),
                        bounds=(bound_low,bound_hig), x_scale='jac', ftol=1e-9, xtol=1e-9, gtol=1e-9
                        , method='trf', loss=loss,#loss='arctan',#loss='soft_l1',#loss='cauchy',#loss='linear'
                        f_scale = 50.0,
                    args=( params_bundle, params_indices, params_fixed,alpha))
    return res           
               
def initialization(params_optimized, params_fixed, params_bundle, params_indices):
    
    n_intr_param_optimized, optimized_intr_parameters, n_cameras, n_images, n_3dpoints, n_observations = params_bundle
    intr_indices, extr_indices, point3d_indices = params_indices
    camera_intr_fixed, points_2d, centers_2d, mia = params_fixed
    camera_intr_optimized, camera_extr, points_3d = params_optimized
    points2d_indices = np.arange(points_2d.shape[0])
    camera_intr = get_camera_parameters_from_intr(camera_intr_optimized,camera_intr_fixed,params_bundle)
    #coarse initialisation
    is_inlier = extr_indices == -1
    #is_inlier = extr_indices > -1
    points_3d_per_camera = np.array([points_3d]*n_images)
    points_3d[point3d_indices[extr_indices == 0]] = deproject_through_cam(points_2d[extr_indices == 0], camera_intr[intr_indices[extr_indices == 0]], mia[intr_indices[extr_indices == 0]])
    points_3d_per_camera[0,...] = points_3d
    for i in range(1,n_images):
        points_visible_in_cam0_and_cam = np.isin(point3d_indices[extr_indices == i],point3d_indices[extr_indices < i])
        points_visible_in_cam0_and_cam_indices = point3d_indices[extr_indices == i][points_visible_in_cam0_and_cam]
        cam_of_visible_in_cam0_and_cam_indices = intr_indices[extr_indices == i][points_visible_in_cam0_and_cam]
        is_point3d_visible = np.isin(point3d_indices[extr_indices == i], point3d_indices[extr_indices == i][points_visible_in_cam0_and_cam])
        camera_extr[i,...], inliers_idx              = find_extr(points_2d  [extr_indices == i][is_point3d_visible], 
                                                                points_3d  [points_visible_in_cam0_and_cam_indices],
                                                                camera_intr[cam_of_visible_in_cam0_and_cam_indices],
                                                                mia        [cam_of_visible_in_cam0_and_cam_indices])
        points_3d[point3d_indices[extr_indices == i]] = deproject(points_2d  [extr_indices == i], 
                                                                camera_intr[intr_indices[extr_indices == i]], 
                                                                camera_extr.reshape(n_images,-1)[i], 
                                                                mia        [intr_indices[extr_indices == i]])
        #points_3d_per_camera[i,...][point3d_indices[extr_indices == i]]= deproject(points_2d  [extr_indices == i], 
        #                                                        camera_intr[intr_indices[extr_indices == i]], 
        #                                                        camera_extr.reshape(n_images,-1)[i], 
        #                                                        mia        [intr_indices[extr_indices == i]])
        #points_3d_per_camera[i,...][point3d_indices[extr_indices == i][is_point3d_visible][np.invert(inliers_idx)]] = 0
        #cardinalseenpoints = np.sum(np.array([np.isin(points_3d[...,0],points_3d[point3d_indices[extr_indices==k]][...,0])&
        #                                      np.isin(points_3d[...,1],points_3d[point3d_indices[extr_indices==k]][...,1])&
        #                                      np.isin(points_3d[...,2],points_3d[point3d_indices[extr_indices==k]][...,2])
        #                                      for k in range(i+1)]).astype(int),axis=0)
        #cardinalseenpoints[cardinalseenpoints<1] = 1 
        #points_3d = np.sum(points_3d_per_camera[:i+1,...],axis=0)/np.transpose(np.array([cardinalseenpoints,cardinalseenpoints,cardinalseenpoints]))
       # 
        #Bundle adjustment
        #params_optimized_minibundle = np.array([[]]), camera_extr[:i+1,...], points_3d
        #params_bundle_minibundle = 0, np.array([False,False,False,False,False,False,False,False,False,False]), n_cameras, i+1, n_3dpoints, np.count_nonzero([extr_indices <= i])
        #params_indices_minibundle = intr_indices[extr_indices <= i], extr_indices[extr_indices <= i], point3d_indices[extr_indices <= i]
        #params_fixed_minibundle = camera_intr, points_2d[extr_indices <= i], centers_2d[extr_indices <= i], mia
        #x0 = ravel_for_bundle(params_optimized_minibundle)
        #res = bundle_adjust(x0, params_bundle_minibundle, params_indices_minibundle, params_fixed_minibundle,1,optimize_extr=True)   
        #x0 = res.x
        #params_optimized_minibundle = unravel_post_bundle(x0,params_bundle_minibundle)   
        #_, camera_extr[:i+1,...], points_3d = params_optimized_minibundle
        
        
        points3d_indices_inlier = np.arange(points_3d.shape[0])[points_visible_in_cam0_and_cam_indices][inliers_idx]
        is_inlier_of_cam_i = np.isin(points2d_indices, points2d_indices[extr_indices == i][is_point3d_visible][inliers_idx])
        is_inlier_all = np.isin(point3d_indices, points3d_indices_inlier)
        is_inlier = is_inlier | is_inlier_all | is_inlier_of_cam_i
        print("reduced number of points {}%:".format(100.0*points2d_indices[extr_indices == i][is_point3d_visible][inliers_idx].shape[0]/points2d_indices[extr_indices == i][is_point3d_visible].shape[0]))
    
    params_optimized = camera_intr_optimized, camera_extr, points_3d
    f = residual(ravel_for_bundle(params_optimized),params_bundle,params_indices,params_fixed,1)
    max_error = 2*np.mean(np.abs(f))
    inliers_indices = (np.abs(f)<=max_error).reshape(-1,3)
    inliers_indices = (inliers_indices[...,0] &inliers_indices[...,1] &inliers_indices[...,2])
    #params_fixed, params_bundle, params_indices, n_observations_old = reject_outliers(params_fixed, params_bundle, params_indices, inliers_indices)
                
    return params_optimized, inliers_indices

def reject_outliers(params_fixed, params_bundle, params_indices, is_inlier):
    n_intr_param_optimized, optimized_intr_parameters, n_cameras, n_images, n_3dpoints, n_observations_init = params_bundle
    intr_indices, extr_indices, point3d_indices = params_indices
    camera_intr_fixed, points_2d, centers_2d, mia = params_fixed
    intr_indices    = (intr_indices [is_inlier])
    extr_indices    = (extr_indices [is_inlier])
    point3d_indices = (point3d_indices[is_inlier])
    points_2d       = (points_2d    [is_inlier])
    centers_2d      = (centers_2d   [is_inlier])
    params_bundle  = n_intr_param_optimized, optimized_intr_parameters, n_cameras, n_images, n_3dpoints, centers_2d.shape[0]
    params_indices = intr_indices, extr_indices, point3d_indices
    params_fixed = camera_intr_fixed, points_2d, centers_2d, mia
    return params_fixed,params_bundle,params_indices,n_observations_init
    
def seen_by_severalcam(params_indices,params_bundle):
    n_intr_param_optimized, optimized_intr_parameters, n_cameras, n_images, n_3dpoints, n_observations = params_bundle
    intr_indices, extr_indices, point3d_indices = params_indices
    points3d_seenbyseveralcameras = np.array([np.unique(extr_indices[point3d_indices==i]).shape[0]>1 for i in range(n_3dpoints)])
    return points3d_seenbyseveralcameras[point3d_indices]
       
if __name__ == "__main__":
    #x right, y bottom, z forwards
    args = parse_args()
    
    create_folder(args.out)
    
    n_intr_param = 10
    n_intr_param_optimized = 4
    if args.distortion:
        with_distortion = True
        n_intr_param_optimized = n_intr_param_optimized+5
    if args.pitch:
        with_pitch = True
    if args.pp:
        with_pp = False
        n_intr_param_optimized = n_intr_param_optimized-2
    alpha_disp_error = args.alpha
     
    optimized_intr_parameters = np.array([False, True, True, with_pp, with_pp, with_distortion, with_distortion, with_distortion, with_distortion, with_distortion])
 
    #parse matches        
    params_optimized, params_fixed, params_bundle, params_indices, colors = parse_files(args,optimized_intr_parameters)
    
    t0 = time.time()
    
    #Initialization of extrinsic and 3d points
    params_optimized, is_inlier = initialization(params_optimized, params_fixed, params_bundle, params_indices)
    params_fixed, params_bundle, params_indices, n_observations_init = reject_outliers(params_fixed, params_bundle, params_indices, is_inlier)
    
    #prepare vector with all optimized parameters
    x0 = ravel_for_bundle(params_optimized)
    bound_low,bound_hig = get_bounds(params_bundle)
    x0 = np.clip(x0, bound_low, bound_hig)
    
    print_params_bundle(params_bundle)
    
    #first estimate of the residual
    f0 = residual(x0, params_bundle, params_indices, params_fixed, 1, True)
    t1 = time.time()
    #plt.plot(f0)
    #plt.show()
    
    f = f0
    max_accepted = np.min([8000.0,np.max(f)])
    
    out_log = args.out+"/log.txt"
    with open(out_log, mode='w') as file:
        file.write("time ; reproj err ; disp err\n")
                
    #bundle adjustments
    kept_all = False
    for trial in range(1, args.iterations + 1):
        error = f.reshape(-1,3)
        pix_error = np.sqrt(error[...,0]*error[...,0]+error[...,1]*error[...,1])
        pix_error_mean = np.mean(pix_error)
        disp_error = np.abs(error[...,2])
        disp_error_mean = np.mean(disp_error)
        if not args.fixed_alpha:
            alpha_disp_error = np.min([np.max([pix_error_mean,disp_error_mean**2]), args.alpha])
        
        print("Mean reprojection error: {}".format(pix_error_mean))
        print("Mean disparity error: {}".format(disp_error_mean))
        if trial % 10 == 1:
            dump_3Dmodel(args.out+"/"+str(trial),params_optimized, params_fixed, params_bundle, params_indices,colors,pix_error)
        s,M = get_sM(params_optimized)
        append_log(out_log,t1-t0,pix_error_mean,disp_error_mean,s,M)
        
        #outlier rejection
        print("Outlier rejection threshold: {}".format(max_accepted))
        if params_bundle[-1]>n_observations_init/10: 
            #1 - points with too much error           
            inliers_indices = (np.abs(f)<=max_accepted).reshape(-1,3)
            inliers_indices = (inliers_indices[...,0] &inliers_indices[...,1] &inliers_indices[...,2])
            if (np.count_nonzero(inliers_indices)>0.98*params_bundle[-1]):
                params_fixed, params_bundle, params_indices, n_observations_old = reject_outliers(params_fixed, params_bundle, params_indices, inliers_indices)
                max_accepted    = np.max([1.0,np.min([max_accepted*0.95,np.max([np.abs(f)*0.95])])])
                kept_all = False
            else:
                max_accepted = max_accepted/0.97
                kept_all = True
                                
            #2 - points observed by 1 camera
            non_single = seen_by_severalcam(params_indices,params_bundle)
            params_fixed, params_bundle, params_indices, n_observations_old = reject_outliers(params_fixed, params_bundle, params_indices, non_single)
            print("Initial  number of observations: {}".format(n_observations_init))
            print("Previous number of observations: {}".format(n_observations_old))
            print("New      number of observations: {}".format(params_bundle[-1]))
        
        #Bundle adjustment
        x0 = ravel_for_bundle(params_optimized)
        t0 = time.time()
        res = bundle_adjust(x0, params_bundle, params_indices, params_fixed,alpha_disp_error,loss = "soft_l1")    
        t1 = time.time()
        
        print("Optimization n: {}".format(trial))
        print("Optimization took {0:.0f} seconds".format(t1 - t0))
        f = res.fun
        
        max_accepted    = np.min([max_accepted,np.max(f)])
                
        print_position(x0,   "Initial",params_bundle[0])
        print_position(res.x,"Found  ",params_bundle[0])        
        print_intrinsics("Initial",params_optimized,params_fixed,params_bundle)
            
        x0 = res.x
        f = residual(x0, params_bundle, params_indices, params_fixed, alpha_disp_error=1,print_debug=True)
        #plt.show()
        params_optimized = unravel_post_bundle(x0,params_bundle)   
        print_intrinsics("Found  ",params_optimized,params_fixed,params_bundle)
        
        if trial > 21 and kept_all:
            # stop when no outlier was removed and the bundle adjustment converged (least_squares status > 0)
            if pix_error_mean > 100:
                raise ValueError("does not converge: mean reprojection error above 100 px")
            if res.status > 0:
                print("Converged after {} iterations".format(trial))
                break

    # the model after the last iteration
    error = f.reshape(-1,3)
    dump_3Dmodel(args.out+"/final",params_optimized, params_fixed, params_bundle, params_indices,colors,np.sqrt(error[...,0]**2+error[...,1]**2))
