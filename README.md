# Structure-from-motion in micro-image domain for uncalibrated plenoptic 2.0 cameras

Project page: https://lisa-vr.github.io/PlenoSfM/

Structure-from-motion for plenoptic 2.0 (focused plenoptic) cameras. It works directly on the raw micro-images, with no
calibration pattern and no conversion to subaperture views. The inputs are a set of plenoptic images, their disparity
maps and a coarse description of the camera. The outputs, in metric units, are:

- the camera poses;
- the intrinsic parameters: the distances between the main lens, the micro-lens array and the sensor, the principal
  point and the distortion;
- a point cloud.

The pipeline has three steps:

1. **Disparity maps**, one per plenoptic image (not in this repository, see below).
2. **Feature matching** between the plenoptic images, in the micro-image domain: `matching/` (C++).
3. **Initialization and bundle adjustment** on the plenoptic reprojection error: `plenosfm/` (Python).

## Code

- `matching/`: the matcher `calib` (`src/calib.cpp`), with two supporting files:
  - `mia.cpp`, the micro-image array (hexagonal lattice, micro-lens centres);
  - `feature.cpp`, the micro-image features (representative pixel).

  This is the CPU version of the code used in the paper. Its CUDA and SURF paths and the interactive matching tools are
  removed.
- `plenosfm/plenosfm.py`: the initialization (Sec. 3.5 of the paper) and the optimization loop (Sec. 3.6).
- `examples/cubes_images.txt`: the list of images of the synthetic dataset Cubes.

## Building

The matcher needs CMake 3.16 or later, a C++20 compiler and OpenCV 4.4 or later (SIFT is in `features2d`).
On Ubuntu: `sudo apt install cmake g++ libopencv-dev`.

```
cd matching
mkdir build && cd build
cmake ..
make -j
```

This writes `matching/build/calib`.

The bundle adjustment needs Python 3 with NumPy and SciPy: `pip install -r plenosfm/requirements.txt`.

## 1. Disparity maps

Each plenoptic image needs a disparity map of the same size. The map is computed in the micro-image domain, by matching
pixels of neighbouring micro-images.

The value stored for a pixel `p` is the disparity `d = D - mu(p)` in pixels, where:

- `D` is the micro-image diameter;
- `mu(p)` is the matching distance: the distance between `p` and the pixel that sees the same point in an adjacent
  micro-image (Fig. 3 of the paper).

The maps are 8- or 16-bit images. Their full range (255 or 65535) stands for a maximum disparity, given next to each
map in the image list. 0 means no disparity.

In the paper, the disparity maps were computed with the
[Plenoptic Toolbox 2.0](https://github.com/freerafiki/PlenopticToolbox2.0). Our own micro-image disparity estimation is
described in [Multiview from Micro-Lens Image of Multi-Focused Plenoptic Camera](https://lisa-vr.github.io/PlenoMultiview/)
(IC3D 2021). The synthetic datasets [Cubes and Shapes](https://zenodo.org/records/14728982) come with their disparity
maps.

## 2. Feature matching

```
calib -c cameras.txt -i images.txt -oc cameras_matched.txt -oi images_matched.txt -op points3D_matched.txt -cf -cm
```

Run it from the folder of the dataset: the paths in `images.txt` are relative to the working directory.

### `cameras.txt`

One line per camera:

```
CAMERA_ID PLENOPTIC WIDTH HEIGHT cx cy rotation D pixel_size F M s tx ty
```

| Field          | Meaning                                                                         | Unit |
| -------------- | ------------------------------------------------------------------------------- | ---- |
| `cx cy`        | centre of one micro-image                                                       | px   |
| `rotation`     | rotation of the micro-image lattice                                             | rad  |
| `D`            | diameter of the micro-images                                                    | px   |
| `pixel_size`   | size of a pixel                                                                 | mm   |
| `F`            | nominal focal length of the main lens                                           | mm   |
| `M`            | initial distance between the focal plane and the micro-lens array               | mm   |
| `s`            | initial distance between the micro-lens array and the sensor                    | mm   |
| `tx ty`        | initial principal point (usually `0 0`)                                         | mm   |

The micro-image lattice (`cx cy rotation D`) comes from a pre-calibration with white images. For Raytrix cameras, it
comes from the `calib.xml` of RxLive.

### `images.txt`

Two lines per image, in COLMAP's format with three more columns. The first line is:

```
IMAGE_ID 0 0 0 0 0 0 CAMERA_ID image.png disparity.png mask.png max_disparity
```

The second line is empty.

- The pose is unknown, so it is all zeros.
- `mask.png` is the micro-lens mask, white inside the micro-images. It is captured with a diffuser on the main lens.
- `max_disparity` is the disparity (px) that the full range of the disparity map stands for.

### Options

- `-k SIFT|ORB`: the feature detector (SIFT by default).
- `-s n`: match each image only with its `n` following images. By default, all pairs are matched.
- `-md`, `-Md`: the range of accepted disparities (px, 4 and 70 by default). A match outside it in either image is
  dropped.
- `-nmatches`: the number of matches kept per pair of images (100 by default), spread over a 3 x 3 tiling of the image.
- `-cf`, `-cm`: merge the features that are projections of the same point, and the matches that share a feature.
  Recommended.
- `-raytrix`: the disparity maps hold the matching distance `mu` instead of the disparity (`d = D - mu`).
- `-pinhole`: the images are regular pinhole images, with no micro-images.
- `--show`: display the matches of each pair.

### Outputs

Each match is converted to the representative pixel of its features: the projection of the same point that is closest
to the centre of its micro-lens. `calib` writes:

- `cameras_matched.txt`: a copy of the cameras;
- `images_matched.txt`: for each image, the observations `x y disparity point_id`;
- `points3D_matched.txt`: one line per point, with its colour.

## 3. Bundle adjustment

```
python plenosfm/plenosfm.py -c cameras_matched.txt -i images_matched.txt -p points3D_matched.txt -o model/ --alpha 20 --pitch
```

How it works:

1. The first image is placed at the origin.
2. Each observation is projected to 3D with its disparity and the initial parameters.
3. The other images are registered one after the other, each by a rigid transform (RANSAC).
4. A loop alternates outlier removal and a bundle adjustment of the plenoptic reprojection error. That error is the
   reprojection error in the representative micro-image, plus `alpha` times the disparity error.

Options:

- `--alpha`: the initial weight `alpha_0` of the disparity error (20 in the paper). It then adapts to the current
  errors; `--fixed_alpha` keeps it constant.
- `--pitch`: distinguish the micro-lens and micro-image diameters (Eq. 6 of the paper). Whether it helps depends on the
  dataset, so check the recovered camera spacing against the capture:
  - on Cubes, it is needed: without it, the camera rig is distorted;
  - on Rabbit, the run without it gives the expected camera spacing.
- `--distortion`: also optimize the 5 distortion coefficients of the main lens.
- `--pp`: keep the principal point fixed.
- `--iterations`: the maximum number of outlier removal and bundle adjustment iterations (301 by default). The loop
  stops earlier once no outlier is removed and the bundle adjustment has converged.

### Outputs

The model is written in a numbered folder every 10 iterations, and in `model/final/` after the last one. Each folder
holds:

- `cameras_pleno.txt`: the optimized plenoptic parameters;
- `cameras.txt` and `images.txt`: a pinhole camera and the poses, in COLMAP's text format;
- `points3D.txt`: the point cloud;
- `cameras.json`: the cameras in the format of the [Reference View Synthesizer](https://gitlab.com/mpeg-i-visual/rvs).

`model/log.txt` records the reprojection and disparity errors of each iteration.

## Example: Cubes

1. Download and unzip `cubes.zip` from the [synthetic datasets](https://zenodo.org/records/14728982).
2. Copy `examples/cubes_images.txt` into the unzipped `cubes/` folder.
3. From that folder, run the two steps (`PlenoSfM/` is the path to this repository):

```
PlenoSfM/matching/build/calib -c cameras.txt -i cubes_images.txt \
    -oc cameras_matched.txt -oi images_matched.txt -op points3D_matched.txt -cf -cm
python PlenoSfM/plenosfm/plenosfm.py -c cameras_matched.txt -i images_matched.txt -p points3D_matched.txt \
    -o model/ --alpha 20 --pitch
```

The nine cameras of Cubes are on a 3 x 3 grid; the recovered positions are in `model/final/cameras.json`. The
registration uses RANSAC, so the results change slightly from one run to the next.

## Citation

```bibtex
@article{dury2026structure,
  title   = {Structure-from-motion in micro-image domain for uncalibrated plenoptic 2.0 cameras},
  author  = {Dury, Sarah and Bonatto, Daniele and Sancho, Jaime and Juarez, Eduardo and Teratani, Mehrdad and Lafruit, Gauthier},
  journal = {International Journal of Computer Vision},
  volume  = {134},
  number  = {1},
  pages   = {34},
  year    = {2026},
  doi     = {10.1007/s11263-025-02612-2}
}
```

The project page (`index.html`, `static/`) is built with the
[Academic Project Page Template](https://github.com/eliahuhorwitz/Academic-project-page-template).
