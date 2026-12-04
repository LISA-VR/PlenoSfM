# Original authors:
#
# Universite Libre de Bruxelles, Brussels, Belgium:
#   Sarah Fachada, Sarah.Fernandes.Pinto.Fachada@ulb.be
#   Daniele Bonatto, Daniele.Bonatto@ulb.be

cmake_minimum_required(VERSION 3.16)
project(multicalib LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

# OpenCV 4.4 or later (SIFT is in features2d)
find_package(OpenCV 4.4 REQUIRED COMPONENTS core imgproc imgcodecs features2d highgui)

add_library(multicalib STATIC src/mia.cpp src/feature.cpp)
target_include_directories(multicalib PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include ${OpenCV_INCLUDE_DIRS})
target_link_libraries(multicalib PUBLIC ${OpenCV_LIBS})

add_executable(calib src/calib.cpp)
target_link_libraries(calib PRIVATE multicalib)
