cmake_minimum_required (VERSION 4.0)

project (neural_network LANGUAGES CXX)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

file(GLOB SOURCE
     "src/*.cpp"
     "src/*.hpp"
)

add_executable( ${PROJECT_NAME} ${SOURCE} )
