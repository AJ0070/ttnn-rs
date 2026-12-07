cmake_minimum_required(VERSION 3.22...4.2)
project(tt_shim CXX)
set(CMAKE_CXX_STANDARD 20)
add_library(tt_shim SHARED tt_shim.cpp)
find_package(TT-NN REQUIRED)
target_link_libraries(tt_shim PRIVATE TTNN::TTNN)

target_compile_definitions(tt_shim PRIVATE TT_SHIM_BUILD)
install(TARGETS tt_shim LIBRARY DESTINATION lib)
