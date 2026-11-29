cmake_minimum_required(VERSION 3.16)
project(VkLayer_sparse_delay LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

add_compile_options($<$<CXX_COMPILER_ID:GNU,Clang>:-fno-exceptions>)
add_compile_options($<$<CXX_COMPILER_ID:MSVC>:/EHs-c->)

find_package(Vulkan REQUIRED)
find_path(XXHASH_INCLUDE_DIR xxhash.h REQUIRED)

set(SPARSE_DELAY_CORE_SOURCES
  layer/src/sd_tracker.cpp
  layer/src/sd_clock.cpp
  layer/src/sd_util.cpp
  layer/src/sd_stats.cpp
  layer/src/sd_memory.cpp
  layer/src/sd_resource.cpp
  layer/src/sd_bind.cpp
  layer/src/sd_device.cpp
  layer/src/sd_instance.cpp
  layer/src/sd_queue.cpp)

add_library(VkLayer_sparse_delay SHARED
  ${SPARSE_DELAY_CORE_SOURCES}
  layer/src/sd_layer.cpp)

target_include_directories(VkLayer_sparse_delay PRIVATE
  ${Vulkan_INCLUDE_DIRS}
  ${XXHASH_INCLUDE_DIR}
  ${CMAKE_CURRENT_SOURCE_DIR}/layer/src)

target_compile_options(VkLayer_sparse_delay PRIVATE
  $<$<CXX_COMPILER_ID:GNU,Clang>:-fvisibility=hidden -fvisibility-inlines-hidden -Wall -Wextra>
  $<$<CXX_COMPILER_ID:MSVC>:/W3>)

include(CheckIPOSupported)
check_ipo_supported(RESULT SD_IPO_SUPPORTED LANGUAGES CXX)
if(SD_IPO_SUPPORTED)
  set_target_properties(VkLayer_sparse_delay PROPERTIES
    INTERPROCEDURAL_OPTIMIZATION_RELEASE TRUE
    INTERPROCEDURAL_OPTIMIZATION_RELWITHDEBINFO TRUE
    INTERPROCEDURAL_OPTIMIZATION_MINSIZEREL TRUE)
endif()

set(SPARSE_DELAY_LIBRARY_NAME
  "${CMAKE_SHARED_LIBRARY_PREFIX}VkLayer_sparse_delay${CMAKE_SHARED_LIBRARY_SUFFIX}")

include(GNUInstallDirs)

set(SPARSE_DELAY_LIBRARY_PATH "./${SPARSE_DELAY_LIBRARY_NAME}")
configure_file(layer/VkLayer_sparse_delay.json.in
  ${CMAKE_CURRENT_BINARY_DIR}/VkLayer_sparse_delay.json @ONLY)

file(RELATIVE_PATH SPARSE_DELAY_LIBRARY_PATH
  "${CMAKE_INSTALL_FULL_DATADIR}/vulkan/explicit_layer.d"
  "${CMAKE_INSTALL_FULL_LIBDIR}/${SPARSE_DELAY_LIBRARY_NAME}")
configure_file(layer/VkLayer_sparse_delay.json.in
  ${CMAKE_CURRENT_BINARY_DIR}/VkLayer_sparse_delay.install.json @ONLY)

install(TARGETS VkLayer_sparse_delay
  LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
  RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
install(FILES ${CMAKE_CURRENT_BINARY_DIR}/VkLayer_sparse_delay.install.json
  DESTINATION ${CMAKE_INSTALL_DATADIR}/vulkan/explicit_layer.d
  RENAME VkLayer_sparse_delay.json)
