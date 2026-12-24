cmake_minimum_required(VERSION 3.20)
project(AuraDB VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

option(AURA_BUILD_TESTS "Build unit tests" ON)
option(AURA_BUILD_BENCHMARKS "Build benchmarks" ON)
option(AURA_SANITIZE "Build with AddressSanitizer + UBSan" OFF)
option(AURA_TSAN "Build with ThreadSanitizer (finds data races)" OFF)
option(AURA_BUILD_PYTHON "Build the Python module (pip install . sets this)" OFF)
option(AURA_BUILD_SERVER "Build the HTTP server aura_server" ON)

find_package(Threads REQUIRED)

# ---------- Engine library ----------
add_library(aura_core
  src/distance.cpp
  src/distance_avx2.cpp
  src/vector_store.cpp
  src/flat_index.cpp
  src/dataset.cpp
  src/thread_pool.cpp
  src/hnsw_index.cpp
  src/hnsw_persistence.cpp
  src/io.cpp
  src/mapped_file.cpp
  src/wal.cpp
  src/database.cpp
  src/sq8.cpp
  src/metadata.cpp
  src/tuner.cpp
)
target_include_directories(aura_core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_options(aura_core PRIVATE -Wall -Wextra -Wpedantic -Wconversion -Wshadow)
target_link_libraries(aura_core PUBLIC Threads::Threads)
# Position-independent code: lets aura_core be linked into the Python module (a shared library).
set_target_properties(aura_core PROPERTIES POSITION_INDEPENDENT_CODE ON)

if(AURA_SANITIZE)
  target_compile_options(aura_core PUBLIC -fsanitize=address,undefined -fno-omit-frame-pointer)
  target_link_options(aura_core PUBLIC -fsanitize=address,undefined)
endif()

if(AURA_TSAN)
  target_compile_options(aura_core PUBLIC -fsanitize=thread -fno-omit-frame-pointer)
  target_link_options(aura_core PUBLIC -fsanitize=thread)
endif()

# ---------- Tools ----------
add_executable(eval_sift tools/eval_sift.cpp)
target_link_libraries(eval_sift PRIVATE aura_core)
add_executable(eval_hnsw tools/eval_hnsw.cpp)
target_link_libraries(eval_hnsw PRIVATE aura_core)

# ---------- HTTP server (Step 7C) ----------
if(AURA_BUILD_SERVER)
  include(FetchContent)
  # Header-only HTTP server; no TLS/compression (put a proxy in front for HTTPS).
  set(HTTPLIB_USE_OPENSSL_IF_AVAILABLE OFF CACHE BOOL "" FORCE)
  set(HTTPLIB_USE_ZLIB_IF_AVAILABLE OFF CACHE BOOL "" FORCE)
  set(HTTPLIB_USE_BROTLI_IF_AVAILABLE OFF CACHE BOOL "" FORCE)
  FetchContent_Declare(httplib GIT_REPOSITORY https://github.com/yhirose/cpp-httplib GIT_TAG v0.18.3
                       GIT_SHALLOW TRUE)
  FetchContent_Declare(json URL https://github.com/nlohmann/json/releases/download/v3.11.3/json.tar.xz
                       DOWNLOAD_EXTRACT_TIMESTAMP TRUE)
  FetchContent_MakeAvailable(httplib json)

  add_library(aura_server_lib server/collection_manager.cpp server/http_api.cpp)
  target_include_directories(aura_server_lib PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/server)
  target_link_libraries(aura_server_lib PUBLIC aura_core httplib::httplib nlohmann_json::nlohmann_json)
  target_compile_options(aura_server_lib PRIVATE -Wall -Wextra)

  add_executable(aura_server server/main.cpp)
  target_link_libraries(aura_server PRIVATE aura_server_lib)
  install(TARGETS aura_server RUNTIME DESTINATION bin)
endif()

# ---------- Tests ----------
if(AURA_BUILD_TESTS)
  find_package(GTest REQUIRED)
  enable_testing()
  add_executable(aura_tests
    tests/test_distance.cpp
    tests/test_distance_simd.cpp
    tests/test_topk.cpp
    tests/test_vector_store.cpp
    tests/test_flat_index.cpp
    tests/test_dataset.cpp
    tests/test_thread_pool.cpp
    tests/test_hnsw_index.cpp
    tests/test_persistence.cpp
    tests/test_wal.cpp
    tests/test_database.cpp
    tests/test_segments.cpp
    tests/test_sq8.cpp
    tests/test_metadata.cpp
    tests/test_tuner.cpp
  )
  target_link_libraries(aura_tests PRIVATE aura_core GTest::gtest_main)
  if(AURA_BUILD_SERVER)
    target_sources(aura_tests PRIVATE tests/test_server.cpp)
    target_link_libraries(aura_tests PRIVATE aura_server_lib)
  endif()
  include(GoogleTest)
  gtest_discover_tests(aura_tests)
endif()

# ---------- Benchmarks ----------
if(AURA_BUILD_BENCHMARKS)
  find_package(benchmark REQUIRED)
  add_executable(aura_bench benchmarks/bench_flat.cpp)
  target_link_libraries(aura_bench PRIVATE aura_core benchmark::benchmark)
endif()

# ---------- Python module (Step 7B) ----------
if(AURA_BUILD_PYTHON)
  find_package(Python 3.9 COMPONENTS Interpreter Development.Module REQUIRED)
  find_package(pybind11 CONFIG REQUIRED)
  pybind11_add_module(auradb python/auradb.cpp)
  target_link_libraries(auradb PRIVATE aura_core)
  install(TARGETS auradb DESTINATION .)
endif()
