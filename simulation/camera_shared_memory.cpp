#include "camera_shared_memory.hpp"
#include "performance_log.hpp"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cerrno>
#include <cmath>
#include <cstring>
#include <exception>
#include <iostream>
#include <thread>
#include <stdexcept>
#include <vector>

namespace mujocosai {
namespace {

constexpr char kMagic[8] = {'M', 'J', 'C', 'S', 'H', 'M', '4', '\0'};

template <typename T>
void write_value(std::uint8_t* destination, std::size_t offset, T value) {
  std::memcpy(destination + offset, &value, sizeof(T));
}

std::runtime_error system_error(const char* operation, const std::string& name) {
  return std::runtime_error(std::string(operation) + " `" + name + "`: " +
                            std::strerror(errno));
}

void convert_depth_to_meters(std::vector<float>* depth, const mjModel* model,
                             const mjrContext* context) {
  const double near_plane = model->vis.map.znear * model->stat.extent;
  const double far_plane = model->vis.map.zfar * model->stat.extent;
  if (near_plane <= 0.0 || far_plane <= near_plane) {
    throw std::runtime_error("Invalid MuJoCo camera clipping planes.");
  }

  double c_coefficient = -(far_plane + near_plane) / (far_plane - near_plane);
  double d_coefficient =
      -(2.0 * far_plane * near_plane) / (far_plane - near_plane);
  const bool reversed_depth = context->readDepthMap == mjDEPTH_ZEROFAR;
  if (reversed_depth) {
    c_coefficient = -0.5 * c_coefficient - 0.5;
    d_coefficient = -0.5 * d_coefficient;
  }

  for (float& raw_depth : *depth) {
    const double depth_coordinate = reversed_depth
                                        ? static_cast<double>(raw_depth)
                                        : 2.0 * static_cast<double>(raw_depth) - 1.0;
    const double meters = d_coefficient / (depth_coordinate + c_coefficient);
    raw_depth = static_cast<float>(std::isfinite(meters)
                                       ? std::clamp(meters, near_plane, far_plane)
                                       : far_plane);
  }
}

}  // namespace

CameraSharedMemoryPublisher::CameraSharedMemoryPublisher(
    const std::string& name, std::uint32_t width, std::uint32_t height,
    double rate_hz, double fovy, double near_plane, double far_plane,
    const double* camera_to_base)
    : posix_name_("/" + name),
      rgb_payload_size_(static_cast<std::size_t>(width) * height * 3),
      depth_payload_offset_(rgb_payload_size_),
      depth_payload_size_(static_cast<std::size_t>(width) * height * sizeof(float)),
      slot_size_((kCameraSlotHeaderSize + rgb_payload_size_ + depth_payload_size_ +
                  63) &
                 ~std::size_t(63)),
      mapping_size_(kCameraGlobalHeaderSize + kCameraSlotCount * slot_size_) {
  shm_unlink(posix_name_.c_str());
  file_descriptor_ = shm_open(posix_name_.c_str(), O_CREAT | O_EXCL | O_RDWR,
                              S_IRUSR | S_IWUSR);
  if (file_descriptor_ < 0) {
    throw system_error("Could not create POSIX shared memory", posix_name_);
  }
  if (ftruncate(file_descriptor_, static_cast<off_t>(mapping_size_)) != 0) {
    close_and_unlink();
    throw system_error("Could not size POSIX shared memory", posix_name_);
  }
  mapping_ = mmap(nullptr, mapping_size_, PROT_READ | PROT_WRITE, MAP_SHARED,
                  file_descriptor_, 0);
  if (mapping_ == MAP_FAILED) {
    mapping_ = nullptr;
    close_and_unlink();
    throw system_error("Could not map POSIX shared memory", posix_name_);
  }

  auto* bytes = static_cast<std::uint8_t*>(mapping_);
  std::memset(bytes, 0, mapping_size_);
  std::memcpy(bytes, kMagic, sizeof(kMagic));
  write_value(bytes, 8, kCameraSharedMemoryVersion);
  write_value(bytes, 12, static_cast<std::uint32_t>(kCameraGlobalHeaderSize));
  write_value(bytes, 16, width);
  write_value(bytes, 20, height);
  write_value(bytes, 24, static_cast<std::uint32_t>(3));
  write_value(bytes, 28, width * 3);
  write_value(bytes, 32, kCameraPixelFormatRgb8BottomLeft);
  write_value(bytes, 36, kCameraSlotCount);
  write_value(bytes, 40, static_cast<std::uint32_t>(kCameraSlotHeaderSize));
  write_value(bytes, 48, static_cast<std::uint64_t>(slot_size_));
  write_value(bytes, 56, static_cast<std::uint64_t>(mapping_size_));
  write_value(bytes, 64, static_cast<std::uint64_t>(getpid()));
  write_value(bytes, 80, rate_hz);
  write_value(bytes, 88, static_cast<std::uint64_t>(rgb_payload_size_));
  write_value(bytes, 96, static_cast<std::uint64_t>(depth_payload_offset_));
  write_value(bytes, 104, static_cast<std::uint64_t>(depth_payload_size_));
  write_value(bytes, 112, width * static_cast<std::uint32_t>(sizeof(float)));
  write_value(bytes, 116, kCameraDepthFormatFloat32CameraZBottomLeft);
  write_value(bytes, 120, kCameraPixelOriginBottomLeft);
  write_value(bytes, 128, fovy);
  write_value(bytes, 136, near_plane);
  write_value(bytes, 144, far_plane);
  std::memcpy(bytes + 152, camera_to_base, 16 * sizeof(double));
  const char camera_name[] = "top_down_camera";
  std::memcpy(bytes + 280, camera_name, sizeof(camera_name));
}

CameraSharedMemoryPublisher::~CameraSharedMemoryPublisher() {
  close_and_unlink();
}

void CameraSharedMemoryPublisher::publish(const std::uint8_t* rgb_pixels,
                                          const float* depth_pixels,
                                          std::int64_t timestamp_ns) {
  const std::uint64_t generation = next_generation_++;
  const std::size_t slot_index = generation % kCameraSlotCount;
  auto* bytes = static_cast<std::uint8_t*>(mapping_);
  auto* slot = bytes + kCameraGlobalHeaderSize + slot_index * slot_size_;

  auto* payload = slot + kCameraSlotHeaderSize;
  std::memcpy(payload, rgb_pixels, rgb_payload_size_);
  std::memcpy(payload + depth_payload_offset_, depth_pixels, depth_payload_size_);
  write_value(slot, 8, timestamp_ns);
  write_value(slot, 16,
              static_cast<std::uint64_t>(rgb_payload_size_ + depth_payload_size_));
  __atomic_store_n(reinterpret_cast<std::uint64_t*>(slot), generation,
                   __ATOMIC_RELEASE);
  __atomic_store_n(reinterpret_cast<std::uint64_t*>(bytes + 72), generation,
                   __ATOMIC_RELEASE);
}

void CameraSharedMemoryPublisher::close_and_unlink() noexcept {
  if (mapping_) {
    munmap(mapping_, mapping_size_);
    mapping_ = nullptr;
  }
  if (file_descriptor_ >= 0) {
    close(file_descriptor_);
    file_descriptor_ = -1;
  }
  if (!posix_name_.empty()) {
    shm_unlink(posix_name_.c_str());
  }
}

namespace {

std::int64_t system_time_ns() {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(
             std::chrono::system_clock::now().time_since_epoch())
      .count();
}

}  // namespace

void camera_capture_thread_main(GLFWwindow* window, const mjModel* model,
                                const mjData* simulation_data,
                                std::mutex* simulation_mutex,
                                std::atomic<bool>* shutdown_requested,
                                CameraCaptureConfig config) {
  mjData* camera_data = nullptr;
  mjvScene scene;
  mjrContext context;
  mjvCamera camera;
  mjvOption options;
  bool scene_created = false;
  bool context_created = false;

  mjv_defaultScene(&scene);
  mjr_defaultContext(&context);
  mjv_defaultCamera(&camera);
  mjv_defaultOption(&options);

  try {
    glfwMakeContextCurrent(window);
    camera_data = mj_makeData(model);
    if (!camera_data) {
      throw std::runtime_error("Could not allocate camera data.");
    }
    mjv_makeScene(model, &scene, 2000);
    scene_created = true;
    mjr_makeContext(model, &context, mjFONTSCALE_150);
    context_created = true;

    camera.type = mjCAMERA_FIXED;
    camera.fixedcamid = config.camera_id;
    {
      std::lock_guard<std::mutex> lock(*simulation_mutex);
      mj_copyData(camera_data, model, simulation_data);
    }
    const int base_id = mj_name2id(model, mjOBJ_BODY, "link0");
    if (base_id < 0 || model->cam_bodyid[config.camera_id] != 0) {
      throw std::runtime_error("Point-cloud camera must be fixed in the world and link0 must exist.");
    }
    const mjtNum* base_r = camera_data->xmat + 9 * base_id;
    const mjtNum* base_p = camera_data->xpos + 3 * base_id;
    const mjtNum* cam_r = camera_data->cam_xmat + 9 * config.camera_id;
    const mjtNum* cam_p = camera_data->cam_xpos + 3 * config.camera_id;
    double camera_to_base[16] = {};
    camera_to_base[15] = 1.0;
    for (int i = 0; i < 3; ++i) {
      for (int j = 0; j < 3; ++j) {
        for (int k = 0; k < 3; ++k)
          camera_to_base[4*i+j] += base_r[3*k+i] * cam_r[3*k+j];
      }
      for (int k = 0; k < 3; ++k)
        camera_to_base[4*i+3] += base_r[3*k+i] * (cam_p[k] - base_p[k]);
    }
    CameraSharedMemoryPublisher publisher(config.shared_memory_name,
                                          config.width, config.height,
                                          config.rate_hz, model->cam_fovy[config.camera_id],
                                          model->vis.map.znear * model->stat.extent,
                                          model->vis.map.zfar * model->stat.extent,
                                          camera_to_base);
    std::vector<std::uint8_t> pixels(
        static_cast<std::size_t>(config.width) * config.height * 3);
    std::vector<float> depth(
        static_cast<std::size_t>(config.width) * config.height);
    const mjrRect viewport = {0, 0, config.width, config.height};
    const auto period = std::chrono::duration_cast<std::chrono::steady_clock::duration>(
        std::chrono::duration<double>(1.0 / config.rate_hz));
    auto next_frame = std::chrono::steady_clock::now();
    perf::Log log("camera", {"lock_wait", "copy", "scene", "render", "read_pixels", "convert_publish", "cycle", "deadline_late"});

    while (!shutdown_requested->load()) {
      const auto begin = perf::Clock::now();
      auto locked = begin, copied = begin;
      {
        std::lock_guard<std::mutex> lock(*simulation_mutex);
        locked = perf::Clock::now();
        mj_copyData(camera_data, model, simulation_data);
        copied = perf::Clock::now();
      }
      mjv_updateScene(model, camera_data, &options, nullptr, &camera,
                      mjCAT_ALL, &scene);
      const auto scene_done = perf::Clock::now();
      mjr_setBuffer(mjFB_OFFSCREEN, &context);
      mjr_render(viewport, &scene, &context);
      const auto rendered = perf::Clock::now();
      mjr_readPixels(pixels.data(), depth.data(), viewport, &context);
      const auto read = perf::Clock::now();
      convert_depth_to_meters(&depth, model, &context);
      publisher.publish(pixels.data(), depth.data(), system_time_ns());
      const auto end = perf::Clock::now();

      next_frame += period;
      log.add({perf::ms(begin, locked), perf::ms(locked, copied), perf::ms(copied, scene_done), perf::ms(scene_done, rendered), perf::ms(rendered, read), perf::ms(read, end), perf::ms(begin, end), std::max(0.0, perf::ms(next_frame, end))}, end > next_frame);
      // A late capture cannot recreate past simulation states. Skip missed
      // slots instead of rendering a burst of stale, closely spaced frames.
      const auto now = std::chrono::steady_clock::now();
      if (next_frame <= now) {
        next_frame += ((now - next_frame) / period + 1) * period;
      }
      std::this_thread::sleep_until(next_frame);
    }
  } catch (const std::exception& error) {
    std::cerr << "Camera capture stopped: " << error.what() << "\n";
    shutdown_requested->store(true);
  }

  if (context_created) {
    mjr_freeContext(&context);
  }
  if (scene_created) {
    mjv_freeScene(&scene);
  }
  if (camera_data) {
    mj_deleteData(camera_data);
  }
  glfwMakeContextCurrent(nullptr);
}

}  // namespace mujocosai
