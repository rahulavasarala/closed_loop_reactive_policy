#include "camera_shared_memory.hpp"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <chrono>
#include <cerrno>
#include <cstring>
#include <exception>
#include <iostream>
#include <thread>
#include <stdexcept>
#include <vector>

namespace mujocosai {
namespace {

constexpr char kMagic[8] = {'M', 'J', 'C', 'S', 'H', 'M', '2', '\0'};

template <typename T>
void write_value(std::uint8_t* destination, std::size_t offset, T value) {
  std::memcpy(destination + offset, &value, sizeof(T));
}

std::runtime_error system_error(const char* operation, const std::string& name) {
  return std::runtime_error(std::string(operation) + " `" + name + "`: " +
                            std::strerror(errno));
}

}  // namespace

CameraSharedMemoryPublisher::CameraSharedMemoryPublisher(
    const std::string& name, std::uint32_t width, std::uint32_t height,
    double rate_hz)
    : posix_name_("/" + name),
      payload_size_(static_cast<std::size_t>(width) * height * 3),
      slot_size_((kCameraSlotHeaderSize + payload_size_ + 63) & ~std::size_t(63)),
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
}

CameraSharedMemoryPublisher::~CameraSharedMemoryPublisher() {
  close_and_unlink();
}

void CameraSharedMemoryPublisher::publish(const std::uint8_t* rgb_pixels,
                                          std::int64_t timestamp_ns) {
  const std::uint64_t generation = next_generation_++;
  const std::size_t slot_index = generation % kCameraSlotCount;
  auto* bytes = static_cast<std::uint8_t*>(mapping_);
  auto* slot = bytes + kCameraGlobalHeaderSize + slot_index * slot_size_;

  std::memcpy(slot + kCameraSlotHeaderSize, rgb_pixels, payload_size_);
  write_value(slot, 8, timestamp_ns);
  write_value(slot, 16, static_cast<std::uint64_t>(payload_size_));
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
    CameraSharedMemoryPublisher publisher(config.shared_memory_name,
                                          config.width, config.height,
                                          config.rate_hz);
    std::vector<std::uint8_t> pixels(
        static_cast<std::size_t>(config.width) * config.height * 3);
    const mjrRect viewport = {0, 0, config.width, config.height};
    const auto period = std::chrono::duration<double>(1.0 / config.rate_hz);
    auto next_frame = std::chrono::steady_clock::now();

    while (!shutdown_requested->load()) {
      {
        std::lock_guard<std::mutex> lock(*simulation_mutex);
        mj_copyData(camera_data, model, simulation_data);
      }
      mjv_updateScene(model, camera_data, &options, nullptr, &camera,
                      mjCAT_ALL, &scene);
      mjr_setBuffer(mjFB_OFFSCREEN, &context);
      mjr_render(viewport, &scene, &context);
      mjr_readPixels(pixels.data(), nullptr, viewport, &context);
      publisher.publish(pixels.data(), system_time_ns());

      next_frame += std::chrono::duration_cast<std::chrono::steady_clock::duration>(
          period);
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
