#pragma once

#include <GLFW/glfw3.h>
#include <mujoco/mujoco.h>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <string>

namespace mujocosai {

constexpr std::size_t kCameraGlobalHeaderSize = 128;
constexpr std::size_t kCameraSlotHeaderSize = 64;
constexpr std::uint32_t kCameraSharedMemoryVersion = 2;
constexpr std::uint32_t kCameraPixelFormatRgb8BottomLeft = 1;
constexpr std::uint32_t kCameraSlotCount = 2;

class CameraSharedMemoryPublisher {
 public:
  CameraSharedMemoryPublisher(const std::string& name, std::uint32_t width,
                              std::uint32_t height, double rate_hz);
  ~CameraSharedMemoryPublisher();

  CameraSharedMemoryPublisher(const CameraSharedMemoryPublisher&) = delete;
  CameraSharedMemoryPublisher& operator=(const CameraSharedMemoryPublisher&) =
      delete;

  void publish(const std::uint8_t* rgb_pixels, std::int64_t timestamp_ns);

 private:
  void close_and_unlink() noexcept;

  std::string posix_name_;
  int file_descriptor_ = -1;
  void* mapping_ = nullptr;
  std::size_t payload_size_ = 0;
  std::size_t slot_size_ = 0;
  std::size_t mapping_size_ = 0;
  std::uint64_t next_generation_ = 1;
};

struct CameraCaptureConfig {
  int camera_id;
  int width;
  int height;
  double rate_hz;
  const char* shared_memory_name;
};

void camera_capture_thread_main(GLFWwindow* window, const mjModel* model,
                                const mjData* simulation_data,
                                std::mutex* simulation_mutex,
                                std::atomic<bool>* shutdown_requested,
                                CameraCaptureConfig config);

}  // namespace mujocosai
