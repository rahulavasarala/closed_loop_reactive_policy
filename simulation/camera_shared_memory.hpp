#pragma once

#include <GLFW/glfw3.h>
#include <mujoco/mujoco.h>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <string>

namespace mujocosai {

constexpr std::size_t kCameraGlobalHeaderSize = 320;
constexpr std::size_t kCameraSlotHeaderSize = 64;
constexpr std::uint32_t kCameraSharedMemoryVersion = 4;
constexpr std::uint32_t kCameraPixelFormatRgb8BottomLeft = 1;
constexpr std::uint32_t kCameraDepthFormatFloat32CameraZBottomLeft = 1;
constexpr std::uint32_t kCameraPixelOriginBottomLeft = 1;
constexpr std::uint32_t kCameraSlotCount = 2;

class CameraSharedMemoryPublisher {
 public:
  CameraSharedMemoryPublisher(const std::string& name, std::uint32_t width,
                              std::uint32_t height, double rate_hz,
                              double fovy, double near_plane, double far_plane,
                              const double* camera_to_base);
  ~CameraSharedMemoryPublisher();

  CameraSharedMemoryPublisher(const CameraSharedMemoryPublisher&) = delete;
  CameraSharedMemoryPublisher& operator=(const CameraSharedMemoryPublisher&) =
      delete;

  void publish(const std::uint8_t* rgb_pixels, const float* depth_pixels,
               std::int64_t timestamp_ns);

 private:
  void close_and_unlink() noexcept;

  std::string posix_name_;
  int file_descriptor_ = -1;
  void* mapping_ = nullptr;
  std::size_t rgb_payload_size_ = 0;
  std::size_t depth_payload_offset_ = 0;
  std::size_t depth_payload_size_ = 0;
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
