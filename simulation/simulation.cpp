#include <GLFW/glfw3.h>
#include <mujoco/mujoco.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <iostream>
#include <mutex>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>

#include "camera_shared_memory.hpp"
#include "redis_client.hpp"
#include "performance_log.hpp"

#ifndef PANDA_SCENE_PATH
#error "PANDA_SCENE_PATH must be provided by CMake"
#endif

namespace {

using Eigen::Vector3d;
using Eigen::Vector4d;
using Eigen::VectorXd;

constexpr int kArmDof = 7;
constexpr int kWindowWidth = 1200;
constexpr int kWindowHeight = 900;
constexpr int kSceneMaxGeometry = 2000;
constexpr double kSimulationFrequencyHz = 1000.0;
constexpr int kCameraWidth = 224;
constexpr int kCameraHeight = 224;
constexpr double kCameraRateHz = 30.0;
constexpr double kGripperMaxApertureMeters = 0.08;

// Reset randomization hyperparameters.
constexpr std::uint32_t kBlockRandomizationBaseSeed = 20261114;
constexpr double kSourceTableCenterX = 0.40;
constexpr double kSourceTableCenterY = 0.20;
constexpr double kTableHalfExtent = 0.15;
constexpr double kBlockHalfExtentX = 0.03;
constexpr double kBlockHalfExtentY = 0.02;
constexpr double kBlockCenterHeight = 0.07;
constexpr double kBlockPlacementClearance = 0.015;
constexpr int kBlockPlacementAttempts = 128;
constexpr double kPi = 3.14159265358979323846;

// Desired-pressure force-loop hyperparameters. The position correction and
// aperture command are normalized: 0.0 is closed and 1.0 is fully open.
constexpr double kForcePidKp = 0.005;
constexpr double kForcePidKi = 0.08;
constexpr double kForcePidKd = 0.0;
constexpr double kForcePositionDeltaX = 0.25;
constexpr double kForceIntegralLimit = 3.0;
constexpr double kForceIntegralResetOpenThreshold = 0.05;
constexpr double kForcePressureTolerance = 0.05;
constexpr double kForceSaturationEpsilon = 1e-6;

constexpr char kRedisNamespace[] = "sim";
constexpr char kResetKey[] = "franka::reset";
constexpr char kCommandedTorquesKey[] = "franka::commanded_torques";
constexpr char kGripperPositionKey[] = "franka::gripper_q_des";
constexpr char kGripperTorqueKey[] = "franka::gripper_tau";
constexpr char kDesiredPressureKey[] = "franka::desired_pressure";
constexpr char kQposKey[] = "franka::qpos";
constexpr char kQvelKey[] = "franka::qvel";
constexpr char kGripperQKey[] = "franka::gripper_q";
constexpr char kGripperDqKey[] = "franka::gripper_dq";
constexpr char kSensedForceKey[] = "franka::sensed_force";
constexpr char kLeftFingertipForceKey[] = "franka::left_fingertip_force";
constexpr char kRightFingertipForceKey[] = "franka::right_fingertip_force";
constexpr char kRectangle1PositionKey[] = "objects::rectangle_1::position";
constexpr char kRectangle1OrientationKey[] = "objects::rectangle_1::orientation";
constexpr char kRectangle2PositionKey[] = "objects::rectangle_2::position";
constexpr char kRectangle2OrientationKey[] = "objects::rectangle_2::orientation";
constexpr char kSimulationTimeKey[] = "franka::simulation_time";
constexpr char kResetGenerationKey[] = "franka::reset_generation";
constexpr char kSharedMemoryName[] = "panda_wrist_camera";

constexpr std::array<const char*, kArmDof> kArmJointNames = {
    "joint1", "joint2", "joint3", "joint4", "joint5", "joint6", "joint7"};
constexpr std::array<const char*, kArmDof> kArmActuatorNames = {
    "actuator1", "actuator2", "actuator3", "actuator4", "actuator5", "actuator6", "actuator7"};

mjModel* model = nullptr;
mjData* simulation_data = nullptr;
mjData* viewer_data = nullptr;
mjData* gravity_data = nullptr;

mjvCamera viewer_camera;
mjvOption viewer_options;
mjvScene viewer_scene;
mjrContext viewer_context;

std::mutex simulation_mutex;
std::atomic<bool> shutdown_requested = false;
std::atomic<bool> viewer_reset_requested = false;
volatile std::sig_atomic_t interrupt_requested = 0;

bool left_mouse_button = false;
bool middle_mouse_button = false;
bool right_mouse_button = false;
double previous_mouse_x = 0.0;
double previous_mouse_y = 0.0;

mujocosai::RedisClient redis_client(kRedisNamespace);
VectorXd q = VectorXd::Zero(kArmDof);
VectorXd dq = VectorXd::Zero(kArmDof);
double fingertip_force = 0.0;
double right_fingertip_force = 0.0;
Vector3d rectangle_1_position = Vector3d::Zero();
Vector4d rectangle_1_orientation = Vector4d::Zero();
Vector3d rectangle_2_position = Vector3d::Zero();
Vector4d rectangle_2_orientation = Vector4d::Zero();
std::string simulation_time_seconds;
VectorXd commanded_torques = VectorXd::Zero(kArmDof);
bool reset_requested = false;
double gripper_opening_target = 1.0;
double gripper_torque = 0.0;
double desired_pressure = 0.0;
double gripper_opening = 0.0;
double gripper_opening_velocity = 0.0;
double pressure_integral = 0.0;
double previous_pressure_error = 0.0;
double previous_gripper_opening = 1.0;
std::uint64_t reset_count = 0;
int reset_generation = 0;

std::array<int, kArmDof> arm_qpos_addresses{};
std::array<int, kArmDof> arm_dof_addresses{};
std::array<int, kArmDof> arm_actuator_ids{};
int finger_1_qpos_address = -1;
int finger_2_qpos_address = -1;
int finger_1_dof_address = -1;
int finger_2_dof_address = -1;
int gripper_position_actuator_id = -1;
int gripper_torque_actuator_id = -1;
int left_force_sensor_id = -1;
int right_force_sensor_id = -1;
int rectangle_1_body_id = -1;
int rectangle_2_body_id = -1;
int home_keyframe_id = -1;

struct FreeJointAddresses {
  int qpos = -1;
  int dof = -1;
};

std::array<FreeJointAddresses, 2> rectangle_free_joint_addresses{};

void handle_interrupt(int) {
  interrupt_requested = 1;
}

int require_id(mjtObj type, const char* name) {
  const int id = mj_name2id(model, type, name);
  if (id < 0) {
    throw std::runtime_error(std::string("Missing MuJoCo object: ") + name);
  }
  return id;
}

void resolve_model_ids() {
  for (int index = 0; index < kArmDof; ++index) {
    const int joint_id = require_id(mjOBJ_JOINT, kArmJointNames[index]);
    arm_qpos_addresses[index] = model->jnt_qposadr[joint_id];
    arm_dof_addresses[index] = model->jnt_dofadr[joint_id];
    arm_actuator_ids[index] = require_id(mjOBJ_ACTUATOR, kArmActuatorNames[index]);
  }

  const int finger_1_id = require_id(mjOBJ_JOINT, "finger_joint1");
  const int finger_2_id = require_id(mjOBJ_JOINT, "finger_joint2");
  finger_1_qpos_address = model->jnt_qposadr[finger_1_id];
  finger_2_qpos_address = model->jnt_qposadr[finger_2_id];
  finger_1_dof_address = model->jnt_dofadr[finger_1_id];
  finger_2_dof_address = model->jnt_dofadr[finger_2_id];
  gripper_position_actuator_id = require_id(mjOBJ_ACTUATOR, "gripper_position");
  gripper_torque_actuator_id = require_id(mjOBJ_ACTUATOR, "gripper_torque");
  left_force_sensor_id = require_id(mjOBJ_SENSOR, "left_fingertip_force");
  right_force_sensor_id = require_id(mjOBJ_SENSOR, "right_fingertip_force");
  rectangle_1_body_id = require_id(mjOBJ_BODY, "rectangle_1");
  rectangle_2_body_id = require_id(mjOBJ_BODY, "rectangle_2");
  const std::array<const char*, 2> free_joint_names = {
      "rectangle_1_free_joint", "rectangle_2_free_joint"};
  for (int index = 0; index < static_cast<int>(free_joint_names.size()); ++index) {
    const int joint_id = require_id(mjOBJ_JOINT, free_joint_names[index]);
    if (model->jnt_type[joint_id] != mjJNT_FREE) {
      throw std::runtime_error("Rectangle joint must be a free joint.");
    }
    rectangle_free_joint_addresses[index] = {
        model->jnt_qposadr[joint_id], model->jnt_dofadr[joint_id]};
  }
  home_keyframe_id = require_id(mjOBJ_KEY, "scene_home");
}

void zero_controls(mjData* data) {
  mju_zero(data->ctrl, model->nu);
}

void update_state() {
  for (int index = 0; index < kArmDof; ++index) {
    q(index) = simulation_data->qpos[arm_qpos_addresses[index]];
    dq(index) = simulation_data->qvel[arm_dof_addresses[index]];
  }
  const int left_sensor_address = model->sensor_adr[left_force_sensor_id];
  const int right_sensor_address = model->sensor_adr[right_force_sensor_id];
  fingertip_force = simulation_data->sensordata[left_sensor_address];
  right_fingertip_force = simulation_data->sensordata[right_sensor_address];
  for (int index = 0; index < 3; ++index) {
    rectangle_1_position(index) =
        simulation_data->xpos[3 * rectangle_1_body_id + index];
    rectangle_2_position(index) =
        simulation_data->xpos[3 * rectangle_2_body_id + index];
  }
  mju_mat2Quat(rectangle_1_orientation.data(),
               simulation_data->xmat + 9 * rectangle_1_body_id);
  mju_mat2Quat(rectangle_2_orientation.data(),
               simulation_data->xmat + 9 * rectangle_2_body_id);
  simulation_time_seconds = std::to_string(simulation_data->time);
}

void publish_state() {
  update_state();
  const double aperture = simulation_data->qpos[finger_1_qpos_address] +
                          simulation_data->qpos[finger_2_qpos_address];
  const double aperture_velocity = simulation_data->qvel[finger_1_dof_address] +
                                   simulation_data->qvel[finger_2_dof_address];
  gripper_opening = std::clamp(aperture / kGripperMaxApertureMeters, 0.0, 1.0);
  gripper_opening_velocity = aperture_velocity / kGripperMaxApertureMeters;
  redis_client.sendAllFromGroup("state");
}

void reset_pressure_controller() {
  pressure_integral = 0.0;
  previous_pressure_error = 0.0;
  previous_gripper_opening = gripper_opening;
}

void randomize_rectangles() {
  std::mt19937 generator(kBlockRandomizationBaseSeed +
                         static_cast<std::uint32_t>(reset_count++));
  const double footprint_radius = std::hypot(kBlockHalfExtentX, kBlockHalfExtentY) +
                                  kBlockPlacementClearance;
  std::uniform_real_distribution<double> x_distribution(
      kSourceTableCenterX - kTableHalfExtent + footprint_radius,
      kSourceTableCenterX + kTableHalfExtent - footprint_radius);
  std::uniform_real_distribution<double> near_y_distribution(
      kSourceTableCenterY - kTableHalfExtent + footprint_radius,
      kSourceTableCenterY - footprint_radius);
  std::uniform_real_distribution<double> far_y_distribution(
      kSourceTableCenterY + footprint_radius,
      kSourceTableCenterY + kTableHalfExtent - footprint_radius);
  std::uniform_real_distribution<double> yaw_distribution(-kPi, kPi);
  const int near_block = std::uniform_int_distribution<int>(0, 1)(generator);

  std::array<Vector3d, 2> positions{};
  for (int block = 0; block < static_cast<int>(positions.size()); ++block) {
    bool placed = false;
    for (int attempt = 0; attempt < kBlockPlacementAttempts; ++attempt) {
      const double y = block == near_block ? near_y_distribution(generator)
                                           : far_y_distribution(generator);
      const Vector3d candidate(x_distribution(generator), y,
                               kBlockCenterHeight);
      bool overlaps = false;
      for (int previous = 0; previous < block; ++previous) {
        if ((candidate.head<2>() - positions[previous].head<2>()).norm() <
            2.0 * footprint_radius) {
          overlaps = true;
          break;
        }
      }
      if (!overlaps) {
        positions[block] = candidate;
        placed = true;
        break;
      }
    }
    if (!placed) {
      throw std::runtime_error("Could not sample non-overlapping block positions.");
    }

    const FreeJointAddresses& addresses = rectangle_free_joint_addresses[block];
    const double half_yaw = 0.5 * yaw_distribution(generator);
    simulation_data->qpos[addresses.qpos + 0] = positions[block](0);
    simulation_data->qpos[addresses.qpos + 1] = positions[block](1);
    simulation_data->qpos[addresses.qpos + 2] = positions[block](2);
    simulation_data->qpos[addresses.qpos + 3] = std::cos(half_yaw);
    simulation_data->qpos[addresses.qpos + 4] = 0.0;
    simulation_data->qpos[addresses.qpos + 5] = 0.0;
    simulation_data->qpos[addresses.qpos + 6] = std::sin(half_yaw);
    mju_zero(simulation_data->qvel + addresses.dof, 6);
  }
}

void reset_simulation() {
  mj_resetDataKeyframe(model, simulation_data, home_keyframe_id);
  mju_zero(simulation_data->qvel, model->nv);
  zero_controls(simulation_data);
  randomize_rectangles();
  mj_forward(model, simulation_data);
  ++reset_generation;
  reset_requested = false;
  gripper_opening_target = 1.0;
  gripper_torque = 0.0;
  desired_pressure = 0.0;
  publish_state();
  reset_pressure_controller();
  redis_client.setBool(kResetKey, reset_requested);
  redis_client.setDouble(kGripperPositionKey, gripper_opening_target);
  redis_client.setDouble(kGripperTorqueKey, gripper_torque);
  redis_client.setDouble(kDesiredPressureKey, desired_pressure);
}

double force_controlled_gripper_opening() {
  const double nominal_opening = std::clamp(gripper_opening_target, 0.0, 1.0);
  const double requested_pressure = std::max(desired_pressure, 0.0);
  if (requested_pressure <= 0.0) {
    reset_pressure_controller();
    return nominal_opening;
  }

  if (gripper_opening > previous_gripper_opening +
                            kForceIntegralResetOpenThreshold) {
    pressure_integral = 0.0;
  }
  const double measured_pressure =
      std::max(fingertip_force, right_fingertip_force);
  const double raw_pressure_error = requested_pressure - measured_pressure;
  const double pressure_error =
      std::abs(raw_pressure_error) <= kForcePressureTolerance
          ? 0.0
          : raw_pressure_error;
  const double derivative =
      (pressure_error - previous_pressure_error) * kSimulationFrequencyHz;
  const double candidate_integral = std::clamp(
      pressure_integral + pressure_error / kSimulationFrequencyHz,
      -kForceIntegralLimit, kForceIntegralLimit);
  const double minimum_opening = std::max(0.0, nominal_opening - kForcePositionDeltaX);
  const double maximum_opening = std::min(1.0, nominal_opening + kForcePositionDeltaX);
  const auto position_from_integral = [&](double integral) {
    return nominal_opening -
           (kForcePidKp * pressure_error + kForcePidKi * integral +
            kForcePidKd * derivative);
  };

  const double candidate_position = position_from_integral(candidate_integral);
  const double clamped_position =
      std::clamp(candidate_position, minimum_opening, maximum_opening);
  const bool saturated_closing =
      clamped_position <= minimum_opening + kForceSaturationEpsilon && pressure_error > 0.0;
  const bool saturated_opening =
      clamped_position >= maximum_opening - kForceSaturationEpsilon && pressure_error < 0.0;
  if (!saturated_closing && !saturated_opening) {
    pressure_integral = candidate_integral;
  }

  previous_pressure_error = pressure_error;
  previous_gripper_opening = gripper_opening;
  return std::clamp(position_from_integral(pressure_integral),
                    minimum_opening, maximum_opening);
}

bool apply_controls() {
  redis_client.receiveAllFromGroup("controls");
  if (viewer_reset_requested.exchange(false)) {
    reset_requested = true;
  }
  if (reset_requested) {
    reset_simulation();
    return false;
  }

  mju_copy(gravity_data->qpos, simulation_data->qpos, model->nq);
  mju_zero(gravity_data->qvel, model->nv);
  mju_zero(gravity_data->qacc, model->nv);
  mj_forward(model, gravity_data);

  for (int index = 0; index < kArmDof; ++index) {
    simulation_data->ctrl[arm_actuator_ids[index]] =
        commanded_torques(index) +
        gravity_data->qfrc_bias[arm_dof_addresses[index]];
  }
  simulation_data->ctrl[gripper_position_actuator_id] =
      0.5 * kGripperMaxApertureMeters * force_controlled_gripper_opening();
  simulation_data->ctrl[gripper_torque_actuator_id] =
      gripper_torque;
  return true;
}

void simulation_loop() {
  perf::Log log("physics", {"lock_wait", "controls_redis_and_bias", "step", "publish_redis", "cycle", "deadline_late"});
  const auto period = std::chrono::duration<double>(1.0 / kSimulationFrequencyHz);
  auto next_step = std::chrono::steady_clock::now();
  try {
    while (!shutdown_requested.load() && !interrupt_requested) {
      next_step += std::chrono::duration_cast<std::chrono::steady_clock::duration>(period);
      const auto begin = perf::Clock::now();
      auto locked = begin, controlled = begin, stepped = begin, published = begin;
      {
        std::lock_guard<std::mutex> lock(simulation_mutex);
        locked = perf::Clock::now();
        const bool run_step = apply_controls();
        controlled = perf::Clock::now();
        if (run_step) {
          mj_step(model, simulation_data);
          stepped = perf::Clock::now();
          publish_state();
        } else {
          stepped = controlled;
        }
        published = perf::Clock::now();
      }
      log.add({perf::ms(begin, locked), perf::ms(locked, controlled), perf::ms(controlled, stepped), perf::ms(stepped, published), perf::ms(begin, published), std::max(0.0, perf::ms(next_step, published))}, published > next_step);
      std::this_thread::sleep_until(next_step);
    }
  } catch (const std::exception& error) {
    std::cerr << "Simulation stopped: " << error.what() << "\n";
    shutdown_requested = true;
  }
}

void keyboard(GLFWwindow* window, int key, int, int action, int) {
  if (action == GLFW_PRESS && key == GLFW_KEY_ESCAPE) {
    shutdown_requested = true;
    glfwSetWindowShouldClose(window, GLFW_TRUE);
  }
  if (action == GLFW_PRESS && key == GLFW_KEY_BACKSPACE) {
    viewer_reset_requested = true;
  }
}

void mouse_button(GLFWwindow* window, int, int, int) {
  left_mouse_button = glfwGetMouseButton(window, GLFW_MOUSE_BUTTON_LEFT) == GLFW_PRESS;
  middle_mouse_button = glfwGetMouseButton(window, GLFW_MOUSE_BUTTON_MIDDLE) == GLFW_PRESS;
  right_mouse_button = glfwGetMouseButton(window, GLFW_MOUSE_BUTTON_RIGHT) == GLFW_PRESS;
  glfwGetCursorPos(window, &previous_mouse_x, &previous_mouse_y);
}

void mouse_move(GLFWwindow* window, double mouse_x, double mouse_y) {
  if (!left_mouse_button && !middle_mouse_button && !right_mouse_button) {
    return;
  }
  const double dx = mouse_x - previous_mouse_x;
  const double dy = mouse_y - previous_mouse_y;
  previous_mouse_x = mouse_x;
  previous_mouse_y = mouse_y;

  int width = 0;
  int height = 0;
  glfwGetWindowSize(window, &width, &height);
  if (height == 0) {
    return;
  }
  const mjtMouse action = right_mouse_button ? mjMOUSE_MOVE_V
                          : left_mouse_button ? mjMOUSE_ROTATE_V
                                              : mjMOUSE_ZOOM;
  mjv_moveCamera(model, action, dx / height, dy / height, &viewer_camera);
}

void scroll(GLFWwindow*, double, double y_offset) {
  mjv_moveCamera(model, mjMOUSE_ZOOM, 0.0, -0.05 * y_offset,
                 &viewer_camera);
}

void initialize_viewer() {
  mjv_defaultCamera(&viewer_camera);
  viewer_camera.type = mjCAMERA_FREE;
  viewer_camera.azimuth = 135.0;
  viewer_camera.elevation = -20.0;
  viewer_camera.distance = 2.2;
  viewer_camera.lookat[0] = 0.0;
  viewer_camera.lookat[1] = 0.0;
  viewer_camera.lookat[2] = 0.6;
  mjv_defaultOption(&viewer_options);
  mjv_defaultScene(&viewer_scene);
  mjr_defaultContext(&viewer_context);
  mjv_makeScene(model, &viewer_scene, kSceneMaxGeometry);
  mjr_makeContext(model, &viewer_context, mjFONTSCALE_150);
}

void render_loop(GLFWwindow* window) {
  perf::Log log("viewer", {"lock_wait", "copy", "scene", "render", "overlay", "swap", "events", "frame"});
  auto fps_start = std::chrono::steady_clock::now();
  int frame_count = 0;
  double fps = 0.0;
  while (!glfwWindowShouldClose(window) && !shutdown_requested.load() &&
         !interrupt_requested) {
    const auto begin = perf::Clock::now();
    auto locked = begin, copied = begin, scene_done = begin, rendered = begin, overlay_done = begin, swapped = begin;
    {
      std::lock_guard<std::mutex> lock(simulation_mutex);
      locked = perf::Clock::now();
      mj_copyData(viewer_data, model, simulation_data);
      copied = perf::Clock::now();
    }
    mjrRect viewport = {0, 0, 0, 0};
    glfwGetFramebufferSize(window, &viewport.width, &viewport.height);
    if (viewport.width > 0 && viewport.height > 0) {
      mjv_updateScene(model, viewer_data, &viewer_options, nullptr,
                      &viewer_camera, mjCAT_ALL, &viewer_scene);
      scene_done = perf::Clock::now();
      mjr_setBuffer(mjFB_WINDOW, &viewer_context);
      mjr_render(viewport, &viewer_scene, &viewer_context);
      rendered = perf::Clock::now();
      char fps_text[64];
      std::snprintf(fps_text, sizeof(fps_text), "%.1f", fps);
      mjr_overlay(mjFONT_NORMAL, mjGRID_TOPLEFT, viewport, "FPS", fps_text,
                  &viewer_context);
      overlay_done = perf::Clock::now();
      glfwSwapBuffers(window);
      swapped = perf::Clock::now();
      ++frame_count;
      const auto now = std::chrono::steady_clock::now();
      const double elapsed = std::chrono::duration<double>(now - fps_start).count();
      if (elapsed >= 0.5) {
        fps = frame_count / elapsed;
        frame_count = 0;
        fps_start = now;
      }
    }
    glfwPollEvents();
    const auto end = perf::Clock::now();
    if (viewport.width > 0 && viewport.height > 0)
      log.add({perf::ms(begin, locked), perf::ms(locked, copied), perf::ms(copied, scene_done), perf::ms(scene_done, rendered), perf::ms(rendered, overlay_done), perf::ms(overlay_done, swapped), perf::ms(swapped, end), perf::ms(begin, end)});
  }
}

void delete_mujoco_objects() {
  if (gravity_data) {
    mj_deleteData(gravity_data);
  }
  if (viewer_data) {
    mj_deleteData(viewer_data);
  }
  if (simulation_data) {
    mj_deleteData(simulation_data);
  }
  if (model) {
    mj_deleteModel(model);
  }
}

}  // namespace

int main(int argc, char** argv) {
  bool camera_enabled = true;
  for (int i = 1; i < argc; ++i) {
    const std::string argument = argv[i];
    if (argument == "--camera") {
      camera_enabled = true;
    } else if (argument == "--no-camera") {
      camera_enabled = false;
    } else if (argument == "--help" || argument == "-h") {
      std::cout << "Usage: panda_simulation [--camera | --no-camera]\n"
                   "  --camera     Enable the recording camera (default).\n"
                   "  --no-camera  Disable the recording camera for FPS comparisons.\n";
      return 0;
    } else {
      std::cerr << "Unknown argument: " << argument << " (see --help)\n";
      return 1;
    }
  }
  GLFWwindow* viewer_window = nullptr;
  GLFWwindow* camera_window = nullptr;
  bool glfw_initialized = false;
  bool viewer_initialized = false;
  std::thread simulation_thread;
  std::thread camera_thread;
  int exit_code = 0;

  try {
    std::signal(SIGINT, handle_interrupt);
    std::signal(SIGTERM, handle_interrupt);

    char load_error[1024] = "Could not load MuJoCo scene";
    model = mj_loadXML(PANDA_SCENE_PATH, nullptr, load_error, sizeof(load_error));
    if (!model) {
      throw std::runtime_error(load_error);
    }
    resolve_model_ids();
    model->vis.global.offwidth = kCameraWidth;
    model->vis.global.offheight = kCameraHeight;

    simulation_data = mj_makeData(model);
    viewer_data = mj_makeData(model);
    gravity_data = mj_makeData(model);
    if (!simulation_data || !viewer_data || !gravity_data) {
      throw std::runtime_error("Could not allocate MuJoCo data.");
    }

    redis_client.connect();
    redis_client.createNewReceiveGroup("controls");
    redis_client.addToReceiveGroup(kCommandedTorquesKey, commanded_torques,
                                   "controls");
    redis_client.addToReceiveGroup(kResetKey, reset_requested, "controls");
    redis_client.addToReceiveGroup(kGripperPositionKey,
                                   gripper_opening_target, "controls");
    redis_client.addToReceiveGroup(kGripperTorqueKey, gripper_torque,
                                   "controls");
    redis_client.addToReceiveGroup(kDesiredPressureKey, desired_pressure,
                                   "controls");
    redis_client.createNewSendGroup("state");
    redis_client.addToSendGroup(kQposKey, q, "state");
    redis_client.addToSendGroup(kQvelKey, dq, "state");
    redis_client.addToSendGroup(kGripperQKey, gripper_opening, "state");
    redis_client.addToSendGroup(kGripperDqKey, gripper_opening_velocity,
                                "state");
    redis_client.addToSendGroup(kSensedForceKey, fingertip_force, "state");
    redis_client.addToSendGroup(kLeftFingertipForceKey, fingertip_force, "state");
    redis_client.addToSendGroup(kRightFingertipForceKey, right_fingertip_force,
                                "state");
    redis_client.addToSendGroup(kRectangle1PositionKey, rectangle_1_position,
                                "state");
    redis_client.addToSendGroup(kRectangle1OrientationKey, rectangle_1_orientation,
                                "state");
    redis_client.addToSendGroup(kRectangle2PositionKey, rectangle_2_position,
                                "state");
    redis_client.addToSendGroup(kRectangle2OrientationKey, rectangle_2_orientation,
                                "state");
    redis_client.addToSendGroup(kSimulationTimeKey, simulation_time_seconds,
                                "state");
    redis_client.addToSendGroup(kResetGenerationKey, reset_generation, "state");
    reset_simulation();

    if (!glfwInit()) {
      throw std::runtime_error("Could not initialize GLFW.");
    }
    glfw_initialized = true;
    viewer_window = glfwCreateWindow(kWindowWidth, kWindowHeight,
                                     "Panda simulation", nullptr, nullptr);
    if (!viewer_window) {
      throw std::runtime_error("Could not create viewer window.");
    }
    glfwMakeContextCurrent(viewer_window);
    glfwSwapInterval(1);
    initialize_viewer();
    viewer_initialized = true;
    glfwSetKeyCallback(viewer_window, keyboard);
    glfwSetMouseButtonCallback(viewer_window, mouse_button);
    glfwSetCursorPosCallback(viewer_window, mouse_move);
    glfwSetScrollCallback(viewer_window, scroll);

    if (camera_enabled) {
      glfwWindowHint(GLFW_VISIBLE, GLFW_FALSE);
      camera_window = glfwCreateWindow(1, 1, "camera", nullptr, viewer_window);
      glfwDefaultWindowHints();
      if (!camera_window) {
        throw std::runtime_error("Could not create camera context.");
      }
    }

    simulation_thread = std::thread(simulation_loop);
    if (camera_enabled) {
      camera_thread = std::thread(
          mujocosai::camera_capture_thread_main, camera_window, model,
          simulation_data, &simulation_mutex, &shutdown_requested,
          mujocosai::CameraCaptureConfig{require_id(mjOBJ_CAMERA, "top_down_camera"),
                                         kCameraWidth, kCameraHeight, kCameraRateHz,
                                         kSharedMemoryName});
    }

    std::cout << "Panda simulation running. Redis prefix: sim::franka::.\n";
    std::cout << "Recording camera: " << (camera_enabled ? "enabled" : "disabled") << ".\n";
    std::cout << "Viewer: left drag rotate, right drag pan, scroll zoom, "
                 "Backspace resets, Escape exits.\n";
    render_loop(viewer_window);
  } catch (const std::exception& error) {
    std::cerr << error.what() << "\n";
    exit_code = 1;
  }

  shutdown_requested = true;
  if (simulation_thread.joinable()) {
    simulation_thread.join();
  }
  if (camera_thread.joinable()) {
    camera_thread.join();
  }
  if (camera_window) {
    glfwDestroyWindow(camera_window);
  }
  if (viewer_initialized) {
    mjr_freeContext(&viewer_context);
    mjv_freeScene(&viewer_scene);
  }
  if (viewer_window) {
    glfwDestroyWindow(viewer_window);
  }
  if (glfw_initialized) {
    glfwTerminate();
  }
  delete_mujoco_objects();
  return exit_code;
}
