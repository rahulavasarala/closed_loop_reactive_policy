#include <GLFW/glfw3.h>
#include <mujoco/mujoco.h>

#include <array>
#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdint>
#include <exception>
#include <iostream>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>

#include "camera_shared_memory.hpp"
#include "redis_client.hpp"

#ifndef PANDA_SCENE_PATH
#error "PANDA_SCENE_PATH must be provided by CMake"
#endif

namespace {

using Eigen::Vector3d;
using Eigen::VectorXd;

constexpr int kArmDof = 7;
constexpr int kWindowWidth = 1200;
constexpr int kWindowHeight = 900;
constexpr int kSceneMaxGeometry = 2000;
constexpr double kSimulationFrequencyHz = 1000.0;
constexpr int kCameraWidth = 640;
constexpr int kCameraHeight = 480;
constexpr double kCameraRateHz = 30.0;

constexpr char kRedisNamespace[] = "sim";
constexpr char kResetKey[] = "franka::reset";
constexpr char kCommandedTorquesKey[] = "franka::commanded_torques";
constexpr char kGripperPositionKey[] = "franka::gripper_q_des";
constexpr char kGripperTorqueKey[] = "franka::gripper_tau";
constexpr char kQposKey[] = "franka::qpos";
constexpr char kQvelKey[] = "franka::qvel";
constexpr char kGripperQKey[] = "franka::gripper_q";
constexpr char kGripperDqKey[] = "franka::gripper_dq";
constexpr char kSensedForceKey[] = "franka::sensed_force";
constexpr char kSimulationTimeKey[] = "franka::simulation_time";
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
volatile std::sig_atomic_t interrupt_requested = 0;

bool left_mouse_button = false;
bool middle_mouse_button = false;
bool right_mouse_button = false;
double previous_mouse_x = 0.0;
double previous_mouse_y = 0.0;

mujocosai::RedisClient redis_client(kRedisNamespace);
VectorXd q = VectorXd::Zero(kArmDof);
VectorXd dq = VectorXd::Zero(kArmDof);
Vector3d fingertip_force = Vector3d::Zero();
std::string timestamp_ns;
VectorXd commanded_torques = VectorXd::Zero(kArmDof);
bool reset_requested = false;
double gripper_aperture_target = 0.08;
double gripper_torque = 0.0;
double gripper_aperture = 0.0;
double gripper_aperture_velocity = 0.0;

std::array<int, kArmDof> arm_qpos_addresses{};
std::array<int, kArmDof> arm_dof_addresses{};
std::array<int, kArmDof> arm_actuator_ids{};
int finger_1_qpos_address = -1;
int finger_2_qpos_address = -1;
int finger_1_dof_address = -1;
int finger_2_dof_address = -1;
int gripper_position_actuator_id = -1;
int gripper_torque_actuator_id = -1;
int force_sensor_id = -1;
int home_keyframe_id = -1;

std::int64_t system_time_ns() {
  return std::chrono::duration_cast<std::chrono::nanoseconds>(
             std::chrono::system_clock::now().time_since_epoch())
      .count();
}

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
  force_sensor_id = require_id(mjOBJ_SENSOR, "left_fingertip_force");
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
  const int sensor_address = model->sensor_adr[force_sensor_id];
  for (int index = 0; index < 3; ++index) {
    fingertip_force(index) = simulation_data->sensordata[sensor_address + index];
  }
  timestamp_ns = std::to_string(system_time_ns());
}

void publish_state() {
  update_state();
  const double aperture = simulation_data->qpos[finger_1_qpos_address] +
                          simulation_data->qpos[finger_2_qpos_address];
  const double aperture_velocity = simulation_data->qvel[finger_1_dof_address] +
                                   simulation_data->qvel[finger_2_dof_address];
  gripper_aperture = aperture;
  gripper_aperture_velocity = aperture_velocity;
  redis_client.sendAllFromGroup("state");
}

void reset_simulation() {
  mj_resetDataKeyframe(model, simulation_data, home_keyframe_id);
  mju_zero(simulation_data->qvel, model->nv);
  zero_controls(simulation_data);
  mj_forward(model, simulation_data);
  reset_requested = false;
  gripper_aperture_target = 0.08;
  gripper_torque = 0.0;
  redis_client.setBool(kResetKey, reset_requested);
  redis_client.setDouble(kGripperPositionKey, gripper_aperture_target);
  redis_client.setDouble(kGripperTorqueKey, gripper_torque);
  publish_state();
}

bool apply_controls() {
  redis_client.receiveAllFromGroup("controls");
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
      0.5 * gripper_aperture_target;
  simulation_data->ctrl[gripper_torque_actuator_id] =
      gripper_torque;
  return true;
}

void simulation_loop() {
  const auto period = std::chrono::duration<double>(1.0 / kSimulationFrequencyHz);
  auto next_step = std::chrono::steady_clock::now();
  try {
    while (!shutdown_requested.load() && !interrupt_requested) {
      next_step += std::chrono::duration_cast<std::chrono::steady_clock::duration>(period);
      {
        std::lock_guard<std::mutex> lock(simulation_mutex);
        if (apply_controls()) {
          mj_step(model, simulation_data);
          publish_state();
        }
      }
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
  while (!glfwWindowShouldClose(window) && !shutdown_requested.load() &&
         !interrupt_requested) {
    {
      std::lock_guard<std::mutex> lock(simulation_mutex);
      mj_copyData(viewer_data, model, simulation_data);
    }
    mjrRect viewport = {0, 0, 0, 0};
    glfwGetFramebufferSize(window, &viewport.width, &viewport.height);
    if (viewport.width > 0 && viewport.height > 0) {
      mjv_updateScene(model, viewer_data, &viewer_options, nullptr,
                      &viewer_camera, mjCAT_ALL, &viewer_scene);
      mjr_setBuffer(mjFB_WINDOW, &viewer_context);
      mjr_render(viewport, &viewer_scene, &viewer_context);
      glfwSwapBuffers(window);
    }
    glfwPollEvents();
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

int main() {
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
                                   gripper_aperture_target, "controls");
    redis_client.addToReceiveGroup(kGripperTorqueKey, gripper_torque,
                                   "controls");
    redis_client.createNewSendGroup("state");
    redis_client.addToSendGroup(kQposKey, q, "state");
    redis_client.addToSendGroup(kQvelKey, dq, "state");
    redis_client.addToSendGroup(kGripperQKey, gripper_aperture, "state");
    redis_client.addToSendGroup(kGripperDqKey, gripper_aperture_velocity,
                                "state");
    redis_client.addToSendGroup(kSensedForceKey, fingertip_force, "state");
    redis_client.addToSendGroup(kSimulationTimeKey, timestamp_ns, "state");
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

    glfwWindowHint(GLFW_VISIBLE, GLFW_FALSE);
    camera_window = glfwCreateWindow(1, 1, "camera", nullptr, viewer_window);
    glfwDefaultWindowHints();
    if (!camera_window) {
      throw std::runtime_error("Could not create camera context.");
    }

    simulation_thread = std::thread(simulation_loop);
    camera_thread = std::thread(
        mujocosai::camera_capture_thread_main, camera_window, model,
        simulation_data, &simulation_mutex, &shutdown_requested,
        mujocosai::CameraCaptureConfig{require_id(mjOBJ_CAMERA, "wrist_camera"),
                                       kCameraWidth, kCameraHeight, kCameraRateHz,
                                       kSharedMemoryName});

    std::cout << "Panda simulation running. Redis prefix: sim::franka::.\n";
    std::cout << "Viewer: left drag rotate, right drag pan, scroll zoom, Escape exits.\n";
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
