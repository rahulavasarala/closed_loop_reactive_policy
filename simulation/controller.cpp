#include <mujoco/mujoco.h>

#include <Eigen/Core>
#include <Eigen/Geometry>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdlib>
#include <exception>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>
#include <unistd.h>

#include "redis_client.hpp"
#include "performance_log.hpp"

#ifndef PANDA_SCENE_PATH
#error "PANDA_SCENE_PATH must be provided by CMake"
#endif

namespace {

constexpr int kArmDof = 7;
constexpr double kControlFrequencyHz = 1000.0;
constexpr double kTaskRegularization = 1e-6;
constexpr double kMassRegularization = 1e-9;
constexpr double kQuaternionNormEpsilon = 1e-8;
constexpr double kLink7ToGripperZRotationRadians = 0.7853981633974483;

using Vector3 = Eigen::Vector3d;
using Vector4 = Eigen::Vector4d;
using Vector6 = Eigen::Matrix<double, 6, 1>;
using Vector7 = Eigen::Matrix<double, kArmDof, 1>;
using Matrix3 = Eigen::Matrix3d;
using Matrix67 = Eigen::Matrix<double, 6, kArmDof>;
using Matrix76 = Eigen::Matrix<double, kArmDof, 6>;
using Matrix6 = Eigen::Matrix<double, 6, 6>;
using Matrix7 = Eigen::Matrix<double, kArmDof, kArmDof>;

const Vector3 HOME_POS(0.4, 0.0, 0.5);
const Matrix3 HOME_ORIENT = (Matrix3() << 1.0, 0.0, 0.0,
                                          0.0, -1.0, 0.0,
                                          0.0, 0.0, -1.0)
                                 .finished();

constexpr char kRedisNamespace[] = "sim";
constexpr char kQposKey[] = "franka::qpos";
constexpr char kQvelKey[] = "franka::qvel";
constexpr char kDesiredCartesianPositionKey[] = "franka::desired_cartesian_position";
constexpr char kDesiredCartesianOrientationKey[] =
    "franka::desired_cartesian_orientation";
constexpr char kDesiredPoseKey[] = "franka::desired_pose_7d";
constexpr char kCurrentPoseKey[] = "franka::current_pose_7d";
constexpr char kCommandedTorquesKey[] = "franka::commanded_torques";
constexpr char kResetGenerationKey[] = "franka::reset_generation";
constexpr char kSimulationTimeKey[] = "franka::simulation_time";
constexpr char kControllerLeaseKey[] = "franka::controller_lease";
constexpr int kControllerLeaseMs = 5000;

class ControllerLease {
 public:
  explicit ControllerLease(mujocosai::RedisClient& redis) : redis_(redis), token_(
      std::to_string(getpid()) + ":" + std::to_string(
          std::chrono::steady_clock::now().time_since_epoch().count())) {
    if (!redis_.acquireLease(kControllerLeaseKey, token_, kControllerLeaseMs))
      throw std::runtime_error("Another Panda controller is already running (Redis lease held).");
  }
  ~ControllerLease() {
    try { redis_.releaseLease(kControllerLeaseKey, token_); } catch (...) {}
  }
  void renew() {
    if (!redis_.renewLease(kControllerLeaseKey, token_, kControllerLeaseMs))
      throw std::runtime_error("Panda controller lost its Redis lease; stopping commands.");
  }
 private:
  mujocosai::RedisClient& redis_;
  std::string token_;
};

constexpr std::array<const char*, kArmDof> kArmJointNames = {
    "joint1", "joint2", "joint3", "joint4", "joint5", "joint6", "joint7"};
constexpr std::array<const char*, kArmDof> kArmActuatorNames = {
    "actuator1", "actuator2", "actuator3", "actuator4", "actuator5", "actuator6", "actuator7"};

struct RobotIds {
  int link7_body = -1;
  std::array<int, kArmDof> qpos_addresses{};
  std::array<int, kArmDof> dof_addresses{};
  std::array<int, kArmDof> actuator_ids{};
};

std::atomic<bool> shutdown_requested = false;

void handle_interrupt(int) {
  shutdown_requested.store(true);
}

int require_id(const mjModel* model, mjtObj type, const char* name) {
  const int id = mj_name2id(model, type, name);
  if (id < 0) {
    throw std::runtime_error(std::string("Missing MuJoCo object: ") + name);
  }
  return id;
}

RobotIds resolve_robot_ids(const mjModel* model) {
  RobotIds ids;
  ids.link7_body = require_id(model, mjOBJ_BODY, "link7");
  for (int index = 0; index < kArmDof; ++index) {
    const int joint_id = require_id(model, mjOBJ_JOINT, kArmJointNames[index]);
    ids.qpos_addresses[index] = model->jnt_qposadr[joint_id];
    ids.dof_addresses[index] = model->jnt_dofadr[joint_id];
    ids.actuator_ids[index] =
        require_id(model, mjOBJ_ACTUATOR, kArmActuatorNames[index]);
  }
  return ids;
}

template <int Size>
bool copy_vector(const Eigen::MatrixXd& source,
                 Eigen::Matrix<double, Size, 1>* destination) {
  if (source.size() != Size || !source.allFinite()) {
    return false;
  }
  for (int index = 0; index < Size; ++index) {
    (*destination)(index) = source(index);
  }
  return true;
}

bool normalize_quaternion(Vector4* quaternion) {
  if (!quaternion->allFinite()) {
    return false;
  }
  const double norm = quaternion->norm();
  if (norm < kQuaternionNormEpsilon) {
    return false;
  }
  *quaternion /= norm;
  return true;
}

Vector4 home_orientation_quaternion() {
  const Eigen::Quaterniond quaternion(HOME_ORIENT);
  return Vector4(quaternion.w(), quaternion.x(), quaternion.y(), quaternion.z());
}

Vector7 make_pose_7d(const Vector3& position, const Vector4& orientation) {
  Vector7 pose;
  pose.head<3>() = position;
  pose.tail<4>() = orientation;
  return pose;
}

Vector4 rotate_about_local_z(const Vector4& orientation, double angle_radians) {
  const Eigen::Quaterniond frame_orientation(
      orientation(0), orientation(1), orientation(2), orientation(3));
  const Eigen::Quaterniond z_rotation(
      Eigen::AngleAxisd(angle_radians, Vector3::UnitZ()));
  const Eigen::Quaterniond rotated = frame_orientation * z_rotation;
  return Vector4(rotated.w(), rotated.x(), rotated.y(), rotated.z());
}

Vector4 gripper_goal_to_link7_goal(const Vector4& gripper_orientation) {
  return rotate_about_local_z(gripper_orientation,
                              kLink7ToGripperZRotationRadians);
}

Vector4 link7_orientation_to_gripper_orientation(const Vector4& link7_orientation) {
  return rotate_about_local_z(link7_orientation,
                              -kLink7ToGripperZRotationRadians);
}

Vector3 quaternion_error(const Vector4& desired, const Vector4& current) {
  const Eigen::Quaterniond desired_quaternion(desired(0), desired(1), desired(2),
                                              desired(3));
  const Eigen::Quaterniond current_quaternion(current(0), current(1), current(2),
                                              current(3));
  Eigen::Quaterniond error = desired_quaternion * current_quaternion.conjugate();
  if (error.w() < 0.0) {
    error.coeffs() *= -1.0;
  }

  const Vector3 vector_part(error.x(), error.y(), error.z());
  const double sine_half_angle = vector_part.norm();
  if (sine_half_angle < 1e-10) {
    return 2.0 * vector_part;
  }
  const double angle = 2.0 * std::atan2(sine_half_angle, error.w());
  return angle * vector_part / sine_half_angle;
}

void set_robot_state(const RobotIds& ids, const Vector7& q, const Vector7& dq,
                     mjData* data) {
  for (int index = 0; index < kArmDof; ++index) {
    data->qpos[ids.qpos_addresses[index]] = q(index);
    data->qvel[ids.dof_addresses[index]] = dq(index);
  }
}

void calculate_kinematics(const mjModel* model, mjData* data, const RobotIds& ids,
                          const Vector7& dq, Vector3* position,
                          Vector4* orientation, Matrix67* jacobian,
                          Vector6* spatial_velocity) {
  position->setZero();
  for (int index = 0; index < 3; ++index) {
    (*position)(index) = data->xpos[3 * ids.link7_body + index];
  }

  std::array<mjtNum, 4> quaternion{};
  mju_mat2Quat(quaternion.data(), data->xmat + 9 * ids.link7_body);
  for (int index = 0; index < 4; ++index) {
    (*orientation)(index) = quaternion[index];
  }

  std::vector<mjtNum> jacobian_position(3 * model->nv, 0.0);
  std::vector<mjtNum> jacobian_rotation(3 * model->nv, 0.0);
  mj_jac(model, data, jacobian_position.data(), jacobian_rotation.data(),
         data->xpos + 3 * ids.link7_body, ids.link7_body);

  for (int column = 0; column < kArmDof; ++column) {
    const int dof_address = ids.dof_addresses[column];
    for (int row = 0; row < 3; ++row) {
      (*jacobian)(row, column) = jacobian_position[row * model->nv + dof_address];
      (*jacobian)(row + 3, column) =
          jacobian_rotation[row * model->nv + dof_address];
    }
  }
  *spatial_velocity = *jacobian * dq;
}

Matrix7 calculate_arm_mass_matrix(const mjModel* model, const mjData* data,
                                  const RobotIds& ids) {
  std::vector<mjtNum> full_mass(model->nv * model->nv, 0.0);
  mj_fullM(model, data, full_mass.data());

  Matrix7 mass_matrix;
  for (int row = 0; row < kArmDof; ++row) {
    for (int column = 0; column < kArmDof; ++column) {
      mass_matrix(row, column) =
          full_mass[ids.dof_addresses[row] * model->nv + ids.dof_addresses[column]];
    }
  }
  return mass_matrix;
}

Vector7 calculate_torques(const mjModel* model, const mjData* data,
                          const RobotIds& ids, const Vector7& q,
                          const Vector7& dq, const Vector7& nullspace_target,
                          const Vector3& current_position,
                          const Vector4& current_orientation,
                          const Vector3& desired_position,
                          const Vector4& desired_orientation,
                          const Matrix67& jacobian,
                          const Vector6& spatial_velocity,
                          double nullspace_kp = 10.0,
                          double nullspace_kd = 6.32) {
  constexpr double kPositionKp = 100.0;
  constexpr double kPositionKd = 20.0;
  constexpr double kOrientationKp = 256.0;
  constexpr double kOrientationKd = 32.0;

  const Matrix7 mass_matrix = calculate_arm_mass_matrix(model, data, ids);
  Eigen::LDLT<Matrix7> mass_solver(mass_matrix +
                                    kMassRegularization * Matrix7::Identity());
  if (mass_solver.info() != Eigen::Success) {
    throw std::runtime_error("Could not factorize arm mass matrix.");
  }

  const Matrix76 mass_inverse_jacobian_transpose =
      mass_solver.solve(jacobian.transpose());
  const Matrix6 task_inertia_inverse =
      jacobian * mass_inverse_jacobian_transpose +
      kTaskRegularization * Matrix6::Identity();
  Eigen::LDLT<Matrix6> task_solver(task_inertia_inverse);
  if (task_solver.info() != Eigen::Success) {
    throw std::runtime_error("Could not factorize task inertia matrix.");
  }
  const Matrix6 task_inertia = task_solver.solve(Matrix6::Identity());
  const Matrix76 dynamically_consistent_inverse =
      mass_inverse_jacobian_transpose * task_inertia;

  Vector6 task_acceleration;
  task_acceleration.head<3>() =
      kPositionKp * (desired_position - current_position) -
      kPositionKd * spatial_velocity.head<3>();
  task_acceleration.tail<3>() =
      kOrientationKp * quaternion_error(desired_orientation, current_orientation) -
      kOrientationKd * spatial_velocity.tail<3>();

  const Vector7 task_torque = jacobian.transpose() * task_inertia * task_acceleration;
  const Matrix7 nullspace_projector =
      Matrix7::Identity() - dynamically_consistent_inverse * jacobian;
  const Vector7 nullspace_torque =
      nullspace_kp * (nullspace_target - q) - nullspace_kd * dq;
  return task_torque + nullspace_projector.transpose() * nullspace_torque;
}

Vector7 calculate_simulator_bias(const mjModel* model, mjData* gravity_data,
                                 const RobotIds& ids, const Vector7& q) {
  for (int index = 0; index < kArmDof; ++index) {
    gravity_data->qpos[ids.qpos_addresses[index]] = q(index);
  }
  mju_zero(gravity_data->qvel, model->nv);
  mju_zero(gravity_data->qacc, model->nv);
  mj_forward(model, gravity_data);

  Vector7 bias;
  for (int index = 0; index < kArmDof; ++index) {
    bias(index) = gravity_data->qfrc_bias[ids.dof_addresses[index]];
  }
  return bias;
}

void limit_residual_torques(const mjModel* model, const RobotIds& ids,
                            const Vector7& simulator_bias, Vector7* torques) {
  for (int index = 0; index < kArmDof; ++index) {
    const int actuator_id = ids.actuator_ids[index];
    const double lower = model->actuator_ctrlrange[2 * actuator_id];
    const double upper = model->actuator_ctrlrange[2 * actuator_id + 1];
    (*torques)(index) = std::clamp((*torques)(index),
                                   lower - simulator_bias(index),
                                   upper - simulator_bias(index));
  }
}

bool wait_for_initial_state(mujocosai::RedisClient* redis, ControllerLease* lease,
                            Vector7* q, Vector7* dq) {
  auto next_renewal = std::chrono::steady_clock::now() + std::chrono::seconds(1);
  while (!shutdown_requested.load()) {
    if (std::chrono::steady_clock::now() >= next_renewal) {
      lease->renew();
      next_renewal = std::chrono::steady_clock::now() + std::chrono::seconds(1);
    }
    try {
      if (redis->exists(kQposKey) && redis->exists(kQvelKey)) {
        const Eigen::MatrixXd q_raw = redis->getEigen(kQposKey);
        const Eigen::MatrixXd dq_raw = redis->getEigen(kQvelKey);
        if (copy_vector(q_raw, q) && copy_vector(dq_raw, dq)) {
          return true;
        }
      }
    } catch (const std::exception&) {
      // Redis can be available before the simulator has initialized its values.
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }
  return false;
}

}  // namespace

int main() {
  mjModel* model = nullptr;
  mjData* data = nullptr;
  mjData* gravity_data = nullptr;
  int exit_code = 0;

  try {
    std::signal(SIGINT, handle_interrupt);
    std::signal(SIGTERM, handle_interrupt);

    char load_error[1024] = "Could not load MuJoCo scene";
    model = mj_loadXML(PANDA_SCENE_PATH, nullptr, load_error, sizeof(load_error));
    if (!model) {
      throw std::runtime_error(load_error);
    }
    const RobotIds ids = resolve_robot_ids(model);
    const int home_keyframe = require_id(model, mjOBJ_KEY, "scene_home");
    data = mj_makeData(model);
    if (!data) {
      throw std::runtime_error("Could not allocate MuJoCo data.");
    }
    gravity_data = mj_makeData(model);
    if (!gravity_data) {
      throw std::runtime_error("Could not allocate MuJoCo gravity data.");
    }
    mj_resetDataKeyframe(model, data, home_keyframe);
    mj_resetDataKeyframe(model, gravity_data, home_keyframe);

    mujocosai::RedisClient redis(kRedisNamespace);
    redis.connect();
    ControllerLease lease(redis);
    const Vector4 home_orientation = home_orientation_quaternion();
    const Vector7 home_pose = make_pose_7d(HOME_POS, home_orientation);
    redis.setEigen(kDesiredCartesianPositionKey, HOME_POS);
    redis.setEigen(kDesiredCartesianOrientationKey, home_orientation);
    redis.setEigen(kDesiredPoseKey, home_pose);

    Vector7 q = Vector7::Zero();
    Vector7 dq = Vector7::Zero();
    if (!wait_for_initial_state(&redis, &lease, &q, &dq)) {
      throw std::runtime_error("Controller stopped before simulator state was available.");
    }

    set_robot_state(ids, q, dq, data);
    mj_forward(model, data);

    Vector3 current_position;
    Vector4 link7_orientation;
    Vector4 current_orientation;
    Matrix67 jacobian;
    Vector6 spatial_velocity;
    calculate_kinematics(model, data, ids, dq, &current_position,
                         &link7_orientation, &jacobian, &spatial_velocity);
    current_orientation =
        link7_orientation_to_gripper_orientation(link7_orientation);
    Vector7 current_pose = make_pose_7d(current_position, current_orientation);

    Vector3 desired_position = HOME_POS;
    Vector4 desired_gripper_orientation = home_orientation;
    Vector4 desired_link7_orientation =
        gripper_goal_to_link7_goal(desired_gripper_orientation);
    Vector7 desired_pose = make_pose_7d(desired_position,
                                         desired_gripper_orientation);

    Vector7 nullspace_target = q;
    int reset_generation = 0;
    int previous_reset_generation = -1;
    double simulation_time = 0.0;
    const char* trace_path = std::getenv("PANDA_CONTROL_TRACE");
    std::ofstream trace;
    if (trace_path && *trace_path) {
      trace.open(trace_path);
      if (!trace) throw std::runtime_error("Could not open controller trace file.");
      trace << "wall_time_s,simulation_time,reset_generation";
      for (const char* prefix : {"q", "dq", "torque"})
        for (int j = 0; j < kArmDof; ++j) trace << ',' << prefix << j + 1;
      for (const char* prefix : {"position", "desired_position"})
        for (const char* axis : {"x", "y", "z"}) trace << ',' << prefix << '_' << axis;
      trace << '\n';
      trace << std::fixed;
      trace.precision(9);
    }
    const bool nullspace_disabled = std::getenv("PANDA_DISABLE_NULLSPACE") &&
        std::string(std::getenv("PANDA_DISABLE_NULLSPACE")) == "1";
    Eigen::MatrixXd q_raw;
    Eigen::MatrixXd dq_raw;
    Eigen::MatrixXd desired_position_raw;
    Eigen::MatrixXd desired_orientation_raw;
    redis.createNewReceiveGroup("controller_inputs");
    redis.addToReceiveGroup(kQposKey, q_raw, "controller_inputs", false);
    redis.addToReceiveGroup(kQvelKey, dq_raw, "controller_inputs", false);
    redis.addToReceiveGroup(kDesiredCartesianPositionKey, desired_position_raw,
                            "controller_inputs", false);
    redis.addToReceiveGroup(kDesiredCartesianOrientationKey, desired_orientation_raw,
                            "controller_inputs", false);
    redis.addToReceiveGroup(kResetGenerationKey, reset_generation,
                            "controller_inputs", false);
    redis.addToReceiveGroup(kSimulationTimeKey, simulation_time,
                            "controller_inputs", false);

    Vector7 commanded_torques = Vector7::Zero();
    redis.createNewSendGroup("controller_outputs");
    redis.addToSendGroup(kDesiredPoseKey, desired_pose, "controller_outputs");
    redis.addToSendGroup(kCurrentPoseKey, current_pose, "controller_outputs");
    redis.addToSendGroup(kCommandedTorquesKey, commanded_torques,
                         "controller_outputs");

    const auto period = std::chrono::duration_cast<std::chrono::steady_clock::duration>(
        std::chrono::duration<double>(1.0 / kControlFrequencyHz));
    auto next_tick = std::chrono::steady_clock::now();
    auto next_lease_renewal = next_tick + std::chrono::seconds(1);
    const auto renew_if_due = [&] {
      if (std::chrono::steady_clock::now() >= next_lease_renewal) {
        lease.renew();
        next_lease_renewal = std::chrono::steady_clock::now() + std::chrono::seconds(1);
      }
    };
    perf::Log log("controller", {"redis_read", "compute", "redis_write", "cycle", "deadline_late"});
    std::cout << "Panda OSC controller running at 1000 Hz. Redis prefix: sim::franka::.\n";

    while (!shutdown_requested.load()) {
      renew_if_due();
      next_tick += period;
      const auto begin = perf::Clock::now();
      try {
        redis.receiveAllFromGroup("controller_inputs");
        const auto received = perf::Clock::now();
        Vector7 received_q;
        Vector7 received_dq;
        if (copy_vector(q_raw, &received_q) && copy_vector(dq_raw, &received_dq)) {
          q = received_q;
          dq = received_dq;
          if (reset_generation != previous_reset_generation) {
            nullspace_target = q;
            previous_reset_generation = reset_generation;
          }
          Vector3 received_position;
          if (copy_vector(desired_position_raw, &received_position)) {
            desired_position = received_position;
          }
          Vector4 received_orientation;
          if (copy_vector(desired_orientation_raw, &received_orientation)) {
            if (normalize_quaternion(&received_orientation)) {
              desired_gripper_orientation = received_orientation;
              desired_link7_orientation =
                  gripper_goal_to_link7_goal(desired_gripper_orientation);
            }
          }
          desired_pose = make_pose_7d(desired_position,
                                      desired_gripper_orientation);

          set_robot_state(ids, q, dq, data);
          mj_forward(model, data);
          calculate_kinematics(model, data, ids, dq, &current_position,
                               &link7_orientation, &jacobian, &spatial_velocity);
          current_orientation =
              link7_orientation_to_gripper_orientation(link7_orientation);
          current_pose = make_pose_7d(current_position, current_orientation);
          commanded_torques = calculate_torques(
              model, data, ids, q, dq, nullspace_target, current_position,
              link7_orientation, desired_position, desired_link7_orientation, jacobian,
              spatial_velocity, nullspace_disabled ? 0.0 : 10.0,
              nullspace_disabled ? 0.0 : 6.32);
          const Vector7 simulator_bias =
              calculate_simulator_bias(model, gravity_data, ids, q);
          limit_residual_torques(model, ids, simulator_bias, &commanded_torques);
          if (trace.is_open()) {
            trace << std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch()).count()
                  << ',' << simulation_time << ',' << reset_generation;
            for (const auto* vector : {&q, &dq, &commanded_torques})
              for (int j = 0; j < kArmDof; ++j) trace << ',' << (*vector)[j];
            for (const auto* vector : {&current_position, &desired_position})
              for (int j = 0; j < 3; ++j) trace << ',' << (*vector)[j];
            trace << '\n';
          }
        } else {
          commanded_torques.setZero();
        }
        const auto computed = perf::Clock::now();
        renew_if_due();
        redis.sendAllFromGroup("controller_outputs");
        const auto sent = perf::Clock::now();
        log.add({perf::ms(begin, received), perf::ms(received, computed), perf::ms(computed, sent), perf::ms(begin, sent), std::max(0.0, perf::ms(next_tick, sent))}, sent > next_tick);
      } catch (const std::exception& error) {
        renew_if_due();
        std::cerr << "Controller cycle failed: " << error.what() << "\n";
        commanded_torques.setZero();
        try {
          redis.sendAllFromGroup("controller_outputs");
        } catch (const std::exception&) {
          // The next cycle retries the Redis connection already held by the client.
        }
      }

      const auto now = std::chrono::steady_clock::now();
      if (now < next_tick) {
        std::this_thread::sleep_until(next_tick);
      } else {
        next_tick = now;
      }
    }

    lease.renew();
    commanded_torques.setZero();
    redis.sendAllFromGroup("controller_outputs");
  } catch (const std::exception& error) {
    std::cerr << error.what() << "\n";
    exit_code = 1;
  }

  if (data) {
    mj_deleteData(data);
  }
  if (gravity_data) {
    mj_deleteData(gravity_data);
  }
  if (model) {
    mj_deleteModel(model);
  }
  return exit_code;
}
