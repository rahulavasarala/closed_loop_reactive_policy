#pragma once

#include <hiredis/hiredis.h>

#include <Eigen/Core>

#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace mujocosai {

class RedisClient {
 public:
  explicit RedisClient(const std::string& key_namespace = {});
  ~RedisClient();

  RedisClient(const RedisClient&) = delete;
  RedisClient& operator=(const RedisClient&) = delete;

  void connect(const std::string& host = "127.0.0.1", int port = 6379);

  std::string get(const std::string& key);
  void set(const std::string& key, const std::string& value);
  void del(const std::string& key);
  bool exists(const std::string& key);

  double getDouble(const std::string& key);
  int getInt(const std::string& key);
  bool getBool(const std::string& key);
  Eigen::MatrixXd getEigen(const std::string& key);

  void setDouble(const std::string& key, double value);
  void setInt(const std::string& key, int value);
  void setBool(const std::string& key, bool value);
  bool acquireLease(const std::string& key, const std::string& token, int ttl_ms);
  bool renewLease(const std::string& key, const std::string& token, int ttl_ms);
  void releaseLease(const std::string& key, const std::string& token);

  template <typename Derived>
  void setEigen(const std::string& key,
                const Eigen::MatrixBase<Derived>& value) {
    set(key, encodeEigen(value));
  }

  void createNewSendGroup(const std::string& group_name);
  void createNewReceiveGroup(const std::string& group_name);
  void deleteSendGroup(const std::string& group_name);
  void deleteReceiveGroup(const std::string& group_name);

  void addToSendGroup(const std::string& key, const double& value,
                      const std::string& group_name = "default");
  void addToSendGroup(const std::string& key, const int& value,
                      const std::string& group_name = "default");
  void addToSendGroup(const std::string& key, const bool& value,
                      const std::string& group_name = "default");
  void addToSendGroup(const std::string& key, const std::string& value,
                      const std::string& group_name = "default");

  template <typename Derived>
  void addToSendGroup(const std::string& key,
                      const Eigen::MatrixBase<Derived>& value,
                      const std::string& group_name = "default") {
    send_group(group_name).entries.push_back(
        {key, [&value] { return encodeEigen(value); }});
  }

  void addToReceiveGroup(const std::string& key, double& value,
                         const std::string& group_name = "default",
                         bool initialize = true);
  void addToReceiveGroup(const std::string& key, int& value,
                         const std::string& group_name = "default",
                         bool initialize = true);
  void addToReceiveGroup(const std::string& key, bool& value,
                         const std::string& group_name = "default",
                         bool initialize = true);
  void addToReceiveGroup(const std::string& key, std::string& value,
                         const std::string& group_name = "default",
                         bool initialize = true);

  template <typename Scalar, int Rows, int Cols, int Options, int MaxRows,
            int MaxCols>
  void addToReceiveGroup(
      const std::string& key,
      Eigen::Matrix<Scalar, Rows, Cols, Options, MaxRows, MaxCols>& value,
      const std::string& group_name = "default", bool initialize = true) {
    if (initialize) {
      setEigen(key, value);
    }
    receive_group(group_name).entries.push_back({key, [&value](const std::string& raw) {
                                           value = getEigenValue(raw);
                                         }});
  }

  void sendAllFromGroup(const std::string& group_name = "default");
  void receiveAllFromGroup(const std::string& group_name = "default");
  void sendAllFromGroup(const std::vector<std::string>& group_names);
  void receiveAllFromGroup(const std::vector<std::string>& group_names);

 private:
  struct ReplyDeleter {
    void operator()(redisReply* reply) const { freeReplyObject(reply); }
  };
  struct ContextDeleter {
    void operator()(redisContext* context) const { redisFree(context); }
  };
  using Reply = std::unique_ptr<redisReply, ReplyDeleter>;

  struct SendEntry {
    std::string key;
    std::function<std::string()> encode;
  };
  struct ReceiveEntry {
    std::string key;
    std::function<void(const std::string&)> decode;
  };
  struct SendGroup {
    std::string name;
    std::vector<SendEntry> entries;
  };
  struct ReceiveGroup {
    std::string name;
    std::vector<ReceiveEntry> entries;
  };

  Reply command(const std::vector<std::string>& args);
  std::vector<std::string> mget(const std::vector<std::string>& keys);
  void mset(const std::vector<std::pair<std::string, std::string>>& values);
  std::string prefixed_key(const std::string& key) const;
  SendGroup& send_group(const std::string& name);
  ReceiveGroup& receive_group(const std::string& name);

  static Eigen::MatrixXd getEigenValue(const std::string& value);
  template <typename Derived>
  static std::string encodeEigen(const Eigen::MatrixBase<Derived>& value);

  std::string prefix_;
  std::unique_ptr<redisContext, ContextDeleter> context_;
  std::vector<SendGroup> send_groups_;
  std::vector<ReceiveGroup> receive_groups_;
};

template <typename Derived>
std::string RedisClient::encodeEigen(const Eigen::MatrixBase<Derived>& value) {
  std::string encoded = "[";
  const bool nested = value.cols() > 1 && value.rows() > 1;
  for (int row = 0; row < value.rows(); ++row) {
    if (row) {
      encoded += ',';
    }
    if (nested) {
      encoded += '[';
    }
    const int columns = value.cols();
    for (int column = 0; column < columns; ++column) {
      if (column) {
        encoded += ',';
      }
      encoded += std::to_string(value(row, column));
    }
    if (nested) {
      encoded += ']';
    }
  }
  encoded += ']';
  return encoded;
}

}  // namespace mujocosai
