#include "redis_client.hpp"

#include <algorithm>
#include <cerrno>
#include <cstdlib>
#include <stdexcept>
#include <utility>

namespace mujocosai {
namespace {

std::runtime_error redis_error(const std::string& message) {
  return std::runtime_error("Redis: " + message);
}

void require_reply(const redisReply* reply, const char* operation) {
  if (!reply || reply->type == REDIS_REPLY_ERROR) {
    throw redis_error(std::string(operation) + " failed.");
  }
}

std::string reply_string(const redisReply* reply, const char* operation) {
  if (!reply || reply->type != REDIS_REPLY_STRING) {
    throw redis_error(std::string(operation) + " returned no string.");
  }
  return {reply->str, reply->len};
}

}  // namespace

RedisClient::RedisClient(const std::string& key_namespace)
    : prefix_(key_namespace.empty() ? "" : key_namespace + "::") {}

RedisClient::~RedisClient() = default;

void RedisClient::connect(const std::string& host, int port) {
  redisContext* raw_context = redisConnect(host.c_str(), port);
  context_.reset(raw_context);
  if (!context_ || context_->err) {
    throw redis_error(context_ ? context_->errstr : "could not allocate context");
  }
  createNewSendGroup("default");
  createNewReceiveGroup("default");
}

RedisClient::Reply RedisClient::command(const std::vector<std::string>& args) {
  std::vector<const char*> argv;
  std::vector<size_t> lengths;
  argv.reserve(args.size());
  lengths.reserve(args.size());
  for (const auto& arg : args) {
    argv.push_back(arg.data());
    lengths.push_back(arg.size());
  }
  return Reply(static_cast<redisReply*>(redisCommandArgv(
      context_.get(), static_cast<int>(argv.size()), argv.data(), lengths.data())));
}

std::string RedisClient::prefixed_key(const std::string& key) const {
  return prefix_ + key;
}

std::string RedisClient::get(const std::string& key) {
  Reply reply = command({"GET", prefixed_key(key)});
  return reply_string(reply.get(), "GET");
}

void RedisClient::set(const std::string& key, const std::string& value) {
  Reply reply = command({"SET", prefixed_key(key), value});
  require_reply(reply.get(), "SET");
}

void RedisClient::del(const std::string& key) {
  Reply reply = command({"DEL", prefixed_key(key)});
  require_reply(reply.get(), "DEL");
}

bool RedisClient::exists(const std::string& key) {
  Reply reply = command({"EXISTS", prefixed_key(key)});
  require_reply(reply.get(), "EXISTS");
  return reply->integer != 0;
}

double RedisClient::getDouble(const std::string& key) {
  return std::stod(get(key));
}

int RedisClient::getInt(const std::string& key) {
  return std::stoi(get(key));
}

bool RedisClient::getBool(const std::string& key) {
  return getInt(key) != 0;
}

Eigen::MatrixXd RedisClient::getEigen(const std::string& key) {
  return getEigenValue(get(key));
}

void RedisClient::setDouble(const std::string& key, double value) {
  set(key, std::to_string(value));
}

void RedisClient::setInt(const std::string& key, int value) {
  set(key, std::to_string(value));
}

void RedisClient::setBool(const std::string& key, bool value) {
  set(key, value ? "1" : "0");
}

bool RedisClient::acquireLease(const std::string& key, const std::string& token, int ttl_ms) {
  Reply reply = command({"SET", prefixed_key(key), token, "NX", "PX", std::to_string(ttl_ms)});
  require_reply(reply.get(), "lease acquisition");
  return reply->type == REDIS_REPLY_STATUS;
}

bool RedisClient::renewLease(const std::string& key, const std::string& token, int ttl_ms) {
  Reply reply = command({"EVAL", "if redis.call('get', KEYS[1]) == ARGV[1] then return redis.call('pexpire', KEYS[1], ARGV[2]) else return 0 end", "1", prefixed_key(key), token, std::to_string(ttl_ms)});
  require_reply(reply.get(), "lease renewal");
  return reply->type == REDIS_REPLY_INTEGER && reply->integer == 1;
}

void RedisClient::releaseLease(const std::string& key, const std::string& token) {
  Reply reply = command({"EVAL", "if redis.call('get', KEYS[1]) == ARGV[1] then return redis.call('del', KEYS[1]) else return 0 end", "1", prefixed_key(key), token});
  require_reply(reply.get(), "lease release");
}

RedisClient::SendGroup& RedisClient::send_group(const std::string& name) {
  const auto group = std::find_if(send_groups_.begin(), send_groups_.end(),
                                  [&name](const SendGroup& item) {
                                    return item.name == name;
                                  });
  if (group == send_groups_.end()) {
    throw redis_error("unknown send group `" + name + "`");
  }
  return *group;
}

RedisClient::ReceiveGroup& RedisClient::receive_group(const std::string& name) {
  const auto group = std::find_if(receive_groups_.begin(), receive_groups_.end(),
                                  [&name](const ReceiveGroup& item) {
                                    return item.name == name;
                                  });
  if (group == receive_groups_.end()) {
    throw redis_error("unknown receive group `" + name + "`");
  }
  return *group;
}

void RedisClient::createNewSendGroup(const std::string& group_name) {
  if (std::none_of(send_groups_.begin(), send_groups_.end(),
                   [&group_name](const SendGroup& group) {
                     return group.name == group_name;
                   })) {
    send_groups_.push_back({group_name, {}});
  }
}

void RedisClient::createNewReceiveGroup(const std::string& group_name) {
  if (std::none_of(receive_groups_.begin(), receive_groups_.end(),
                   [&group_name](const ReceiveGroup& group) {
                     return group.name == group_name;
                   })) {
    receive_groups_.push_back({group_name, {}});
  }
}

void RedisClient::deleteSendGroup(const std::string& group_name) {
  send_groups_.erase(
      std::remove_if(send_groups_.begin(), send_groups_.end(),
                     [&group_name](const SendGroup& group) {
                       return group.name == group_name;
                     }),
      send_groups_.end());
}

void RedisClient::deleteReceiveGroup(const std::string& group_name) {
  receive_groups_.erase(
      std::remove_if(receive_groups_.begin(), receive_groups_.end(),
                     [&group_name](const ReceiveGroup& group) {
                       return group.name == group_name;
                     }),
      receive_groups_.end());
}

void RedisClient::addToSendGroup(const std::string& key, const double& value,
                                 const std::string& group_name) {
  send_group(group_name).entries.push_back(
      {key, [&value] { return std::to_string(value); }});
}

void RedisClient::addToSendGroup(const std::string& key, const int& value,
                                 const std::string& group_name) {
  send_group(group_name).entries.push_back(
      {key, [&value] { return std::to_string(value); }});
}

void RedisClient::addToSendGroup(const std::string& key, const bool& value,
                                 const std::string& group_name) {
  send_group(group_name).entries.push_back(
      {key, [&value] { return value ? "1" : "0"; }});
}

void RedisClient::addToSendGroup(const std::string& key,
                                 const std::string& value,
                                 const std::string& group_name) {
  send_group(group_name).entries.push_back({key, [&value] { return value; }});
}

void RedisClient::addToReceiveGroup(const std::string& key, double& value,
                                    const std::string& group_name,
                                    bool initialize) {
  if (initialize) {
    setDouble(key, value);
  }
  receive_group(group_name).entries.push_back(
      {key, [&value](const std::string& raw) { value = std::stod(raw); }});
}

void RedisClient::addToReceiveGroup(const std::string& key, int& value,
                                    const std::string& group_name,
                                    bool initialize) {
  if (initialize) {
    setInt(key, value);
  }
  receive_group(group_name).entries.push_back(
      {key, [&value](const std::string& raw) { value = std::stoi(raw); }});
}

void RedisClient::addToReceiveGroup(const std::string& key, bool& value,
                                    const std::string& group_name,
                                    bool initialize) {
  if (initialize) {
    setBool(key, value);
  }
  receive_group(group_name).entries.push_back(
      {key, [&value](const std::string& raw) { value = std::stoi(raw) != 0; }});
}

void RedisClient::addToReceiveGroup(const std::string& key, std::string& value,
                                    const std::string& group_name,
                                    bool initialize) {
  if (initialize) {
    set(key, value);
  }
  receive_group(group_name).entries.push_back(
      {key, [&value](const std::string& raw) { value = raw; }});
}

std::vector<std::string> RedisClient::mget(const std::vector<std::string>& keys) {
  std::vector<std::string> args = {"MGET"};
  args.reserve(keys.size() + 1);
  for (const auto& key : keys) {
    args.push_back(prefixed_key(key));
  }
  Reply reply = command(args);
  require_reply(reply.get(), "MGET");
  if (reply->type != REDIS_REPLY_ARRAY) {
    throw redis_error("MGET returned no array.");
  }
  std::vector<std::string> values;
  values.reserve(reply->elements);
  for (size_t index = 0; index < reply->elements; ++index) {
    values.push_back(reply_string(reply->element[index], "MGET"));
  }
  return values;
}

void RedisClient::mset(
    const std::vector<std::pair<std::string, std::string>>& values) {
  std::vector<std::string> args = {"MSET"};
  args.reserve(values.size() * 2 + 1);
  for (const auto& [key, value] : values) {
    args.push_back(prefixed_key(key));
    args.push_back(value);
  }
  Reply reply = command(args);
  require_reply(reply.get(), "MSET");
}

void RedisClient::sendAllFromGroup(const std::string& group_name) {
  sendAllFromGroup(std::vector<std::string>{group_name});
}

void RedisClient::receiveAllFromGroup(const std::string& group_name) {
  receiveAllFromGroup(std::vector<std::string>{group_name});
}

void RedisClient::sendAllFromGroup(
    const std::vector<std::string>& group_names) {
  std::vector<std::pair<std::string, std::string>> values;
  for (const auto& group_name : group_names) {
    for (const auto& entry : send_group(group_name).entries) {
      values.push_back({entry.key, entry.encode()});
    }
  }
  if (!values.empty()) {
    mset(values);
  }
}

void RedisClient::receiveAllFromGroup(
    const std::vector<std::string>& group_names) {
  std::vector<ReceiveEntry*> entries;
  std::vector<std::string> keys;
  for (const auto& group_name : group_names) {
    for (auto& entry : receive_group(group_name).entries) {
      entries.push_back(&entry);
      keys.push_back(entry.key);
    }
  }
  if (keys.empty()) {
    return;
  }
  const std::vector<std::string> values = mget(keys);
  for (size_t index = 0; index < entries.size(); ++index) {
    entries[index]->decode(values[index]);
  }
}

Eigen::MatrixXd RedisClient::getEigenValue(const std::string& value) {
  const size_t first = value.find('[');
  if (first == std::string::npos) {
    throw redis_error("could not decode Eigen value");
  }
  size_t position = first + 1;
  while (position < value.size() && (value[position] == ' ' || value[position] == ',')) {
    ++position;
  }

  std::vector<std::vector<double>> rows;
  const bool nested = position < value.size() && value[position] == '[';
  if (nested) {
    while (position < value.size()) {
      while (position < value.size() && value[position] != '[') {
        ++position;
      }
      if (position == value.size()) {
        break;
      }
      const size_t end = value.find(']', position);
      if (end == std::string::npos) {
        throw redis_error("could not decode Eigen matrix");
      }
      std::vector<double> row;
      const char* cursor = value.c_str() + position + 1;
      const char* limit = value.c_str() + end;
      while (cursor < limit) {
        char* next = nullptr;
        const double number = std::strtod(cursor, &next);
        if (next != cursor) {
          row.push_back(number);
          cursor = next;
        } else {
          ++cursor;
        }
      }
      rows.push_back(std::move(row));
      position = end + 1;
    }
  } else {
    std::vector<double> vector;
    const char* cursor = value.c_str() + position;
    const char* limit = value.c_str() + value.size();
    while (cursor < limit) {
      char* next = nullptr;
      const double number = std::strtod(cursor, &next);
      if (next != cursor) {
        vector.push_back(number);
        cursor = next;
      } else {
        ++cursor;
      }
    }
    rows.push_back(std::move(vector));
  }

  if (rows.empty() || rows.front().empty()) {
    throw redis_error("could not decode empty Eigen value");
  }
  if (!nested) {
    Eigen::MatrixXd vector(rows.front().size(), 1);
    for (int index = 0; index < vector.rows(); ++index) {
      vector(index) = rows.front()[index];
    }
    return vector;
  }

  Eigen::MatrixXd matrix(rows.size(), rows.front().size());
  for (int row = 0; row < matrix.rows(); ++row) {
    for (int column = 0; column < matrix.cols(); ++column) {
      matrix(row, column) = rows[row][column];
    }
  }
  return matrix;
}

}  // namespace mujocosai
