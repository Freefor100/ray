// Copyright 2022 The Ray Authors.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//  http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include "ray/ray_syncer/ray_syncer.h"

#include <functional>
#include <future>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "absl/hash/hash.h"
#include "absl/synchronization/mutex.h"
#include "ray/asio/asio_util.h"
#include "ray/ray_syncer/node_state.h"
#include "ray/ray_syncer/ray_syncer_client.h"
#include "ray/ray_syncer/ray_syncer_server.h"

namespace ray::syncer {

namespace {

void DrainContext(instrumented_io_context &context) {
  std::promise<void> barrier;
  auto done = barrier.get_future();
  boost::asio::post(context.get_executor(),
                    [barrier = std::move(barrier)]() mutable { barrier.set_value(); });
  done.get();
}

}  // namespace

/// Owns outbound state for a disjoint set of server streams. Only the primary
/// context publishes work or changes membership, and only this worker touches
/// its reactors' send buffers, batch timers and outstanding writes.
class SendShard {
 public:
  explicit SendShard(size_t index) : worker_("sync_tx_" + std::to_string(index)) {}
  ~SendShard() { worker_.Stop(); }

  instrumented_io_context &Context() { return worker_.GetIoService(); }

  void Add(std::shared_ptr<RaySyncerBidiReactor> reactor,
           std::vector<std::shared_ptr<const RaySyncMessage>> snapshot) {
    // A pending broadcast may only include updates on its side of this membership
    // change. The new stream starts from the snapshot taken at registration.
    pending_.reset();
    boost::asio::post(
        Context().get_executor(),
        [this, reactor = std::move(reactor), snapshot = std::move(snapshot)]() {
          reactors_.emplace(reactor->GetRemoteNodeID(), reactor);
          for (const auto &message : snapshot) {
            reactor->PushToSendingQueue(message);
          }
        });
  }

  void Remove(const std::shared_ptr<RaySyncerBidiReactor> &reactor, bool disconnect) {
    pending_.reset();
    boost::asio::post(Context().get_executor(), [this, reactor, disconnect]() {
      const auto iter = reactors_.find(reactor->GetRemoteNodeID());
      if (iter != reactors_.end() && iter->second == reactor) {
        reactors_.erase(iter);
      }
      if (disconnect) {
        reactor->Disconnect();
      }
    });
  }

  void Publish(const std::vector<std::shared_ptr<const RaySyncMessage>> &messages) {
    if (pending_) {
      absl::MutexLock lock(&pending_->mutex);
      if (!pending_->taken) {
        Merge(pending_->messages, messages);
        return;
      }
    }

    pending_ = std::make_shared<Pending>();
    {
      absl::MutexLock lock(&pending_->mutex);
      Merge(pending_->messages, messages);
    }
    boost::asio::post(Context().get_executor(), [this, batch = pending_]() {
      Updates updates;
      {
        absl::MutexLock lock(&batch->mutex);
        batch->taken = true;
        updates.swap(batch->messages);
      }
      for (const auto &[_, message] : updates) {
        for (const auto &[_, reactor] : reactors_) {
          reactor->PushToSendingQueue(message);
        }
      }
    });
  }

 private:
  using Updates = absl::flat_hash_map<std::pair<std::string, MessageType>,
                                      std::shared_ptr<const RaySyncMessage>>;

  struct Pending {
    absl::Mutex mutex;
    Updates messages ABSL_GUARDED_BY(mutex);
    bool taken ABSL_GUARDED_BY(mutex) = false;
  };

  static void Merge(Updates &pending,
                    const std::vector<std::shared_ptr<const RaySyncMessage>> &messages) {
    for (const auto &message : messages) {
      auto [it, inserted] = pending.try_emplace(
          std::make_pair(message->node_id(), message->message_type()), message);
      if (!inserted && it->second->version() < message->version()) {
        it->second = message;
      }
    }
  }

  InstrumentedIOContextWithThread worker_;
  std::shared_ptr<Pending> pending_;  // Primary context only.
  absl::flat_hash_map<std::string, std::shared_ptr<RaySyncerBidiReactor>> reactors_;
};

RaySyncer::RaySyncer(instrumented_io_context &io_context,
                     std::shared_ptr<PeriodicalRunnerInterface> periodical_runner,
                     const std::string &local_node_id,
                     size_t max_batch_size,
                     uint64_t max_batch_delay_ms,
                     MessagesReceivedCallback on_messages_received,
                     RaySyncerServerThreads server_threads)
    : io_context_(io_context),
      local_node_id_(local_node_id),
      node_state_(std::make_unique<NodeState>()),
      periodical_runner_(std::move(periodical_runner)),
      max_batch_size_(max_batch_size),
      max_batch_delay_ms_(max_batch_delay_ms),
      on_messages_received_(std::move(on_messages_received)) {
  stopped_ = std::make_shared<bool>(false);
  RAY_CHECK_GE(server_threads.receive, 1);
  RAY_CHECK_GE(server_threads.send, 0);
  for (int64_t i = 1; i < server_threads.receive; ++i) {
    receive_threads_.push_back(std::make_unique<InstrumentedIOContextWithThread>(
        "sync_rx_" + std::to_string(i)));
  }
  for (int64_t i = 0; i < server_threads.send; ++i) {
    send_shards_.push_back(std::make_unique<SendShard>(i));
  }
}

RaySyncer::~RaySyncer() {
  *stopped_ = true;
  boost::asio::dispatch(io_context_.get_executor(), [reactors = sync_reactors_]() {
    for (auto &[_, reactor] : reactors) {
      reactor->Disconnect();
    }
  });
}

void RaySyncer::DrainServerThreads() {
  if (receive_threads_.empty() && send_shards_.empty()) {
    return;
  }
  for (auto &thread : receive_threads_) {
    DrainContext(thread->GetIoService());
  }
  for (auto &shard : send_shards_) {
    // OnDone cleanup runs on the sending context before returning to the primary.
    DrainContext(shard->Context());
  }
  DrainContext(io_context_);
  for (auto &shard : send_shards_) {
    // Drain final disconnects and any last broadcast from the primary context.
    DrainContext(shard->Context());
  }
}

SendShard *RaySyncer::GetSendShard(const std::string &node_id) {
  if (send_shards_.empty()) {
    return nullptr;
  }
  return send_shards_[absl::HashOf(node_id) % send_shards_.size()].get();
}

instrumented_io_context &RaySyncer::GetReceiveContext(const std::string &node_id) {
  const size_t index = absl::HashOf(node_id) % (receive_threads_.size() + 1);
  return index == 0 ? io_context_ : receive_threads_[index - 1]->GetIoService();
}

std::shared_ptr<const RaySyncMessage> RaySyncer::GetSyncMessage(
    const std::string &node_id, MessageType message_type) const {
  if (!IsValidMessageType(message_type)) {
    RAY_LOG_EVERY_MS(WARNING, 1000)
        << "Ignoring GetSyncMessage for invalid message type " << message_type;
    return nullptr;
  }
  auto task = std::packaged_task<std::shared_ptr<const RaySyncMessage>()>(
      [this, &node_id, message_type]() -> std::shared_ptr<const RaySyncMessage> {
        auto &view = node_state_->GetClusterView();
        if (auto iter = view.find(node_id); iter != view.end()) {
          return iter->second[message_type];
        }
        return nullptr;
      });

  return boost::asio::dispatch(io_context_.get_executor(), std::move(task)).get();
}

std::vector<std::string> RaySyncer::GetAllConnectedNodeIDs() const {
  auto task = std::packaged_task<std::vector<std::string>()>([&]() {
    std::vector<std::string> nodes;
    nodes.reserve(sync_reactors_.size());
    for (auto [node_id, _] : sync_reactors_) {
      nodes.emplace_back(std::move(node_id));
    }
    return nodes;
  });
  return boost::asio::dispatch(io_context_.get_executor(), std::move(task)).get();
}

void RaySyncer::Connect(const std::string &node_id,
                        std::shared_ptr<grpc::Channel> channel) {
  RAY_CHECK(send_shards_.empty()) << "Send shards are for server streams";
  boost::asio::dispatch(
      io_context_.get_executor(), std::packaged_task<void()>([=]() {
        auto stub = ray::rpc::syncer::RaySyncer::NewStub(channel);
        auto reactor = std::make_shared<RayClientBidiReactor>(
            /* remote_node_id */ node_id,
            /* local_node_id */ GetLocalNodeID(),
            /* io_context */ io_context_,
            /* message_processor */
            [this](auto messages) { BroadcastMessages(std::move(messages)); },
            /* cleanup_cb */
            [this, channel](RaySyncerBidiReactor *bidi_reactor, bool restart) {
              const std::string &remote_node_id = bidi_reactor->GetRemoteNodeID();
              auto iter = sync_reactors_.find(remote_node_id);
              if (iter != sync_reactors_.end()) {
                if (iter->second.get() != bidi_reactor) {
                  // The client is already reconnected.
                  return;
                }
                sync_reactors_.erase(iter);
              }
              if (restart) {
                execute_after(
                    io_context_,
                    [this, remote_node_id, channel]() {
                      RAY_LOG(INFO).WithField(NodeID::FromBinary(remote_node_id))
                          << "Connection to the node was broken, reconnecting.";
                      Connect(remote_node_id, channel);
                    },
                    /* delay_microseconds = */ std::chrono::milliseconds(2000));
              } else {
                node_state_->RemoveNode(remote_node_id);
              }
            },
            /* stub */ std::move(stub),
            /* max_batch_size */ max_batch_size_,
            /* max_batch_delay_ms */ max_batch_delay_ms_);
        reactor->SetSelfRef(reactor);
        Connect(reactor);
        reactor->StartCall();
      }))
      .get();
}

void RaySyncer::Connect(std::shared_ptr<RaySyncerBidiReactor> reactor) {
  if (on_messages_received_) {
    reactor->SetMessagesReceivedCallbackForOnce(on_messages_received_);
  }

  boost::asio::dispatch(
      io_context_.get_executor(), std::packaged_task<void()>([this, reactor]() {
        auto is_new = sync_reactors_.emplace(reactor->GetRemoteNodeID(), reactor).second;
        RAY_CHECK(is_new) << NodeID::FromBinary(reactor->GetRemoteNodeID())
                          << " has already registered.";
        auto *shard = GetSendShard(reactor->GetRemoteNodeID());
        std::vector<std::shared_ptr<const RaySyncMessage>> snapshot;
        // Send the view for new connections.
        for (const auto &[_, messages] : node_state_->GetClusterView()) {
          for (const auto &message : messages) {
            if (!message) {
              continue;
            }
            RAY_LOG(DEBUG) << "Push init view from: "
                           << NodeID::FromBinary(GetLocalNodeID()) << " to "
                           << NodeID::FromBinary(reactor->GetRemoteNodeID()) << " about "
                           << NodeID::FromBinary(message->node_id());
            if (shard == nullptr) {
              reactor->PushToSendingQueue(message);
            } else {
              snapshot.push_back(message);
            }
          }
        }
        if (shard != nullptr) {
          shard->Add(reactor, std::move(snapshot));
        }
      }))
      .get();
}

void RaySyncer::ReplaceServerConnection(std::shared_ptr<RaySyncerBidiReactor> reactor) {
  boost::asio::dispatch(io_context_.get_executor(),
                        std::packaged_task<void()>([this, reactor]() {
                          Disconnect(reactor->GetRemoteNodeID());
                          Connect(reactor);
                        }))
      .get();
}

void RaySyncer::Disconnect(const std::string &node_id) {
  auto task = std::packaged_task<void()>([&]() {
    auto iter = sync_reactors_.find(node_id);
    if (iter == sync_reactors_.end()) {
      return;
    }

    auto reactor = iter->second;
    sync_reactors_.erase(iter);
    if (auto *shard = GetSendShard(node_id)) {
      shard->Remove(reactor, /*disconnect=*/true);
    } else {
      reactor->Disconnect();
    }
  });
  boost::asio::dispatch(io_context_.get_executor(), std::move(task)).get();
}

void RaySyncer::Register(MessageType message_type,
                         const ReporterInterface *reporter,
                         ReceiverInterface *receiver,
                         int64_t pull_from_reporter_interval_ms) {
  io_context_.dispatch(
      [this, message_type, reporter, receiver, pull_from_reporter_interval_ms]() mutable {
        if (!node_state_->SetComponent(message_type, reporter, receiver)) {
          return;
        }

        // Set job to pull from reporter periodically
        if (reporter != nullptr && pull_from_reporter_interval_ms > 0) {
          periodical_runner_->RunFnPeriodically(
              [this, stopped = stopped_, message_type]() {
                if (*stopped) {
                  return;
                }
                BroadcastMessageIfNewVersion(message_type);
              },
              pull_from_reporter_interval_ms,
              "RaySyncer.BroadcastMessageIfNewVersion");
        }

        RAY_LOG(DEBUG) << "Registered components: "
                       << "message_type:" << message_type << ", reporter:" << reporter
                       << ", receiver:" << receiver << ", pull_from_reporter_interval_ms:"
                       << pull_from_reporter_interval_ms;
      },
      "RaySyncerRegister");
}

bool RaySyncer::BroadcastMessageIfNewVersion(MessageType message_type) {
  auto msg = node_state_->CreateSyncMessage(message_type);
  if (msg) {
    RAY_CHECK(msg->node_id() == GetLocalNodeID());
    BroadcastMessages({std::make_shared<RaySyncMessage>(std::move(*msg))});
    return true;
  }
  return false;
}

void RaySyncer::BroadcastMessages(
    std::vector<std::shared_ptr<const RaySyncMessage>> messages) {
  io_context_.dispatch(
      [this, messages = std::move(messages)]() mutable {
        ApplyAndBroadcast(std::move(messages));
      },
      "RaySyncer.BroadcastMessages");
}

void RaySyncer::ApplyAndBroadcast(
    std::vector<std::shared_ptr<const RaySyncMessage>> messages) {
  auto accepted = node_state_->ConsumeSyncMessages(std::move(messages));
  if (accepted.empty()) {
    return;
  }
  if (send_shards_.empty()) {
    for (const auto &message : accepted) {
      for (const auto &[_, reactor] : sync_reactors_) {
        reactor->PushToSendingQueue(message);
      }
    }
  } else {
    for (auto &shard : send_shards_) {
      shard->Publish(accepted);
    }
  }
}

SyncStreamReactor *RaySyncerService::StartSync(grpc::CallbackServerContext *context) {
  auto remote_node_id = RayServerBidiReactor::GetNodeIDFromServerContext(context);
  auto *shard = syncer_.GetSendShard(remote_node_id);
  auto &receive_context = syncer_.GetReceiveContext(remote_node_id);
  auto reactor = std::make_shared<RayServerBidiReactor>(
      context,
      shard == nullptr ? syncer_.GetIOContext() : shard->Context(),
      std::move(remote_node_id),
      syncer_.GetLocalNodeID(),
      /*message_processor=*/
      [this](auto &source, auto messages) {
        syncer_.GetIOContext().dispatch(
            [this,
             source = source.shared_from_this(),
             messages = std::move(messages)]() mutable {
              const auto it = syncer_.sync_reactors_.find(source->GetRemoteNodeID());
              if (it != syncer_.sync_reactors_.end() && it->second == source) {
                syncer_.ApplyAndBroadcast(std::move(messages));
              }
            },
            "RaySyncer.ConsumeServerMessages");
      },
      /*cleanup_cb=*/
      [this](RaySyncerBidiReactor *bidi_reactor, bool reconnect) {
        RAY_CHECK(!reconnect);
        syncer_.GetIOContext().dispatch(
            [this, reactor = bidi_reactor->shared_from_this()]() {
              const auto &node_id = reactor->GetRemoteNodeID();
              const auto iter = syncer_.sync_reactors_.find(node_id);
              if (iter != syncer_.sync_reactors_.end()) {
                // An old stream may finish after its replacement has registered.
                if (iter->second != reactor) {
                  return;
                }
                if (auto *connection_shard = syncer_.GetSendShard(node_id)) {
                  connection_shard->Remove(reactor, /*disconnect=*/false);
                }
                syncer_.sync_reactors_.erase(iter);
              }
              RAY_LOG(INFO).WithField(NodeID::FromBinary(node_id))
                  << "Connection is broken.";
              syncer_.node_state_->RemoveNode(node_id);
            },
            "RaySyncer.RemoveServerConnection");
      },
      /*auth_token=*/auth_token_,
      /*auth_token_validator=*/auth_token_validator_,
      /*max_batch_size=*/syncer_.max_batch_size_,
      /*max_batch_delay_ms=*/syncer_.max_batch_delay_ms_,
      &receive_context);
  RAY_LOG(DEBUG).WithField(NodeID::FromBinary(reactor->GetRemoteNodeID()))
      << "Get connection";

  reactor->SetSelfRef(reactor);

  // If the reactor has already called Finish() (e.g., due to authentication failure),
  // skip registration. The reactor will clean itself up via OnDone().
  if (reactor->IsFinished()) {
    return reactor.get();
  }

  syncer_.ReplaceServerConnection(reactor);
  return reactor.get();
}

}  // namespace ray::syncer
