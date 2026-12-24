// Copyright 2019-2021 The Ray Authors.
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

#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "absl/container/flat_hash_map.h"
#include "absl/strings/string_view.h"
#include "ray/common/scheduling/resource_set.h"
#include "src/ray/protobuf/ray_syncer.pb.h"

namespace ray {

/// Owned by a single local resource manager. Only the decomposition of each
/// live key is cached. All references on the wire are local to one snapshot.
class ResourceViewEncoder {
 public:
  using View = rpc::syncer::ResourceViewSyncMessage;

  void Encode(const NodeResourceSet &total, const NodeResourceSet &available, View &view);

  void Forget(ResourceID id) { keys_.erase(id); }

  /// Call after Encode, in activity order. Missing resources retain the text.
  void AddResourceActivity(ResourceID id, View &view) const;
  static void AddLiteralActivity(std::string text, View &view);

 private:
  struct Key {
    explicit Key(ResourceID id);
    rpc::syncer::CompactResourceView::Resource::Kind kind;
    std::string name;
    // Borrows the immutable, process-lifetime family storage.
    absl::string_view pg;
    uint32_t bundle = 0;
  };

  absl::flat_hash_map<ResourceID, Key> keys_;
  absl::flat_hash_map<ResourceID, uint32_t> refs_;
};

/// Compatibility conversion for consumers that require protobuf string maps.
bool ExpandResourceView(rpc::syncer::ResourceViewSyncMessage &view);

/// Decode both sets without rendering names. Optionally retain IDs in wire
/// order so GCS can share the same decode with usage and activity reporting.
bool DecodeResourceView(const rpc::syncer::ResourceViewSyncMessage &view,
                        NodeResourceSet &total,
                        NodeResourceSet &available,
                        std::vector<ResourceID> *ordered_ids = nullptr);

/// Render just the referenced activity lines for the public node snapshot.
/// Requires a successfully decoded compact view and its IDs in wire order.
void ExpandResourceActivity(const rpc::syncer::ResourceViewSyncMessage &view,
                            const std::vector<ResourceID> &ordered_ids,
                            google::protobuf::RepeatedPtrField<std::string> *out);

}  // namespace ray
