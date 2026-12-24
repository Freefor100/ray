// Copyright 2017 The Ray Authors.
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
#include <functional>
#include <memory>
#include <string>

#include "absl/container/flat_hash_map.h"
#include "absl/container/flat_hash_set.h"
#include "absl/strings/string_view.h"
#include "absl/synchronization/mutex.h"
#include "ray/common/constants.h"

namespace ray {

/// List of predefined resources.
enum PredefinedResourcesEnum {
  CPU,
  MEM,
  GPU,
  OBJECT_STORE_MEM,
  PredefinedResourcesEnum_MAX
};

inline constexpr char kCPU_ResourceLabel[] = "CPU";
inline constexpr char kGPU_ResourceLabel[] = "GPU";
inline constexpr char kObjectStoreMemory_ResourceLabel[] = "object_store_memory";
inline constexpr char kMemory_ResourceLabel[] = "memory";
inline constexpr char kBundle_ResourceLabel[] = "bundle";

/// Class to map string IDs to unique integer IDs and back.
class StringIdMap {
 public:
  explicit StringIdMap(bool resource_names = false) : resource_names_(resource_names) {}
  ~StringIdMap() = default;

  /// Get integer ID associated with an existing string ID.
  ///
  /// \param String ID.
  /// \return The integer ID associated with the given string ID.
  int64_t Get(const std::string &string_id) const;

  /// Get string ID associated with an existing integer ID.
  ///
  /// \param Integre ID.
  /// \return The string ID associated with the given integer ID.
  std::string Get(uint64_t id) const;

  /// Insert a string ID and get the associated integer ID.
  ///
  /// \param String ID to be inserted.
  /// \param max_id The number of unique possible ids. This is used
  ///               to force collisions for testing. If 0, it is not used.
  /// \return The integer ID associated with string ID string_id.
  int64_t Insert(const std::string &string_id, uint8_t num_ids = 0);

  /// Insert string ID and its integer ID in the map.
  /// It will crash the process if either string_id or id exists.
  StringIdMap &InsertOrDie(const std::string &string_id, int64_t id);

  /// Removing an ID is unsupported, because it is prone to erroneously
  /// deleting an ID still in use.

  /// Get number of identifiers.
  int64_t Count();

 private:
  const bool resource_names_;
  absl::flat_hash_map<std::string, int64_t> string_to_int_ ABSL_GUARDED_BY(mutex_);
  absl::flat_hash_map<int64_t, std::string> int_to_string_ ABSL_GUARDED_BY(mutex_);
  const std::hash<std::string> hasher_{};
  mutable absl::Mutex mutex_;
};

enum class SchedulingIDTag { Node, Resource };

/// Represent a string scheduling id. It optimizes the storage by
/// using a singleton StringIdMap, and only store the integer index as
/// its only member.
///
/// Note: this class is not thread safe!
template <SchedulingIDTag T>
class BaseSchedulingID {
 public:
  explicit BaseSchedulingID() = default;

  explicit BaseSchedulingID(const std::string &name) : id_{GetMap().Insert(name)} {}

  explicit BaseSchedulingID(int64_t id) : id_{id} {}

  int64_t ToInt() const { return id_; }

  std::string Binary() const { return GetMap().Get(id_); }

  bool operator==(const BaseSchedulingID &rhs) const { return id_ == rhs.id_; }

  bool operator!=(const BaseSchedulingID &rhs) const { return id_ != rhs.id_; }

  bool operator<(const BaseSchedulingID &rhs) const { return id_ < rhs.id_; }

  bool IsNil() const { return id_ == -1; }

  static BaseSchedulingID Nil() { return BaseSchedulingID(-1); }

 protected:
  /// Meyer's singleton to store the StringIdMap.
  static StringIdMap &GetMap() {
    static StringIdMap map;
    return map;
  }
  int64_t id_ = -1;
};

template <ray::SchedulingIDTag T>
std::ostream &operator<<(std::ostream &os, const ray::BaseSchedulingID<T> &id) {
  os << id.ToInt();
  return os;
}

template <>
inline std::ostream &operator<<(
    std::ostream &os, const ray::BaseSchedulingID<SchedulingIDTag::Resource> &id) {
  os << id.Binary();
  return os;
}

/// Specialization for SchedulingIDTag. Specifically, we populate
/// the singleton map with PredefinedResources.
template <>
inline StringIdMap &BaseSchedulingID<SchedulingIDTag::Resource>::GetMap() {
  static std::unique_ptr<StringIdMap> singleton_map{[]() {
    std::unique_ptr<StringIdMap> map_ptr(new StringIdMap(/*resource_names=*/true));
    map_ptr->InsertOrDie(kCPU_ResourceLabel, CPU)
        .InsertOrDie(kGPU_ResourceLabel, GPU)
        .InsertOrDie(kObjectStoreMemory_ResourceLabel, OBJECT_STORE_MEM)
        .InsertOrDie(kMemory_ResourceLabel, MEM);
    return map_ptr;
  }()};
  return *singleton_map;
}

namespace scheduling {
/// The actual scheduling id definitions which are used in scheduler.
using NodeID = BaseSchedulingID<SchedulingIDTag::Node>;

/// Immutable, process-local descriptor shared by every slot of one PG resource.
/// The group is binary, never the hexadecimal spelling used by legacy RPCs.
struct PlacementResourceFamily {
  int64_t base_id;
  std::string group;
};

class ResourceID : public BaseSchedulingID<SchedulingIDTag::Resource> {
 public:
  explicit ResourceID(const std::string &name) : BaseSchedulingID(name) {}
  explicit ResourceID(int64_t id) : BaseSchedulingID(id) {}

  /// Whether this resource is a unit-instance resource.
  bool IsUnitInstanceResource() const { return UnitInstanceResources().contains(id_); }

  bool IsPredefinedResource() const {
    return id_ >= 0 && id_ < PredefinedResourcesEnum_MAX;
  }

  /// Ordinary resource hashes and PG handles occupy disjoint positive ranges.
  /// Bits 62 and 61 mark PG and implicit resources. PG bits 32..60 select
  /// a family. Bits 0..31 store index+1, with zero denoting the wildcard.
  /// Never send this integer to another process.
  static ResourceID ForPlacementGroup(ResourceID base,
                                      absl::string_view binary_group,
                                      int64_t bundle_index);
  bool IsPlacementGroup() const { return id_ >= 0 && (id_ & kGroupBit); }
  bool IsImplicitResource() const { return id_ >= 0 && (id_ & kImplicitBit); }
  bool MayHaveLegacyGroupName() const {
    return id_ >= 0 && !(id_ & kGroupBit) && (id_ & kLegacyBit);
  }
  /// The following accessors require IsPlacementGroup().
  int64_t BundleIndex() const {
    return static_cast<int64_t>(static_cast<uint32_t>(id_)) - 1;
  }
  ResourceID Wildcard() const { return ResourceID(id_ & ~int64_t{0xffffffff}); }
  ResourceID WithBundleSlot(uint32_t slot) const {
    return ResourceID(Wildcard().ToInt() | slot);
  }
  const PlacementResourceFamily &Family() const;
  static ResourceID BundleMarker() {
    static const ResourceID marker(kBundle_ResourceLabel);
    return marker;
  }

  /// Resource ID of CPU.
  static ResourceID CPU() { return ResourceID(PredefinedResourcesEnum::CPU); }

  /// Resource ID of memory.
  static ResourceID Memory() { return ResourceID(PredefinedResourcesEnum::MEM); }

  /// Resource ID of GPU.
  static ResourceID GPU() { return ResourceID(PredefinedResourcesEnum::GPU); }

  /// Resource ID of object store memory.
  static ResourceID ObjectStoreMemory() {
    return ResourceID(PredefinedResourcesEnum::OBJECT_STORE_MEM);
  }

  /// Used to allow tests to dynamically change unit-instance resource IDs.
  /// NOTE, "FRIEND_TEST" doesn't work because "ResourceID" and
  /// "ClusterResourceSchedulerTest" have different namespaces.
  friend void SetUnitInstanceResourceIds(absl::flat_hash_set<ResourceID> ids);

 private:
  friend class ::ray::StringIdMap;
  static constexpr int64_t kGroupBit = int64_t{1} << 62;
  static constexpr int64_t kImplicitBit = int64_t{1} << 61;
  // On ordinary IDs, reserve one bit for the uncommon noncanonical spelling.
  static constexpr int64_t kLegacyBit = int64_t{1} << 60;

  /// Return the IDs of all unit-instance resources.
  static absl::flat_hash_set<int64_t> &UnitInstanceResources();
};

}  // namespace scheduling
}  // namespace ray

/// implements hash function for BaseSchedulingID<T>
namespace std {
template <ray::SchedulingIDTag T>
struct hash<ray::BaseSchedulingID<T>> {
  std::size_t operator()(const ray::BaseSchedulingID<T> &id) const {
    return std::hash<int64_t>()(id.ToInt());
  }
};
template <>
struct hash<ray::scheduling::ResourceID> {
  std::size_t operator()(const ray::scheduling::ResourceID &id) const {
    return std::hash<int64_t>()(id.ToInt());
  }
};
}  // namespace std
