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

#include "ray/common/scheduling/scheduling_ids.h"

#include <array>
#include <boost/algorithm/string.hpp>
#include <charconv>
#include <deque>
#include <limits>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "absl/strings/escaping.h"
#include "absl/strings/match.h"
#include "absl/strings/str_cat.h"
#include "ray/common/id.h"
#include "ray/common/ray_config.h"
#include "ray/util/logging.h"

namespace ray {
namespace {
using scheduling::PlacementResourceFamily;
using scheduling::ResourceID;

constexpr absl::string_view kGroupSuffix = "_group_";

/// As in StringIdMap, handles can outlive a bundle (e.g. outstanding leases).
/// Never recycle them. One immutable record per (base, PG), not per bundle.
/// Pointers and string_views into deque elements survive concurrent insertions.
class FamilyTable {
 public:
  uint32_t Intern(int64_t base, absl::string_view group) {
    // Most requests alternate CPU, GPU and the synthetic marker in one PG.
    // The entries never move and are immutable once published.
    struct Recent {
      const PlacementResourceFamily *family = nullptr;
      uint32_t offset = 0;
    };
    static thread_local std::array<Recent, PredefinedResourcesEnum_MAX + 1> cache{};
    auto &recent = cache[base >= 0 && base < PredefinedResourcesEnum_MAX
                             ? base
                             : PredefinedResourcesEnum_MAX];
    if (recent.family && recent.family->base_id == base &&
        recent.family->group == group) {
      return recent.offset;
    }
    const auto key = std::make_pair(base, group);
    {
      absl::ReaderMutexLock lock(&mu_);
      auto it = ids_.find(key);
      if (it != ids_.end()) {
        recent = {&entries_[it->second], it->second};
        return it->second;
      }
    }
    absl::WriterMutexLock lock(&mu_);
    auto it = ids_.find(key);
    if (it != ids_.end()) return it->second;
    RAY_CHECK_LT(entries_.size(), size_t{1} << 29);
    const auto offset = static_cast<uint32_t>(entries_.size());
    entries_.push_back({base, std::string(group)});
    ids_.emplace(std::make_pair(base, absl::string_view(entries_.back().group)), offset);
    recent = {&entries_.back(), offset};
    return offset;
  }

  const PlacementResourceFamily &At(uint32_t offset) const {
    absl::ReaderMutexLock lock(&mu_);
    RAY_CHECK_LT(offset, entries_.size());
    return entries_[offset];
  }

 private:
  mutable absl::Mutex mu_;
  std::deque<PlacementResourceFamily> entries_ ABSL_GUARDED_BY(mu_);
  absl::flat_hash_map<std::pair<int64_t, absl::string_view>, uint32_t> ids_
      ABSL_GUARDED_BY(mu_);
};

FamilyTable &Families() {
  static FamilyTable table;
  return table;
}

int Predefined(absl::string_view name) {
  if (name == kCPU_ResourceLabel) return CPU;
  if (name == kGPU_ResourceLabel) return GPU;
  if (name == kMemory_ResourceLabel) return MEM;
  if (name == kObjectStoreMemory_ResourceLabel) return OBJECT_STORE_MEM;
  return -1;
}

// Only accept spellings which can be reproduced byte for byte. In
// particular, an indexed name with leading zeros is a distinct resource.
struct Suffix {
  absl::string_view hex;
  int64_t index;
};

std::optional<Suffix> SplitSuffix(absl::string_view suffix) {
  constexpr size_t digits = PlacementGroupID::Size() * 2;
  if (suffix.size() < digits) return std::nullopt;
  int64_t index = -1;
  if (suffix.size() > digits) {
    const size_t split = suffix.size() - digits - 1;
    if (!split || suffix[split] != '_' || (split > 1 && suffix.front() == '0')) {
      return std::nullopt;
    }
    const auto *end = suffix.data() + split;
    uint32_t value;
    auto result = std::from_chars(suffix.data(), end, value);
    if (result.ec != std::errc{} || result.ptr != end ||
        value == std::numeric_limits<uint32_t>::max())
      return std::nullopt;
    index = value;
    suffix.remove_prefix(split + 1);
  }
  return Suffix{suffix, index};
}

// A task or lease repeats the same PG in several wire keys. Keep a bounded
// per-thread conversion cache only at the text boundary, not per bundle.
struct LastGroup {
  std::string hex;
  std::string binary;
};
thread_local LastGroup last_group;

bool DecodeSuffix(const Suffix &suffix) {
  if (suffix.hex == last_group.hex) return true;
  if (suffix.hex.find_first_not_of("0123456789abcdef") != absl::string_view::npos)
    return false;
  std::string bytes;
  if (!absl::HexStringToBytes(suffix.hex, &bytes)) return false;
  last_group.hex = std::string(suffix.hex);
  last_group.binary = std::move(bytes);
  return true;
}

std::optional<ResourceID> ParseCanonical(absl::string_view name, size_t pos) {
  auto suffix = SplitSuffix(name.substr(pos + kGroupSuffix.size()));
  if (!pos || !suffix || !DecodeSuffix(*suffix)) return std::nullopt;
  auto base = name.substr(0, pos);
  if (base.find_first_of("\r\n") != absl::string_view::npos) return std::nullopt;
  // The base can itself look like a PG label. Strip nested suffixes
  // iteratively so a user-supplied resource cannot recurse on the stack.
  std::vector<Suffix> outer;
  while ((pos = base.rfind(kGroupSuffix)) != absl::string_view::npos && pos != 0) {
    auto nested = SplitSuffix(base.substr(pos + kGroupSuffix.size()));
    if (!nested || !DecodeSuffix(*nested)) break;
    outer.push_back(*suffix);
    suffix = nested;
    base = base.substr(0, pos);
  }
  const auto type = Predefined(base);
  auto resource = type >= 0                       ? ResourceID(type)
                  : base == kBundle_ResourceLabel ? ResourceID::BundleMarker()
                                                  : ResourceID(std::string(base));
  // An ordinary base cannot change the cache except for a noncanonical
  // name. Recheck it before consuming the selected suffix.
  if (!DecodeSuffix(*suffix)) return std::nullopt;
  resource = ResourceID::ForPlacementGroup(resource, last_group.binary, suffix->index);
  for (auto it = outer.rbegin(); it != outer.rend(); ++it) {
    RAY_CHECK(DecodeSuffix(*it));
    resource = ResourceID::ForPlacementGroup(resource, last_group.binary, it->index);
  }
  return resource;
}

std::string FormatGroup(ResourceID id) {
  std::vector<ResourceID> outer;
  const auto *family = &id.Family();
  while (ResourceID(family->base_id).IsPlacementGroup()) {
    outer.push_back(id);
    id = ResourceID(family->base_id);
    family = &id.Family();
  }
  std::string result = ResourceID(family->base_id).Binary();
  result.reserve(result.size() + kGroupSuffix.size() + 2 * PlacementGroupID::Size() + 12);
  auto append = [&](ResourceID key, const std::string &group) {
    if (group != last_group.binary) {
      last_group.hex = absl::BytesToHexString(group);
      last_group.binary = group;
    }
    absl::StrAppend(&result, kGroupSuffix);
    if (key.BundleIndex() >= 0) absl::StrAppend(&result, key.BundleIndex(), "_");
    absl::StrAppend(&result, last_group.hex);
  };
  append(id, family->group);
  for (auto it = outer.rbegin(); it != outer.rend(); ++it)
    append(*it, it->Family().group);
  return result;
}
}  // namespace

ResourceID ResourceID::ForPlacementGroup(ResourceID base,
                                         absl::string_view group,
                                         int64_t index) {
  RAY_CHECK_EQ(group.size(), PlacementGroupID::Size());
  RAY_CHECK_GE(index, -1);
  RAY_CHECK_LT(index, int64_t{std::numeric_limits<uint32_t>::max()});
  const auto family = Families().Intern(base.ToInt(), group);
  return ResourceID(kGroupBit | (base.IsImplicitResource() ? kImplicitBit : 0) |
                    (static_cast<int64_t>(family) << 32) | (index + 1));
}

const PlacementResourceFamily &ResourceID::Family() const {
  return Families().At(static_cast<uint32_t>((id_ & (kImplicitBit - 1)) >> 32));
}

int64_t StringIdMap::Get(const std::string &string_id) const {
  absl::ReaderMutexLock lock(&mutex_);
  auto it = string_to_int_.find(string_id);
  if (it == string_to_int_.end()) {
    return -1;
  }
  return it->second;
};

std::string StringIdMap::Get(uint64_t id) const {
  if (resource_names_) {
    if (ResourceID(id).IsPlacementGroup()) return FormatGroup(ResourceID(id));
    switch (id) {
    case CPU:
      return kCPU_ResourceLabel;
    case GPU:
      return kGPU_ResourceLabel;
    case MEM:
      return kMemory_ResourceLabel;
    case OBJECT_STORE_MEM:
      return kObjectStoreMemory_ResourceLabel;
    }
  }
  absl::ReaderMutexLock lock(&mutex_);
  std::string id_string;
  auto it = int_to_string_.find(id);
  if (it == int_to_string_.end()) {
    id_string = "-1";
  } else {
    id_string = it->second;
  }
  return id_string;
};

int64_t StringIdMap::Insert(const std::string &string_id, uint8_t max_id) {
  int64_t flags = 0;
  if (resource_names_) {
    const auto type = Predefined(string_id);
    if (type >= 0) return type;
    const size_t pos = absl::string_view(string_id).rfind(kGroupSuffix);
    if (pos != std::string::npos) {
      if (auto pg = ParseCanonical(string_id, pos)) return pg->ToInt();
      flags |= ResourceID::kLegacyBit;
    }
    if (absl::StartsWith(string_id, kImplicitResourcePrefix))
      flags |= ResourceID::kImplicitBit;
  }
  auto hash = [&](const std::string &name) -> int64_t {
    auto raw = static_cast<int64_t>(hasher_(name));
    return resource_names_ ? ((raw & (ResourceID::kLegacyBit - 1)) | flags) : raw;
  };
  absl::WriterMutexLock lock(&mutex_);
  auto sit = string_to_int_.find(string_id);
  if (sit == string_to_int_.end()) {
    int64_t id = hash(string_id);
    if (max_id != 0) {
      id = id % max_id;
    }
    for (size_t i = 0; true; i++) {
      auto it = int_to_string_.find(id);
      if (it == int_to_string_.end()) {
        /// No hash collision, so associate string_id with id.
        string_to_int_.emplace(string_id, id);
        int_to_string_.emplace(id, string_id);
        break;
      }
      id = hash(string_id + std::to_string(i));
      if (max_id != 0) {
        id = id % max_id;
      }
    }
    return id;
  }
  return sit->second;
};

StringIdMap &StringIdMap::InsertOrDie(const std::string &string_id, int64_t value) {
  absl::WriterMutexLock lock(&mutex_);
  RAY_CHECK(string_to_int_.emplace(string_id, value).second)
      << string_id << " or " << value << " already exist!";
  RAY_CHECK(int_to_string_.emplace(value, string_id).second)
      << string_id << " or " << value << " already exist!";
  return *this;
}

int64_t StringIdMap::Count() {
  absl::ReaderMutexLock lock(&mutex_);
  return string_to_int_.size();
}

namespace scheduling {

absl::flat_hash_set<int64_t> &ResourceID::UnitInstanceResources() {
  static absl::flat_hash_set<int64_t> set{[]() {
    absl::flat_hash_set<int64_t> res;

    std::string predefined_unit_instance_resources =
        RayConfig::instance().predefined_unit_instance_resources();
    if (!predefined_unit_instance_resources.empty()) {
      std::vector<std::string> results;
      boost::split(results, predefined_unit_instance_resources, boost::is_any_of(","));
      for (std::string &result : results) {
        int64_t resource_id = ResourceID(result).ToInt();
        RAY_CHECK(resource_id < PredefinedResourcesEnum_MAX)
            << result << " is not a valid predefined resource.";
        res.insert(resource_id);
      }
    }

    std::string custom_unit_instance_resources =
        RayConfig::instance().custom_unit_instance_resources();
    if (!custom_unit_instance_resources.empty()) {
      std::vector<std::string> results;
      boost::split(results, custom_unit_instance_resources, boost::is_any_of(","));
      for (std::string &result : results) {
        int64_t resource_id = scheduling::ResourceID(result).ToInt();
        res.insert(resource_id);
      }
    }
    return res;
  }()};
  return set;
}

}  // namespace scheduling

}  // namespace ray
