// Copyright 2025 The Ray Authors.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//   http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#include "ray/common/scheduling/placement_group_util.h"

#include <charconv>
#include <string>

#include "ray/util/logging.h"

namespace ray {

std::optional<ResourceID> LegacyPlacementGroupWildcard(ResourceID id) {
  auto legacy = ParsePgFormattedResource(id.Binary(), true, true);
  if (!legacy) return std::nullopt;
  if (legacy->bundle_index == -1) return id;
  return ResourceID(legacy->original_resource + "_group_" + legacy->group_id);
}

bool IsCPUOrPlacementGroupCPUResource(ResourceID resource_id) {
  if (resource_id.IsPlacementGroup()) {
    return resource_id.Family().base_id == ResourceID::CPU().ToInt();
  }
  if (!resource_id.MayHaveLegacyGroupName()) {
    return resource_id == ResourceID::CPU();
  }

  auto possible_pg_resource = ParsePgFormattedResource(resource_id.Binary(),
                                                       /*for_wildcard_resource*/ true,
                                                       /*for_indexed_resource*/ true);
  if (possible_pg_resource.has_value() &&
      possible_pg_resource->original_resource == kCPU_ResourceLabel) {
    return true;
  }

  return false;
}

std::optional<PgFormattedResourceData> ParsePgFormattedResource(
    const std::string &resource, bool for_wildcard_resource, bool for_indexed_resource) {
  RAY_CHECK(for_wildcard_resource || for_indexed_resource);
  constexpr absl::string_view delimiter = "_group_";
  absl::string_view name(resource);
  auto pos = name.rfind(delimiter);
  if (pos == absl::string_view::npos ||
      name.substr(0, pos).find_first_of("\r\n") != absl::string_view::npos)
    return std::nullopt;
  auto group = name.substr(pos + delimiter.size());
  if (group.empty()) return std::nullopt;
  if (for_wildcard_resource &&
      group.find_first_not_of("0123456789abcdef") == absl::string_view::npos) {
    return PgFormattedResourceData{resource.substr(0, pos), -1, std::string(group)};
  }
  if (!for_indexed_resource || !pos) return std::nullopt;
  const auto sep = group.find('_');
  if (sep == absl::string_view::npos || !sep || sep + 1 == group.size())
    return std::nullopt;
  int64_t index = 0;
  const auto *end = group.data() + sep;
  const auto result = std::from_chars(group.data(), end, index);
  if (result.ec != std::errc{} || result.ptr != end || group[0] == '-')
    return std::nullopt;
  group.remove_prefix(sep + 1);
  if (group.find_first_not_of(
          "0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ") !=
      absl::string_view::npos)
    return std::nullopt;
  return PgFormattedResourceData{resource.substr(0, pos), index, std::string(group)};
}

}  // namespace ray
