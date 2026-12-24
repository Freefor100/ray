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

#include "ray/common/bundle_spec.h"

#include "absl/strings/str_cat.h"
#include "ray/common/scheduling/label_selector.h"
#include "ray/common/scheduling/placement_group_util.h"
#include "ray/common/scheduling/scheduling_ids.h"

namespace ray {

void BundleSpecification::ComputeResources() {
  const auto &unit_resource = message_->unit_resources();

  if (unit_resource.empty()) {
    // A static nil object is used here to avoid allocating the empty object every time.
    static std::shared_ptr<ResourceRequest> nil_unit_resource =
        std::make_shared<ResourceRequest>();
    unit_resource_ = nil_unit_resource;
  } else {
    unit_resource_ = std::make_shared<ResourceRequest>();
    for (const auto &[name, amount] : unit_resource) {
      unit_resource_->Set(ResourceID(name), FixedPoint(amount));
    }

    // Set LabelSelector required for scheduling this bundle if specified.
    // Parses string map from proto to LabelSelector data type.
    unit_resource_->SetLabelSelector(LabelSelector(message_->label_selector()));
  }
}

void BundleSpecification::ForEachResource(
    const std::function<void(std::optional<ResourceID>, ResourceID, FixedPoint)> &visit)
    const {
  const auto &group = message_->bundle_id().placement_group_id();
  const auto marker = ResourceID::BundleMarker();
  auto emit = [&](ResourceID id, FixedPoint amount) {
    auto key = ResourceID::ForPlacementGroup(id, group, Index());
    const std::optional<ResourceID> base =
        id == marker ? std::nullopt : std::make_optional(id);
    visit(base, key, amount);
    visit(base, key.Wildcard(), amount);
  };
  for (const auto &[id, amount] : unit_resource_->GetResourceSet().Resources()) {
    // The reserved synthetic marker takes precedence over a custom "bundle".
    if (id != marker) emit(id, amount);
  }
  emit(marker, FixedPoint(1000));
}

void BundleSpecification::ForEachFormattedResource(
    const std::function<void(std::optional<ResourceID>, const std::string &, FixedPoint)>
        &visit) const {
  ForEachResource([&](std::optional<ResourceID> base, ResourceID id, FixedPoint amount) {
    visit(base, id.Binary(), amount);
  });
}

absl::flat_hash_map<std::string, double> BundleSpecification::GetFormattedResources()
    const {
  absl::flat_hash_map<std::string, double> result;
  ForEachFormattedResource(
      [&](std::optional<ResourceID>, const std::string &name, FixedPoint amount) {
        result.emplace(name, amount.Double());
      });
  return result;
}

const ResourceRequest &BundleSpecification::GetRequiredResources() const {
  return *unit_resource_;
}

BundleID BundleSpecification::BundleId() const {
  if (message_->bundle_id()
          .placement_group_id()
          .empty() /* e.g., empty proto default */) {
    int64_t index = message_->bundle_id().bundle_index();
    return std::make_pair(PlacementGroupID::Nil(), index);
  }
  int64_t index = message_->bundle_id().bundle_index();
  return std::make_pair(
      PlacementGroupID::FromBinary(message_->bundle_id().placement_group_id()), index);
}

PlacementGroupID BundleSpecification::PlacementGroupId() const {
  return PlacementGroupID::FromBinary(message_->bundle_id().placement_group_id());
}

NodeID BundleSpecification::NodeId() const {
  return NodeID::FromBinary(message_->node_id());
}

int64_t BundleSpecification::Index() const {
  return message_->bundle_id().bundle_index();
}

std::string BundleSpecification::DebugString() const {
  std::ostringstream stream;
  auto bundle_id = BundleId();
  stream << "placement group id={" << bundle_id.first << "}, bundle index={"
         << bundle_id.second << "}";
  return stream.str();
}

std::string FormatPlacementGroupResource(const std::string &original_resource_name,
                                         const std::string &group_id_hex,
                                         int64_t bundle_index) {
  RAY_CHECK_GE(bundle_index, -1);
  auto result =
      bundle_index < 0
          ? absl::StrCat(original_resource_name, kGroupKeyword, group_id_hex)
          : absl::StrCat(
                original_resource_name, kGroupKeyword, bundle_index, "_", group_id_hex);
#ifndef NDEBUG
  // RAY_DCHECK evaluates its predicate even in optimized builds.
  RAY_CHECK_EQ(GetOriginalResourceName(result), original_resource_name);
#endif
  return result;
}

std::string FormatPlacementGroupResource(const std::string &original_resource_name,
                                         const PlacementGroupID &group_id,
                                         int64_t bundle_index) {
  return FormatPlacementGroupResource(
      original_resource_name, group_id.Hex(), bundle_index);
}

std::string GetOriginalResourceName(const std::string &resource) {
  auto data = ParsePgFormattedResource(
      resource, /*for_wildcard_resource*/ true, /*for_indexed_resource*/ true);
  RAY_CHECK(data) << "This isn't a placement group resource " << resource;
  return data->original_resource;
}

std::string GetOriginalResourceNameFromWildcardResource(const std::string &resource) {
  auto data = ParsePgFormattedResource(
      resource, /*for_wildcard_resource*/ true, /*for_indexed_resource*/ false);
  if (!data) {
    return "";
  } else {
    RAY_CHECK(data->original_resource != "");
    RAY_CHECK(data->bundle_index == -1);
    return data->original_resource;
  }
}

std::string GetDebugStringForBundles(
    const std::vector<std::shared_ptr<const BundleSpecification>> &bundles) {
  std::ostringstream debug_info;
  for (const auto &bundle : bundles) {
    debug_info << "{" << bundle->DebugString() << "},";
  }
  return debug_info.str();
};

std::unordered_map<std::string, double> AddPlacementGroupConstraint(
    const std::unordered_map<std::string, double> &resources,
    const PlacementGroupID &placement_group_id,
    int64_t bundle_index) {
  if (placement_group_id.IsNil()) {
    return resources;
  }

  std::unordered_map<std::string, double> new_resources;
  RAY_CHECK((bundle_index == -1 || bundle_index >= 0))
      << "Invalid bundle index " << bundle_index;
  const auto group = placement_group_id.Hex();
  new_resources.reserve((resources.size() + 1) * (bundle_index >= 0 ? 2 : 1));
  for (const auto &[name, amount] : resources) {
    new_resources[FormatPlacementGroupResource(name, group, -1)] = amount;
    if (bundle_index >= 0) {
      new_resources[FormatPlacementGroupResource(name, group, bundle_index)] = amount;
    }
  }

  // Note that all nodes that have placement group have a special
  // keyword bundle_group_[pg_id].
  // Always include bundle resource wildcard resources, so that
  // even when the task doesn't require any resource, it can use the placement group.
  new_resources[FormatPlacementGroupResource(kBundle_ResourceLabel, group, -1)] = 0.001;
  if (bundle_index >= 0) {
    new_resources[FormatPlacementGroupResource(
        kBundle_ResourceLabel, group, bundle_index)] = 0.001;
  }
  return new_resources;
}

std::unordered_map<std::string, double> AddPlacementGroupConstraint(
    const std::unordered_map<std::string, double> &resources,
    const rpc::SchedulingStrategy &scheduling_strategy) {
  auto placement_group_id = PlacementGroupID::Nil();
  auto bundle_index = -1;
  if (scheduling_strategy.scheduling_strategy_case() ==
      rpc::SchedulingStrategy::SchedulingStrategyCase::
          kPlacementGroupSchedulingStrategy) {
    placement_group_id = PlacementGroupID::FromBinary(
        scheduling_strategy.placement_group_scheduling_strategy().placement_group_id());
    bundle_index = scheduling_strategy.placement_group_scheduling_strategy()
                       .placement_group_bundle_index();
  }
  return AddPlacementGroupConstraint(resources, placement_group_id, bundle_index);
}

}  // namespace ray
