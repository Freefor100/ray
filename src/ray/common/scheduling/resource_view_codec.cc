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

#include "ray/common/scheduling/resource_view_codec.h"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <limits>
#include <string>
#include <utility>
#include <vector>

#include "absl/container/flat_hash_set.h"
#include "absl/strings/escaping.h"
#include "absl/strings/str_cat.h"
#include "absl/strings/string_view.h"
#include "ray/common/id.h"

namespace ray {
namespace {
using View = rpc::syncer::ResourceViewSyncMessage;
using Entry = rpc::syncer::CompactResourceView::Resource;
constexpr absl::string_view kGroup = "_group_";
constexpr absl::string_view kTypes[] = {kCPU_ResourceLabel,
                                        kMemory_ResourceLabel,
                                        kGPU_ResourceLabel,
                                        kObjectStoreMemory_ResourceLabel,
                                        kBundle_ResourceLabel};

static_assert(static_cast<int>(CPU) == static_cast<int>(Entry::CPU));
static_assert(static_cast<int>(MEM) == static_cast<int>(Entry::MEMORY));
static_assert(static_cast<int>(GPU) == static_cast<int>(Entry::GPU));
static_assert(static_cast<int>(OBJECT_STORE_MEM) ==
              static_cast<int>(Entry::OBJECT_STORE_MEMORY));

// Only split spellings that round trip exactly. Look at the final marker so
// that custom resource names may themselves contain "_group_".
bool SplitGroup(absl::string_view &base, std::string &pg, uint32_t &bundle) {
  const auto pos = base.rfind(kGroup);
  if (pos == absl::string_view::npos || pos == 0) {
    return false;
  }
  auto suffix = base.substr(pos + kGroup.size());
  constexpr auto hex_size = PlacementGroupID::Size() * 2;
  uint32_t slot = 0;
  if (suffix.size() > hex_size) {
    const auto sep = suffix.size() - hex_size - 1;
    if (sep == 0 || suffix[sep] != '_' || (sep > 1 && suffix.front() == '0')) {
      return false;
    }
    const auto *end = suffix.data() + sep;
    auto parsed = std::from_chars(suffix.data(), end, slot);
    if (parsed.ec != std::errc{} || parsed.ptr != end ||
        slot == std::numeric_limits<uint32_t>::max()) {
      return false;
    }
    ++slot;
    suffix.remove_prefix(sep + 1);
  }
  std::string bytes;
  if (suffix.size() != hex_size || !absl::HexStringToBytes(suffix, &bytes) ||
      absl::BytesToHexString(bytes) != suffix) {
    return false;
  }
  pg = std::move(bytes);
  bundle = slot;
  base = base.substr(0, pos);
  return true;
}

std::string Activity(const std::string &name) {
  return absl::StrCat("Resource: ", name, " currently in use.");
}

// Validate references before applying a snapshot. No dictionary from an
// earlier version is needed, even if updates were coalesced or replayed.
template <typename Visitor>
bool VisitResources(const View &view, Visitor visit) {
  const auto &compact = view.compact();
  if (!view.has_compact() || !view.resources_total().empty() ||
      !view.resources_available().empty()) {
    return false;
  }
  int literals = 0;
  for (auto ref : compact.activity_refs()) {
    if (ref > static_cast<uint32_t>(compact.resources_size())) {
      return false;
    }
    literals += ref == 0;
  }
  if (compact.activity_refs_size() && literals != view.node_activity_size()) {
    return false;
  }
  std::vector<std::string> hex;
  hex.reserve(compact.pg_ids_size());
  for (const auto &id : compact.pg_ids()) {
    if (id.size() != PlacementGroupID::Size()) {
      return false;
    }
    hex.push_back(absl::BytesToHexString(id));
  }
  for (const auto &entry : compact.resources()) {
    if ((!entry.has_total() && !entry.has_available()) || !std::isfinite(entry.total()) ||
        !std::isfinite(entry.available()) || entry.pg_ref() > hex.size() ||
        (!entry.pg_ref() && (entry.bundle() || entry.kind() == Entry::BUNDLE)) ||
        entry.kind() < Entry::CPU || entry.kind() > Entry::CUSTOM ||
        (entry.kind() != Entry::CUSTOM && !entry.custom_name().empty())) {
      return false;
    }
    const auto base = entry.kind() == Entry::CUSTOM
                          ? absl::string_view(entry.custom_name())
                          : kTypes[entry.kind()];
    if (entry.pg_ref()) {
      const auto &id = hex[entry.pg_ref() - 1];
      auto name = entry.bundle() ? absl::StrCat(base, kGroup, entry.bundle() - 1, "_", id)
                                 : absl::StrCat(base, kGroup, id);
      if (!visit(entry, std::move(name))) {
        return false;
      }
    } else if (!visit(entry, base)) {
      return false;
    }
  }
  return true;
}
}  // namespace

ResourceViewEncoder::Key::Key(ResourceID id) : kind(Entry::CUSTOM) {
  if (id.IsPredefinedResource()) {
    kind = static_cast<Entry::Kind>(id.ToInt());
    return;
  }
  const auto full = id.Binary();
  absl::string_view base(full);
  if (SplitGroup(base, pg, bundle)) {
    for (int i = 0; i <= Entry::BUNDLE; ++i) {
      if (base == kTypes[i]) {
        kind = static_cast<Entry::Kind>(i);
        return;
      }
    }
  }
  name = std::string(base);
}

void ResourceViewEncoder::Encode(const NodeResourceSet &total,
                                 const NodeResourceSet &available,
                                 View &view) {
  auto &out = *view.mutable_compact();
  const auto &totals = total.ExplicitResources();
  const auto &free = available.ExplicitResources();
  out.mutable_resources()->Reserve(totals.size());
  refs_.clear();
  refs_.reserve(totals.size());
  absl::flat_hash_map<std::string, uint32_t> groups;
  auto add = [&](ResourceID id) {
    const auto &key = keys_.try_emplace(id, id).first->second;
    auto *entry = out.add_resources();
    entry->set_kind(key.kind);
    if (key.kind == Entry::CUSTOM) {
      entry->set_custom_name(key.name);
    }
    if (!key.pg.empty()) {
      auto [it, inserted] = groups.try_emplace(key.pg, groups.size() + 1);
      if (inserted) {
        out.add_pg_ids(key.pg);
      }
      entry->set_pg_ref(it->second);
      entry->set_bundle(key.bundle);
    }
    refs_.emplace(id, out.resources_size());
    return entry;
  };
  for (const auto &[id, value] : totals) {
    auto *entry = add(id);
    entry->set_total(value.Double());
    auto it = free.find(id);
    if (it != free.end()) {
      entry->set_available(std::max(0.0, it->second.Double()));
    }
  }
  for (const auto &[id, value] : free) {
    if (!totals.contains(id)) {
      add(id)->set_available(std::max(0.0, value.Double()));
    }
  }
}

void ResourceViewEncoder::AddResourceActivity(ResourceID id, View &view) const {
  const auto it = refs_.find(id);
  if (it == refs_.end()) {
    AddLiteralActivity(Activity(id.Binary()), view);
  } else {
    view.mutable_compact()->add_activity_refs(it->second);
  }
}

void ResourceViewEncoder::AddLiteralActivity(std::string text, View &view) {
  if (view.has_compact()) {
    view.mutable_compact()->add_activity_refs(0);
  }
  view.add_node_activity(std::move(text));
}

bool ExpandResourceView(View &view) {
  if (!view.has_compact()) {
    return true;
  }
  std::vector<std::string> names;
  const bool has_refs = view.compact().activity_refs_size() > 0;
  if (has_refs) {
    names.reserve(view.compact().resources_size());
  }
  auto *total = view.mutable_resources_total();
  auto *available = view.mutable_resources_available();
  const bool ok = VisitResources(view, [&](const Entry &entry, auto &&name) {
    // Keep the PG name built by VisitResources. Do not allocate it again.
    std::string key(std::forward<decltype(name)>(name));
    // Most keys occur in both maps. Use one lookup per map while rejecting
    // duplicates even if one entry has only total and the other only available.
    if ((entry.has_total() ? !total->try_emplace(key, entry.total()).second
                           : total->contains(key)) ||
        (entry.has_available() ? !available->try_emplace(key, entry.available()).second
                               : available->contains(key))) {
      return false;
    }
    if (has_refs) {
      names.push_back(std::move(key));
    }
    return true;
  });
  if (!ok) {
    return false;
  }
  if (has_refs) {
    // Expand backwards so unread literals never need a temporary string list.
    auto *lines = view.mutable_node_activity();
    int literal = lines->size();
    const int count = view.compact().activity_refs_size();
    lines->Reserve(count);
    while (lines->size() < count) {
      lines->Add();
    }
    for (int i = count - 1; i >= 0; --i) {
      const auto ref = view.compact().activity_refs(i);
      if (ref) {
        *lines->Mutable(i) = Activity(names[ref - 1]);
      } else {
        lines->SwapElements(i, --literal);
      }
    }
  }
  view.clear_compact();
  return true;
}

bool DecodeResourceView(const View &view,
                        NodeResourceSet &total,
                        NodeResourceSet &available) {
  absl::flat_hash_set<ResourceID> seen;
  seen.reserve(view.compact().resources_size());
  return VisitResources(view, [&](const Entry &entry, absl::string_view name) {
    const ResourceID id = !entry.pg_ref() && entry.kind() != Entry::CUSTOM
                              ? ResourceID(static_cast<int64_t>(entry.kind()))
                              : ResourceID(std::string(name));
    if (!seen.insert(id).second) {
      return false;
    }
    if (entry.has_total()) {
      total.Set(id, FixedPoint(entry.total()));
    }
    if (entry.has_available()) {
      available.Set(id, FixedPoint(entry.available()));
    }
    return true;
  });
}
}  // namespace ray
