// Copyright 2021 The Ray Authors.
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

#include <string>
#include <thread>
#include <vector>

#include "gtest/gtest.h"
#include "ray/common/ray_config.h"

namespace ray {

struct SchedulingIDsTest : public ::testing::Test {};

TEST_F(SchedulingIDsTest, BasicTest) {
  std::vector<std::string> string_ids = {"hello", "whaaat", "yes"};
  std::vector<scheduling::NodeID> node_ids;
  for (auto &string_id : string_ids) {
    node_ids.emplace_back(string_id);
    ASSERT_EQ(node_ids.back().Binary(), string_id);
  }
  ASSERT_EQ(node_ids[0], scheduling::NodeID(string_ids[0]));
  ASSERT_EQ(node_ids[0], scheduling::NodeID(node_ids[0].ToInt()));

  ASSERT_TRUE(scheduling::NodeID::Nil().IsNil());
  ASSERT_EQ(scheduling::NodeID::Nil().ToInt(), -1);
  ASSERT_EQ(scheduling::NodeID::Nil().Binary(), "-1");

  ASSERT_EQ(scheduling::NodeID(13), scheduling::NodeID(13));
  ASSERT_NE(scheduling::NodeID(1), scheduling::NodeID(2));
  ASSERT_TRUE(scheduling::NodeID(1) < scheduling::NodeID(2));
}

TEST_F(SchedulingIDsTest, PrepopulateResourceIDTest) {
  ASSERT_EQ(kCPU_ResourceLabel, scheduling::ResourceID(CPU).Binary());
  ASSERT_EQ(kGPU_ResourceLabel, scheduling::ResourceID(GPU).Binary());
  ASSERT_EQ(kObjectStoreMemory_ResourceLabel,
            scheduling::ResourceID(OBJECT_STORE_MEM).Binary());
  ASSERT_EQ(kMemory_ResourceLabel, scheduling::ResourceID(MEM).Binary());

  // mean while NodeID is not populated.
  ASSERT_NE(kCPU_ResourceLabel, scheduling::NodeID(CPU).Binary());
}

TEST_F(SchedulingIDsTest, ImplicitNamePrefix) {
  EXPECT_FALSE(scheduling::ResourceID::CPU().IsImplicitResource());
  EXPECT_FALSE(scheduling::ResourceID(-1).IsImplicitResource());
  const std::string name = std::string(kImplicitResourcePrefix) + "rack-a";
  EXPECT_TRUE(scheduling::ResourceID(name).IsImplicitResource());
  EXPECT_FALSE(scheduling::ResourceID("custom:" + name).IsImplicitResource());
}

TEST_F(SchedulingIDsTest, StructuredGroupKeysRoundTrip) {
  using scheduling::ResourceID;
  static_assert(sizeof(ResourceID) == sizeof(int64_t));
  const std::string group(18, '\x01');
  const std::string hex = "010101010101010101010101010101010101";
  for (auto base : {ResourceID::CPU(),
                    ResourceID::GPU(),
                    ResourceID::Memory(),
                    ResourceID::ObjectStoreMemory(),
                    ResourceID::BundleMarker(),
                    ResourceID("custom_group_model"),
                    ResourceID(std::string(kImplicitResourcePrefix) + "test")}) {
    const auto wildcard = ResourceID::ForPlacementGroup(base, group, -1);
    EXPECT_TRUE(wildcard.IsPlacementGroup());
    EXPECT_EQ(wildcard.Binary(), base.Binary() + "_group_" + hex);
    EXPECT_EQ(ResourceID(wildcard.Binary()), wildcard);
    EXPECT_EQ(wildcard.IsImplicitResource(), base.IsImplicitResource());
    for (int64_t index : {0LL, 1LL, 123456LL, 4294967294LL}) {
      auto id = ResourceID::ForPlacementGroup(base, group, index);
      EXPECT_EQ(id.BundleIndex(), index);
      EXPECT_EQ(id.Wildcard(), wildcard);
      EXPECT_EQ(&id.Family(), &wildcard.Family());
      EXPECT_EQ(id.Family().base_id, base.ToInt());
      EXPECT_EQ(id.Family().group, group);
      EXPECT_EQ(id.Binary(),
                base.Binary() + "_group_" + std::to_string(index) + "_" + hex);
      EXPECT_EQ(id, ResourceID(id.Binary()));
      EXPECT_EQ(id, ResourceID(id.ToInt()));
    }
  }
  ResourceID nested("rack_group_0_" + hex + "_group_4_" + hex);
  EXPECT_EQ(nested.Binary(), "rack_group_0_" + hex + "_group_4_" + hex);
  EXPECT_EQ(nested,
            ResourceID::ForPlacementGroup(ResourceID("rack_group_0_" + hex), group, 4));
  EXPECT_NE(ResourceID("CPU_group_00_" + hex), ResourceID("CPU_group_0_" + hex));
  for (const auto &odd : {"CPU_group_00_" + hex,
                          "CPU_group_4294967295_" + hex,
                          "CPU_group_" + std::string(36, 'A'),
                          std::string("CPU_group_aaa")}) {
    EXPECT_FALSE(ResourceID(odd).IsPlacementGroup());
    EXPECT_EQ(ResourceID(odd).Binary(), odd);
  }
}

TEST_F(SchedulingIDsTest, GroupKeysSurviveConcurrentInsertion) {
  using scheduling::ResourceID;
  std::vector<std::thread> threads;
  for (int t = 0; t < 6; ++t) {
    threads.emplace_back([t]() {
      for (int i = 0; i < 256; ++i) {
        std::string group(18, static_cast<char>(i));
        const auto id = ResourceID::ForPlacementGroup(ResourceID::CPU(), group, t);
        EXPECT_EQ(id, ResourceID(id.Binary()));
        EXPECT_EQ(id.Family().group, group);
        EXPECT_EQ(id.Wildcard(),
                  ResourceID::ForPlacementGroup(ResourceID::CPU(), group, -1));
      }
    });
  }
  for (auto &thread : threads) thread.join();
}

TEST_F(SchedulingIDsTest, UnitInstanceResourceTest) {
  RayConfig::instance().initialize(
      R"(
{
  "predefined_unit_instance_resources": "CPU,GPU",
  "custom_unit_instance_resources": "neuron_cores,TPU,custom1"
}
  )");
  ASSERT_TRUE(scheduling::ResourceID::CPU().IsUnitInstanceResource());
  ASSERT_TRUE(scheduling::ResourceID::GPU().IsUnitInstanceResource());
  ASSERT_TRUE(scheduling::ResourceID("custom1").IsUnitInstanceResource());
  ASSERT_TRUE(scheduling::ResourceID("neuron_cores").IsUnitInstanceResource());
  ASSERT_TRUE(scheduling::ResourceID("TPU").IsUnitInstanceResource());

  ASSERT_FALSE(scheduling::ResourceID::Memory().IsUnitInstanceResource());
  ASSERT_FALSE(scheduling::ResourceID("custom2").IsUnitInstanceResource());
}
}  // namespace ray
