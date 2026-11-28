// MIT License
//
// Copyright (c) 2026 Miguel Ángel González Santamarta
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in
// all copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

#include <gtest/gtest.h>
#include <memory>
#include <string>
#include <thread>

#include "huggingface_hub.h"
#include "llama_ros/llama.hpp"
#include "llama_ros/prompt_cache.hpp"

using llama_ros::PromptCache;
using llama_ros::PromptCacheEntry;

TEST(PromptCacheTest, DisabledAtZeroMib) {
  PromptCache cache(0);

  EXPECT_FALSE(cache.enabled());
  EXPECT_EQ(cache.alloc({1, 2, 3}), nullptr);
  EXPECT_EQ(cache.find_best({1, 2, 3}), nullptr);
}

TEST(PromptCacheTest, AllocAndEvictByBytes) {
  PromptCache cache(1); // 1 MiB

  PromptCacheEntry *e1 = cache.alloc({1, 2, 3});
  ASSERT_NE(e1, nullptr);
  e1->state.data_tgt.resize(700 * 1024);
  cache.update();
  EXPECT_EQ(cache.size_bytes(), 700u * 1024);

  PromptCacheEntry *e2 = cache.alloc({4, 5, 6});
  ASSERT_NE(e2, nullptr);
  e2->state.data_tgt.resize(700 * 1024);
  cache.update();

  // e1 was evicted to stay within the byte limit
  EXPECT_EQ(cache.size_bytes(), 700u * 1024);
  EXPECT_EQ(cache.find_best({1, 2, 3}), nullptr);
  ASSERT_NE(cache.find_best({4, 5, 6}), nullptr);
}

TEST(PromptCacheTest, FindsBestEntryAndRejectsLowOverlap) {
  PromptCache cache(-1); // unlimited

  PromptCacheEntry *e1 = cache.alloc({1, 2, 3, 4, 5, 6, 7, 8});
  ASSERT_NE(e1, nullptr);
  e1->state.data_tgt.resize(10);

  const PromptCacheEntry *best = cache.find_best({1, 2, 3, 4, 9});
  ASSERT_NE(best, nullptr);
  EXPECT_EQ(best, e1);

  // lcp = 1 / 8 tokens -> f_keep = 0.125 < 0.25 threshold
  EXPECT_EQ(cache.find_best({1, 9, 9, 9, 9}), nullptr);
}

TEST(PromptCacheTest, FindsOnlyFullPrefixEntries) {
  PromptCache cache(-1); // unlimited

  PromptCacheEntry *e1 = cache.alloc({10, 20, 30});
  ASSERT_NE(e1, nullptr);
  e1->state.data_tgt.resize(10);

  // the whole cached prompt is a strict prefix of the new prompt
  EXPECT_EQ(cache.find_best_prefix({10, 20, 30, 40, 50}), e1);

  // a divergent prompt is not a full prefix
  EXPECT_EQ(cache.find_best_prefix({10, 20, 99, 40}), nullptr);

  // an identical prompt leaves nothing new to evaluate for fresh logits
  EXPECT_EQ(cache.find_best_prefix({10, 20, 30}), nullptr);
}

TEST(PromptCacheTest, SkipsContainedPrompt) {
  PromptCache cache(-1);

  PromptCacheEntry *e1 = cache.alloc({1, 2, 3, 4, 5});
  ASSERT_NE(e1, nullptr);
  e1->state.data_tgt.resize(10);

  // new prompt fully contained in an existing entry -> skip
  EXPECT_EQ(cache.alloc({1, 2, 3}), nullptr);
}

TEST(PromptCacheTest, DropsObsoleteEntries) {
  PromptCache cache(-1);

  PromptCacheEntry *e1 = cache.alloc({1, 2, 3});
  ASSERT_NE(e1, nullptr);
  e1->state.data_tgt.resize(10);

  // new prompt extends e1 -> e1 is obsolete and removed
  PromptCacheEntry *e2 = cache.alloc({1, 2, 3, 4, 5});
  ASSERT_NE(e2, nullptr);
  e2->state.data_tgt.resize(10);

  EXPECT_EQ(cache.n_tokens(), 5u); // only e2 remains
  const PromptCacheEntry *best = cache.find_best({1, 2, 3, 4, 5});
  ASSERT_NE(best, nullptr);
  EXPECT_EQ(best, e2);
}

/**
 * @brief Restoring a prompt state must not leave stale positions behind on a
 * model whose memory cannot be truncated to an arbitrary prefix (hybrid
 * recurrent + SWA). Such models may only reuse a cached state that is a full
 * prefix of the new prompt.
 */
class HybridPromptCacheTest : public ::testing::Test {
protected:
  void SetUp() override {
    auto result = huggingface_hub::hf_hub_download_with_shards(
        "ggml-org/tinyopenjev-for-testing-gguf",
        "tinyopenjev-for-testing-Q8_0.gguf");
    ASSERT_TRUE(result.success) << "Failed to download model";
    ASSERT_FALSE(result.path.empty());

    this->params.model.path = result.path;
    this->params.n_ctx = 256;
    this->params.n_batch = 128;
    this->params.n_ubatch = 64;
    this->params.n_parallel = 1;
    this->params.n_predict = 4;
    this->params.n_gpu_layers = 0;
    this->params.cpuparams.n_threads = 1;
    this->params.cpuparams_batch.n_threads = 1;
    this->params.cache_prompt = true;
    this->params.n_cache_reuse = 0;
    this->params.cache_ram_mib = 64;
    this->params.cache_ram_explicit = true;
    this->params.cache_idle_slots = false;
    this->params.warmup = false;
    this->params.sampling.temp = 0.0f;
    this->params.sampling.seed = 42;

    this->llama = std::make_unique<llama_ros::Llama>(this->params, "");
    this->run_loop_thread = std::thread([this] { this->llama->run_loop(); });
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
  }

  void TearDown() override {
    if (this->llama) {
      this->llama->cancel();
    }
    if (this->run_loop_thread.joinable()) {
      this->run_loop_thread.join();
    }
  }

  void reserve() {
    auto *slot = this->llama->wait_for_available_slot();
    ASSERT_NE(slot, nullptr);
    slot->goal_id = this->goal;
    slot->state = llama_ros::SLOT_STATE_RESERVED;
  }

  common_params params;
  std::unique_ptr<llama_ros::Llama> llama;
  std::thread run_loop_thread;
  uint64_t goal = 9401;
};

TEST_F(HybridPromptCacheTest, DivergingPromptFallsBackToColdStart) {
  std::string prefix;
  for (int i = 0; i < 8; ++i) {
    prefix += "This is a shared prompt prefix used by the test. ";
  }

  reserve();
  auto first = this->llama->generate_response(
      this->goal, prefix + "First question: name a color.",
      this->params.sampling);
  ASSERT_TRUE(first.is_ok()) << first.error();

  // Shares the system prefix but diverges before the cached prompt ends, so
  // the prompt cache state cannot be reused as-is.
  reserve();
  auto second = this->llama->generate_response(
      this->goal, prefix + "Second question: name an animal.",
      this->params.sampling);
  ASSERT_TRUE(second.is_ok()) << second.error();

  auto *slot = this->llama->wait_for_available_slot();
  ASSERT_NE(slot, nullptr);
  // Nothing could be reused: the whole prompt had to be evaluated again.
  EXPECT_EQ(slot->n_prompt_tokens_processed, second.value().n_prompt_tokens);
}
