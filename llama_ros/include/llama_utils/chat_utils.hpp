// MIT License
//
// Copyright (c) 2025 Miguel Ángel González Santamarta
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

#ifndef LLAMA_UTILS__CHAT_UTILS_HPP
#define LLAMA_UTILS__CHAT_UTILS_HPP

#include <common.h>
#include <llama_msgs/action/generate_chat_completions.hpp>
#include <llama_msgs/action/generate_response.hpp>
#include <memory>
#include <random>
#include <rclcpp/rclcpp.hpp>
#include <rclcpp_lifecycle/lifecycle_node.hpp>

#include "chat.h"
#include "llama_msgs/msg/chat_reasoning_format.hpp"
#include "llama_utils/llama_params.hpp"

// Forward declarations to avoid circular dependencies
namespace llama_ros {
class Llama;
struct ServerTaskResultCompletion;
struct CompletionOutput;
} // namespace llama_ros

namespace llama_utils {
/**
 * @brief Represents the result of a chat response.
 */

/**
 * @brief Generates a random alphanumeric string.
 *
 * @param string_size The size of the string to generate. Default is 32.
 * @return A random alphanumeric string.
 */
static inline std::string random_string(int string_size) {
  static const std::string str(
      "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz");

  std::random_device rd;
  std::mt19937 generator(rd());

  std::string result(string_size, ' ');

  for (int i = 0; i < string_size; ++i) {
    result[i] = str[generator() % str.size()];
  }

  return result;
}

/**
 * @brief Validates UTF-8 encoding and returns the safe truncation length.
 *
 * Checks the last few bytes of the string to detect if a multi-byte
 * UTF-8 character has been cut off. Returns the safe length at which
 * the string can be truncated without splitting a character.
 *
 * @param text The UTF-8 encoded string to validate.
 * @return The safe truncation length in bytes.
 */
inline size_t validate_utf8(const std::string &text) {
  size_t len = text.size();
  if (len == 0)
    return 0;

  // Check the last few bytes to see if a multi-byte character is cut off
  for (size_t i = 1; i <= 4 && i <= len; ++i) {
    unsigned char c = text[len - i];
    // Check for start of a multi-byte sequence from the end
    if ((c & 0xE0) == 0xC0) {
      // 2-byte character start: 110xxxxx
      // Needs at least 2 bytes
      if (i < 2)
        return len - i;
    } else if ((c & 0xF0) == 0xE0) {
      // 3-byte character start: 1110xxxx
      // Needs at least 3 bytes
      if (i < 3)
        return len - i;
    } else if ((c & 0xF8) == 0xF0) {
      // 4-byte character start: 11110xxx
      // Needs at least 4 bytes
      if (i < 4)
        return len - i;
    }
  }

  // If no cut-off multi-byte character is found, return full length
  return len;
}

static inline std::string random_string() { return random_string(32); }

/**
 * @brief Generates a unique chat completion ID.
 *
 * @return A unique chat completion ID.
 */
inline std::string gen_chatcmplid() { return "chatcmpl-" + random_string(); }

/**
 * @brief Computes the logit (logarithm of odds) of a value.
 *
 * @param x The input value.
 * @return The logit of the input value.
 */
inline float logit(float x) {
  if (x <= 0.0f) {
    return -std::numeric_limits<float>::infinity();
  }
  if (x >= 1.0f) {
    return std::numeric_limits<float>::infinity();
  }
  return std::log(x / (1.0f - x));
}

/**
 * @brief Parses a chat tool choice from an integer.
 *
 * @param choice The integer representing the tool choice.
 * @return The parsed chat tool choice.
 */
common_chat_tool_choice parse_chat_tool_choice(int choice);

/**
 * @brief Parses a reasoning format from an integer value.
 *
 * Converts a numeric reasoning format identifier (typically from a ROS
 * message) into the corresponding common_reasoning_format enum value.
 *
 * @param reasoning_format The integer representing the reasoning format.
 * @return The parsed reasoning format enum value.
 */
common_reasoning_format parse_reasoning_format(const int reasoning_format);

/**
 * @brief Parses the goal for generating chat completions.
 *
 * @param goal The goal shared pointer from the action server.
 * @return The parsed chat templates inputs.
 */
common_chat_templates_inputs parse_chat_completions_goal(
    const std::shared_ptr<
        const llama_msgs::action::GenerateChatCompletions::Goal>
        goal);

/**
 * @brief Checks whether a generation prompt contains an empty think block.
 *
 * Some chat templates prefill an empty reasoning block even when thinking is
 * disabled. The response parser must still consume that block.
 *
 * @param generation_prompt The rendered assistant generation prompt.
 * @return true when an empty `<think>...</think>` block is present.
 */
bool has_empty_thinking_block(const std::string &generation_prompt);

/**
 * @brief Builds a chat session with a parser suitable for the rendered prompt.
 *
 * @param tmpls The initialized chat templates.
 * @param vocab The model vocabulary, or nullptr for text-only tests.
 * @param session_inputs Chat template and parser inputs.
 * @return The prepared chat session.
 */
common_chat_session
prepare_chat_session(const common_chat_templates *tmpls,
                     const llama_vocab *vocab,
                     common_chat_templates_inputs session_inputs);

/**
 * @brief Generates the result for a chat completion action.
 *
 * @param result The response result to convert.
 * @return The generated result for the action.
 */
llama_msgs::action::GenerateChatCompletions::Result
generate_chat_completions_result(
    const llama_ros::ServerTaskResultCompletion &result);

/**
 * @brief Generates feedback for a chat completion action.
 *
 * @param result The response result to convert.
 * @param deltas The message deltas.
 * @param probs The token probabilities for this token (with text already
 * filled).
 * @return A vector of feedback messages for the action.
 */
std::vector<llama_msgs::action::GenerateChatCompletions::Feedback>
generate_chat_completions_feedback(
    const llama_ros::ServerTaskResultCompletionPartial &result,
    std::vector<common_chat_msg_diff> deltas = {},
    std::vector<llama_msgs::msg::TokenProb> probs = {});

/**
 * @brief Represents the context for chat completions.
 */
struct ChatCompletionsContext {
  common_chat_session chat_session;
  common_params_sampling sparams;
};

/**
 * @brief Represents the context for text completions.
 */
struct CompletionContext {
  std::string prompt;
  common_params_sampling sparams;
  std::vector<std::string> stop;
  bool reset;
};

/**
 * @brief Prepares the context for chat completions.
 *
 * @param goal The goal shared pointer from the action server.
 * @param llama The Llama instance.
 * @return The prepared chat completions context.
 */
ChatCompletionsContext prepare_chat_completions_call(
    const std::shared_ptr<
        const llama_msgs::action::GenerateChatCompletions::Goal> &goal,
    llama_ros::Llama *llama);

/**
 * @brief Prepares the context for text completion.
 *
 * @param goal The goal shared pointer from the action server.
 * @param llama The Llama instance.
 * @return The prepared completion context.
 */
CompletionContext prepare_completion_call(
    const std::shared_ptr<const llama_msgs::action::GenerateResponse::Goal>
        &goal,
    llama_ros::Llama *llama);

/**
 * @brief Converts ServerTaskResultCompletion to ROS result message.
 *
 * @param result The internal completion result.
 * @param llama The Llama instance for detokenization.
 * @return The ROS result message.
 */
llama_msgs::action::GenerateResponse::Result
generate_completion_result(const llama_ros::ServerTaskResultCompletion &result,
                           llama_ros::Llama *llama);

/**
 * @brief Creates feedback message from CompletionOutput.
 *
 * @param completion The completion output containing token data.
 * @param llama The Llama instance for detokenization.
 * @return The ROS feedback message.
 */
llama_msgs::action::GenerateResponse::Feedback
create_completion_feedback(const llama_ros::CompletionOutput &completion,
                           llama_ros::Llama *llama);

/**
 * @brief Converts a UUID byte array to a 32-bit integer.
 *
 * Hashes the 16-byte UUID into a compact int32 representation,
 * suitable for use as a slot or goal identifier.
 *
 * @param uuid The 16-byte UUID array.
 * @return A 32-bit integer derived from the UUID.
 */
int32_t uuid_to_int32(const std::array<uint8_t, 16> &uuid);

/**
 * @brief Generates a random 64-bit unsigned integer.
 *
 * Uses a random device to produce a uniformly distributed uint64 value,
 * used for assigning unique goal identifiers.
 *
 * @return A random 64-bit unsigned integer.
 */
uint64_t generate_random_uint64();
} // namespace llama_utils

#endif
