#pragma once

#include "common.h"
#include "console.h"

#include <nlohmann/json.hpp>

// forward declaration for subprocess
struct subprocess_s;

using json = nlohmann::ordered_json;

// result_timings struct - copied from server-task.h for CLI use
struct result_timings {
    int32_t cache_n = -1;

    int32_t prompt_n = -1;
    double prompt_ms = 0.0;
    double prompt_per_token_ms = 0.0;
    double prompt_per_second = 0.0;

    int32_t predicted_n = -1;
    double predicted_ms = 0.0;
    double predicted_per_token_ms = 0.0;
    double predicted_per_second = 0.0;

    // Optional speculative metrics
    int32_t predicted_draft_n = -1;
    double predicted_draft_ms = 0.0;
    double draft_per_token_ms = 0.0;
};

//
// Backend interface — connects to llama-server via HTTP(S)
// Can connect to external server or spawn local server subprocess
//

struct cli_backend {
    std::string endpoint_url;
    std::string model_name;
    bool has_vision_ = false;
    bool has_audio_  = false;
    std::string build_info_;

    // subprocess management for local server
    std::shared_ptr<subprocess_s> server_proc;
    bool is_local_server = false;
    bool was_interrupted = false;  // track if last request was interrupted

    cli_backend();

    // connect to a running server at endpoint_url
    bool connect();

    // spawn a local server subprocess
    // argc/argv are the original command-line arguments
    // CLI-specific arguments are filtered out, rest passed to llama-server
    bool spawn_local_server(int argc, char ** argv);

    // model / server info
    std::string get_model_name() const;
    bool has_vision() const;
    bool has_audio() const;
    std::string get_build_info() const;

    // chat completion (streaming), returns assistant content text
    std::string generate_completion(
        const json & messages,
        const common_params & params,
        bool verbose_prompt,
        result_timings & out_timings);

    // load a local text file, return its contents (empty string on failure)
    static std::string load_text_file(const std::string & fname);

    // load a local media file, return the OAI content part JSON for it
    // returns empty JSON object on failure
    static json load_media_file(const std::string & fname);

    // cleanup - terminates subprocess if running local server
    void terminate();
};
