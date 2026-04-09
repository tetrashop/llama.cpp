#pragma once

#include "common.h"
#include "console.h"

#include "server-task.h"

//
// Backend interface — abstracts local (in-process) vs remote (HTTP) server
//

struct cli_backend {
    virtual ~cli_backend() = default;

    // model / server info
    virtual std::string get_model_name() const = 0;
    virtual bool has_vision() const = 0;
    virtual bool has_audio() const = 0;
    virtual std::string get_build_info() const = 0;

    // chat completion (streaming), returns assistant content text
    virtual std::string generate_completion(
        const json & messages,
        const common_params & params,
        bool verbose_prompt,
        result_timings & out_timings) = 0;

    // load a local text file, return its contents (empty string on failure)
    virtual std::string load_text_file(const std::string & fname) = 0;

    // load a local media file, return the OAI content part JSON for it
    // returns empty JSON object on failure
    virtual json load_media_file(const std::string & fname) = 0;

    // cleanup
    virtual void terminate() = 0;
};

//
// Remote backend — connects to a running llama-server via HTTP(S)
//

struct cli_backend_remote : cli_backend {
    std::string endpoint_url;
    std::string model_name;
    bool has_vision_ = false;
    bool has_audio_  = false;
    std::string build_info_;

    cli_backend_remote(const std::string & url);

    bool connect();

    std::string get_model_name() const override;
    bool has_vision() const override;
    bool has_audio() const override;
    std::string get_build_info() const override;

    std::string generate_completion(
            const json & messages,
            const common_params & params,
            bool verbose_prompt,
            result_timings & out_timings) override;

    std::string load_text_file(const std::string & fname) override;
    json load_media_file(const std::string & fname) override;

    void terminate() override;
};
