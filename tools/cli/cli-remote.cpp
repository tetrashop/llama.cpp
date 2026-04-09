#include "cli-remote.h"

#include "common.h"
#include "console.h"
#include "http.h"

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <thread>

// shared with cli.cpp
extern std::atomic<bool> g_is_interrupted;

// base64 encoding for multimodal content over HTTP
static std::string base64_encode(const std::string & in) {
    static const char base64_chars[] =
        "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    out.reserve(4 * ((in.size() + 2) / 3));
    int i = 0;
    int j = 0;
    unsigned char arr3[3];
    unsigned char arr4[4];
    size_t in_len = in.size();
    const unsigned char * bytes = reinterpret_cast<const unsigned char *>(in.data());
    while (in_len--) {
        arr3[i++] = *(bytes++);
        if (i == 3) {
            arr4[0] = (arr3[0] & 0xfc) >> 2;
            arr4[1] = ((arr3[0] & 0x03) << 4) + ((arr3[1] & 0xf0) >> 4);
            arr4[2] = ((arr3[1] & 0x0f) << 2) + ((arr3[2] & 0xc0) >> 6);
            arr4[3] = arr3[2] & 0x3f;
            for (i = 0; i < 4; i++) {
                out += base64_chars[arr4[i]];
            }
            i = 0;
        }
    }
    if (i) {
        for (j = i; j < 3; j++) {
            arr3[j] = '\0';
        }
        arr4[0] = (arr3[0] & 0xfc) >> 2;
        arr4[1] = ((arr3[0] & 0x03) << 4) + ((arr3[1] & 0xf0) >> 4);
        arr4[2] = ((arr3[1] & 0x0f) << 2) + ((arr3[2] & 0xc0) >> 6);
        for (j = 0; j < i + 1; j++) {
            out += base64_chars[arr4[j]];
        }
        while (i++ < 3) {
            out += '=';
        }
    }
    return out;
}

//
// cli_backend_remote
//

cli_backend_remote::cli_backend_remote(const std::string & url) : endpoint_url(url) {
    // strip trailing slash
    while (!endpoint_url.empty() && endpoint_url.back() == '/') {
        endpoint_url.pop_back();
    }
}

bool cli_backend_remote::connect() {
    // query /props to get server metadata
    try {
        auto http_res = common_http_client(endpoint_url);
        httplib::Client & cli = http_res.first;
        cli.set_connection_timeout(5, 0);
        cli.set_read_timeout(10, 0);

        auto res = cli.Get("/props");
        if (!res || res->status != 200) {
            console::error("Failed to connect to server at %s\n", endpoint_url.c_str());
            if (res) {
                console::error("HTTP status: %d\n", res->status);
            } else {
                console::error("Connection error: %s\n", httplib::to_string(res.error()).c_str());
            }
            return false;
        }

        auto data = json::parse(res->body);
        model_name  = json_value(data, "model_alias", std::string("unknown"));
        build_info_ = json_value(data, "build_info", std::string(""));

        if (data.contains("modalities")) {
            auto mods = data.at("modalities");
            has_vision_ = json_value(mods, "vision", false);
            has_audio_  = json_value(mods, "audio",  false);
        }

        return true;
    } catch (const std::exception & e) {
        console::error("Failed to connect to server at %s: %s\n", endpoint_url.c_str(), e.what());
        return false;
    }
}

std::string cli_backend_remote::get_model_name() const { return model_name; }
bool cli_backend_remote::has_vision() const { return has_vision_; }
bool cli_backend_remote::has_audio() const { return has_audio_; }
std::string cli_backend_remote::get_build_info() const { return build_info_; }

std::string cli_backend_remote::generate_completion(
        const json & messages,
        const common_params & params,
        bool verbose_prompt,
        result_timings & out_timings) {
    // build the OAI chat completion request
    json request_body = {
        {"messages", messages},
        {"stream",   true},
    };

    // sampling parameters
    {
        auto & s = params.sampling;
        if (s.temp != 0.8f)    request_body["temperature"]         = s.temp;
        if (s.top_k != 40)     request_body["top_k"]               = s.top_k;
        if (s.top_p != 0.95f)  request_body["top_p"]               = s.top_p;
        if (s.min_p != 0.05f)  request_body["min_p"]              = s.min_p;
        if (s.penalty_repeat != 1.0f) request_body["repeat_penalty"] = s.penalty_repeat;
        if (s.penalty_present != 0.0f) request_body["presence_penalty"] = s.penalty_present;
        if (s.penalty_freq != 0.0f) request_body["frequency_penalty"] = s.penalty_freq;
        if (s.seed != LLAMA_DEFAULT_SEED) request_body["seed"] = s.seed;
    }

    if (params.n_predict >= 0) {
        request_body["max_tokens"] = params.n_predict;
    }

    if (!params.antiprompt.empty()) {
        request_body["stop"] = params.antiprompt;
    }

    // reasoning budget
    if (params.sampling.reasoning_budget_tokens >= 0) {
        request_body["thinking_budget_tokens"] = params.sampling.reasoning_budget_tokens;
    }

    // reasoning/thinking control via chat_template_kwargs
    if (params.enable_reasoning == 0) {
        request_body["chat_template_kwargs"] = json{{"enable_thinking", false}};
    }

    if (verbose_prompt) {
        console::set_display(DISPLAY_TYPE_PROMPT);
        console::log("POST /v1/chat/completions %s\n\n", request_body.dump().c_str());
        console::set_display(DISPLAY_TYPE_RESET);
    }

    // do the HTTP request with SSE streaming
    std::string curr_content;
    bool is_thinking = false;

    try {
        auto http_res = common_http_client(endpoint_url);
        httplib::Client cli = std::move(http_res.first);
        cli.set_connection_timeout(10, 0);
        cli.set_read_timeout(600, 0); // 10 min read timeout for long generations
        cli.set_write_timeout(10, 0);

        std::string body_str = request_body.dump();

        auto done = std::make_shared<std::atomic<bool>>(false);
        auto error_msg = std::make_shared<std::string>();

        httplib::Request req;
        req.method = "POST";
        req.path = "/v1/chat/completions";
        req.set_header("Content-Type", "application/json");
        req.body = body_str;

        // collect chunks into a thread-safe queue
        auto chunks = std::make_shared<std::vector<std::string>>();
        auto chunks_mutex = std::make_shared<std::mutex>();
        auto chunks_cv = std::make_shared<std::condition_variable>();

        req.content_receiver = [chunks, chunks_mutex, chunks_cv](const char * data, size_t data_length, size_t, size_t) -> bool {
            std::string chunk(data, data_length);
            {
                std::lock_guard<std::mutex> lock(*chunks_mutex);
                chunks->push_back(std::move(chunk));
            }
            chunks_cv->notify_one();
            return true;
        };

        // send request in a separate thread
        std::thread req_thread([&cli, req = std::move(req), done, error_msg]() mutable {
            auto result = cli.send(std::move(req));
            if (result.error() != httplib::Error::Success) {
                *error_msg = httplib::to_string(result.error());
            } else if (result && result->status != 200) {
                try {
                    auto err_json = json::parse(result->body);
                    if (err_json.contains("error") && err_json["error"].contains("message")) {
                        *error_msg = err_json["error"]["message"].get<std::string>();
                    } else {
                        *error_msg = "HTTP " + std::to_string(result->status) + ": " + result->body.substr(0, 500);
                    }
                } catch (...) {
                    *error_msg = "HTTP " + std::to_string(result->status) + ": " + result->body.substr(0, 500);
                }
            }
            done->store(true);
        });
        req_thread.detach();

        // process SSE stream
        console::spinner::start();

        std::string sse_buffer;
        bool first_chunk = true;
        bool stream_done = false;

        while (!stream_done) {
            // wait for data
            std::string new_data;
            {
                std::unique_lock<std::mutex> lock(*chunks_mutex);
                if (chunks->empty()) {
                    chunks_cv->wait_for(lock, std::chrono::milliseconds(100), [&] {
                        return !chunks->empty() || done->load() || g_is_interrupted.load();
                    });
                    if (chunks->empty()) {
                        if (done->load() || g_is_interrupted.load()) {
                            break;
                        }
                        continue;
                    }
                }
                for (auto & chunk : *chunks) {
                    new_data += chunk;
                }
                chunks->clear();
            }

            if (new_data.empty()) {
                continue;
            }

            sse_buffer += new_data;

            // process complete SSE lines
            // SSE format: "data: {json}\n\n" or "data: [DONE]\n\n"
            size_t pos = 0;
            while (pos < sse_buffer.size() && !stream_done) {
                // find "data: " prefix
                size_t data_pos = sse_buffer.find("data: ", pos);
                if (data_pos == std::string::npos) {
                    break;
                }

                // find the end of this line
                size_t line_end = sse_buffer.find('\n', data_pos);
                if (line_end == std::string::npos) {
                    // incomplete line, wait for more data
                    break;
                }

                std::string data_str = sse_buffer.substr(data_pos + 6, line_end - data_pos - 6);
                // trim whitespace
                while (!data_str.empty() && (data_str.back() == '\n' || data_str.back() == '\r' || data_str.back() == ' ')) {
                    data_str.pop_back();
                }

                pos = line_end + 1;

                if (first_chunk) {
                    console::spinner::stop();
                    first_chunk = false;
                }

                if (data_str == "[DONE]") {
                    stream_done = true;
                    break;
                }

                if (data_str.empty()) {
                    continue;
                }

                // parse the JSON chunk
                try {
                    auto chunk_json = json::parse(data_str);

                    // check for error
                    if (chunk_json.contains("error")) {
                        auto & err = chunk_json["error"];
                        if (err.is_object() && err.contains("message")) {
                            console::error("Error: %s\n", err["message"].get<std::string>().c_str());
                        } else {
                            console::error("Error: %s\n", err.dump().c_str());
                        }
                        stream_done = true;
                        break;
                    }

                    if (!chunk_json.contains("choices") || !chunk_json["choices"].is_array() || chunk_json["choices"].empty()) {
                        continue;
                    }

                    auto & choice = chunk_json["choices"][0];

                    // check finish_reason
                    if (choice.contains("finish_reason") && !choice["finish_reason"].is_null()) {
                        // extract timing info if present
                        if (chunk_json.contains("timings")) {
                            auto & t = chunk_json["timings"];
                            out_timings.prompt_n            = json_value(t, "prompt_n", -1);
                            out_timings.prompt_ms           = json_value(t, "prompt_ms", 0.0);
                            out_timings.prompt_per_second   = json_value(t, "prompt_per_second", 0.0);
                            out_timings.predicted_n         = json_value(t, "predicted_n", -1);
                            out_timings.predicted_ms        = json_value(t, "predicted_ms", 0.0);
                            out_timings.predicted_per_second = json_value(t, "predicted_per_second", 0.0);
                        }
                        stream_done = true;
                        break;
                    }

                    // extract delta
                    if (!choice.contains("delta")) {
                        continue;
                    }
                    auto & delta = choice["delta"];

                    // extract usage/timings from streaming chunks
                    if (chunk_json.contains("timings")) {
                        auto & t = chunk_json["timings"];
                        out_timings.prompt_n            = json_value(t, "prompt_n", out_timings.prompt_n);
                        out_timings.prompt_ms           = json_value(t, "prompt_ms", out_timings.prompt_ms);
                        out_timings.prompt_per_second   = json_value(t, "prompt_per_second", out_timings.prompt_per_second);
                        out_timings.predicted_n         = json_value(t, "predicted_n", out_timings.predicted_n);
                        out_timings.predicted_ms        = json_value(t, "predicted_ms", out_timings.predicted_ms);
                        out_timings.predicted_per_second = json_value(t, "predicted_per_second", out_timings.predicted_per_second);
                    }

                    // content delta
                    if (delta.contains("content") && delta["content"].is_string()) {
                        std::string content_delta = delta["content"].get<std::string>();
                        if (!content_delta.empty()) {
                            if (is_thinking) {
                                console::log("\n[End thinking]\n\n");
                                console::set_display(DISPLAY_TYPE_RESET);
                                is_thinking = false;
                            }
                            curr_content += content_delta;
                            console::log("%s", content_delta.c_str());
                            console::flush();
                        }
                    }

                    // reasoning content delta
                    if (delta.contains("reasoning_content") && delta["reasoning_content"].is_string()) {
                        std::string reasoning_delta = delta["reasoning_content"].get<std::string>();
                        if (!reasoning_delta.empty()) {
                            console::set_display(DISPLAY_TYPE_REASONING);
                            if (!is_thinking) {
                                console::log("[Start thinking]\n");
                            }
                            is_thinking = true;
                            console::log("%s", reasoning_delta.c_str());
                            console::flush();
                        }
                    }
                } catch (const json::parse_error &) {
                    // skip malformed JSON
                    continue;
                }

                if (g_is_interrupted.load()) {
                    stream_done = true;
                    break;
                }
            }

            // keep unprocessed part of the buffer
            sse_buffer = sse_buffer.substr(pos);
        }

        if (first_chunk) {
            console::spinner::stop();
        }

        if (!error_msg->empty()) {
            console::error("Error: %s\n", error_msg->c_str());
        }

    } catch (const std::exception & e) {
        console::spinner::stop();
        console::error("HTTP error: %s\n", e.what());
    }

    g_is_interrupted.store(false);
    return curr_content;
}

std::string cli_backend_remote::load_text_file(const std::string & fname) {
    std::ifstream file(fname, std::ios::binary);
    if (!file) {
        return "";
    }
    return std::string((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
}

json cli_backend_remote::load_media_file(const std::string & fname) {
    std::ifstream file(fname, std::ios::binary);
    if (!file) {
        return json::object();
    }

    // read the file
    std::string file_data((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
    std::string b64 = base64_encode(file_data);

    // determine media type from extension
    std::string media_type = "image/png"; // default
    std::string content_type = "image_url"; // OAI content part type
    auto ext = std::filesystem::path(fname).extension().string();
    std::transform(ext.begin(), ext.end(), ext.begin(), ::tolower);

    if (ext == ".jpg" || ext == ".jpeg") {
        media_type = "image/jpeg";
    } else if (ext == ".png") {
        media_type = "image/png";
    } else if (ext == ".gif") {
        media_type = "image/gif";
    } else if (ext == ".webp") {
        media_type = "image/webp";
    } else if (ext == ".wav") {
        media_type = "audio/wav";
        content_type = "input_audio";
    } else if (ext == ".mp3") {
        media_type = "audio/mpeg";
        content_type = "input_audio";
    }

    // build the OAI content part
    if (content_type == "image_url") {
        return json{
            {"type", "image_url"},
            {"image_url", {
                {"url", "data:" + media_type + ";base64," + b64}
            }}
        };
    } else {
        // audio
        return json{
            {"type", "input_audio"},
            {"input_audio", {
                {"data", b64},
                {"format", ext == ".mp3" ? "mp3" : "wav"}
            }}
        };
    }
}

void cli_backend_remote::terminate() {
    // nothing to do for remote — just return
}
