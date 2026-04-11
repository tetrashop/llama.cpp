#include "cli-backend.h"

#include "common.h"
#include "console.h"
#include "http.h"
#include "log.h"
#include "server-common.h"

#include <sheredom/subprocess.h>

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <thread>
#include <unordered_map>

#ifdef _WIN32
#include <winsock2.h>
#include <windows.h>
#else
#include <sys/socket.h>
#include <netinet/in.h>
#include <arpa/inet.h>
#include <unistd.h>
#include <signal.h>
#endif

#if defined(__APPLE__) && defined(__MACH__)
#include <mach-o/dyld.h>
#include <limits.h>
#endif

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

// get path to current executable
static std::filesystem::path get_current_exec_path() {
#if defined(_WIN32)
    wchar_t buf[32768] = { 0 };
    DWORD len = GetModuleFileNameW(nullptr, buf, _countof(buf));
    if (len == 0 || len >= _countof(buf)) {
        throw std::runtime_error("GetModuleFileNameW failed or path too long");
    }
    return std::filesystem::path(buf);
#elif defined(__APPLE__) && defined(__MACH__)
    char small_path[PATH_MAX];
    uint32_t size = sizeof(small_path);

    if (_NSGetExecutablePath(small_path, &size) == 0) {
        try {
            return std::filesystem::canonical(std::filesystem::path(small_path));
        } catch (...) {
            return std::filesystem::path(small_path);
        }
    } else {
        std::vector<char> buf(size);
        if (_NSGetExecutablePath(buf.data(), &size) == 0) {
            try {
                return std::filesystem::canonical(std::filesystem::path(buf.data()));
            } catch (...) {
                return std::filesystem::path(buf.data());
            }
        }
        throw std::runtime_error("_NSGetExecutablePath failed after buffer resize");
    }
#else
    char path[FILENAME_MAX];
    ssize_t count = readlink("/proc/self/exe", path, FILENAME_MAX);
    if (count <= 0) {
        throw std::runtime_error("failed to resolve /proc/self/exe");
    }
    return std::filesystem::path(std::string(path, count));
#endif
}

// get path to llama-server executable
static std::filesystem::path get_server_exec_path() {
    std::filesystem::path exec_path = get_current_exec_path();
    std::filesystem::path exec_dir = exec_path.parent_path();

#if defined(_WIN32)
    return exec_dir / "llama-server.exe";
#else
    return exec_dir / "llama-server";
#endif
}

// check if a port is available
static bool is_port_available(int port) {
#ifdef _WIN32
    typedef SOCKET native_socket_t;
#define INVALID_SOCKET_VAL INVALID_SOCKET
#define CLOSE_SOCKET(s) closesocket(s)
    WSADATA wsaData;
    if (WSAStartup(MAKEWORD(2, 2), &wsaData) != 0) {
        return false;
    }
#else
    typedef int native_socket_t;
#define INVALID_SOCKET_VAL (-1)
#define CLOSE_SOCKET(s) close(s)
#endif

    native_socket_t sock = socket(AF_INET, SOCK_STREAM, 0);
    if (sock == INVALID_SOCKET_VAL) {
#ifdef _WIN32
        WSACleanup();
#endif
        return false;
    }

    struct sockaddr_in serv_addr;
    std::memset(&serv_addr, 0, sizeof(serv_addr));
    serv_addr.sin_family = AF_INET;
    serv_addr.sin_addr.s_addr = htonl(INADDR_ANY);
    serv_addr.sin_port = htons(port);

    bool available = bind(sock, (struct sockaddr*)&serv_addr, sizeof(serv_addr)) == 0;

    CLOSE_SOCKET(sock);
#ifdef _WIN32
    WSACleanup();
#endif

    return available;
}

// helper to convert vector<string> to char **
static std::vector<char *> to_char_ptr_array(const std::vector<std::string> & vec) {
    std::vector<char *> result;
    result.reserve(vec.size() + 1);
    for (const auto & s : vec) {
        result.push_back(const_cast<char*>(s.c_str()));
    }
    result.push_back(nullptr);
    return result;
}

//
// cli_backend implementation
//

cli_backend::cli_backend() = default;

// List of CLI-specific arguments that should NOT be passed to llama-server
// These are arguments that the CLI consumes directly
static const std::vector<std::string> CLI_SPECIFIC_ARGS = {
    // Connection
    "--endpoint",
    // Input (prompt related)
    "-p", "--prompt",
    "-f", "--file",
    "-sys", "--system-prompt",
    "-sysf", "--system-prompt-file",
    "--image",
    // CLI behavior/display
    "--show-timings", "--no-show-timings",
    "--simple-io",
    "--color", "--no-color",
    "--multiline-input",
    "-cnv", "--conversation", "--no-conversation",
    "-i", "--interactive",
    "--verbose-prompt",
};

// Check if an argument is CLI-specific
static bool is_cli_specific_arg(const std::string & arg) {
    return std::any_of(CLI_SPECIFIC_ARGS.begin(), CLI_SPECIFIC_ARGS.end(), [&] (auto & x) {
        return (arg == x || arg.find(x + "=") == 0);

    });
}

bool cli_backend::spawn_local_server(int argc, char ** argv) {
    // 1. Find available port starting from 8080
    int port = 8080;
    const int max_port = 65535;
    while (port < max_port && !is_port_available(port)) {
        port++;
    }
    if (port >= max_port) {
        console::error("Failed to find an available port\n");
        return false;
    }

    // 2. Get path to llama-server executable
    std::filesystem::path server_path;
    try {
        server_path = get_server_exec_path();
    } catch (const std::exception & e) {
        console::error("Failed to find llama-server executable: %s\n", e.what());
        return false;
    }

    if (!std::filesystem::exists(server_path)) {
        console::error("llama-server executable not found at: %s\n", server_path.string().c_str());
        return false;
    }

    // 3. Build command line arguments
    // Start with the server executable
    std::vector<std::string> args;
    args.push_back(server_path.string());

    // Add --host 127.0.0.1 to bind only to localhost
    args.push_back("--host");
    args.push_back("127.0.0.1");

    // Add the available port
    args.push_back("--port");
    args.push_back(std::to_string(port));

    // Filter and copy arguments from original argv
    // Skip argv[0] (program name)
    for (int i = 1; i < argc; i++) {
        std::string arg = argv[i];

        // Skip CLI-specific arguments
        if (is_cli_specific_arg(arg)) {
            // Skip the value for arguments that take one
            // Check if this arg doesn't contain '=' and next arg doesn't start with '-'
            if (arg.find('=') == std::string::npos &&
                (arg == "-p" || arg == "--prompt" ||
                 arg == "-f" || arg == "--file" ||
                 arg == "-sys" || arg == "--system-prompt" ||
                 arg == "-sysf" || arg == "--system-prompt-file" ||
                 arg == "--image" || arg == "--endpoint")) {
                if (i + 1 < argc && argv[i + 1][0] != '-') {
                    i++; // Skip the value too
                }
            }
            continue;
        }

        args.push_back(arg);
    }

    // 4. Spawn subprocess in its own session/process group
    // so that Ctrl+C (SIGINT) from the terminal doesn't reach the server.
    server_proc = std::make_shared<subprocess_s>();
    std::vector<char *> server_argv = to_char_ptr_array(args);

    int options = subprocess_option_no_window
                | subprocess_option_combined_stdout_stderr
                | subprocess_option_new_session;

    int spawn_result = subprocess_create_ex(server_argv.data(), options, nullptr, server_proc.get());

    if (spawn_result != 0) {
        console::error("Failed to spawn llama-server subprocess\n");
        server_proc.reset();
        return false;
    }

    is_local_server = true;

    // 5. Wait for server to be ready by polling /props endpoint
    endpoint_url = "http://127.0.0.1:" + std::to_string(port);

    const int max_retries = 60; // 30 seconds total (500ms per retry)
    const int retry_delay_ms = 500;

    for (int i = 0; i < max_retries && !g_is_interrupted.load(); i++) {
        std::this_thread::sleep_for(std::chrono::milliseconds(retry_delay_ms));

        try {
            auto http_res = common_http_client(endpoint_url);
            httplib::Client & cli = http_res.first;
            cli.set_connection_timeout(1, 0);
            cli.set_read_timeout(1, 0);

            auto res = cli.Get("/props");
            if (res && (res->status == 200 || res->status == 404)) {
                // Server is ready, parse metadata
                auto data = json::parse(res->body);
                model_name  = json_value(data, "model_alias", std::string("unknown"));
                build_info_ = json_value(data, "build_info", std::string(""));

                if (data.contains("modalities")) {
                    auto mods = data.at("modalities");
                    has_vision_ = json_value(mods, "vision", false);
                    has_audio_  = json_value(mods, "audio",  false);
                }

                return true;
            }
        } catch (...) {
            LOG_DBG("Server not yet ready, still polling...");
            // Server not ready yet, continue polling
        }
    }

    // Timeout - terminate subprocess
    console::error("Timeout waiting for local server to start\n");
    subprocess_terminate(server_proc.get());
    subprocess_destroy(server_proc.get());
    server_proc.reset();
    is_local_server = false;
    return false;
}

bool cli_backend::connect() {
    // strip trailing slash
    while (!endpoint_url.empty() && endpoint_url.back() == '/') {
        endpoint_url.pop_back();
    }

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

std::string cli_backend::get_model_name() const { return model_name; }
bool cli_backend::has_vision() const { return has_vision_; }
bool cli_backend::has_audio() const { return has_audio_; }
std::string cli_backend::get_build_info() const { return build_info_; }

std::string cli_backend::generate_completion(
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
        const auto & s = params.sampling;
        if (s.temp != 0.8f)          { request_body["temperature"]     = s.temp; }
        if (s.top_k != 40)           { request_body["top_k"]           = s.top_k; }
        if (s.top_p != 0.95f)        { request_body["top_p"]           = s.top_p; }
        if (s.min_p != 0.05f)        { request_body["min_p"]           = s.min_p; }
        if (s.penalty_repeat != 1.0f)  { request_body["repeat_penalty"]  = s.penalty_repeat; }
        if (s.penalty_present != 0.0f) { request_body["presence_penalty"] = s.penalty_present; }
        if (s.penalty_freq != 0.0f)    { request_body["frequency_penalty"] = s.penalty_freq; }
        if (s.seed != LLAMA_DEFAULT_SEED) { request_body["seed"]         = s.seed; }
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
    std::thread req_thread;

    try {
        // Reset interrupt flag at start of new request
        if (g_is_interrupted.load()) {
            LOG_DBG("Resetting interrupt flag at start of new request");
            g_is_interrupted.store(false);
            this->was_interrupted = true;
            // Longer delay after interruption to let server clean up slot
            std::this_thread::sleep_for(std::chrono::milliseconds(500));
        }

        // After interruption, poll server until ready
        if (this->was_interrupted) {
            LOG_DBG("Polling server slots after interruption");
            auto test_res = common_http_client(endpoint_url);
            httplib::Client & test_cli = test_res.first;
            test_cli.set_connection_timeout(2, 0);
            int retries = 0;
            bool connected = false;
            while (retries < 100) {
                auto res = test_cli.Get("/slots?fail_on_no_slot=1");
                if (res && (res->status == 200 || res->status == 404)) {
                    LOG_DBG("Server ready after %d retries (status=%d)", retries, res ? res->status : 0);
                    connected = true;
                    break;
                }
                // If cannot connect at all, server may have crashed
                if (!res) {
                    LOG_DBG("Cannot connect to server (retry %d)", retries);
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(100));
                retries++;
            }
            this->was_interrupted = false;
            if (!connected) {
                LOG_DBG("Failed to reconnect to server after interruption");
                console::error("Server unavailable after interruption\n");
                return "";
            }
        }
        LOG_DBG("Connecting to %s", endpoint_url.c_str());
        auto http_res = common_http_client(endpoint_url);
        LOG_DBG("Connected successfully");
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
        req_thread = std::thread([&cli, req = std::move(req), done, error_msg]() mutable {
            LOG_DBG("HTTP request thread started");
            auto result = cli.send(req);
            LOG_DBG("HTTP request done, error=%d", (int)result.error());
            // Don't set error if interrupted (Error::Read or Error::Connection expected)
            if (result.error() != httplib::Error::Success) {
                auto err_str = httplib::to_string(result.error());
                // Only set error if not a connection error (likely from interruption)
                if (err_str.find("read") == std::string::npos &&
                    err_str.find("connection") == std::string::npos) {
                    *error_msg = err_str;
                    LOG_DBG("HTTP error set: %s", error_msg->c_str());
                } else {
                    LOG_DBG("HTTP connection error (likely from interrupt): %s", err_str.c_str());
                }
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

        // process SSE stream
        console::spinner::start();

        std::string sse_buffer;
        bool first_chunk = true;
        bool stream_done = false;
        bool interrupted = false;

        while (!stream_done && !interrupted) {
            // Check for interrupt at start of each iteration
            if (g_is_interrupted.load()) {
                LOG_DBG("Interrupt detected, stopping client");
                interrupted = true;
                cli.stop();
                break;
            }

            // wait for data
            std::string new_data;
            {
                std::unique_lock<std::mutex> lock(*chunks_mutex);
                if (chunks->empty()) {
                    chunks_cv->wait_for(lock, std::chrono::milliseconds(100), [&] {
                        return !chunks->empty() || done->load() || g_is_interrupted.load();
                    });
                    if (chunks->empty()) {
                        if (done->load()) {
                            break;
                        }
                        if (g_is_interrupted.load()) {
                            interrupted = true;
                            cli.stop();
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

            sse_buffer += new_data;

            // process SSE lines
            size_t pos;
            while ((pos = sse_buffer.find("\n\n")) != std::string::npos) {
                std::string event = sse_buffer.substr(0, pos);
                sse_buffer.erase(0, pos + 2);

                // look for data: line
                size_t data_pos = event.find("data: ");
                if (data_pos == std::string::npos) { continue; }

                std::string data_line = event.substr(data_pos + 6);

                if (data_line == "[DONE]") {
                    stream_done = true;
                    break;
                }

                try {
                    auto chunk_json = json::parse(data_line);
                    if (!chunk_json.contains("choices")) { continue; }

                    auto & choices = chunk_json["choices"];
                    if (choices.empty()) { continue; }

                    // Extract timings if present (usually in the final chunk)
                    if (chunk_json.contains("timings")) {
                        auto & t = chunk_json["timings"];
                        out_timings.prompt_n            = json_value(t, "prompt_n", out_timings.prompt_n);
                        out_timings.prompt_ms           = json_value(t, "prompt_ms", out_timings.prompt_ms);
                        out_timings.prompt_per_second   = json_value(t, "prompt_per_second", out_timings.prompt_per_second);
                        out_timings.predicted_n         = json_value(t, "predicted_n", out_timings.predicted_n);
                        out_timings.predicted_ms        = json_value(t, "predicted_ms", out_timings.predicted_ms);
                        out_timings.predicted_per_second = json_value(t, "predicted_per_second", out_timings.predicted_per_second);
                    }

                    // Check for completion
                    if (choices[0].contains("finish_reason") && !choices[0]["finish_reason"].is_null()) {
                        stream_done = true;
                        break;
                    }

                    if (!choices[0].contains("delta")) { continue; }

                    auto & delta = choices[0]["delta"];

                    if (first_chunk) {
                        first_chunk = false;
                        console::spinner::stop();
                    }

                    // Handle content (only display if not interrupted)
                    if (delta.contains("content") && !delta["content"].is_null()) {
                        std::string content_delta = delta["content"].get<std::string>();
                        curr_content += content_delta;
                        if (!interrupted) {
                            if (is_thinking) {
                                console::log("\n[End thinking]\n\n");
                                console::set_display(DISPLAY_TYPE_RESET);
                                is_thinking = false;
                            }
                            console::log("%s", content_delta.c_str());
                            console::flush();
                        }
                    }

                    // Handle reasoning_content (only display if not interrupted)
                    if (delta.contains("reasoning_content") && !delta["reasoning_content"].is_null()) {
                        std::string reasoning_delta = delta["reasoning_content"].get<std::string>();
                        if (!interrupted) {
                            console::set_display(DISPLAY_TYPE_REASONING);
                            if (!is_thinking) {
                                console::log("[Start thinking]\n");
                            }
                            is_thinking = true;
                            console::log("%s", reasoning_delta.c_str());
                            console::flush();
                        }
                    }
                } catch (const json::parse_error & e) {
                    // Ignore parsing errors for malformed chunks
                    LOG_DBG("Ignoring malformed chunk due to JSON parse error: %s\n", e.what());
                }
            }
        }

        console::spinner::stop();

        // Wait for request thread to finish (if not already done)
        if (req_thread.joinable()) {
            req_thread.join();
        }

        // Reset interrupt flag if we were interrupted
        if (interrupted) {
            g_is_interrupted.store(false);
            this->was_interrupted = true;
            // Don't show error messages when user intentionally interrupted
            // Give server a moment to clean up the aborted request
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
            return curr_content;
        }

        // Check for errors (only if not interrupted)
        // When interrupted, we expect connection errors - don't show them
        if (!interrupted && !error_msg->empty()) {
            LOG_DBG("Error during request: %s", error_msg->c_str());
            console::error("Error: %s\n", error_msg->c_str());
            return curr_content;
        }

        LOG_DBG("Request completed successfully, content length: %zu", curr_content.length());
        return curr_content;
    } catch (const std::exception & e) {
        console::spinner::stop();
        // Make sure to join the thread on exception
        if (req_thread.joinable()) {
            req_thread.join();
        }
        // Don't show error if we were interrupted
        if (!g_is_interrupted.load()) {
            LOG_DBG("Exception during request: %s", e.what());
            console::error("Error in generate_completion: %s\n", e.what());
        } else {
            LOG_DBG("Exception during request but interrupted, suppressing: %s", e.what());
        }
        return curr_content;
    }
}

std::string cli_backend::load_text_file(const std::string & fname) {
    std::ifstream file(fname, std::ios::binary);
    if (!file) {
        return "";
    }
    return std::string((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
}

json cli_backend::load_media_file(const std::string & fname) {
    std::ifstream file(fname, std::ios::binary);
    if (!file) {
        return json::object();
    }

    std::string data((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
    if (data.empty()) {
        return json::object();
    }

    // detect file type from extension
    std::string ext;
    size_t dot_pos = fname.find_last_of('.');
    if (dot_pos != std::string::npos) {
        ext = fname.substr(dot_pos);
        std::transform(ext.begin(), ext.end(), ext.begin(), ::tolower);
    }

    // base64 encode
    std::string b64 = base64_encode(data);

    // Media type info struct
    struct media_type_info {
        std::string media_type;
        std::string content_type;
    };

    // Map of extension to media type info
    static const std::unordered_map<std::string, media_type_info> MEDIA_TYPE_MAP = {
        {".png",   {"image/png",  "image_url"}},
        {".jpg",   {"image/jpeg", "image_url"}},
        {".jpeg",  {"image/jpeg", "image_url"}},
        {".gif",   {"image/gif",  "image_url"}},
        {".webp",  {"image/webp", "image_url"}},
        {".wav",   {"audio/wav",  "input_audio"}},
        {".mp3",   {"audio/mpeg", "input_audio"}},
    };

    const auto it = MEDIA_TYPE_MAP.find(ext);
    if (it == MEDIA_TYPE_MAP.end()) {
        // unknown type, treat as binary
        return json::object();
    }
    const auto & info = it->second;

    // build the OAI content part
    if (info.content_type == "image_url") {
        return json{
            {"type", "image_url"},
            {"image_url", {
                {"url", "data:" + info.media_type + ";base64," + b64}
            }}
        };
    }
    // audio
    return json{
        {"type", "input_audio"},
        {"input_audio", {
            {"data", b64},
            {"format", ext == ".mp3" ? "mp3" : "wav"}
        }}
    };
}

void cli_backend::terminate() {
    // terminate subprocess if running local server
    if (is_local_server && server_proc) {
        subprocess_terminate(server_proc.get());
        subprocess_destroy(server_proc.get());
        server_proc.reset();
        is_local_server = false;
    }
}
