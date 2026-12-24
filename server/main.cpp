// aura_server: AuraDB over HTTP (Step 7C).
//
//   aura_server [--port 8080] [--host 0.0.0.0] [--data-dir ./data] [--threads 0]
//
// Shutdown (Ctrl+C, or SIGTERM from `docker stop`): the server stops taking
// requests, then checkpoints every collection, so the next start replays no WAL.
// Even a hard kill loses nothing that was acknowledged: the WAL has it.

#include <httplib.h>

#include <pthread.h>

#include <algorithm>
#include <csignal>
#include <cstdio>
#include <exception>
#include <string>
#include <thread>

#include "collection_manager.hpp"
#include "http_api.hpp"

int main(int argc, char** argv) {
    std::string host = "0.0.0.0";
    std::string data_dir = "./data";
    int port = 8080;
    std::size_t threads = 0;
    for (int i = 1; i + 1 < argc; i += 2) {
        const std::string flag = argv[i];
        const std::string value = argv[i + 1];
        if (flag == "--port") port = std::stoi(value);
        else if (flag == "--host") host = value;
        else if (flag == "--data-dir") data_dir = value;
        else if (flag == "--threads") threads = std::stoul(value);
        else {
            std::fprintf(stderr, "unknown flag %s\nusage: %s [--port 8080] [--host 0.0.0.0] "
                                 "[--data-dir ./data] [--threads 0]\n", flag.c_str(), argv[0]);
            return 1;
        }
    }
    if (threads == 0) threads = std::max(4u, std::thread::hardware_concurrency());

    // Block SIGINT/SIGTERM in every thread; one thread waits for them with
    // sigwait(). (A plain signal handler may not safely call svr.stop().)
    sigset_t signals;
    sigemptyset(&signals);
    sigaddset(&signals, SIGINT);
    sigaddset(&signals, SIGTERM);
    pthread_sigmask(SIG_BLOCK, &signals, nullptr);

    try {
        aura::CollectionManager collections(data_dir);
        httplib::Server svr;
        svr.new_task_queue = [threads] { return new httplib::ThreadPool(threads); };
        svr.set_payload_max_length(64 * 1024 * 1024);
        aura::register_routes(svr, collections);

        std::thread waiter([&] {
            int sig = 0;
            sigwait(&signals, &sig);
            std::printf("\nshutting down...\n");
            svr.stop();
        });
        waiter.detach();

        std::printf("AuraDB server on http://%s:%d  (data: %s, %zu collections, %zu threads)\n",
                    host.c_str(), port, data_dir.c_str(), collections.list().size(), threads);
        std::fflush(stdout);
        if (!svr.listen(host, port)) {
            std::fprintf(stderr, "error: cannot listen on %s:%d\n", host.c_str(), port);
            return 1;
        }
        collections.checkpoint_all();
        std::printf("all collections saved. bye\n");
    } catch (const std::exception& e) {
        std::fprintf(stderr, "error: %s\n", e.what());
        return 1;
    }
    return 0;
}
