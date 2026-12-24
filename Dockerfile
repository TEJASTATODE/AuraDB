# AuraDB server image (Step 7C)
#   docker build -t auradb .
#   docker run -d -p 8080:8080 -v auradb-data:/data --name auradb auradb
#
# Stage 1 compiles; stage 2 holds only the binary (small image, no compilers).
# No -march=native: AVX2 is detected at runtime, so the image runs on any x86-64 CPU.

FROM ubuntu:24.04 AS build
RUN apt-get update && apt-get install -y --no-install-recommends \
        g++ cmake ninja-build git ca-certificates \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /src
COPY CMakeLists.txt ./
COPY include include
COPY src src
COPY server server
COPY tools tools
RUN cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release \
        -DAURA_BUILD_TESTS=OFF -DAURA_BUILD_BENCHMARKS=OFF -DAURA_BUILD_SERVER=ON \
    && cmake --build build --target aura_server

FROM ubuntu:24.04
RUN useradd --system --uid 10001 aura && mkdir /data && chown aura /data
COPY --from=build /src/build/aura_server /usr/local/bin/aura_server
USER aura
VOLUME /data
EXPOSE 8080
HEALTHCHECK --interval=30s --timeout=3s CMD ["/bin/bash", "-c", "exec 3<>/dev/tcp/127.0.0.1/8080 && printf 'GET /health HTTP/1.0\\r\\n\\r\\n' >&3 && grep -q ok <&3"]
ENTRYPOINT ["aura_server", "--host", "0.0.0.0", "--port", "8080", "--data-dir", "/data"]
