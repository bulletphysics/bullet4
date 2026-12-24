// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// A native client of the sponge material solver. No Python runtime.
#include "Sponge.h"
#include <cuda_runtime.h>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iterator>
#include <stdexcept>
#include <vector>

constexpr int N = SpongeMesh::N;
constexpr float dt = 1.f / 960;
void ensure(cudaError_t e) {
    if (e)
        throw std::runtime_error(cudaGetErrorString(e));
}
void ensure(const char *e) {
    if (e)
        throw std::runtime_error(e);
}

#ifdef SPONGE_BULLET
void checkBullet(void *solver, float *device, const SpongeMesh &mesh);
#endif

int main(int argc, char **argv) try {
    if (argc < 2 || argc > 4)
        throw std::runtime_error("usage: sponge_check sponge.bin [copies [nedo.bin]]");
    int copies = argc >= 3 ? std::stoi(argv[2]) : 1;
    if (copies < 1 || copies > 4096)
        throw std::runtime_error("Expected 1 to 4096 copies");
    SpongeMesh mesh;
    std::ifstream in(argv[1], std::ios::binary);
    if (!in.read(reinterpret_cast<char *>(&mesh), sizeof(mesh)) || in.peek() != EOF)
        throw std::runtime_error("Expected a mesh from piper_sponge.py --export");
    std::vector<char> weights;
    if (argc == 4) {
        std::ifstream net(argv[3], std::ios::binary);
        if (!net)
            throw std::runtime_error("Cannot open NeDO weights");
        weights.assign(std::istreambuf_iterator<char>(net), {});
        if (weights.empty())
            throw std::runtime_error("Empty NeDO weights");
    }
    cudaStream_t stream;
    ensure(cudaStreamCreate(&stream));
    float *device, *initial;
    size_t bytes = copies * N * 20 * sizeof(float);
    ensure(cudaMalloc(&device, bytes));
    ensure(cudaMalloc(&initial, bytes));
    void *solver = nullptr;
    ensure(foamCreate(&solver, stream, device, 0, copies, &mesh, sizeof(mesh),
                    weights.empty() ? nullptr : weights.data(), weights.size()));
#ifdef SPONGE_BULLET
    if (copies == 1)
        checkBullet(solver, device, mesh);
#endif
    // Compress the unloaded block by 15% along y. Zero initial velocities.
    std::vector<float> state(copies * N * 20);
    for (int j = 0; j < N * copies; j++)
        for (int k = 0; k < 3; k++)
            state[j * 20 + k] = mesh.rest[j % N][k] * (k == 1 ? .85f : 1.f);
    ensure(cudaMemcpy(initial, state.data(), bytes, cudaMemcpyHostToDevice));
    cudaEvent_t start, stop;
    ensure(cudaEventCreate(&start));
    ensure(cudaEventCreate(&stop));
    constexpr int repeats = 200;
    const char *names[] = {"neohookean", "corotated", "reduced", "nedo", "nedo_xpbd"};
    for (int mode = NeoHookean; mode <= (weights.empty() ? Reduced : NeDOXPBD); mode++) {
        cudaGraph_t graph;
        cudaGraphExec_t exec;
        ensure(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal));
        ensure(cudaMemcpyAsync(device, initial, bytes, cudaMemcpyDeviceToDevice, stream));
        ensure(foamStep(solver, mode, mode >= NeDO ? 8 : 32, dt));
        ensure(cudaStreamEndCapture(stream, &graph));
        ensure(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
        for (int k = 0; k < 10; k++)
            ensure(cudaGraphLaunch(exec, stream));
        ensure(cudaEventRecord(start, stream));
        for (int k = 0; k < repeats; k++)
            ensure(cudaGraphLaunch(exec, stream));
        ensure(cudaEventRecord(stop, stream));
        ensure(cudaEventSynchronize(stop));
        float ms;
        ensure(cudaEventElapsedTime(&ms, start, stop));
        ensure(cudaMemcpy(state.data(), device, bytes, cudaMemcpyDeviceToHost));
        for (int i = 0; i < copies; i++) {
            double sum[3] = {}, work = 0;
            for (int j = 0; j < N; j++) {
                const float *v = &state[(i * N + j) * 20 + 8];
                for (int k = 0; k < 3; k++)
                    sum[k] += v[k];
                work += mesh.rest[j][1] * v[1];
            }
            if (!(work > 0))
                throw std::runtime_error("No restoring motion");
            for (double s : sum)
                if (!(std::abs(s) / N < 1e-4))
                    throw std::runtime_error("Momentum drift");
        }
        std::printf("%s  %d copies  %.2f us/batch  %.0f foam steps/s (device reset + material)\n",
                    names[mode], copies, 1000 * ms / repeats, 1000. * repeats * copies / ms);
        ensure(cudaGraphExecDestroy(exec));
        ensure(cudaGraphDestroy(graph));
    }
    foamFree(solver);
    ensure(cudaFree(device));
    ensure(cudaFree(initial));
    ensure(cudaEventDestroy(start));
    ensure(cudaEventDestroy(stop));
    ensure(cudaStreamDestroy(stream));
} catch (const std::exception &e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
}
