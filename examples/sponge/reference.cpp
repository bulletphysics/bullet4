// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "Sponge.h"
#include <cuda_runtime.h>
#include <random>
#include <stdexcept>
#include <cmath>
#include <cstdio>
void ensure(cudaError_t);
void ensure(const char *);
// Link the unmodified Bullet headers and libraries for an independent CPU check.
#include "BulletSoftBody/btDeformableNeoHookeanForce.h"
#include "BulletSoftBody/btDeformableCorotatedForce.h"
#include "BulletSoftBody/btSoftBody.h"
#include <vector>
static void compareCpu(int method, int n, int nt, const float *x, const float *y, const int *t, float mu,
                       float lambda, float *out) {
    std::vector<btVector3> pos(n);
    std::vector<float> m(n, 1.f);
    for (int i = 0; i < n; i++)
        pos[i].setValue(x[3 * i], x[3 * i + 1], x[3 * i + 2]);
    btSoftBodyWorldInfo info;
    btSoftBody foam(&info, n, pos.data(), m.data());
    for (int i = 0; i < nt; i++, t += 4)
        foam.appendTetra(t[0], t[1], t[2], t[3]);
    foam.m_tetraScratches.resize(nt);
    foam.initializeDmInverse();
    btDeformableLagrangianForce::TVStack forces;
    forces.resize(n);
    for (int i = 0; i < n; i++) {
        foam.m_nodes[i].index = i;
        foam.m_nodes[i].m_q.setValue(y[3 * i], y[3 * i + 1], y[3 * i + 2]);
        forces[i].setZero();
    }
    foam.updateDeformation();
    btDeformableNeoHookeanForce nh(mu, lambda, 0.f);
    btDeformableCorotatedForce cor(mu, lambda);
    btDeformableLagrangianForce *f = &nh;
    if (method)
        f = &cor;
    f->addSoftBody(&foam);
    f->addScaledExplicitForce(1.f, forces);
    for (int i = 0; i < n; i++)
        for (int j = 0; j < 3; j++)
            out[3 * i + j] = forces[i][j];
}

void checkBullet(void *solver, float *device, const SpongeMesh &m) {
    constexpr int N = SpongeMesh::N;
    float *test;
    ensure(cudaMalloc(&test, 3 * N * sizeof(float)));
    std::mt19937 rng(27);
    std::normal_distribution<float> jitter(0, .0002f);
    for (int method : {NeoHookean, Corotated}) {
        double worst = 0;
        for (float strain : {1.f, .6f, .85f, 1.3f})
            for (int j = 0; j < 8; j++) {
                float x[N][3], state[N][20] = {}, cpu[3 * N], gpu[3 * N];
                float a = .78f * j;
                for (int i = 0; i < N; i++) {
                    float u = strain * m.rest[i][0], v = m.rest[i][1];
                    x[i][0] = cosf(a) * u - sinf(a) * v + jitter(rng);
                    x[i][1] = sinf(a) * u + cosf(a) * v + jitter(rng);
                    x[i][2] = m.rest[i][2] + jitter(rng);
                    for (int k = 0; k < 3; k++)
                        state[i][k] = x[i][k];
                }
                compareCpu(method, N, m.T, m.rest[0], x[0], m.tets[0], m.mu, m.lambda, cpu);
                ensure(cudaMemcpy(device, state, sizeof(state), cudaMemcpyHostToDevice));
                ensure(foamStep(solver, method, 1, 1.f / 960, test));
                ensure(cudaDeviceSynchronize());
                ensure(cudaMemcpy(gpu, test, sizeof(gpu), cudaMemcpyDeviceToHost));
                double err = 0, norm = 0;
                for (int i = 0; i < 3 * N; i++) {
                    err += (gpu[i] - cpu[i]) * (gpu[i] - cpu[i]);
                    norm += cpu[i] * cpu[i];
                }
                double rel = sqrt(err / norm);
                if (!(rel < 1.5e-4))
                    throw std::runtime_error("Bullet force mismatch");
                worst = std::max(worst, rel);
            }
        std::printf("Bullet %s, 32 cases, worst relative L2 %.8g\n", method ? "corotated" : "neo-Hookean",
                    worst);
    }
    ensure(cudaFree(test));
}
