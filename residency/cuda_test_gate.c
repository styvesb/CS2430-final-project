/* Test-only CUDA host-function gate. No CUDA calls, GPU kernels or Python GIL.
 * Absolute native timeout guarantees release even if a CUDA host API blocks.
 * The caller must synchronize the stream before destroying this object. */
#include <pthread.h>
#include <stdlib.h>
#include <time.h>
#include <errno.h>

typedef struct {
    pthread_mutex_t mutex;
    pthread_cond_t cond;
    int started, released, expired;
    long timeout_ms;
} Gate;

void *gate_create(long timeout_ms) {
    Gate *g = calloc(1, sizeof(*g));
    if (!g) return NULL;
    pthread_mutex_init(&g->mutex, NULL);
    pthread_cond_init(&g->cond, NULL);
    g->timeout_ms = timeout_ms;
    return g;
}

void gate_wait(void *data) {
    Gate *g = data;
    struct timespec deadline;
    clock_gettime(CLOCK_REALTIME, &deadline);
    deadline.tv_sec += g->timeout_ms / 1000;
    deadline.tv_nsec += (g->timeout_ms % 1000) * 1000000;
    if (deadline.tv_nsec >= 1000000000) {
        deadline.tv_sec++;
        deadline.tv_nsec -= 1000000000;
    }
    pthread_mutex_lock(&g->mutex);
    g->started = 1;
    while (!g->released) {
        int result = pthread_cond_timedwait(&g->cond, &g->mutex, &deadline);
        if (result != 0) {
            g->expired = 1;
            break;
        }
    }
    pthread_mutex_unlock(&g->mutex);
}

void gate_open(void *data) {
    Gate *g = data;
    pthread_mutex_lock(&g->mutex);
    g->released = 1;
    pthread_cond_broadcast(&g->cond);
    pthread_mutex_unlock(&g->mutex);
}

int gate_started(void *data) {
    Gate *g = data;
    pthread_mutex_lock(&g->mutex);
    int value = g->started;
    pthread_mutex_unlock(&g->mutex);
    return value;
}

int gate_expired(void *data) {
    Gate *g = data;
    pthread_mutex_lock(&g->mutex);
    int value = g->expired;
    pthread_mutex_unlock(&g->mutex);
    return value;
}

void gate_destroy(void *data) {
    Gate *g = data;
    pthread_cond_destroy(&g->cond);
    pthread_mutex_destroy(&g->mutex);
    free(g);
}
