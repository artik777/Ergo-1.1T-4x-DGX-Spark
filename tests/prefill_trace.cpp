// Diagnostic injection for CUDA 13 on Spark. No modification of engine streams,
// no split GP launches and no per-kernel synchronization. See PREFILL_AUDIT.md.
#include <cupti.h>
#include <cinttypes>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <unistd.h>

namespace {
FILE *output;
std::mutex writer;

bool ok(CUptiResult rc, const char *op) {
    if (rc == CUPTI_SUCCESS) return true;
    const char *reason = nullptr;
    cuptiGetResultString(rc, &reason);
    fprintf(stderr, "[pf-trace] %s: %s\n", op, reason ? reason : "unknown CUPTI error");
    return false;
}

void CUPTIAPI request(uint8_t **data, size_t *size, size_t *limit) {
    *size = 1024 * 1024;
    *limit = 0;
    *data = static_cast<uint8_t *>(malloc(*size));
    if (!*data) *size = 0;
}

void CUPTIAPI complete(CUcontext context, uint32_t stream, uint8_t *data, size_t, size_t used) {
    std::lock_guard<std::mutex> lock(writer);
    CUpti_Activity *record = nullptr;
    while (used) {
        CUptiResult rc = cuptiActivityGetNextRecord(data, used, &record);
        if (rc == CUPTI_ERROR_MAX_LIMIT_REACHED) break;
        if (!ok(rc, "read activity")) { fputs("# invalid buffer\n", output); break; }
        if (record->kind != CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL) continue;
        auto *k = reinterpret_cast<const CUpti_ActivityKernel10 *>(record);
        if (!k->start || k->end <= k->start || !k->name) {
            fputs("# incomplete activity\n", output);
            continue;
        }
        fprintf(output, "%" PRIu64 "\t%" PRIu64 "\t%u\t%d\t%d\t%d\t%u\t%s\n",
                k->start, k->end, k->streamId, k->gridX, k->gridY, k->gridZ,
                unsigned(k->registersPerThread), k->name);
    }
    size_t lost = 0;
    if (!ok(cuptiActivityGetNumDroppedRecords(context, stream, &lost), "check drops") || lost)
        fprintf(output, "# lost records: %zu\n", lost);
    fflush(output);
    free(data);
}
} // namespace

extern "C" int InitializeInjection() {
    const char *dir = getenv("ERGO_TRACE_DIR");
    if (!dir || !*dir) return 1;
    char path[4096];
    int n = snprintf(path, sizeof(path), "%s/kernels-%ld.tsv", dir, long(getpid()));
    if (n < 0 || size_t(n) >= sizeof(path) || !(output = fopen(path, "wx"))) {
        fprintf(stderr, "[pf-trace] cannot create trace in %s\n", dir);
        return 0;
    }
    if (!ok(cuptiActivityRegisterCallbacks(request, complete), "callbacks") ||
        !ok(cuptiActivityEnable(CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL), "concurrent kernels") ||
        !ok(cuptiActivityFlushPeriod(250), "periodic flush")) return 0;
    atexit([] { cuptiActivityFlushAll(0); });
    fprintf(stderr, "[pf-trace] writing %s\n", path);
    return 1;
}
