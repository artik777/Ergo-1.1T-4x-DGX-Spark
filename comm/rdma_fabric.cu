/*
 * rdma_fabric.cu — Standalone 1-hop dual-rail 200G switched RoCEv2 collective engine
 * for 4x NVIDIA DGX Spark (GB10 UMA, sm_121a).
 *
 * Sprint A optimizations:
 *   - Fused k_wait_and_reduce4_bf16 & k_wait_and_gather4_u4 (halves kernel launches per collective)
 *   - Monotonic seq counter stored in device memory (100% CUDA-Graph capturable & replayable!)
 *   - Proxy thread pinned to dedicated CPU core (sched_setaffinity) + IBV_SEND_INLINE for <=256 B
 *   - DSCP 26 + ECT(0) (TC=106, SL=3 -> PFC prio 3, +0/+0 RoCE drops)
 */
#include "rdma_fabric.h"

#include <arpa/inet.h>
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <errno.h>
#include <fcntl.h>
#include <infiniband/verbs.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <pthread.h>
#include <sched.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <unistd.h>
#include <time.h>

#include <atomic>

#define ERGO_SLOTS 2
#define ERGO_CQ_DEPTH 1024
#define ERGO_SQ_DEPTH 256
#define ERGO_RQ_DEPTH 512

#if defined(__aarch64__)
#define ERGO_DMB_OSH() __asm__ volatile("dmb osh" ::: "memory")
#else
#define ERGO_DMB_OSH() __sync_synchronize()
#endif

enum OpKind : uint32_t {
    OP_NONE = 0,
    OP_ALLREDUCE = 1,
    OP_REDUCESCATTER = 2,
    OP_ALLGATHER = 3,
    OP_REDUCESCATTER_NU = 4,
    OP_BIG_AR = 11,
    OP_BIG_RS = 12,
    OP_BIG_AG = 13,
    OP_SHUTDOWN = 99,
};

enum ImmTag : uint32_t {
    TAG_SMALL   = 0,
    TAG_DATA_P1 = 1,
    TAG_SYNC_P1 = 2,
    TAG_DATA_P2 = 3,
    TAG_SYNC_P2 = 4,
    TAG_DATA_P3 = 5,
    TAG_SYNC_P3 = 6,
    TAG_COUNT   = 8,
};

struct alignas(64) ControlBlock {
    volatile uint32_t req_seq;
    volatile uint32_t op_kind;
    volatile uint32_t nbytes;   /* total bytes for AR / shard bytes for RS or AG */
    volatile uint32_t slot;
    volatile uint32_t bank;     /* reserved for legacy small/decode path */
    volatile uint32_t nu_row_bytes;   /* OP_REDUCESCATTER_NU: wire bytes per row */
    volatile uint32_t nu_total_toks;  /* OP_REDUCESCATTER_NU: total M tokens */
    volatile uint32_t nu_slots;       /* OP_REDUCESCATTER_NU: slots_per_tok (e.g. 9) */
    uint32_t pad0[8];
    volatile uint32_t ack_seq;
    volatile uint32_t status;
    uint32_t pad1[14];
    /* Device-side state for CUDA-Graph-replayable monotonic sequence numbers! */
    uint32_t dev_seq;
    uint32_t done_counter;
    uint32_t big_wait_slot;     /* written by k_big_wait_only (fallback), read by k_big_wait_* */
    uint32_t big_done_counter;  /* CTA barrier counter for k_big_copy_and_ring (fallback) */
    uint32_t pad2[12];
    /* Dedicated 0-SM Big-Prefill doorbell & ack (100% independent of CUDA-Graph decode dev_seq/req_seq!) */
    alignas(64) volatile uint32_t big_req_seq;
    volatile uint32_t big_op_kind;
    volatile uint32_t big_nbytes;
    volatile uint32_t big_slot;
    volatile uint32_t big_bank;
    alignas(64) volatile uint32_t big_ack_seq;
    volatile uint32_t big_status;
    uint32_t big_wait_slot_val[2]; /* constant {0, 1} on device so d_slot needs ZERO kernel write! */
    volatile uint32_t big_probe_word;
};
static_assert(sizeof(ControlBlock) <= 4096, "ControlBlock must fit in 4096-byte page");
/* Compile-time layout proof matching kernels/decode_fused_sharded_ops.cuh Direct-UMA offsets */
static_assert(offsetof(ControlBlock, req_seq) == 0,  "ControlBlock::req_seq must be at offset 0");
static_assert(offsetof(ControlBlock, op_kind) == 4,  "ControlBlock::op_kind must be at offset 4");
static_assert(offsetof(ControlBlock, nbytes)  == 8,  "ControlBlock::nbytes must be at offset 8");
static_assert(offsetof(ControlBlock, slot)    == 12, "ControlBlock::slot must be at offset 12");
static_assert(offsetof(ControlBlock, ack_seq) == 64, "ControlBlock::ack_seq must be at offset 64");
static_assert(OP_ALLGATHER == 3u, "OP_ALLGATHER must equal 3");
static_assert(ERGO_SLOTS == 2, "ERGO_SLOTS must equal 2");
static_assert(ERGO_MAX_WORLD == 4, "ERGO_MAX_WORLD must equal 4");
static_assert(ERGO_RDMA_BIG_RX_TOTAL_BYTES == (size_t)ERGO_SLOTS * ERGO_MAX_WORLD * ERGO_RDMA_BIG_RX_STRIDE,
              "ERGO_RDMA_BIG_RX_TOTAL_BYTES mismatch");

struct QpInfo {
    uint32_t qpn;
    uint16_t lid;
    uint16_t mtu;
    uint8_t  gid[16];
};

struct RailPeerQp {
    struct ibv_qp *qp;
    uint32_t max_inline_data;
    uint32_t remote_rkey;
    uint64_t remote_rx_addr;
    uint32_t remote_big_rkey;
    uint64_t remote_big_rx_addr;
};

struct RailCtx {
    char hca_name[64];
    struct ibv_context *ctx;
    struct ibv_pd *pd;
    struct ibv_cq *scq;
    struct ibv_cq *rcq;
    struct ibv_mr *mr;
    struct ibv_mr *big_mr;
    int gid_index;
    union ibv_gid local_gid;
    uint16_t lid;
    enum ibv_mtu mtu;
    uint32_t max_inline_data;
    RailPeerQp peers[ERGO_MAX_WORLD];
};

struct ergo_rdma {
    int rank;
    int world_size;
    int num_rails;
    size_t max_bytes;       /* RX per-peer slot capacity & AllReduce/AllGather capacity */
    size_t tx_max_bytes;    /* TX slot capacity (>= max(max_bytes, ERGO_RDMA_MIN_TX_SLOT_BYTES)) */
    size_t tx_slot_stride;  /* 4096-aligned TX slot stride */
    size_t rx_slot_stride;  /* 4096-aligned RX slot stride */
    uint8_t traffic_class;
    uint8_t sl;
    int timeout_ms;

    uint8_t *uma_host;
    uint8_t *uma_dev;
    uint8_t *uma_rx_dev;
    size_t uma_bytes;

    uint8_t *big_host;
    uint8_t *big_dev;
    size_t big_bytes;

    ControlBlock *ctrl_host;
    ControlBlock *ctrl_dev;
    uint32_t *d_gpu_ack_seq; /* 64B device memory: [0]=gpu_ack_seq, [1]=gpu_dev_seq, [2]=gpu_done_counter */

    uint32_t host_big_seq;
    int use_stream_memops;
    unsigned int wait_flush_flag;

    RailCtx rails[ERGO_MAX_RAILS];
    pthread_t proxy_thread;
    int proxy_started;
    std::atomic<int> stop_flag;
};

static void set_err(char *buf, size_t cap, const char *fmt, ...) {
    if (!buf || cap == 0) return;
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(buf, cap, fmt, ap);
    va_end(ap);
}

static size_t align_up(size_t v, size_t a) { return (v + a - 1) & ~(a - 1); }

static __host__ __device__ __forceinline__ uint32_t normalize_big_tx_bank(uint32_t bank_id) {
    if (bank_id >= (uint32_t)ERGO_BIG_TX_BANKS &&
        bank_id < (uint32_t)(ERGO_BIG_TX_BANKS + ERGO_RDMA_BIG_AG_TX_BANKS)) {
        return bank_id;
    }
    return bank_id % (uint32_t)ERGO_BIG_TX_BANKS;
}

static __host__ __device__ __forceinline__ size_t big_tx_bank_offset(uint32_t bank_id) {
    if (bank_id >= (uint32_t)ERGO_BIG_TX_BANKS &&
        bank_id < (uint32_t)(ERGO_BIG_TX_BANKS + ERGO_RDMA_BIG_AG_TX_BANKS)) {
        return (size_t)ERGO_RDMA_BIG_AG_TX_OFFSET +
               (size_t)(bank_id - (uint32_t)ERGO_BIG_TX_BANKS) * (size_t)ERGO_RDMA_BIG_AG_TX_BANK_STRIDE;
    }
    return (size_t)(bank_id % (uint32_t)ERGO_BIG_TX_BANKS) * (size_t)ERGO_RDMA_BIG_TX_BANK_STRIDE;
}

static inline void nonuniform_slice_inline(int rank, int M, int *out_tok_off, int *out_tok_cnt) {
    int base = M / ERGO_MAX_WORLD;
    int rem = M % ERGO_MAX_WORLD;
    int cnt = base + (rank < rem ? 1 : 0);
    int off = base * rank + (rank < rem ? rank : rem);
    if (out_tok_off) *out_tok_off = off;
    if (out_tok_cnt) *out_tok_cnt = cnt;
}

void ergo_rdma_nonuniform_slice(int rank, int M, int *out_tok_off, int *out_tok_cnt) {
    if (M < 0) M = 0;
    if (rank < 0) rank = 0;
    if (rank >= ERGO_MAX_WORLD) rank = ERGO_MAX_WORLD - 1;
    nonuniform_slice_inline(rank, M, out_tok_off, out_tok_cnt);
}

static uint8_t *tx_ptr_host(ergo_rdma_t *r, uint32_t slot) {
    return r->uma_host + (size_t)slot * r->tx_slot_stride;
}

static int find_ipv4_rocev2_gid(const char *hca, const char *subnet_prefix, int *out_idx) {
    for (int idx = 0; idx < 64; idx++) {
        char type_path[256], gid_path[256];
        snprintf(type_path, sizeof(type_path), "/sys/class/infiniband/%s/ports/1/gid_attrs/types/%d", hca, idx);
        FILE *ft = fopen(type_path, "r");
        if (!ft) continue;
        char tbuf[64] = {0};
        if (!fgets(tbuf, sizeof(tbuf), ft)) { fclose(ft); continue; }
        fclose(ft);
        if (!strstr(tbuf, "RoCE v2")) continue;

        snprintf(gid_path, sizeof(gid_path), "/sys/class/infiniband/%s/ports/1/gids/%d", hca, idx);
        FILE *fg = fopen(gid_path, "r");
        if (!fg) continue;
        char gbuf[128] = {0};
        if (!fgets(gbuf, sizeof(gbuf), fg)) { fclose(fg); continue; }
        fclose(fg);
        if (strncmp(gbuf, "0000:0000:0000:0000:0000:ffff:", 30) != 0) continue;
        unsigned int a = 0, b = 0;
        if (sscanf(gbuf + 30, "%4x:%4x", &a, &b) != 2) continue;
        char ip[32];
        snprintf(ip, sizeof(ip), "%u.%u.%u.%u", (a >> 8) & 0xFF, a & 0xFF, (b >> 8) & 0xFF, b & 0xFF);
        if (!subnet_prefix || !*subnet_prefix || strncmp(ip, subnet_prefix, strlen(subnet_prefix)) == 0) {
            *out_idx = idx;
            return 0;
        }
    }
    return -1;
}

static int tcp_send_all(int fd, const void *buf, size_t n) {
    const uint8_t *p = (const uint8_t *)buf;
    while (n > 0) {
        ssize_t w = send(fd, p, n, 0);
        if (w <= 0) { if (errno == EINTR) continue; return -1; }
        p += w; n -= (size_t)w;
    }
    return 0;
}

static int tcp_recv_all(int fd, void *buf, size_t n) {
    uint8_t *p = (uint8_t *)buf;
    while (n > 0) {
        ssize_t r = recv(fd, p, n, 0);
        if (r <= 0) { if (r < 0 && errno == EINTR) continue; return -1; }
        p += r; n -= (size_t)r;
    }
    return 0;
}

struct BootBlob {
    int rank;
    uint32_t rkey[ERGO_MAX_RAILS];
    uint64_t uma_addr;
    uint64_t slot_stride;
    uint32_t big_rkey[ERGO_MAX_RAILS];
    uint64_t big_rx_addr;
    QpInfo qps[ERGO_MAX_RAILS][ERGO_MAX_WORLD];
};

static int bootstrap_exchange(const ergo_rdma_cfg_t *cfg, const BootBlob *local, BootBlob *all_out, char *err, size_t err_cap) {
    int W = cfg->world_size;
    if (cfg->rank == 0) {
        int srv = socket(AF_INET, SOCK_STREAM, 0);
        if (srv < 0) { set_err(err, err_cap, "socket failed: %s", strerror(errno)); return -1; }
        int one = 1;
        setsockopt(srv, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
        struct sockaddr_in addr;
        memset(&addr, 0, sizeof(addr));
        addr.sin_family = AF_INET;
        addr.sin_port = htons((uint16_t)cfg->tcp_port);
        addr.sin_addr.s_addr = INADDR_ANY;
        if (bind(srv, (struct sockaddr *)&addr, sizeof(addr)) != 0 || listen(srv, W) != 0) {
            set_err(err, err_cap, "bind/listen port %d failed: %s", cfg->tcp_port, strerror(errno));
            close(srv);
            return -1;
        }
        all_out[0] = *local;
        int fds[ERGO_MAX_WORLD] = {-1, -1, -1, -1};
        for (int i = 1; i < W; i++) {
            int cfd = accept(srv, NULL, NULL);
            if (cfd < 0) { set_err(err, err_cap, "accept failed: %s", strerror(errno)); close(srv); return -1; }
            BootBlob b;
            if (tcp_recv_all(cfd, &b, sizeof(b)) != 0 || b.rank <= 0 || b.rank >= W) {
                set_err(err, err_cap, "invalid bootstrap blob");
                close(cfd); close(srv); return -1;
            }
            all_out[b.rank] = b;
            fds[b.rank] = cfd;
        }
        for (int i = 1; i < W; i++) {
            if (tcp_send_all(fds[i], all_out, sizeof(BootBlob) * (size_t)W) != 0) {
                set_err(err, err_cap, "tcp_send_all failed");
                close(srv); return -1;
            }
            close(fds[i]);
        }
        close(srv);
    } else {
        int cfd = -1;
        for (int attempt = 0; attempt < 1200; attempt++) {
            cfd = socket(AF_INET, SOCK_STREAM, 0);
            struct sockaddr_in addr;
            memset(&addr, 0, sizeof(addr));
            addr.sin_family = AF_INET;
            addr.sin_port = htons((uint16_t)cfg->tcp_port);
            inet_pton(AF_INET, cfg->peer_ips[0], &addr.sin_addr);
            if (connect(cfd, (struct sockaddr *)&addr, sizeof(addr)) == 0) break;
            close(cfd);
            cfd = -1;
            usleep(50000);
        }
        if (cfd < 0) {
            set_err(err, err_cap, "connect to rank 0 %s:%d timed out", cfg->peer_ips[0], cfg->tcp_port);
            return -1;
        }
        if (tcp_send_all(cfd, local, sizeof(*local)) != 0 ||
            tcp_recv_all(cfd, all_out, sizeof(BootBlob) * (size_t)W) != 0) {
            set_err(err, err_cap, "bootstrap exchange with rank 0 failed");
            close(cfd);
            return -1;
        }
        close(cfd);
    }
    return 0;
}

static int post_rx_wrs(struct ibv_qp *qp, int peer, int count) {
    struct ibv_recv_wr wrs[32], *bad = NULL;
    while (count > 0) {
        int batch = count > 32 ? 32 : count;
        for (int i = 0; i < batch; i++) {
            wrs[i].wr_id = (uint64_t)peer;
            wrs[i].next = (i + 1 < batch) ? &wrs[i + 1] : NULL;
            wrs[i].sg_list = NULL;
            wrs[i].num_sge = 0;
        }
        if (ibv_post_recv(qp, &wrs[0], &bad) != 0) return -1;
        count -= batch;
    }
    return 0;
}

static inline void replenish_rx_batched(
    ergo_rdma_t *r,
    int rx_consumed[ERGO_MAX_RAILS][ERGO_MAX_WORLD],
    int threshold
) {
    const int R = r->num_rails;
    const int W = r->world_size;
    for (int rail = 0; rail < R; rail++) {
        for (int p = 0; p < W; p++) {
            if (p == r->rank) continue;
            int cnt = rx_consumed[rail][p];
            if (cnt >= threshold) {
                if (post_rx_wrs(r->rails[rail].peers[p].qp, p, cnt) == 0) {
                    rx_consumed[rail][p] = 0;
                } else {
                    fprintf(stderr, "[rdma rank %d] deferred post_rx_wrs failed rail=%d p=%d cnt=%d\n",
                            r->rank, rail, p, cnt);
                }
            }
        }
    }
}

static inline void poll_rcq_rail(
    ergo_rdma_t *r,
    int rail,
    uint8_t rx_seen[ERGO_MAX_RAILS][TAG_COUNT][16],
    int rx_consumed[ERGO_MAX_RAILS][ERGO_MAX_WORLD],
    int *err_flag
) {
    struct ibv_wc wc[16];
    int n = ibv_poll_cq(r->rails[rail].rcq, 16, wc);
    if (n < 0) { *err_flag = 2; return; }
    for (int i = 0; i < n; i++) {
        if (wc[i].status != IBV_WC_SUCCESS) { *err_flag = 2; break; }
        uint32_t peer = (uint32_t)wc[i].wr_id;
        if (peer < ERGO_MAX_WORLD) rx_consumed[rail][peer]++;
        uint32_t imm = ntohl(wc[i].imm_data);
        uint32_t tag = (imm >> 24) & 0xFu;
        uint32_t pseq = imm & 0xFFFFFFu;
        if (tag < TAG_COUNT) rx_seen[rail][tag][pseq & 15u]++;
    }
}

static inline void poll_scq_rail(
    ergo_rdma_t *r,
    int rail,
    int *tx_sig_pending_rail,
    int *err_flag
) {
    struct ibv_wc swc[16];
    int n = ibv_poll_cq(r->rails[rail].scq, 16, swc);
    if (n < 0) { *err_flag = 3; return; }
    for (int i = 0; i < n; i++) {
        if (swc[i].status != IBV_WC_SUCCESS) *err_flag = 3;
        (*tx_sig_pending_rail)--;
    }
}

static inline uint64_t proxy_now_ns() {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static void *proxy_main(void *arg) {
    ergo_rdma_t *r = (ergo_rdma_t *)arg;

    /* Pin proxy to a dedicated Cortex-X925 big core (cores 5-9, 15-19 on GB10 Grace!) */
    cpu_set_t cpuset;
    CPU_ZERO(&cpuset);
    CPU_SET(15, &cpuset);
    pthread_setaffinity_np(pthread_self(), sizeof(cpu_set_t), &cpuset);

    /* Adaptive idle backoff (thermal fix): the proxy used to busy-spin a big core at 100% forever,
     * even with zero requests. Now: hot spin for ERGO_PROXY_SPIN_US after the last collective
     * (default 20 ms, covers every gap inside a decode step / prefill chunk -> zero latency cost
     * while working), then light sleep (50 us) and after 200 ms idle a deep sleep (500 us).
     * ERGO_PROXY_BACKOFF=0 restores the legacy pure busy-spin. */
    const char *bo_env = getenv("ERGO_PROXY_BACKOFF");
    const int backoff_on = !(bo_env && atoi(bo_env) == 0);
    const char *spin_env = getenv("ERGO_PROXY_SPIN_US");
    const uint64_t spin_ns = (uint64_t)((spin_env && atoi(spin_env) > 0) ? atoi(spin_env) : 20000) * 1000ULL;
    const uint64_t deep_after_ns = 200ULL * 1000ULL * 1000ULL;
    uint64_t last_active_ns = proxy_now_ns();
    uint32_t idle_iters = 0;

    uint32_t last_seq = 0;
    uint32_t last_big_seq = 0;
    const int W = r->world_size;
    const int R = r->num_rails;
    const int peers_cnt = W - 1;
    uint8_t rx_seen[ERGO_MAX_RAILS][TAG_COUNT][16];
    memset(rx_seen, 0, sizeof(rx_seen));
    int rx_consumed[ERGO_MAX_RAILS][ERGO_MAX_WORLD];
    memset(rx_consumed, 0, sizeof(rx_consumed));
    uint32_t tx_unsig[ERGO_MAX_RAILS][ERGO_MAX_WORLD];
    memset(tx_unsig, 0, sizeof(tx_unsig));
    int tx_sig_pending[ERGO_MAX_RAILS] = {0, 0};

    while (!r->stop_flag.load(std::memory_order_relaxed)) {
        uint32_t seq = __atomic_load_n(&r->ctrl_host->req_seq, __ATOMIC_ACQUIRE);
        if (seq != last_seq) {
            uint32_t op = r->ctrl_host->op_kind;
            if (op == OP_SHUTDOWN) break;

            uint32_t nbytes = r->ctrl_host->nbytes;
            uint32_t slot = r->ctrl_host->slot;
            uint32_t nu_row_bytes = r->ctrl_host->nu_row_bytes;
            uint32_t nu_total_toks = r->ctrl_host->nu_total_toks;
            uint32_t nu_slots = r->ctrl_host->nu_slots;
            last_seq = seq;

            int err_flag = 0;
            const int is_rs = (op == OP_REDUCESCATTER);
            const int is_rs_nu = (op == OP_REDUCESCATTER_NU);
            const uint32_t sidx = seq & 15u;

            /* Ensure GPU writes to TX UMA buffer are globally visible to ConnectX-7 DMA before doorbell */
            ERGO_DMB_OSH();

            /* ---- Fast 1-hop low-latency CUDA-graph decode collectives ----
             * Collision-free 1-to-1 permutation send order d=1..W-1 eliminates 3-to-1 switch incast on Rank 0! */
            uint8_t *tx_base_host = tx_ptr_host(r, slot);
            size_t rx_slot_off = ((size_t)slot * ERGO_MAX_WORLD + (size_t)r->rank) * r->rx_slot_stride;
            int active_rails = 1;
            int wait_tx_scq = 0;

            if (is_rs_nu) {
                const size_t tok_bytes = (size_t)nu_slots * (size_t)nu_row_bytes;
                int my_off = 0, my_cnt = 0;
                nonuniform_slice_inline(r->rank, (int)nu_total_toks, &my_off, &my_cnt);
                size_t my_payload = (size_t)my_cnt * tok_bytes;
                if (my_payload == 0) {
                    active_rails = 0;
                    wait_tx_scq = 1; /* No RX IMM expected; drain TX SCQ so TX slot cannot be reused early */
                } else {
                    size_t my_half = (R == 2 && my_payload >= 4096) ? align_up(my_payload / 2, 64) : my_payload;
                    if (my_half > my_payload) my_half = my_payload;
                    active_rails = (R == 2 && (my_payload - my_half) > 0) ? 2 : 1;
                }

                for (int d = 1; d < W; d++) {
                    int p = (r->rank + d) & (W - 1);
                    int p_off = 0, p_cnt = 0;
                    nonuniform_slice_inline(p, (int)nu_total_toks, &p_off, &p_cnt);
                    size_t p_payload = (size_t)p_cnt * tok_bytes;
                    if (p_payload == 0) continue;

                    size_t src_base = (size_t)p_off * tok_bytes;
                    size_t p_half = (R == 2 && p_payload >= 4096) ? align_up(p_payload / 2, 64) : p_payload;
                    if (p_half > p_payload) p_half = p_payload;
                    size_t p_rail_off[2] = {0, p_half};
                    size_t p_rail_len[2] = {p_half, (R == 2) ? (p_payload - p_half) : 0};
                    int p_active_rails = (R == 2 && p_rail_len[1] > 0) ? 2 : 1;

                    for (int rail = 0; rail < p_active_rails; rail++) {
                        size_t len = p_rail_len[rail];
                        size_t off = p_rail_off[rail];
                        RailPeerQp *rp = &r->rails[rail].peers[p];
                        struct ibv_sge sge;
                        sge.addr = (uint64_t)(uintptr_t)(tx_base_host + src_base + off);
                        sge.length = (uint32_t)len;
                        sge.lkey = r->rails[rail].mr->lkey;

                        int do_sig = (wait_tx_scq || (((++tx_unsig[rail][p] & 7u) == 0u) ? 1 : 0));
                        struct ibv_send_wr wr, *bad = NULL;
                        memset(&wr, 0, sizeof(wr));
                        wr.wr_id = ((uint64_t)seq << 8) | (uint64_t)p;
                        wr.sg_list = (len > 0) ? &sge : NULL;
                        wr.num_sge = (len > 0) ? 1 : 0;
                        wr.opcode = IBV_WR_RDMA_WRITE_WITH_IMM;
                        wr.send_flags = (do_sig ? IBV_SEND_SIGNALED : 0) |
                                        ((len > 0 && len <= rp->max_inline_data) ? IBV_SEND_INLINE : 0);
                        wr.imm_data = htonl((uint32_t)((r->rank << 28) | (TAG_SMALL << 24) | (seq & 0xFFFFFFu)));
                        wr.wr.rdma.remote_addr = rp->remote_rx_addr + rx_slot_off + off;
                        wr.wr.rdma.rkey = rp->remote_rkey;

                        int rc_send = ibv_post_send(rp->qp, &wr, &bad);
                        if (rc_send != 0) {
                            fprintf(stderr, "[rdma rank %d] nu ibv_post_send failed (rail=%d p=%d len=%zu rc=%d)\n",
                                    r->rank, rail, p, len, rc_send);
                            err_flag = 1;
                        } else if (do_sig) {
                            tx_sig_pending[rail]++;
                        }
                    }
                }
            } else {
                size_t payload = nbytes; /* total for AR/AG, per-peer shard for RS */
                /* Raise dual-rail split threshold to 4096B: tiny collectives <4KB use 1 rail (3 doorbells vs 6!) */
                size_t half = (R == 2 && payload >= 4096) ? align_up(payload / 2, 64) : payload;
                if (half > payload) half = payload;
                size_t rail_off[2] = {0, half};
                size_t rail_len[2] = {half, (R == 2) ? (payload - half) : 0};
                active_rails = (R == 2 && rail_len[1] > 0) ? 2 : 1;

                for (int d = 1; d < W; d++) {
                    int p = (r->rank + d) & (W - 1);
                    size_t src_base = is_rs ? ((size_t)p * payload) : 0;
                    for (int rail = 0; rail < active_rails; rail++) {
                        size_t len = rail_len[rail];
                        size_t off = rail_off[rail];
                        RailPeerQp *rp = &r->rails[rail].peers[p];
                        struct ibv_sge sge;
                        sge.addr = (uint64_t)(uintptr_t)(tx_base_host + src_base + off);
                        sge.length = (uint32_t)len;
                        sge.lkey = r->rails[rail].mr->lkey;

                        int do_sig = (((++tx_unsig[rail][p] & 7u) == 0u) ? 1 : 0);
                        struct ibv_send_wr wr, *bad = NULL;
                        memset(&wr, 0, sizeof(wr));
                        wr.wr_id = ((uint64_t)seq << 8) | (uint64_t)p;
                        wr.sg_list = (len > 0) ? &sge : NULL;
                        wr.num_sge = (len > 0) ? 1 : 0;
                        wr.opcode = IBV_WR_RDMA_WRITE_WITH_IMM;
                        wr.send_flags = (do_sig ? IBV_SEND_SIGNALED : 0) |
                                        ((len > 0 && len <= rp->max_inline_data) ? IBV_SEND_INLINE : 0);
                        wr.imm_data = htonl((uint32_t)((r->rank << 28) | (TAG_SMALL << 24) | (seq & 0xFFFFFFu)));
                        wr.wr.rdma.remote_addr = rp->remote_rx_addr + rx_slot_off + off;
                        wr.wr.rdma.rkey = rp->remote_rkey;

                        int rc_send = ibv_post_send(rp->qp, &wr, &bad);
                        if (rc_send != 0) {
                            fprintf(stderr, "[rdma rank %d] ibv_post_send failed (rail=%d p=%d len=%zu rc=%d)\n",
                                    r->rank, rail, p, len, rc_send);
                            err_flag = 1;
                        } else if (do_sig) {
                            tx_sig_pending[rail]++;
                        }
                    }
                }
            }

            if (active_rails > 0) {
                uint64_t spin_iters = 0;
                while (!err_flag) {
                    int all_ok = 1;
                    for (int rail = 0; rail < active_rails; rail++) {
                        if (rx_seen[rail][TAG_SMALL][sidx] < peers_cnt) {
                            poll_rcq_rail(r, rail, rx_seen, rx_consumed, &err_flag);
                            if (rx_seen[rail][TAG_SMALL][sidx] < peers_cnt) all_ok = 0;
                        }
                    }
                    if (all_ok) break;
                    if (++spin_iters == 50000000ULL) {
                        fprintf(stderr, "[rdma rank %d] STUCK small seq=%u op=%u nbytes=%u active_rails=%d rx=(%u,%u)\n",
                                r->rank, seq, op, nbytes, active_rails,
                                (unsigned)rx_seen[0][TAG_SMALL][sidx], (unsigned)rx_seen[1][TAG_SMALL][sidx]);
                        fflush(stderr);
                    }
                }
                for (int rail = 0; rail < active_rails; rail++) {
                    rx_seen[rail][TAG_SMALL][sidx] = 0;
                }
            } else if (wait_tx_scq) {
                while (!err_flag) {
                    int all_ok = 1;
                    for (int rail = 0; rail < R; rail++) {
                        if (tx_sig_pending[rail] > 0) {
                            poll_scq_rail(r, rail, &tx_sig_pending[rail], &err_flag);
                            if (tx_sig_pending[rail] > 0) all_ok = 0;
                        }
                    }
                    if (all_ok) break;
                }
            }

            if (err_flag) {
                fprintf(stderr, "[rdma rank %d] seq=%u op=%u nbytes=%u ERR=%d\n",
                        r->rank, seq, op, nbytes, err_flag);
                fflush(stderr);
            }
            /* Single outer-shareable barrier: all NIC DMA writes + status visible before releasing ack_seq to GPU! */
            r->ctrl_host->status = (uint32_t)err_flag;
            ERGO_DMB_OSH();
            __atomic_store_n(&r->ctrl_host->ack_seq, seq, __ATOMIC_RELEASE);

            /* Deferred housekeeping OFF critical path (GPU reduce/gather already running!):
             * 1. Batched RX WR replenishment every 8 collectives (RQ depth 512)
             * 2. Lazy SCQ drain after ack_seq release */
            replenish_rx_batched(r, rx_consumed, 8);
            for (int rail = 0; rail < R; rail++) {
                if (tx_sig_pending[rail] >= 2) {
                    int scq_err = 0;
                    poll_scq_rail(r, rail, &tx_sig_pending[rail], &scq_err);
                    while (tx_sig_pending[rail] > 4 && !scq_err) {
                        poll_scq_rail(r, rail, &tx_sig_pending[rail], &scq_err);
                    }
                    if (scq_err) {
                        fprintf(stderr, "[rdma rank %d] deferred scq drain rail=%d ERR=%d\n", r->rank, rail, scq_err);
                        fflush(stderr);
                    }
                }
            }
            last_active_ns = proxy_now_ns();
            idle_iters = 0;
            continue;
        }

        uint32_t bseq = __atomic_load_n(&r->ctrl_host->big_req_seq, __ATOMIC_ACQUIRE);
        if (bseq != last_big_seq) {
            uint32_t op = r->ctrl_host->big_op_kind;
            if (op == OP_SHUTDOWN) break;

            uint32_t nbytes = r->ctrl_host->big_nbytes;
            uint32_t slot = r->ctrl_host->big_slot;
            uint32_t bank = r->ctrl_host->big_bank;
            last_big_seq = bseq;

            int err_flag = 0;
            const int is_rs = (op == OP_BIG_RS);
            size_t payload = nbytes; /* total for AR/AG, per-peer shard for RS */
            size_t half = (R == 2 && payload >= 256) ? align_up(payload / 2, 64) : payload;
            if (half > payload) half = payload;
            size_t rail_off[2] = {0, half};
            size_t rail_len[2] = {half, (R == 2) ? (payload - half) : 0};
            int active_rails = (R == 2 && rail_len[1] > 0) ? 2 : 1;
            const uint32_t bsidx = bseq & 15u;

            /* Ensure GPU/CE writes to Big TX UMA buffer are globally visible to ConnectX-7 DMA before doorbell */
            ERGO_DMB_OSH();

            /* ---- Zero-Incast 3-Phase Synchronized 1-to-1 Schedule for Big Prefill Collectives ----
             * Phase d=1: rank -> (rank+1)&3  (CW 1-to-1 permutation, 0 incast!) -> 1-hop SYNC with (rank+2)&3
             * Phase d=2: rank -> (rank+2)&3  (Opposite 1-to-1 swap,  0 incast!) -> 1-hop SYNC to (rank+1)&3
             * Phase d=3: rank -> (rank+3)&3  (CCW 1-to-1 permutation, 0 incast!) -> done (TX SCQ + RX IMM already drained!)
             * Every switch egress port receives from AT MOST 1 sender at any instant, even under rank skew,
             * eliminating 3-to-1 switch incast, ECN/CNP throttling, and PFC prio-3 pause storms! */
            uint8_t *tx_base_host = r->big_host + big_tx_bank_offset(bank);
            size_t rx_off = ((size_t)(slot & 1u) * ERGO_MAX_WORLD + (size_t)r->rank) * ERGO_RDMA_BIG_RX_STRIDE;

            /* Non-blocking drain of any lazy send CQEs left by earlier decode collectives */
            for (int rail = 0; rail < active_rails && !err_flag; rail++) {
                if (tx_sig_pending[rail] > 0) {
                    poll_scq_rail(r, rail, &tx_sig_pending[rail], &err_flag);
                }
            }

            for (int phase = 0; phase < 3 && !err_flag; phase++) {
                const int dist = phase + 1;
                const int tx_peer = (r->rank + dist) & 3;
                const int sync_peer = (dist == 2) ? ((r->rank + 1) & 3) : ((r->rank + 2) & 3);
                const uint32_t data_tag = (uint32_t)(TAG_DATA_P1 + 2 * phase);
                const uint32_t sync_tag = (uint32_t)(TAG_SYNC_P1 + 2 * phase);
                size_t src_base = is_rs ? ((size_t)tx_peer * payload) : 0;

                /* 1. Post 1-to-1 data write to tx_peer across all active rails */
                for (int rail = 0; rail < active_rails; rail++) {
                    size_t len = rail_len[rail];
                    size_t off = rail_off[rail];
                    RailPeerQp *rp = &r->rails[rail].peers[tx_peer];
                    struct ibv_sge sge;
                    sge.addr = (uint64_t)(uintptr_t)(tx_base_host + src_base + off);
                    sge.length = (uint32_t)len;
                    sge.lkey = r->rails[rail].big_mr->lkey;

                    struct ibv_send_wr wr, *bad = NULL;
                    memset(&wr, 0, sizeof(wr));
                    wr.wr_id = ((uint64_t)bseq << 8) | ((uint64_t)phase << 4) | (uint64_t)tx_peer;
                    wr.sg_list = (len > 0) ? &sge : NULL;
                    wr.num_sge = (len > 0) ? 1 : 0;
                    wr.opcode = IBV_WR_RDMA_WRITE_WITH_IMM;
                    wr.send_flags = IBV_SEND_SIGNALED |
                                    ((len > 0 && len <= rp->max_inline_data) ? IBV_SEND_INLINE : 0);
                    wr.imm_data = htonl((uint32_t)((r->rank << 28) | (data_tag << 24) | (bseq & 0xFFFFFFu)));
                    wr.wr.rdma.remote_addr = rp->remote_big_rx_addr + rx_off + off;
                    wr.wr.rdma.rkey = rp->remote_big_rkey;

                    if (ibv_post_send(rp->qp, &wr, &bad) != 0) {
                        fprintf(stderr, "[rdma rank %d] big post_send failed (p%d rail=%d peer=%d len=%zu errno=%d)\n",
                                r->rank, dist, rail, tx_peer, len, errno);
                        err_flag = 1;
                        break;
                    }
                    tx_sig_pending[rail]++;
                }
                if (err_flag) break;

                /* 2. Wait for BOTH local TX ACK (remote HCA received all packets) AND RX IMM on all active rails */
                uint64_t spin_iters = 0;
                while (!err_flag) {
                    int all_ok = 1;
                    for (int rail = 0; rail < active_rails; rail++) {
                        if (rx_seen[rail][data_tag][bsidx] < 1) {
                            poll_rcq_rail(r, rail, rx_seen, rx_consumed, &err_flag);
                            if (rx_seen[rail][data_tag][bsidx] < 1) all_ok = 0;
                        }
                        if (tx_sig_pending[rail] > 0) {
                            poll_scq_rail(r, rail, &tx_sig_pending[rail], &err_flag);
                            if (tx_sig_pending[rail] > 0) all_ok = 0;
                        }
                    }
                    if (all_ok) break;
                    if (++spin_iters == 50000000ULL) {
                        fprintf(stderr, "[rdma rank %d] STUCK big-data p%d bseq=%u op=%u nbytes=%u bank=%u rx=(%u,%u) txp=(%d,%d)\n",
                                r->rank, dist, bseq, op, nbytes, bank,
                                (unsigned)rx_seen[0][data_tag][bsidx], (unsigned)rx_seen[1][data_tag][bsidx],
                                tx_sig_pending[0], tx_sig_pending[1]);
                        fflush(stderr);
                    }
                }
                if (err_flag) break;
                for (int rail = 0; rail < active_rails; rail++) {
                    rx_seen[rail][data_tag][bsidx]--;
                }

                /* 3. 1-hop 0-byte phase sync (~2 us) guarantees ALL 4 flows of Phase d drained before Phase d+1!
                 * Skipped on final phase (phase == 2): step 2 already drained both local TX SCQ ACK and RX IMM! */
                if (phase < 2) {
                    {
                        RailPeerQp *srp = &r->rails[0].peers[sync_peer];
                        struct ibv_send_wr swr, *sbad = NULL;
                        memset(&swr, 0, sizeof(swr));
                        swr.wr_id = ((uint64_t)bseq << 8) | 0x80ULL | (uint64_t)phase;
                        swr.sg_list = NULL;
                        swr.num_sge = 0;
                        swr.opcode = IBV_WR_RDMA_WRITE_WITH_IMM;
                        swr.send_flags = IBV_SEND_SIGNALED;
                        swr.imm_data = htonl((uint32_t)((r->rank << 28) | (sync_tag << 24) | (bseq & 0xFFFFFFu)));
                        swr.wr.rdma.remote_addr = srp->remote_big_rx_addr;
                        swr.wr.rdma.rkey = srp->remote_big_rkey;
                        if (ibv_post_send(srp->qp, &swr, &sbad) != 0) {
                            fprintf(stderr, "[rdma rank %d] big sync post_send failed (p%d peer=%d errno=%d)\n",
                                    r->rank, dist, sync_peer, errno);
                            err_flag = 1;
                            break;
                        }
                        tx_sig_pending[0]++;
                    }

                    spin_iters = 0;
                    while (!err_flag) {
                        if (rx_seen[0][sync_tag][bsidx] >= 1) break;
                        poll_rcq_rail(r, 0, rx_seen, rx_consumed, &err_flag);
                        if (rx_seen[0][sync_tag][bsidx] >= 1) break;
                        if (++spin_iters == 50000000ULL) {
                            fprintf(stderr, "[rdma rank %d] STUCK big-sync p%d bseq=%u op=%u rx=%u txp0=%d\n",
                                    r->rank, dist, bseq, op, (unsigned)rx_seen[0][sync_tag][bsidx], tx_sig_pending[0]);
                            fflush(stderr);
                        }
                    }
                    if (err_flag) break;
                    rx_seen[0][sync_tag][bsidx]--;
                }
            }

            if (err_flag) {
                fprintf(stderr, "[rdma rank %d] big bseq=%u op=%u nbytes=%u ERR=%d\n",
                        r->rank, bseq, op, nbytes, err_flag);
                fflush(stderr);
            }
            /* Single outer-shareable barrier: all NIC DMA writes + status visible before releasing big_ack_seq to GPU! */
            r->ctrl_host->big_status = (uint32_t)err_flag;
            ERGO_DMB_OSH();
            __atomic_store_n(&r->ctrl_host->big_ack_seq, bseq, __ATOMIC_RELEASE);
            replenish_rx_batched(r, rx_consumed, 8);
            last_active_ns = proxy_now_ns();
            idle_iters = 0;
            continue;
        }

        /* ---- Idle: no small or big collective pending ---- */
        if (backoff_on && ++idle_iters >= 1024u) {
            idle_iters = 0;
            const uint64_t idle_ns = proxy_now_ns() - last_active_ns;
            if (idle_ns > spin_ns) {
                struct timespec ts = {0, (idle_ns > deep_after_ns) ? 500000L : 50000L};
                nanosleep(&ts, NULL);
            }
        }
    }
    return NULL;
}

/* ==================== CUDA-Graph-Replayable Fused Kernels ==================== */

/*
 * Stage 1: Copy d_in -> UMA tx_buf[slot = (dev_seq+1) & 3] (4-slot ring avoids ANY race
 * between consecutive collectives!), increment ctrl->dev_seq on GPU, and ring proxy doorbell.
 * Fully CUDA-Graph replayable infinitely!
 */
__global__ void __launch_bounds__(256, 4) k_copy_and_ring_graph(
    const uint4 *__restrict__ src,
    uint8_t *__restrict__ uma_tx_dev,
    size_t tx_slot_stride,
    size_t n_vec4,
    ControlBlock *ctrl,
    uint32_t *d_gpu_sync,
    uint32_t op_kind,
    uint32_t nbytes
) {
    __shared__ uint32_t s_next_seq;
    if (threadIdx.x == 0) {
        uint32_t cur;
        asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(cur) : "l"(&d_gpu_sync[1]));
        s_next_seq = cur + 1u;
    }
    __syncthreads();
    const uint32_t next_seq = s_next_seq;
    const uint32_t slot = next_seq & (ERGO_SLOTS - 1u);
    uint4 *dst = reinterpret_cast<uint4 *>(uma_tx_dev + (size_t)slot * tx_slot_stride);

    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t stride = (size_t)gridDim.x * blockDim.x;
    #pragma unroll 2
    for (size_t i = idx; i < n_vec4; i += stride) {
        dst[i] = src[i];
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence_system();
        uint32_t prev = atomicAdd(&d_gpu_sync[2], 1u);
        if (prev + 1u == gridDim.x) {
            atomicExch(&d_gpu_sync[2], 0u);
            asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(&d_gpu_sync[1]), "r"(next_seq));
            ctrl->op_kind = op_kind;
            ctrl->nbytes = nbytes;
            ctrl->slot = slot;
            asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(&ctrl->req_seq), "r"(next_seq));
        }
    }
}

/*
 * Stage 1 (Non-Uniform BF16 ReduceScatter): Vectorized 16B (uint4) copy into UMA TX slot
 * and OP_REDUCESCATTER_NU proxy doorbell. 100% CUDA-Graph capturable & replayable infinitely.
 */
__global__ void __launch_bounds__(256, 4) k_copy_bf16_nu_and_ring_graph(
    const uint4 *__restrict__ src,
    uint8_t *__restrict__ uma_tx_dev,
    size_t tx_slot_stride,
    size_t n_vec4,
    ControlBlock *ctrl,
    uint32_t *d_gpu_sync,
    uint32_t nbytes,
    uint32_t nu_row_bytes,
    uint32_t nu_total_toks,
    uint32_t nu_slots
) {
    __shared__ uint32_t s_next_seq;
    if (threadIdx.x == 0) {
        uint32_t cur;
        asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(cur) : "l"(&d_gpu_sync[1]));
        s_next_seq = cur + 1u;
    }
    __syncthreads();
    const uint32_t next_seq = s_next_seq;
    const uint32_t slot = next_seq & (ERGO_SLOTS - 1u);
    uint4 *dst = reinterpret_cast<uint4 *>(uma_tx_dev + (size_t)slot * tx_slot_stride);

    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t stride = (size_t)gridDim.x * blockDim.x;
    #pragma unroll 2
    for (size_t i = idx; i < n_vec4; i += stride) {
        dst[i] = src[i];
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence_system();
        uint32_t prev = atomicAdd(&d_gpu_sync[2], 1u);
        if (prev + 1u == gridDim.x) {
            atomicExch(&d_gpu_sync[2], 0u);
            asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(&d_gpu_sync[1]), "r"(next_seq));
            ctrl->op_kind = OP_REDUCESCATTER_NU;
            ctrl->nbytes = nbytes;
            ctrl->slot = slot;
            ctrl->nu_row_bytes = nu_row_bytes;
            ctrl->nu_total_toks = nu_total_toks;
            ctrl->nu_slots = nu_slots;
            asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(&ctrl->req_seq), "r"(next_seq));
        }
    }
}

/*
 * 1-CTA Ring-Only BF16 AllReduce doorbell (for direct-UMA producer kernels such as wo / L0_down
 * that already wrote [count_bf16] BF16 into uma_tx_dev[next_slot]).
 * Issues ONE single __threadfence_system() (zero C2C fence storm) and rings OP_ALLREDUCE.
 * 100% CUDA-Graph capturable & replayable infinitely.
 */
__global__ void __launch_bounds__(32, 1) k_ring_only_allreduce_graph(
    ControlBlock *ctrl,
    uint32_t *d_gpu_sync,
    uint32_t nbytes
) {
    if (threadIdx.x == 0) {
        uint32_t cur;
        asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(cur) : "l"(&d_gpu_sync[1]));
        const uint32_t next_seq = cur + 1u;
        const uint32_t slot = next_seq & (ERGO_SLOTS - 1u);
        __threadfence_system();
        asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(&d_gpu_sync[1]), "r"(next_seq));
        ctrl->op_kind = OP_ALLREDUCE;
        ctrl->nbytes = nbytes;
        ctrl->slot = slot;
        asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(&ctrl->req_seq), "r"(next_seq));
    }
}

/*
 * 1-CTA Ring-Only Non-Uniform BF16 ReduceScatter doorbell (for direct-UMA producer kernels
 * that already wrote [total_toks * slots_per_tok, 8192] BF16 into uma_tx_dev[next_slot]).
 * Issues ONE single __threadfence_system() (zero C2C fence storm) and rings OP_REDUCESCATTER_NU.
 * 100% CUDA-Graph capturable & replayable infinitely.
 */
__global__ void __launch_bounds__(32, 1) k_ring_only_nu_graph(
    ControlBlock *ctrl,
    uint32_t *d_gpu_sync,
    uint32_t nbytes,
    uint32_t nu_row_bytes,
    uint32_t nu_total_toks,
    uint32_t nu_slots
) {
    if (threadIdx.x == 0) {
        uint32_t cur;
        asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(cur) : "l"(&d_gpu_sync[1]));
        const uint32_t next_seq = cur + 1u;
        const uint32_t slot = next_seq & (ERGO_SLOTS - 1u);
        __threadfence_system();
        asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(&d_gpu_sync[1]), "r"(next_seq));
        ctrl->op_kind = OP_REDUCESCATTER_NU;
        ctrl->nbytes = nbytes;
        ctrl->slot = slot;
        ctrl->nu_row_bytes = nu_row_bytes;
        ctrl->nu_total_toks = nu_total_toks;
        ctrl->nu_slots = nu_slots;
        asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(&ctrl->req_seq), "r"(next_seq));
    }
}

/*
 * 1-CTA Ring-Only AllGather doorbell (for direct-UMA producer kernels such as hstripe UP
 * writing xd[M, 8, 1024] FP16 + xs[M, 2048] BF16 or hstripe combine writing moe_out[M, 2048] BF16
 * into uma_tx_dev[next_slot]). Issues ONE single __threadfence_system() and rings OP_ALLGATHER.
 * 100% CUDA-Graph capturable & replayable infinitely.
 */
__global__ void __launch_bounds__(32, 1) k_ring_only_allgather_graph(
    ControlBlock *ctrl,
    uint32_t *d_gpu_sync,
    uint32_t nbytes
) {
    if (threadIdx.x == 0) {
        uint32_t cur;
        asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(cur) : "l"(&d_gpu_sync[1]));
        const uint32_t next_seq = cur + 1u;
        const uint32_t slot = next_seq & (ERGO_SLOTS - 1u);
        __threadfence_system();
        asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(&d_gpu_sync[1]), "r"(next_seq));
        ctrl->op_kind = OP_ALLGATHER;
        ctrl->nbytes = nbytes;
        ctrl->slot = slot;
        asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(&ctrl->req_seq), "r"(next_seq));
    }
}

/*
 * 1-CTA small/arbitrary-byte copy + ring doorbell (zero multi-CTA atomic barrier overhead!).
 * Handles non-16B-aligned payloads such as hstripe `sum_sq [M, 9]` F32 = 36..576 B with uint32
 * vectorization when 4B-aligned and byte fallback otherwise. 100% CUDA-Graph capturable & replayable.
 */
__global__ void __launch_bounds__(256, 4) k_copy_bytes_1cta_and_ring_graph(
    const uint8_t *__restrict__ src,
    uint8_t *__restrict__ uma_tx_dev,
    size_t tx_slot_stride,
    size_t nbytes,
    ControlBlock *ctrl,
    uint32_t *d_gpu_sync,
    uint32_t op_kind
) {
    __shared__ uint32_t s_next_seq;
    if (threadIdx.x == 0) {
        uint32_t cur;
        asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(cur) : "l"(&d_gpu_sync[1]));
        s_next_seq = cur + 1u;
    }
    __syncthreads();
    const uint32_t next_seq = s_next_seq;
    const uint32_t slot = next_seq & (ERGO_SLOTS - 1u);
    uint8_t *dst = uma_tx_dev + (size_t)slot * tx_slot_stride;

    if ((((uintptr_t)src & 3u) == 0u) && ((nbytes & 3u) == 0u)) {
        const size_t n_u32 = nbytes >> 2;
        const uint32_t *s32 = reinterpret_cast<const uint32_t *>(src);
        uint32_t *d32 = reinterpret_cast<uint32_t *>(dst);
        for (size_t i = threadIdx.x; i < n_u32; i += blockDim.x) {
            d32[i] = s32[i];
        }
    } else {
        for (size_t i = threadIdx.x; i < nbytes; i += blockDim.x) {
            dst[i] = src[i];
        }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence_system();
        asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(&d_gpu_sync[1]), "r"(next_seq));
        ctrl->op_kind = op_kind;
        ctrl->nbytes = (uint32_t)nbytes;
        ctrl->slot = slot;
        asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(&ctrl->req_seq), "r"(next_seq));
    }
}

static __device__ __forceinline__ uint32_t ld_sys_u32(const uint32_t *ptr) {
    uint32_t v;
    asm volatile("ld.relaxed.sys.global.u32 %0, [%1];" : "=r"(v) : "l"(ptr));
    return v;
}

/* Block-0-only UMA host polling: ONLY blockIdx.x==0 && threadIdx.x==0 polls ctrl->ack_seq over host bus;
 * follower CTAs spin on GPU-L2 d_gpu_sync[0] (zero host coherent bus traffic!). */
static __device__ __forceinline__ uint32_t gpu_wait_decode_ack(
    const ControlBlock *ctrl,
    uint32_t *d_gpu_sync,
    uint32_t &s_slot
) {
    if (threadIdx.x == 0) {
        uint32_t target;
        asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(target) : "l"(&d_gpu_sync[1]));
        s_slot = target & (ERGO_SLOTS - 1u);
        if (blockIdx.x == 0) {
            uint32_t ack;
            while (true) {
                asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(ack) : "l"(&ctrl->ack_seq));
                if ((int32_t)(ack - target) >= 0) break;
                __nanosleep(4);
            }
            asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(&d_gpu_sync[0]), "r"(ack));
        } else {
            while (true) {
                uint32_t ack;
                asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(ack) : "l"(&d_gpu_sync[0]));
                if ((int32_t)(ack - target) >= 0) break;
                __nanosleep(4);
            }
        }
        asm volatile("fence.acq_rel.sys;" ::: "memory");
    }
    __syncthreads();
    return s_slot;
}

/* Paced full-window L2 weight prefetch tuning:
 * Up to 16 follower CTAs (f_bid < 16) stream 128B prefetch.global.L2 lines on warp 0
 * with configurable __nanosleep(ERGO_L2_PF_SLEEP_NS) (default 256 ns: 16*32*128B / 256ns = 256 GB/s
 * ceiling) so NIC DMA is never starved while prefetching 4-16 MiB across 18-73 us RDMA waits. */
static constexpr uint32_t ERGO_L2_PF_MAX_FOLLOWERS = 16u;

static inline uint32_t decode_l2_pf_sleep_ns() {
    static int cached = -1;
    if (cached < 0) {
        const char *env = getenv("ERGO_L2_PF_SLEEP_NS");
        if (env && env[0] != '\0') {
            int v = atoi(env);
            if (v < 0) v = 0;
            if (v > 4096) v = 4096;
            cached = v;
        } else {
            cached = 256;
        }
    }
    return (uint32_t)cached;
}

/* Block-0-only UMA host polling with optional dual-region paced L2 prefetch on up to 16 follower CTAs
 * during RDMA wait. Exits immediately once d_gpu_sync[0] >= target. */
static __device__ __forceinline__ uint32_t gpu_wait_decode_ack_prefetch(
    const ControlBlock *ctrl,
    uint32_t *d_gpu_sync,
    const void *pf_ptr1,
    size_t pf_bytes1,
    const void *pf_ptr2,
    size_t pf_bytes2,
    uint32_t pf_sleep_ns,
    uint32_t &s_slot
) {
    const size_t n_lines1 = (pf_ptr1 != nullptr && pf_bytes1 > 0) ? ((pf_bytes1 + 127u) >> 7) : 0u;
    const size_t n_lines2 = (pf_ptr2 != nullptr && pf_bytes2 > 0) ? ((pf_bytes2 + 127u) >> 7) : 0u;
    const size_t total_lines = n_lines1 + n_lines2;
    const uint32_t f_bid = blockIdx.x - 1u;

    if (blockIdx.x == 0) {
        if (threadIdx.x == 0) {
            uint32_t target;
            asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(target) : "l"(&d_gpu_sync[1]));
            s_slot = target & (ERGO_SLOTS - 1u);
            uint32_t ack;
            while (true) {
                asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(ack) : "l"(&ctrl->ack_seq));
                if ((int32_t)(ack - target) >= 0) break;
                __nanosleep(4);
            }
            asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(&d_gpu_sync[0]), "r"(ack));
            asm volatile("fence.acq_rel.sys;" ::: "memory");
        }
    } else if (total_lines > 0 && f_bid < ERGO_L2_PF_MAX_FOLLOWERS) {
        if (threadIdx.x < 32) {
            uint32_t target = 0u;
            if (threadIdx.x == 0) {
                asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(target) : "l"(&d_gpu_sync[1]));
                s_slot = target & (ERGO_SLOTS - 1u);
            }
            const uint8_t *base1 = reinterpret_cast<const uint8_t *>(pf_ptr1);
            const uint8_t *base2 = reinterpret_cast<const uint8_t *>(pf_ptr2);
            const uint32_t avail_f = gridDim.x - 1u;
            const size_t f_grid = (size_t)((avail_f < ERGO_L2_PF_MAX_FOLLOWERS) ? avail_f : ERGO_L2_PF_MAX_FOLLOWERS);
            size_t line = (size_t)f_bid * 32u + (size_t)threadIdx.x;
            const size_t line_stride = f_grid * 32u;

            while (true) {
                int done = 0;
                if (threadIdx.x == 0) {
                    uint32_t ack;
                    asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(ack) : "l"(&d_gpu_sync[0]));
                    done = ((int32_t)(ack - target) >= 0) ? 1 : 0;
                }
                done = __shfl_sync(0xffffffffu, done, 0);
                if (done) break;

                int has_line = (line < total_lines) ? 1 : 0;
                int any_more = __any_sync(0xffffffffu, has_line);
                if (has_line) {
                    const uint8_t *p = (line < n_lines1)
                        ? (base1 + (line << 7))
                        : (base2 + ((line - n_lines1) << 7));
                    asm volatile("prefetch.global.L2 [%0];" :: "l"(p));
                    line += line_stride;
                }
                if (any_more) {
                    if (pf_sleep_ns > 0u) __nanosleep(pf_sleep_ns);
                } else {
                    __nanosleep(4);
                }
            }
            if (threadIdx.x == 0) {
                asm volatile("fence.acq_rel.sys;" ::: "memory");
            }
        }
    } else {
        if (threadIdx.x == 0) {
            uint32_t target;
            asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(target) : "l"(&d_gpu_sync[1]));
            s_slot = target & (ERGO_SLOTS - 1u);
            while (true) {
                uint32_t ack;
                asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(ack) : "l"(&d_gpu_sync[0]));
                if ((int32_t)(ack - target) >= 0) break;
                __nanosleep(4);
            }
            asm volatile("fence.acq_rel.sys;" ::: "memory");
        }
    }
    __syncthreads();
    return s_slot;
}

/* Shared deterministic 100% bit-exact 4-way BF16 reduce body: (((r0 + r1) + r2) + r3) in FP32 -> BF16 (rn) */
static __device__ __forceinline__ void bf16_reduce4_vec_body(
    const uint8_t *uma_tx_dev,
    size_t tx_slot_stride,
    const uint8_t *uma_rx_dev,
    size_t rx_slot_stride,
    uint32_t slot,
    int rank,
    size_t self_tx_byte_off,
    __nv_bfloat162 *__restrict__ out,
    size_t n_pairs
) {
    const uint8_t *tx_base = uma_tx_dev + (size_t)slot * tx_slot_stride + self_tx_byte_off;
    const uint8_t *rx_base = uma_rx_dev + (size_t)slot * ERGO_MAX_WORLD * rx_slot_stride;
    const uint8_t *b0 = (rank == 0) ? tx_base : (rx_base + 0 * rx_slot_stride);
    const uint8_t *b1 = (rank == 1) ? tx_base : (rx_base + 1 * rx_slot_stride);
    const uint8_t *b2 = (rank == 2) ? tx_base : (rx_base + 2 * rx_slot_stride);
    const uint8_t *b3 = (rank == 3) ? tx_base : (rx_base + 3 * rx_slot_stride);

    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t stride = (size_t)gridDim.x * blockDim.x;
    if ((n_pairs & 3u) == 0u) {
        const size_t n4 = n_pairs >> 2;
        const uint4 *v0 = reinterpret_cast<const uint4 *>(b0);
        const uint4 *v1 = reinterpret_cast<const uint4 *>(b1);
        const uint4 *v2 = reinterpret_cast<const uint4 *>(b2);
        const uint4 *v3 = reinterpret_cast<const uint4 *>(b3);
        uint4 *vo = reinterpret_cast<uint4 *>(out);
        for (size_t i = idx; i < n4; i += stride) {
            const uint4 r0 = __ldcg(v0 + i);
            const uint4 r1 = __ldcg(v1 + i);
            const uint4 r2 = __ldcg(v2 + i);
            const uint4 r3 = __ldcg(v3 + i);
            uint4 res;
            const __nv_bfloat162 *p0 = reinterpret_cast<const __nv_bfloat162 *>(&r0);
            const __nv_bfloat162 *p1 = reinterpret_cast<const __nv_bfloat162 *>(&r1);
            const __nv_bfloat162 *p2 = reinterpret_cast<const __nv_bfloat162 *>(&r2);
            const __nv_bfloat162 *p3 = reinterpret_cast<const __nv_bfloat162 *>(&r3);
            __nv_bfloat162 *po = reinterpret_cast<__nv_bfloat162 *>(&res);
            #pragma unroll
            for (int k = 0; k < 4; k++) {
                const float2 a = __bfloat1622float2(p0[k]);
                const float2 b = __bfloat1622float2(p1[k]);
                const float2 c = __bfloat1622float2(p2[k]);
                const float2 d = __bfloat1622float2(p3[k]);
                const float sx = __fadd_rn(__fadd_rn(__fadd_rn(a.x, b.x), c.x), d.x);
                const float sy = __fadd_rn(__fadd_rn(__fadd_rn(a.y, b.y), c.y), d.y);
                po[k] = __floats2bfloat162_rn(sx, sy);
            }
            vo[i] = res;
        }
    } else {
        const uint32_t *u0 = reinterpret_cast<const uint32_t *>(b0);
        const uint32_t *u1 = reinterpret_cast<const uint32_t *>(b1);
        const uint32_t *u2 = reinterpret_cast<const uint32_t *>(b2);
        const uint32_t *u3 = reinterpret_cast<const uint32_t *>(b3);
        for (size_t i = idx; i < n_pairs; i += stride) {
            const uint32_t r0 = __ldcg(u0 + i);
            const uint32_t r1 = __ldcg(u1 + i);
            const uint32_t r2 = __ldcg(u2 + i);
            const uint32_t r3 = __ldcg(u3 + i);
            const float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&r0));
            const float2 b = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&r1));
            const float2 c = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&r2));
            const float2 d = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(&r3));
            const float sx = __fadd_rn(__fadd_rn(__fadd_rn(a.x, b.x), c.x), d.x);
            const float sy = __fadd_rn(__fadd_rn(__fadd_rn(a.y, b.y), c.y), d.y);
            out[i] = __floats2bfloat162_rn(sx, sy);
        }
    }
}

/* Fused wait + 4-way reduce: Block-0-only host polling + coherent-UMA loads (deterministic (((r0+r1)+r2)+r3)) */
__global__ void __launch_bounds__(256, 4) k_reduce4_bf16_graph(
    const ControlBlock *ctrl,
    uint32_t *d_gpu_sync,
    const uint8_t *__restrict__ uma_tx_dev,
    size_t tx_slot_stride,
    const uint8_t *__restrict__ uma_rx_dev,
    size_t rx_slot_stride,
    int rank,
    size_t self_tx_byte_off,
    __nv_bfloat162 *__restrict__ out,
    size_t n_pairs
) {
    __shared__ uint32_t s_slot;
    const uint32_t slot = gpu_wait_decode_ack(ctrl, d_gpu_sync, s_slot);
    if (n_pairs == 0) return;
    bf16_reduce4_vec_body(
        uma_tx_dev, tx_slot_stride, uma_rx_dev, rx_slot_stride,
        slot, rank, self_tx_byte_off, out, n_pairs);
}

/* Fused Block-0 wait + paced dual-region L2 weight prefetch on follower CTAs + 100% bit-exact 4-way BF16 reduce.
 * Supports non-uniform ReduceScatter (including n_pairs == 0 wait-only ranks) and AllReduce+prefetch. */
__global__ void __launch_bounds__(256, 4) k_wait_reduce_bf16_nu_graph(
    const ControlBlock *ctrl,
    uint32_t *d_gpu_sync,
    const uint8_t *__restrict__ uma_tx_dev,
    size_t tx_slot_stride,
    const uint8_t *__restrict__ uma_rx_dev,
    size_t rx_slot_stride,
    int rank,
    size_t self_tx_byte_off,
    __nv_bfloat162 *__restrict__ out,
    size_t n_pairs,
    const void *pf_ptr1,
    size_t pf_bytes1,
    const void *pf_ptr2,
    size_t pf_bytes2,
    uint32_t pf_sleep_ns
) {
    __shared__ uint32_t s_slot;
    const uint32_t slot = gpu_wait_decode_ack_prefetch(
        ctrl, d_gpu_sync, pf_ptr1, pf_bytes1, pf_ptr2, pf_bytes2, pf_sleep_ns, s_slot);
    if (n_pairs == 0) return;
    bf16_reduce4_vec_body(
        uma_tx_dev, tx_slot_stride, uma_rx_dev, rx_slot_stride,
        slot, rank, self_tx_byte_off, out, n_pairs);
}

/* Fused wait + 4-way AllGather: Block-0-only host polling + plain coherent-UMA loads */
__global__ void __launch_bounds__(256, 4) k_gather4_u4_graph(
    const ControlBlock *ctrl,
    uint32_t *d_gpu_sync,
    const uint8_t *__restrict__ uma_tx_dev,
    size_t tx_slot_stride,
    const uint8_t *__restrict__ uma_rx_dev,
    size_t rx_slot_stride,
    int rank,
    uint4 *__restrict__ out,
    size_t shard_vec4
) {
    __shared__ uint32_t s_slot;
    const uint32_t slot = gpu_wait_decode_ack(ctrl, d_gpu_sync, s_slot);
    const uint8_t *tx_base = uma_tx_dev + (size_t)slot * tx_slot_stride;
    const uint8_t *rx_base = uma_rx_dev + (size_t)slot * ERGO_MAX_WORLD * rx_slot_stride;
    const uint4 *p0 = reinterpret_cast<const uint4 *>(rank == 0 ? tx_base : (rx_base + 0 * rx_slot_stride));
    const uint4 *p1 = reinterpret_cast<const uint4 *>(rank == 1 ? tx_base : (rx_base + 1 * rx_slot_stride));
    const uint4 *p2 = reinterpret_cast<const uint4 *>(rank == 2 ? tx_base : (rx_base + 2 * rx_slot_stride));
    const uint4 *p3 = reinterpret_cast<const uint4 *>(rank == 3 ? tx_base : (rx_base + 3 * rx_slot_stride));

    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = idx; i < shard_vec4; i += stride) {
        out[0 * shard_vec4 + i] = __ldcg(p0 + i);
        out[1 * shard_vec4 + i] = __ldcg(p1 + i);
        out[2 * shard_vec4 + i] = __ldcg(p2 + i);
        out[3 * shard_vec4 + i] = __ldcg(p3 + i);
    }
}

/* Fused Block-0 wait + paced dual-region L2 weight prefetch on up to 16 follower CTAs + 4-way AllGather */
__global__ void __launch_bounds__(256, 4) k_gather4_u4_graph_pf(
    const ControlBlock *ctrl,
    uint32_t *d_gpu_sync,
    const uint8_t *__restrict__ uma_tx_dev,
    size_t tx_slot_stride,
    const uint8_t *__restrict__ uma_rx_dev,
    size_t rx_slot_stride,
    int rank,
    uint4 *__restrict__ out,
    size_t shard_vec4,
    const void *pf_ptr1,
    size_t pf_bytes1,
    const void *pf_ptr2,
    size_t pf_bytes2,
    uint32_t pf_sleep_ns
) {
    __shared__ uint32_t s_slot;
    const uint32_t slot = gpu_wait_decode_ack_prefetch(
        ctrl, d_gpu_sync, pf_ptr1, pf_bytes1, pf_ptr2, pf_bytes2, pf_sleep_ns, s_slot);
    const uint8_t *tx_base = uma_tx_dev + (size_t)slot * tx_slot_stride;
    const uint8_t *rx_base = uma_rx_dev + (size_t)slot * ERGO_MAX_WORLD * rx_slot_stride;
    const uint4 *p0 = reinterpret_cast<const uint4 *>(rank == 0 ? tx_base : (rx_base + 0 * rx_slot_stride));
    const uint4 *p1 = reinterpret_cast<const uint4 *>(rank == 1 ? tx_base : (rx_base + 1 * rx_slot_stride));
    const uint4 *p2 = reinterpret_cast<const uint4 *>(rank == 2 ? tx_base : (rx_base + 2 * rx_slot_stride));
    const uint4 *p3 = reinterpret_cast<const uint4 *>(rank == 3 ? tx_base : (rx_base + 3 * rx_slot_stride));

    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = idx; i < shard_vec4; i += stride) {
        out[0 * shard_vec4 + i] = __ldcg(p0 + i);
        out[1 * shard_vec4 + i] = __ldcg(p1 + i);
        out[2 * shard_vec4 + i] = __ldcg(p2 + i);
        out[3 * shard_vec4 + i] = __ldcg(p3 + i);
    }
}

/* Fused Block-0 wait + optional paced dual-region L2 prefetch + arbitrary-byte 4-way AllGather
 * (supports non-16B-aligned small payloads like sum_sq [M, 9] F32 = 36..576 B). */
__global__ void __launch_bounds__(256, 4) k_gather4_bytes_graph_pf(
    const ControlBlock *ctrl,
    uint32_t *d_gpu_sync,
    const uint8_t *__restrict__ uma_tx_dev,
    size_t tx_slot_stride,
    const uint8_t *__restrict__ uma_rx_dev,
    size_t rx_slot_stride,
    int rank,
    uint8_t *__restrict__ out,
    size_t shard_bytes,
    const void *pf_ptr1,
    size_t pf_bytes1,
    const void *pf_ptr2,
    size_t pf_bytes2,
    uint32_t pf_sleep_ns
) {
    __shared__ uint32_t s_slot;
    const uint32_t slot = (pf_bytes1 > 0 || pf_bytes2 > 0)
        ? gpu_wait_decode_ack_prefetch(ctrl, d_gpu_sync, pf_ptr1, pf_bytes1, pf_ptr2, pf_bytes2, pf_sleep_ns, s_slot)
        : gpu_wait_decode_ack(ctrl, d_gpu_sync, s_slot);
    const uint8_t *tx_base = uma_tx_dev + (size_t)slot * tx_slot_stride;
    const uint8_t *rx_base = uma_rx_dev + (size_t)slot * ERGO_MAX_WORLD * rx_slot_stride;
    const uint8_t *p0 = (rank == 0) ? tx_base : (rx_base + 0 * rx_slot_stride);
    const uint8_t *p1 = (rank == 1) ? tx_base : (rx_base + 1 * rx_slot_stride);
    const uint8_t *p2 = (rank == 2) ? tx_base : (rx_base + 2 * rx_slot_stride);
    const uint8_t *p3 = (rank == 3) ? tx_base : (rx_base + 3 * rx_slot_stride);

    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t stride = (size_t)gridDim.x * blockDim.x;
    if ((((uintptr_t)out & 3u) == 0u) && ((shard_bytes & 3u) == 0u)) {
        const size_t n_u32 = shard_bytes >> 2;
        const uint32_t *v0 = reinterpret_cast<const uint32_t *>(p0);
        const uint32_t *v1 = reinterpret_cast<const uint32_t *>(p1);
        const uint32_t *v2 = reinterpret_cast<const uint32_t *>(p2);
        const uint32_t *v3 = reinterpret_cast<const uint32_t *>(p3);
        uint32_t *vo = reinterpret_cast<uint32_t *>(out);
        for (size_t i = idx; i < n_u32; i += stride) {
            vo[0 * n_u32 + i] = __ldcg(v0 + i);
            vo[1 * n_u32 + i] = __ldcg(v1 + i);
            vo[2 * n_u32 + i] = __ldcg(v2 + i);
            vo[3 * n_u32 + i] = __ldcg(v3 + i);
        }
    } else {
        for (size_t i = idx; i < shard_bytes; i += stride) {
            out[0 * shard_bytes + i] = __ldcg(p0 + i);
            out[1 * shard_bytes + i] = __ldcg(p1 + i);
            out[2 * shard_bytes + i] = __ldcg(p2 + i);
            out[3 * shard_bytes + i] = __ldcg(p3 + i);
        }
    }
}

static int probe_big_memops(ergo_rdma_t *r, unsigned int wait_flags) {
    cudaStream_t s = NULL;
    if (cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking) != cudaSuccess) {
        cudaGetLastError();
        return 0;
    }
    const uint32_t magic = 0x5A5A0001u;
    CUdeviceptr w = (CUdeviceptr)(uintptr_t)&r->ctrl_dev->big_probe_word;
    __atomic_store_n(&r->ctrl_host->big_probe_word, 0u, __ATOMIC_RELEASE);

    CUstreamBatchMemOpParams batch[1];
    memset(batch, 0, sizeof(batch));
    batch[0].writeValue.operation = CU_STREAM_MEM_OP_WRITE_VALUE_32;
    batch[0].writeValue.address = w;
    batch[0].writeValue.value = magic;
    batch[0].writeValue.flags = CU_STREAM_WRITE_VALUE_DEFAULT;

    int ok = (cuStreamWriteValue32((CUstream)s, w, magic - 1u, CU_STREAM_WRITE_VALUE_DEFAULT) == CUDA_SUCCESS) &&
             (cuStreamBatchMemOp((CUstream)s, 1u, batch, 0u) == CUDA_SUCCESS) &&
             (cuStreamWaitValue32((CUstream)s, w, magic, CU_STREAM_WAIT_VALUE_GEQ | wait_flags) == CUDA_SUCCESS) &&
             (cudaStreamSynchronize(s) == cudaSuccess) &&
             (__atomic_load_n(&r->ctrl_host->big_probe_word, __ATOMIC_ACQUIRE) == magic);
    cudaGetLastError();
    cudaStreamDestroy(s);
    __atomic_store_n(&r->ctrl_host->big_probe_word, 0u, __ATOMIC_RELEASE);
    return ok;
}

int ergo_rdma_init(const ergo_rdma_cfg_t *cfg, ergo_rdma_t **out, char *err, size_t err_cap) {
    if (!cfg || !out || cfg->world_size != 4 || cfg->num_rails < 1 || cfg->num_rails > 2) {
        set_err(err, err_cap, "invalid rdma_cfg (world_size must be 4, num_rails 1..2)");
        return -1;
    }
    ergo_rdma_t *r = (ergo_rdma_t *)calloc(1, sizeof(ergo_rdma_t));
    if (!r) return -1;
    r->rank = cfg->rank;
    r->world_size = cfg->world_size;
    r->num_rails = cfg->num_rails;
    r->max_bytes = cfg->max_bytes;
    r->rx_slot_stride = align_up(cfg->max_bytes, 4096);
    r->tx_max_bytes = (cfg->max_bytes >= (size_t)ERGO_RDMA_MIN_TX_SLOT_BYTES)
                    ? cfg->max_bytes
                    : (size_t)ERGO_RDMA_MIN_TX_SLOT_BYTES;
    r->tx_slot_stride = align_up(r->tx_max_bytes, 4096);
    r->traffic_class = cfg->traffic_class;
    r->sl = cfg->sl;
    r->timeout_ms = cfg->timeout_ms > 0 ? cfg->timeout_ms : 10000;
    r->stop_flag.store(0);

    r->uma_bytes = (size_t)ERGO_SLOTS * r->tx_slot_stride +
                   (size_t)ERGO_SLOTS * ERGO_MAX_WORLD * r->rx_slot_stride;
    if (cudaHostAlloc((void **)&r->uma_host, r->uma_bytes, cudaHostAllocMapped) != cudaSuccess ||
        cudaHostGetDevicePointer((void **)&r->uma_dev, r->uma_host, 0) != cudaSuccess) {
        set_err(err, err_cap, "cudaHostAllocMapped(%zu) failed", r->uma_bytes);
        free(r);
        return -1;
    }
    r->uma_rx_dev = r->uma_dev + (size_t)ERGO_SLOTS * r->tx_slot_stride;
#ifdef MADV_HUGEPAGE
    (void)madvise(r->uma_host, r->uma_bytes, MADV_HUGEPAGE);
#endif
    memset(r->uma_host, 0, r->uma_bytes);

    r->big_bytes = ERGO_RDMA_BIG_AG_TX_OFFSET + ERGO_RDMA_BIG_AG_TX_TOTAL_BYTES;
    if (cudaHostAlloc((void **)&r->big_host, r->big_bytes, cudaHostAllocMapped) != cudaSuccess ||
        cudaHostGetDevicePointer((void **)&r->big_dev, r->big_host, 0) != cudaSuccess) {
        set_err(err, err_cap, "cudaHostAllocMapped(big %zu) failed", r->big_bytes);
        cudaFreeHost(r->uma_host);
        free(r);
        return -1;
    }
#ifdef MADV_HUGEPAGE
    (void)madvise(r->big_host, r->big_bytes, MADV_HUGEPAGE);
#endif
    memset(r->big_host, 0, r->big_bytes);

    if (cudaHostAlloc((void **)&r->ctrl_host, 4096, cudaHostAllocMapped) != cudaSuccess ||
        cudaHostGetDevicePointer((void **)&r->ctrl_dev, r->ctrl_host, 0) != cudaSuccess) {
        set_err(err, err_cap, "cudaHostAllocMapped(ctrl) failed");
        cudaFreeHost(r->big_host);
        cudaFreeHost(r->uma_host);
        free(r);
        return -1;
    }
    memset(r->ctrl_host, 0, 4096);
    r->ctrl_host->big_wait_slot_val[0] = 0u;
    r->ctrl_host->big_wait_slot_val[1] = 1u;
    __sync_synchronize();

    if (cudaMalloc((void **)&r->d_gpu_ack_seq, 64) != cudaSuccess ||
        cudaMemset(r->d_gpu_ack_seq, 0, 64) != cudaSuccess) {
        set_err(err, err_cap, "cudaMalloc(d_gpu_ack_seq) failed");
        if (r->d_gpu_ack_seq) cudaFree(r->d_gpu_ack_seq);
        cudaFreeHost(r->ctrl_host);
        cudaFreeHost(r->big_host);
        cudaFreeHost(r->uma_host);
        free(r);
        return -1;
    }

    /* Probe 0-SM GPU Command Processor stream mem-ops (cuStreamBatchMemOp + cuStreamWaitValue32) */
    {
        int dev = 0;
        CUdevice cudev = 0;
        int can_flush = 0;
        r->wait_flush_flag = 0u;
        if (cudaGetDevice(&dev) == cudaSuccess &&
            cuDeviceGet(&cudev, dev) == CUDA_SUCCESS &&
            cuDeviceGetAttribute(&can_flush, CU_DEVICE_ATTRIBUTE_CAN_FLUSH_REMOTE_WRITES, cudev) == CUDA_SUCCESS &&
            can_flush) {
            r->wait_flush_flag = CU_STREAM_WAIT_VALUE_FLUSH;
        }
        int ok = probe_big_memops(r, r->wait_flush_flag);
        if (!ok && r->wait_flush_flag) {
            /* FLUSH advertised but refused on mapped host memory: fall back to plain GEQ */
            r->wait_flush_flag = 0u;
            ok = probe_big_memops(r, 0u);
        }
        r->use_stream_memops = ok ? 1 : 0;
        if (r->rank == 0) {
            fprintf(stderr, "[ergo-rdma] big_memops=%d wait_flush=%d\n", r->use_stream_memops, r->wait_flush_flag ? 1 : 0);
            fflush(stderr);
        }
    }

    int num_devs = 0;
    struct ibv_device **dev_list = ibv_get_device_list(&num_devs);
    if (!dev_list || num_devs == 0) { set_err(err, err_cap, "no InfiniBand/RoCE devices found"); return -1; }

    BootBlob local_blob;
    memset(&local_blob, 0, sizeof(local_blob));
    local_blob.rank = r->rank;
    local_blob.uma_addr = (uint64_t)(uintptr_t)(r->uma_host + (size_t)ERGO_SLOTS * r->tx_slot_stride);
    local_blob.slot_stride = (uint64_t)r->rx_slot_stride;
    local_blob.big_rx_addr = (uint64_t)(uintptr_t)(r->big_host + ERGO_RDMA_BIG_TX_TOTAL_BYTES);

    for (int rail = 0; rail < r->num_rails; rail++) {
        RailCtx *rc = &r->rails[rail];
        snprintf(rc->hca_name, sizeof(rc->hca_name), "%s", cfg->hca_names[rail]);
        struct ibv_device *found = NULL;
        for (int i = 0; i < num_devs; i++) {
            if (strcmp(ibv_get_device_name(dev_list[i]), rc->hca_name) == 0) { found = dev_list[i]; break; }
        }
        if (!found) { set_err(err, err_cap, "HCA %s not found", rc->hca_name); ibv_free_device_list(dev_list); return -1; }
        rc->ctx = ibv_open_device(found);
        rc->pd = ibv_alloc_pd(rc->ctx);
        rc->scq = ibv_create_cq(rc->ctx, ERGO_CQ_DEPTH, NULL, NULL, 0);
        rc->rcq = ibv_create_cq(rc->ctx, ERGO_CQ_DEPTH, NULL, NULL, 0);
        rc->mr = ibv_reg_mr(rc->pd, r->uma_host, r->uma_bytes,
                            IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE | IBV_ACCESS_REMOTE_READ);
        rc->big_mr = ibv_reg_mr(rc->pd, r->big_host, r->big_bytes,
                                IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE | IBV_ACCESS_REMOTE_READ);
        if (!rc->mr || !rc->big_mr) { set_err(err, err_cap, "ibv_reg_mr failed"); ibv_free_device_list(dev_list); return -1; }
        local_blob.rkey[rail] = rc->mr->rkey;
        local_blob.big_rkey[rail] = rc->big_mr->rkey;

        struct ibv_port_attr pattr;
        ibv_query_port(rc->ctx, 1, &pattr);
        rc->lid = pattr.lid;
        rc->mtu = pattr.active_mtu;
        if (find_ipv4_rocev2_gid(rc->hca_name, cfg->rail_subnets[rail], &rc->gid_index) != 0) {
            set_err(err, err_cap, "no IPv4 RoCEv2 GID matching %s on %s", cfg->rail_subnets[rail], rc->hca_name);
            ibv_free_device_list(dev_list);
            return -1;
        }
        ibv_query_gid(rc->ctx, 1, rc->gid_index, &rc->local_gid);

        uint32_t req_inline = 256u;
        {
            const char *inl_env = getenv("ERGO_RDMA_MAX_INLINE");
            if (inl_env && inl_env[0] != '\0') {
                int v = atoi(inl_env);
                if (v < 0) v = 0;
                if (v > 896) v = 896;
                req_inline = (uint32_t)v;
            }
        }
        rc->max_inline_data = req_inline;
        for (int p = 0; p < r->world_size; p++) {
            if (p == r->rank) continue;
            struct ibv_qp_init_attr qia;
            memset(&qia, 0, sizeof(qia));
            qia.send_cq = rc->scq;
            qia.recv_cq = rc->rcq;
            qia.qp_type = IBV_QPT_RC;
            qia.cap.max_send_wr = ERGO_SQ_DEPTH;
            qia.cap.max_recv_wr = ERGO_RQ_DEPTH;
            qia.cap.max_send_sge = 1;
            qia.cap.max_recv_sge = 1;
            qia.cap.max_inline_data = req_inline;
            struct ibv_qp *qp = ibv_create_qp(rc->pd, &qia);
            if (!qp && req_inline > 256u) {
                qia.cap.max_inline_data = 256u;
                qp = ibv_create_qp(rc->pd, &qia);
            }
            if (!qp && qia.cap.max_inline_data > 0u) {
                qia.cap.max_inline_data = 0u;
                qp = ibv_create_qp(rc->pd, &qia);
            }
            if (!qp) { set_err(err, err_cap, "ibv_create_qp failed"); return -1; }
            uint32_t granted_inline = (qia.cap.max_inline_data < req_inline) ? qia.cap.max_inline_data : req_inline;
            rc->peers[p].max_inline_data = granted_inline;
            if (granted_inline < rc->max_inline_data) {
                rc->max_inline_data = granted_inline;
            }
            rc->peers[p].qp = qp;

            struct ibv_qp_attr init_attr;
            memset(&init_attr, 0, sizeof(init_attr));
            init_attr.qp_state = IBV_QPS_INIT;
            init_attr.pkey_index = 0;
            init_attr.port_num = 1;
            init_attr.qp_access_flags = IBV_ACCESS_LOCAL_WRITE | IBV_ACCESS_REMOTE_WRITE | IBV_ACCESS_REMOTE_READ;
            if (ibv_modify_qp(qp, &init_attr, IBV_QP_STATE | IBV_QP_PKEY_INDEX | IBV_QP_PORT | IBV_QP_ACCESS_FLAGS) != 0) {
                set_err(err, err_cap, "modify_qp INIT failed");
                return -1;
            }
            QpInfo *qi = &local_blob.qps[rail][p];
            qi->qpn = qp->qp_num;
            qi->lid = rc->lid;
            qi->mtu = (uint16_t)rc->mtu;
            memcpy(qi->gid, rc->local_gid.raw, 16);
        }
    }
    ibv_free_device_list(dev_list);

    BootBlob all_blobs[ERGO_MAX_WORLD];
    if (bootstrap_exchange(cfg, &local_blob, all_blobs, err, err_cap) != 0) return -1;

    for (int rail = 0; rail < r->num_rails; rail++) {
        RailCtx *rc = &r->rails[rail];
        for (int p = 0; p < r->world_size; p++) {
            if (p == r->rank) continue;
            const BootBlob *pb = &all_blobs[p];
            const QpInfo *pq = &pb->qps[rail][r->rank];
            rc->peers[p].remote_rkey = pb->rkey[rail];
            rc->peers[p].remote_rx_addr = pb->uma_addr;
            rc->peers[p].remote_big_rkey = pb->big_rkey[rail];
            rc->peers[p].remote_big_rx_addr = pb->big_rx_addr;

            struct ibv_qp_attr rtr;
            memset(&rtr, 0, sizeof(rtr));
            rtr.qp_state = IBV_QPS_RTR;
            rtr.path_mtu = (enum ibv_mtu)(pq->mtu < (uint16_t)rc->mtu ? pq->mtu : (uint16_t)rc->mtu);
            rtr.dest_qp_num = pq->qpn;
            rtr.rq_psn = 0;
            rtr.max_dest_rd_atomic = 1;
            rtr.min_rnr_timer = 12;
            rtr.ah_attr.is_global = 1;
            rtr.ah_attr.dlid = pq->lid;
            rtr.ah_attr.port_num = 1;
            rtr.ah_attr.sl = r->sl;
            memcpy(rtr.ah_attr.grh.dgid.raw, pq->gid, 16);
            rtr.ah_attr.grh.sgid_index = (uint8_t)rc->gid_index;
            rtr.ah_attr.grh.hop_limit = 64;
            rtr.ah_attr.grh.traffic_class = r->traffic_class;

            if (ibv_modify_qp(rc->peers[p].qp, &rtr,
                              IBV_QP_STATE | IBV_QP_AV | IBV_QP_PATH_MTU | IBV_QP_DEST_QPN |
                              IBV_QP_RQ_PSN | IBV_QP_MAX_DEST_RD_ATOMIC | IBV_QP_MIN_RNR_TIMER) != 0) {
                set_err(err, err_cap, "modify_qp RTR failed rail=%d peer=%d: %s", rail, p, strerror(errno));
                return -1;
            }
            struct ibv_qp_attr rts;
            memset(&rts, 0, sizeof(rts));
            rts.qp_state = IBV_QPS_RTS;
            rts.timeout = 14;
            rts.retry_cnt = 7;
            rts.rnr_retry = 7;
            rts.sq_psn = 0;
            rts.max_rd_atomic = 1;
            if (ibv_modify_qp(rc->peers[p].qp, &rts,
                              IBV_QP_STATE | IBV_QP_TIMEOUT | IBV_QP_RETRY_CNT | IBV_QP_RNR_RETRY |
                              IBV_QP_SQ_PSN | IBV_QP_MAX_QP_RD_ATOMIC) != 0) {
                set_err(err, err_cap, "modify_qp RTS failed rail=%d peer=%d: %s", rail, p, strerror(errno));
                return -1;
            }
            if (post_rx_wrs(rc->peers[p].qp, p, ERGO_RQ_DEPTH - 8) != 0) {
                set_err(err, err_cap, "post_rx_wrs failed");
                return -1;
            }
        }
    }

    if (r->rank == 0) {
        fprintf(stderr, "[ergo-rdma] rails=%d max_inline=%u tc=%u sl=%u\n",
                r->num_rails, r->rails[0].max_inline_data, (unsigned)r->traffic_class, (unsigned)r->sl);
        fflush(stderr);
    }

    if (pthread_create(&r->proxy_thread, NULL, proxy_main, r) != 0) {
        set_err(err, err_cap, "pthread_create failed");
        return -1;
    }
    r->proxy_started = 1;
    *out = r;
    return 0;
}

void ergo_rdma_destroy(ergo_rdma_t *r) {
    if (!r) return;
    usleep(50000);
    if (r->proxy_started) {
        r->stop_flag.store(1);
        r->ctrl_host->op_kind = OP_SHUTDOWN;
        uint32_t cur = __atomic_load_n(&r->ctrl_host->req_seq, __ATOMIC_RELAXED);
        __atomic_store_n(&r->ctrl_host->req_seq, cur + 1, __ATOMIC_RELEASE);
        pthread_join(r->proxy_thread, NULL);
    }
    for (int rail = 0; rail < r->num_rails; rail++) {
        RailCtx *rc = &r->rails[rail];
        for (int p = 0; p < r->world_size; p++) {
            if (rc->peers[p].qp) ibv_destroy_qp(rc->peers[p].qp);
        }
        if (rc->big_mr) ibv_dereg_mr(rc->big_mr);
        if (rc->mr) ibv_dereg_mr(rc->mr);
        if (rc->scq) ibv_destroy_cq(rc->scq);
        if (rc->rcq) ibv_destroy_cq(rc->rcq);
        if (rc->pd) ibv_dealloc_pd(rc->pd);
        if (rc->ctx) ibv_close_device(rc->ctx);
    }
    if (r->d_gpu_ack_seq) cudaFree(r->d_gpu_ack_seq);
    if (r->ctrl_host) cudaFreeHost(r->ctrl_host);
    if (r->big_host) cudaFreeHost(r->big_host);
    if (r->uma_host) cudaFreeHost(r->uma_host);
    free(r);
}

static inline int decode_max_ctas(size_t bytes) {
    if (bytes >= 384ULL * 1024) return 48;
    if (bytes >= 128ULL * 1024) return 32;
    if (bytes >= 32ULL * 1024) return 16;
    return 8;
}

/* Exact POD mirror of `struct ErgoDecodeUmaDesc` in kernels/decode_fused_sharded_ops.cuh */
struct ErgoDecodeUmaDescLayout {
    void     *ctrl_dev;       /* ControlBlock* on device (UMA mapped) */
    uint32_t *d_gpu_sync;     /* [0]=gpu_ack_seq, [1]=gpu_dev_seq, [2]=gpu_done_counter */
    uint8_t  *uma_tx_dev;     /* r->uma_dev */
    uint8_t  *uma_rx_dev;     /* r->uma_rx_dev */
    size_t    tx_slot_stride; /* r->tx_slot_stride */
    size_t    rx_slot_stride; /* r->rx_slot_stride */
    int       rank;           /* 0..3 */
    uint32_t  pf_sleep_ns;    /* paced L2 prefetch nanosleep (default 256) */
};
static_assert(sizeof(ErgoDecodeUmaDescLayout) == 56, "ErgoDecodeUmaDescLayout must be 56 bytes");
static_assert(offsetof(ErgoDecodeUmaDescLayout, ctrl_dev)       == 0,  "ctrl_dev offset");
static_assert(offsetof(ErgoDecodeUmaDescLayout, d_gpu_sync)     == 8,  "d_gpu_sync offset");
static_assert(offsetof(ErgoDecodeUmaDescLayout, uma_tx_dev)     == 16, "uma_tx_dev offset");
static_assert(offsetof(ErgoDecodeUmaDescLayout, uma_rx_dev)     == 24, "uma_rx_dev offset");
static_assert(offsetof(ErgoDecodeUmaDescLayout, tx_slot_stride) == 32, "tx_slot_stride offset");
static_assert(offsetof(ErgoDecodeUmaDescLayout, rx_slot_stride) == 40, "rx_slot_stride offset");
static_assert(offsetof(ErgoDecodeUmaDescLayout, rank)           == 48, "rank offset");
static_assert(offsetof(ErgoDecodeUmaDescLayout, pf_sleep_ns)    == 52, "pf_sleep_ns offset");

void ergo_rdma_fill_decode_uma_desc(ergo_rdma_t *r, void *desc_out) {
    if (!desc_out) return;
    ErgoDecodeUmaDescLayout d;
    memset(&d, 0, sizeof(d));
    if (r) {
        d.ctrl_dev       = (void *)r->ctrl_dev;
        d.d_gpu_sync     = r->d_gpu_ack_seq;
        d.uma_tx_dev     = r->uma_dev;
        d.uma_rx_dev     = r->uma_rx_dev;
        d.tx_slot_stride = r->tx_slot_stride;
        d.rx_slot_stride = r->rx_slot_stride;
        d.rank           = r->rank;
        d.pf_sleep_ns    = decode_l2_pf_sleep_ns();
    }
    memcpy(desc_out, &d, sizeof(d));
}

int ergo_rdma_allreduce_bf16_begin(
    ergo_rdma_t *r,
    const void *d_in_bf16,
    size_t n_elems,
    cudaStream_t stream
) {
    if (!r || !d_in_bf16) return -1;
    if (n_elems == 0) return 0;
    const size_t nbytes = n_elems * 2ULL;
    if (nbytes > r->max_bytes || (n_elems & 7ULL) != 0) return -1;

    const size_t n_vec4 = nbytes / 16ULL;
    const int max_c = decode_max_ctas(nbytes);
    int blocks = (int)((n_vec4 + 255ULL) / 256ULL);
    if (blocks > max_c) blocks = max_c;
    if (blocks < 1) blocks = 1;

    k_copy_and_ring_graph<<<blocks, 256, 0, stream>>>(
        (const uint4 *)d_in_bf16, r->uma_dev, r->tx_slot_stride, n_vec4, r->ctrl_dev, r->d_gpu_ack_seq,
        OP_ALLREDUCE, (uint32_t)nbytes);
    return 0;
}

int ergo_rdma_allreduce_bf16_ring_only(
    ergo_rdma_t *r,
    size_t count_bf16,
    cudaStream_t stream
) {
    if (!r) return -1;
    if (count_bf16 == 0) return 0;
    const size_t nbytes = count_bf16 * 2ULL;
    if (nbytes > r->max_bytes || (count_bf16 & 7ULL) != 0) return -1;

    k_ring_only_allreduce_graph<<<1, 32, 0, stream>>>(
        r->ctrl_dev, r->d_gpu_ack_seq, (uint32_t)nbytes);
    return 0;
}

int ergo_rdma_allreduce_bf16_pf2(
    ergo_rdma_t *r,
    const void *d_in_bf16,
    void *d_out_bf16,
    size_t n_elems,
    const void *pf_ptr1,
    size_t pf_bytes1,
    const void *pf_ptr2,
    size_t pf_bytes2,
    cudaStream_t stream
) {
    if (!r || !d_in_bf16 || !d_out_bf16) return -1;
    if (n_elems == 0) return 0;
    const size_t nbytes = n_elems * 2ULL;
    if (ergo_rdma_allreduce_bf16_begin(r, d_in_bf16, n_elems, stream) != 0) return -1;

    const size_t n_pairs = n_elems / 2ULL;
    const size_t work = ((n_pairs & 3ULL) == 0ULL) ? (n_pairs >> 2) : n_pairs;
    const int max_r = decode_max_ctas(nbytes * 4ULL);
    int rblocks = (int)((work + 255ULL) / 256ULL);
    if (rblocks > max_r) rblocks = max_r;
    if (rblocks < 1) rblocks = 1;
    const int has_pf = ((pf_ptr1 && pf_bytes1 > 0) || (pf_ptr2 && pf_bytes2 > 0)) ? 1 : 0;
    if (has_pf) {
        if (rblocks < 17) rblocks = 17;
        k_wait_reduce_bf16_nu_graph<<<rblocks, 256, 0, stream>>>(
            r->ctrl_dev, r->d_gpu_ack_seq, r->uma_dev, r->tx_slot_stride,
            r->uma_rx_dev, r->rx_slot_stride, r->rank, 0, (__nv_bfloat162 *)d_out_bf16,
            n_pairs, pf_ptr1, pf_bytes1, pf_ptr2, pf_bytes2, decode_l2_pf_sleep_ns());
    } else {
        k_reduce4_bf16_graph<<<rblocks, 256, 0, stream>>>(
            r->ctrl_dev, r->d_gpu_ack_seq, r->uma_dev, r->tx_slot_stride,
            r->uma_rx_dev, r->rx_slot_stride, r->rank, 0, (__nv_bfloat162 *)d_out_bf16, n_pairs);
    }
    return 0;
}

int ergo_rdma_allreduce_bf16_pf(
    ergo_rdma_t *r,
    const void *d_in_bf16,
    void *d_out_bf16,
    size_t n_elems,
    const void *prefetch_ptr,
    size_t prefetch_bytes,
    cudaStream_t stream
) {
    return ergo_rdma_allreduce_bf16_pf2(r, d_in_bf16, d_out_bf16, n_elems, prefetch_ptr, prefetch_bytes, NULL, 0, stream);
}

int ergo_rdma_allreduce_bf16(ergo_rdma_t *r, const void *d_in, void *d_out, size_t n_elems, cudaStream_t stream) {
    return ergo_rdma_allreduce_bf16_pf2(r, d_in, d_out, n_elems, NULL, 0, NULL, 0, stream);
}

int ergo_rdma_reducescatter_bf16(ergo_rdma_t *r, const void *d_in, void *d_out, size_t n_elems, cudaStream_t stream) {
    if (!r || !d_in || !d_out) return -1;
    if (n_elems == 0) return 0;
    const size_t total_bytes = n_elems * 2ULL;
    if ((n_elems % 32ULL) != 0) return -1;
    const size_t shard_elems = n_elems / 4ULL;
    const size_t shard_bytes = shard_elems * 2ULL;
    if (total_bytes > r->tx_max_bytes || shard_bytes > r->max_bytes) return -1;

    const size_t n_vec4 = total_bytes / 16ULL;
    const int max_copy = decode_max_ctas(total_bytes);
    int blocks = (int)((n_vec4 + 255ULL) / 256ULL);
    if (blocks > max_copy) blocks = max_copy;
    if (blocks < 1) blocks = 1;

    k_copy_and_ring_graph<<<blocks, 256, 0, stream>>>(
        (const uint4 *)d_in, r->uma_dev, r->tx_slot_stride, n_vec4, r->ctrl_dev, r->d_gpu_ack_seq,
        OP_REDUCESCATTER, (uint32_t)shard_bytes);

    const size_t n_pairs = shard_elems / 2ULL;
    const size_t work = ((n_pairs & 3ULL) == 0ULL) ? (n_pairs >> 2) : n_pairs;
    const int max_r = decode_max_ctas(shard_bytes * 4ULL);
    int rblocks = (int)((work + 255ULL) / 256ULL);
    if (rblocks > max_r) rblocks = max_r;
    if (rblocks < 1) rblocks = 1;
    k_reduce4_bf16_graph<<<rblocks, 256, 0, stream>>>(
        r->ctrl_dev, r->d_gpu_ack_seq, r->uma_dev, r->tx_slot_stride,
        r->uma_rx_dev, r->rx_slot_stride, r->rank,
        (size_t)r->rank * shard_bytes, (__nv_bfloat162 *)d_out, n_pairs);
    return 0;
}

int ergo_rdma_reducescatter_bf16_nonuniform_begin(
    ergo_rdma_t *r,
    const void *d_in_bf16,
    size_t total_toks,
    size_t slots_per_tok,
    cudaStream_t stream
) {
    if (!r || !d_in_bf16) return -1;
    if (total_toks == 0 || slots_per_tok == 0) return 0;

    const size_t row_bytes = (size_t)ERGO_RDMA_BF16_ROW_BYTES;
    const size_t total_rows = total_toks * slots_per_tok;
    const size_t total_bytes = total_rows * row_bytes;
    const size_t max_tok_cnt = (total_toks + (size_t)ERGO_MAX_WORLD - 1ULL) / (size_t)ERGO_MAX_WORLD;
    const size_t max_rx_bytes = max_tok_cnt * slots_per_tok * row_bytes;
    if (total_bytes > r->tx_max_bytes || max_rx_bytes > r->max_bytes) return -1;

    const size_t n_vec4 = total_bytes / 16ULL;
    const int max_copy = decode_max_ctas(total_bytes);
    int cblocks = (int)((n_vec4 + 255ULL) / 256ULL);
    if (cblocks > max_copy) cblocks = max_copy;
    if (cblocks < 1) cblocks = 1;

    k_copy_bf16_nu_and_ring_graph<<<cblocks, 256, 0, stream>>>(
        (const uint4 *)d_in_bf16, r->uma_dev, r->tx_slot_stride, n_vec4,
        r->ctrl_dev, r->d_gpu_ack_seq, (uint32_t)total_bytes,
        (uint32_t)row_bytes, (uint32_t)total_toks, (uint32_t)slots_per_tok);
    return 0;
}

int ergo_rdma_reducescatter_bf16_nonuniform_ring_only(
    ergo_rdma_t *r,
    size_t total_toks,
    size_t slots_per_tok,
    cudaStream_t stream
) {
    if (!r) return -1;
    if (total_toks == 0 || slots_per_tok == 0) return 0;

    const size_t row_bytes = (size_t)ERGO_RDMA_BF16_ROW_BYTES;
    const size_t total_rows = total_toks * slots_per_tok;
    const size_t total_bytes = total_rows * row_bytes;
    const size_t max_tok_cnt = (total_toks + (size_t)ERGO_MAX_WORLD - 1ULL) / (size_t)ERGO_MAX_WORLD;
    const size_t max_rx_bytes = max_tok_cnt * slots_per_tok * row_bytes;
    if (total_bytes > r->tx_max_bytes || max_rx_bytes > r->max_bytes) return -1;

    k_ring_only_nu_graph<<<1, 32, 0, stream>>>(
        r->ctrl_dev, r->d_gpu_ack_seq, (uint32_t)total_bytes,
        (uint32_t)row_bytes, (uint32_t)total_toks, (uint32_t)slots_per_tok);
    return 0;
}

int ergo_rdma_reducescatter_bf16_nonuniform_pf2(
    ergo_rdma_t *r,
    const void *d_in_bf16,
    void *d_out_bf16,
    size_t total_toks,
    size_t slots_per_tok,
    const void *pf_ptr1,
    size_t pf_bytes1,
    const void *pf_ptr2,
    size_t pf_bytes2,
    cudaStream_t stream
) {
    if (!r || !d_in_bf16) return -1;
    if (total_toks == 0 || slots_per_tok == 0) return 0;

    const size_t row_bytes = (size_t)ERGO_RDMA_BF16_ROW_BYTES;
    int my_tok_off = 0, my_tok_cnt = 0;
    nonuniform_slice_inline(r->rank, (int)total_toks, &my_tok_off, &my_tok_cnt);
    if (my_tok_cnt > 0 && !d_out_bf16) return -1;

    if (ergo_rdma_reducescatter_bf16_nonuniform_begin(
            r, d_in_bf16, total_toks, slots_per_tok, stream) != 0) {
        return -1;
    }

    const size_t my_rows = (size_t)my_tok_cnt * slots_per_tok;
    const size_t my_bytes = my_rows * row_bytes;
    const size_t my_pairs = my_bytes / 4ULL;
    const size_t self_tx_off = (size_t)my_tok_off * slots_per_tok * row_bytes;
    const size_t work = my_pairs >> 2;
    const int max_r = decode_max_ctas(my_bytes * 4ULL);
    int rblocks = (my_pairs > 0) ? (int)((work + 255ULL) / 256ULL) : 1;
    if (rblocks > max_r) rblocks = max_r;
    if (rblocks < 1) rblocks = 1;
    const int has_pf = ((pf_ptr1 && pf_bytes1 > 0) || (pf_ptr2 && pf_bytes2 > 0)) ? 1 : 0;
    if (has_pf && rblocks < 17) rblocks = 17;

    k_wait_reduce_bf16_nu_graph<<<rblocks, 256, 0, stream>>>(
        r->ctrl_dev, r->d_gpu_ack_seq, r->uma_dev, r->tx_slot_stride,
        r->uma_rx_dev, r->rx_slot_stride, r->rank, self_tx_off,
        (__nv_bfloat162 *)d_out_bf16, my_pairs, pf_ptr1, pf_bytes1, pf_ptr2, pf_bytes2,
        decode_l2_pf_sleep_ns());
    return 0;
}

int ergo_rdma_reducescatter_bf16_nonuniform(
    ergo_rdma_t *r,
    const void *d_in_bf16,
    void *d_out_bf16,
    size_t total_toks,
    size_t slots_per_tok,
    const void *prefetch_ptr,
    size_t prefetch_bytes,
    cudaStream_t stream
) {
    return ergo_rdma_reducescatter_bf16_nonuniform_pf2(
        r, d_in_bf16, d_out_bf16, total_toks, slots_per_tok, prefetch_ptr, prefetch_bytes, NULL, 0, stream);
}

int ergo_rdma_allgather_bytes_begin(
    ergo_rdma_t *r,
    const void *d_in,
    size_t shard_bytes,
    cudaStream_t stream
) {
    if (!r || !d_in) return -1;
    if (shard_bytes == 0) return 0;
    if (shard_bytes > r->max_bytes || shard_bytes > r->tx_max_bytes) return -1;

    if (((shard_bytes & 15ULL) == 0ULL) && (((uintptr_t)d_in & 15u) == 0u)) {
        const size_t n_vec4 = shard_bytes / 16ULL;
        const int max_b = decode_max_ctas(shard_bytes * (size_t)r->world_size);
        int blocks = (int)((n_vec4 + 255ULL) / 256ULL);
        if (blocks > max_b) blocks = max_b;
        if (blocks < 1) blocks = 1;

        k_copy_and_ring_graph<<<blocks, 256, 0, stream>>>(
            (const uint4 *)d_in, r->uma_dev, r->tx_slot_stride, n_vec4, r->ctrl_dev, r->d_gpu_ack_seq,
            OP_ALLGATHER, (uint32_t)shard_bytes);
    } else {
        k_copy_bytes_1cta_and_ring_graph<<<1, 256, 0, stream>>>(
            (const uint8_t *)d_in, r->uma_dev, r->tx_slot_stride, shard_bytes, r->ctrl_dev, r->d_gpu_ack_seq,
            OP_ALLGATHER);
    }
    return 0;
}

int ergo_rdma_allgather_bytes_ring_only(
    ergo_rdma_t *r,
    size_t shard_bytes,
    cudaStream_t stream
) {
    if (!r) return -1;
    if (shard_bytes == 0) return 0;
    if (shard_bytes > r->max_bytes || shard_bytes > r->tx_max_bytes) return -1;

    k_ring_only_allgather_graph<<<1, 32, 0, stream>>>(
        r->ctrl_dev, r->d_gpu_ack_seq, (uint32_t)shard_bytes);
    return 0;
}

int ergo_rdma_allgather_bytes_pf2(
    ergo_rdma_t *r,
    const void *d_in,
    void *d_out,
    size_t shard_bytes,
    const void *pf_ptr1,
    size_t pf_bytes1,
    const void *pf_ptr2,
    size_t pf_bytes2,
    cudaStream_t stream
) {
    if (!r || !d_in || !d_out) return -1;
    if (shard_bytes == 0) return 0;
    if (ergo_rdma_allgather_bytes_begin(r, d_in, shard_bytes, stream) != 0) return -1;

    const int has_pf = ((pf_ptr1 && pf_bytes1 > 0) || (pf_ptr2 && pf_bytes2 > 0)) ? 1 : 0;
    if (((shard_bytes & 15ULL) == 0ULL) && (((uintptr_t)d_out & 15u) == 0u)) {
        const size_t n_vec4 = shard_bytes / 16ULL;
        const int max_b = decode_max_ctas(shard_bytes * (size_t)r->world_size);
        int blocks = (int)((n_vec4 + 255ULL) / 256ULL);
        if (blocks > max_b) blocks = max_b;
        if (blocks < 1) blocks = 1;

        if (has_pf) {
            int rblocks = (blocks < 17) ? 17 : blocks;
            k_gather4_u4_graph_pf<<<rblocks, 256, 0, stream>>>(
                r->ctrl_dev, r->d_gpu_ack_seq, r->uma_dev, r->tx_slot_stride,
                r->uma_rx_dev, r->rx_slot_stride, r->rank, (uint4 *)d_out, n_vec4,
                pf_ptr1, pf_bytes1, pf_ptr2, pf_bytes2, decode_l2_pf_sleep_ns());
        } else {
            k_gather4_u4_graph<<<blocks, 256, 0, stream>>>(
                r->ctrl_dev, r->d_gpu_ack_seq, r->uma_dev, r->tx_slot_stride,
                r->uma_rx_dev, r->rx_slot_stride, r->rank, (uint4 *)d_out, n_vec4);
        }
    } else {
        int rblocks = has_pf ? 17 : 1;
        k_gather4_bytes_graph_pf<<<rblocks, 256, 0, stream>>>(
            r->ctrl_dev, r->d_gpu_ack_seq, r->uma_dev, r->tx_slot_stride,
            r->uma_rx_dev, r->rx_slot_stride, r->rank, (uint8_t *)d_out, shard_bytes,
            pf_ptr1, pf_bytes1, pf_ptr2, pf_bytes2, decode_l2_pf_sleep_ns());
    }
    return 0;
}

int ergo_rdma_allgather_bytes_pf(
    ergo_rdma_t *r,
    const void *d_in,
    void *d_out,
    size_t shard_bytes,
    const void *pf_ptr,
    size_t pf_bytes,
    cudaStream_t stream
) {
    return ergo_rdma_allgather_bytes_pf2(r, d_in, d_out, shard_bytes, pf_ptr, pf_bytes, NULL, 0, stream);
}

int ergo_rdma_allgather_bytes(ergo_rdma_t *r, const void *d_in, void *d_out, size_t shard_bytes, cudaStream_t stream) {
    return ergo_rdma_allgather_bytes_pf(r, d_in, d_out, shard_bytes, NULL, 0, stream);
}

/* Fused wait + 4-way FP8B128 dequantize-and-reduce -> BF16 [shard_rows, 8192] */
__global__ void k_reduce4_fp8b128_to_bf16_graph(
    const ControlBlock *ctrl,
    uint32_t *d_gpu_sync,
    const uint8_t *__restrict__ uma_tx_dev,
    size_t tx_slot_stride,
    const uint8_t *__restrict__ uma_rx_dev,
    size_t rx_slot_stride,
    int rank,
    size_t self_tx_byte_off,
    __nv_bfloat16 *__restrict__ out_bf16,
    size_t shard_rows
) {
    __shared__ uint32_t s_slot;
    uint32_t slot = gpu_wait_decode_ack(ctrl, d_gpu_sync, s_slot);
    const uint8_t *tx_base = uma_tx_dev + (size_t)slot * tx_slot_stride + self_tx_byte_off;
    const uint8_t *rx_base = uma_rx_dev + (size_t)slot * ERGO_MAX_WORLD * rx_slot_stride;
    const uint8_t *b0 = (rank == 0) ? tx_base : (rx_base + 0 * rx_slot_stride);
    const uint8_t *b1 = (rank == 1) ? tx_base : (rx_base + 1 * rx_slot_stride);
    const uint8_t *b2 = (rank == 2) ? tx_base : (rx_base + 2 * rx_slot_stride);
    const uint8_t *b3 = (rank == 3) ? tx_base : (rx_base + 3 * rx_slot_stride);

    const size_t ROW_BYTES = 8448; /* 8192 FP8 + 64 F32 scales */
    size_t wid = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    size_t total_warps = ((size_t)gridDim.x * blockDim.x) >> 5;
    int lane = threadIdx.x & 31;
    size_t total_blks = shard_rows * 64;

    for (size_t rb = wid; rb < total_blks; rb += total_warps) {
        size_t row = rb >> 6;
        size_t blk = rb & 63;
        size_t row_off = row * ROW_BYTES;
        size_t sc_off = row_off + 8192 + blk * 4;
        size_t q_off = row_off + blk * 128 + (size_t)lane * 4;

        uint32_t s0u = *reinterpret_cast<const uint32_t *>(b0 + sc_off);
        uint32_t s1u = *reinterpret_cast<const uint32_t *>(b1 + sc_off);
        uint32_t s2u = *reinterpret_cast<const uint32_t *>(b2 + sc_off);
        uint32_t s3u = *reinterpret_cast<const uint32_t *>(b3 + sc_off);
        float sc0 = __uint_as_float(s0u);
        float sc1 = __uint_as_float(s1u);
        float sc2 = __uint_as_float(s2u);
        float sc3 = __uint_as_float(s3u);

        uint32_t q0 = *reinterpret_cast<const uint32_t *>(b0 + q_off);
        uint32_t q1 = *reinterpret_cast<const uint32_t *>(b1 + q_off);
        uint32_t q2 = *reinterpret_cast<const uint32_t *>(b2 + q_off);
        uint32_t q3 = *reinterpret_cast<const uint32_t *>(b3 + q_off);
        const __nv_fp8_e4m3 *p0 = reinterpret_cast<const __nv_fp8_e4m3 *>(&q0);
        const __nv_fp8_e4m3 *p1 = reinterpret_cast<const __nv_fp8_e4m3 *>(&q1);
        const __nv_fp8_e4m3 *p2 = reinterpret_cast<const __nv_fp8_e4m3 *>(&q2);
        const __nv_fp8_e4m3 *p3 = reinterpret_cast<const __nv_fp8_e4m3 *>(&q3);

        float v0 = (((float)p0[0] * sc0 + (float)p1[0] * sc1) + (float)p2[0] * sc2) + (float)p3[0] * sc3;
        float v1 = (((float)p0[1] * sc0 + (float)p1[1] * sc1) + (float)p2[1] * sc2) + (float)p3[1] * sc3;
        float v2 = (((float)p0[2] * sc0 + (float)p1[2] * sc1) + (float)p2[2] * sc2) + (float)p3[2] * sc3;
        float v3 = (((float)p0[3] * sc0 + (float)p1[3] * sc1) + (float)p2[3] * sc2) + (float)p3[3] * sc3;

        __nv_bfloat162 *dst2 = reinterpret_cast<__nv_bfloat162 *>(out_bf16 + row * 8192 + blk * 128 + lane * 4);
        dst2[0] = __floats2bfloat162_rn(v0, v1);
        dst2[1] = __floats2bfloat162_rn(v2, v3);
    }
}

int ergo_rdma_reducescatter_fp8b128_to_bf16(
    ergo_rdma_t *r, const void *d_in, void *d_out_bf16, size_t total_rows, cudaStream_t stream
) {
    const size_t ROW_BYTES = 8448;
    if (!r || !d_in || !d_out_bf16 || (total_rows % 4) != 0) return -1;
    if (total_rows == 0) return 0;
    size_t total_bytes = total_rows * ROW_BYTES;
    size_t shard_rows = total_rows / 4;
    size_t shard_bytes = shard_rows * ROW_BYTES;
    if (total_bytes > r->tx_max_bytes || shard_bytes > r->max_bytes) return -1;

    size_t n_vec4 = total_bytes / 16;
    int max_copy = decode_max_ctas(total_bytes);
    int blocks = (int)((n_vec4 + 255) / 256);
    if (blocks > max_copy) blocks = max_copy;
    if (blocks < 1) blocks = 1;

    k_copy_and_ring_graph<<<blocks, 256, 0, stream>>>(
        (const uint4 *)d_in, r->uma_dev, r->tx_slot_stride, n_vec4, r->ctrl_dev, r->d_gpu_ack_seq,
        OP_REDUCESCATTER, (uint32_t)shard_bytes);

    int rblocks = decode_max_ctas(shard_bytes * 4ULL);
    k_reduce4_fp8b128_to_bf16_graph<<<rblocks, 256, 0, stream>>>(
        r->ctrl_dev, r->d_gpu_ack_seq, r->uma_dev, r->tx_slot_stride,
        r->uma_rx_dev, r->rx_slot_stride, r->rank, (size_t)r->rank * shard_bytes,
        (__nv_bfloat16 *)d_out_bf16, shard_rows);
    return 0;
}

/* ==================== Zero-Copy Big-Buffer Prefill Collectives ==================== */

void *ergo_rdma_big_tx_ptr(ergo_rdma_t *r) { return r ? r->big_dev : NULL; }

void *ergo_rdma_big_tx_bank_ptr(ergo_rdma_t *r, int bank) {
    if (!r) return NULL;
    return r->big_dev + (size_t)((uint32_t)bank % ERGO_BIG_TX_BANKS) * ERGO_RDMA_BIG_TX_BANK_STRIDE;
}

void *ergo_rdma_big_ag_tx_bank_ptr(ergo_rdma_t *r, int bank) {
    if (!r) return NULL;
    uint32_t ab = (uint32_t)bank % (uint32_t)ERGO_RDMA_BIG_AG_TX_BANKS;
    return r->big_dev + big_tx_bank_offset((uint32_t)ERGO_BIG_TX_BANKS + ab);
}

size_t ergo_rdma_nvfp4b16e8_row_bytes(int n_outliers) {
    return (n_outliers > 0) ? (size_t)ERGO_NVFP4B16E8_SIDEBAND_ROW_BYTES
                            : (size_t)ERGO_NVFP4B16E8_BASE_ROW_BYTES;
}

struct ErgoOutliers {
    int n;
    int ch[ERGO_MAX_OUTLIERS];
};

static inline ErgoOutliers make_outliers(const int32_t *outlier_ch, int n_outliers) {
    ErgoOutliers ol;
    if (!outlier_ch || n_outliers <= 0) {
        ol.n = 0;
        for (int i = 0; i < ERGO_MAX_OUTLIERS; i++) ol.ch[i] = 0;
        return ol;
    }
    if (n_outliers > ERGO_MAX_OUTLIERS) n_outliers = ERGO_MAX_OUTLIERS;
    ol.n = n_outliers;
    for (int i = 0; i < ERGO_MAX_OUTLIERS; i++) {
        ol.ch[i] = (i < n_outliers) ? (int)outlier_ch[i] : 0;
    }
    return ol;
}

/* ---- Bit-exact NVFP4B16E8 (out_fmt=4) conversions (sm_121a HW E2M1 + SW fallback) ---- */

static __device__ __forceinline__ float e4m3_to_f32_hw(uint32_t b) {
    const uint16_t in = (uint16_t)(b & 0xffu);
    uint32_t h2;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h2) : "h"(in));
    return __half2float(__ushort_as_half((uint16_t)(h2 & 0xffffu)));
}

static __device__ __forceinline__ uint32_t f32_to_e4m3_hw(float x) {
    uint16_t r;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(r) : "f"(0.0f), "f"(x));
    return (uint32_t)r & 0xffu;
}

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200) && defined(__CUDA_ARCH_SPECIFIC__)
static __device__ __forceinline__ uint32_t e2m1_clear_neg_zero(uint32_t w) {
    return w & (((w & 0x77777777u) + 0x77777777u) | 0x77777777u);
}

static __device__ __forceinline__ uint32_t e2m1_pack4_auto(float v0, float v1, float v2, float v3) {
    uint16_t out;
    asm("{\n"
        ".reg .b8 b0, b1;\n"
        "cvt.rn.satfinite.e2m1x2.f32 b0, %2, %1;\n"
        "cvt.rn.satfinite.e2m1x2.f32 b1, %4, %3;\n"
        "mov.b16 %0, {b0, b1};\n"
        "}"
        : "=h"(out)
        : "f"(v0), "f"(v1), "f"(v2), "f"(v3));
    return e2m1_clear_neg_zero((uint32_t)out);
}

static __device__ __forceinline__ void e2m1_unpack8_auto(uint32_t w, float *o) {
    uint32_t h[4];
    asm("{\n"
        ".reg .b8 b0, b1, b2, b3;\n"
        "mov.b32 {b0, b1, b2, b3}, %4;\n"
        "cvt.rn.f16x2.e2m1x2 %0, b0;\n"
        "cvt.rn.f16x2.e2m1x2 %1, b1;\n"
        "cvt.rn.f16x2.e2m1x2 %2, b2;\n"
        "cvt.rn.f16x2.e2m1x2 %3, b3;\n"
        "}"
        : "=r"(h[0]), "=r"(h[1]), "=r"(h[2]), "=r"(h[3])
        : "r"(w));
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const half2 p = *reinterpret_cast<const half2 *>(&h[i]);
        o[2 * i] = __low2float(p);
        o[2 * i + 1] = __high2float(p);
    }
}
#else
static __device__ __forceinline__ uint32_t e2m1_encode_sw(float x) {
    const float a = fabsf(x);
    const uint32_t idx = a <= 0.25f ? 0u : a < 0.75f ? 1u : a <= 1.25f ? 2u : a < 1.75f ? 3u
                       : a <= 2.5f  ? 4u : a < 3.5f  ? 5u : a <= 5.0f  ? 6u : 7u;
    return idx | ((x < 0.0f && idx) ? 8u : 0u);
}

static __device__ __forceinline__ uint32_t e2m1_pack4_auto(float v0, float v1, float v2, float v3) {
    return e2m1_encode_sw(v0) | (e2m1_encode_sw(v1) << 4) |
           (e2m1_encode_sw(v2) << 8) | (e2m1_encode_sw(v3) << 12);
}

static __device__ __forceinline__ float e2m1_decode_sw(uint32_t code) {
    const uint32_t idx = code & 7u;
    const float mag = idx < 4u ? 0.5f * (float)idx : idx < 6u ? (float)idx - 2.0f : idx == 6u ? 4.0f : 6.0f;
    return (code & 8u) ? -mag : mag;
}

static __device__ __forceinline__ void e2m1_unpack8_auto(uint32_t w, float *o) {
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        o[j] = e2m1_decode_sw((w >> (4 * j)) & 0xfu);
    }
}
#endif

static __device__ __forceinline__ uint32_t cvt_float4_to_e4m3x4_hw(float a, float b, float c, float d) {
    uint16_t lo, hi;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(lo) : "f"(a), "f"(b));
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %2, %1;" : "=h"(hi) : "f"(c), "f"(d));
    return (uint32_t)lo | ((uint32_t)hi << 16);
}

static __device__ __forceinline__ void unpack_e4m3x4_hw(uint32_t w, float *o) {
    const uint16_t lo = (uint16_t)(w & 0xffffu);
    const uint16_t hi = (uint16_t)(w >> 16);
    uint32_t h0, h1;
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h0) : "h"(lo));
    asm("cvt.rn.f16x2.e4m3x2 %0, %1;" : "=r"(h1) : "h"(hi));
    const half2 p0 = *reinterpret_cast<const half2 *>(&h0);
    const half2 p1 = *reinterpret_cast<const half2 *>(&h1);
    o[0] = __low2float(p0);
    o[1] = __high2float(p0);
    o[2] = __low2float(p1);
    o[3] = __high2float(p1);
}

static __device__ __forceinline__ float rdma_div_markstein(float a, float d, float rcp_d) {
    const float q0 = __fmul_rn(a, rcp_d);
    const float q  = __fmaf_rn(__fmaf_rn(-d, q0, a), rcp_d, q0);
    return isinf(q0) ? q0 : q;
}

static __device__ __forceinline__ float rdma_rcp_f16val(float s) {
    float y;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(s));
    return __fmaf_rn(__fmaf_rn(-s, y, 1.0f), y, y);
}

static __device__ __forceinline__ float rdma_rcp_short(float s) {
    if (s >= 0x1p-126f) return rdma_rcp_f16val(s);
    return __fmul_rn(rdma_rcp_f16val(__fmul_rn(s, 0x1p64f)), 0x1p64f);
}

/* ==================== CUDA-Graph-Safe Compressed Decode Collectives ==================== */

/* Fused pack BF16 [total_rows, 8192] -> FP8B128H (8320 B/row = 8192 FP8 + 64 FP16 scales)
 * directly into UMA TX slot and ring proxy doorbell (supports OP_ALLREDUCE & OP_REDUCESCATTER_NU). */
__global__ void __launch_bounds__(256, 4) k_pack_fp8b128h_and_ring_graph(
    const __nv_bfloat16 *__restrict__ src_bf16,
    uint8_t *__restrict__ uma_dev,
    size_t slot_stride,
    size_t total_rows,
    ControlBlock *ctrl,
    uint32_t *d_gpu_sync,
    uint32_t op_kind,
    uint32_t nbytes,
    uint32_t nu_row_bytes,
    uint32_t nu_total_toks,
    uint32_t nu_slots
) {
    __shared__ uint32_t s_next_seq;
    if (threadIdx.x == 0) {
        uint32_t cur;
        asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(cur) : "l"(&d_gpu_sync[1]));
        s_next_seq = cur + 1u;
    }
    __syncthreads();
    const uint32_t next_seq = s_next_seq;
    const uint32_t slot = next_seq & (ERGO_SLOTS - 1u);
    uint8_t *dst_base = uma_dev + (size_t)slot * slot_stride;

    /* 16 half-warps per CTA: each 16-lane half-warp packs one 128-element block (8 elems/lane) */
    const size_t hw_id = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) >> 4;
    const size_t total_hw = ((size_t)gridDim.x * blockDim.x) >> 4;
    const int sub = threadIdx.x & 15;
    const size_t total_blks = total_rows * 64ULL;

    for (size_t rb = hw_id; rb < total_blks; rb += total_hw) {
        const size_t row = rb >> 6;
        const size_t blk = rb & 63ULL;
        const size_t col8 = blk * 16ULL + (size_t)sub;

        const uint4 raw = reinterpret_cast<const uint4 *>(src_bf16 + row * 8192ULL)[col8];
        const float f0 = __uint_as_float(raw.x << 16);
        const float f1 = __uint_as_float(raw.x & 0xffff0000u);
        const float f2 = __uint_as_float(raw.y << 16);
        const float f3 = __uint_as_float(raw.y & 0xffff0000u);
        const float f4 = __uint_as_float(raw.z << 16);
        const float f5 = __uint_as_float(raw.z & 0xffff0000u);
        const float f6 = __uint_as_float(raw.w << 16);
        const float f7 = __uint_as_float(raw.w & 0xffff0000u);

        float amax = fmaxf(
            fmaxf(fmaxf(fabsf(f0), fabsf(f1)), fmaxf(fabsf(f2), fabsf(f3))),
            fmaxf(fmaxf(fabsf(f4), fabsf(f5)), fmaxf(fabsf(f6), fabsf(f7))));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 8));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));

        const float sc_f32 = fminf(fmaxf(amax * (1.0f / 448.0f), 1e-6f), 65504.0f);
        const __half h_sc = __float2half_rn(sc_f32);
        const float sc_q = __half2float(h_sc);
        const float inv_sc = (sc_q > 0.0f) ? (1.0f / sc_q) : 0.0f;

        uint8_t *dst_row = dst_base + row * (size_t)ERGO_RDMA_FP8B128H_ROW_BYTES;
        const uint32_t q0 = cvt_float4_to_e4m3x4_hw(f0 * inv_sc, f1 * inv_sc, f2 * inv_sc, f3 * inv_sc);
        const uint32_t q1 = cvt_float4_to_e4m3x4_hw(f4 * inv_sc, f5 * inv_sc, f6 * inv_sc, f7 * inv_sc);
        reinterpret_cast<uint2 *>(dst_row)[col8] = make_uint2(q0, q1);
        if (sub == 0) {
            reinterpret_cast<uint16_t *>(dst_row + 8192)[blk] = __half_as_ushort(h_sc);
        }
    }

    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence_system();
        uint32_t prev = atomicAdd(&d_gpu_sync[2], 1u);
        if (prev + 1u == gridDim.x) {
            atomicExch(&d_gpu_sync[2], 0u);
            asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(&d_gpu_sync[1]), "r"(next_seq));
            ctrl->dev_seq = next_seq;
            ctrl->op_kind = op_kind;
            ctrl->nbytes = nbytes;
            ctrl->slot = slot;
            ctrl->nu_row_bytes = nu_row_bytes;
            ctrl->nu_total_toks = nu_total_toks;
            ctrl->nu_slots = nu_slots;
            asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(&ctrl->req_seq), "r"(next_seq));
        }
    }
}

/* Fused Block-0 wait (with optional paced L2 prefetch on follower CTAs) + deterministic
 * 4-peer FP8B128H dequantize-and-reduce (((r0+r1)+r2)+r3) -> BF16 [shard_rows, 8192]. */
__global__ void __launch_bounds__(256, 4) k_reduce4_fp8b128h_to_bf16_graph(
    const ControlBlock *ctrl,
    uint32_t *d_gpu_sync,
    const uint8_t *__restrict__ uma_tx_dev,
    size_t tx_slot_stride,
    const uint8_t *__restrict__ uma_rx_dev,
    size_t rx_slot_stride,
    int rank,
    size_t self_tx_byte_off,
    __nv_bfloat16 *__restrict__ out_bf16,
    size_t shard_rows,
    const void *pf_ptr1,
    size_t pf_bytes1,
    const void *pf_ptr2,
    size_t pf_bytes2,
    uint32_t pf_sleep_ns
) {
    __shared__ uint32_t s_slot;
    const uint32_t slot = gpu_wait_decode_ack_prefetch(
        ctrl, d_gpu_sync, pf_ptr1, pf_bytes1, pf_ptr2, pf_bytes2, pf_sleep_ns, s_slot);
    if (shard_rows == 0) return;

    const uint8_t *tx_base = uma_tx_dev + (size_t)slot * tx_slot_stride + self_tx_byte_off;
    const uint8_t *rx_base = uma_rx_dev + (size_t)slot * ERGO_MAX_WORLD * rx_slot_stride;
    const uint8_t *b0 = (rank == 0) ? tx_base : (rx_base + 0 * rx_slot_stride);
    const uint8_t *b1 = (rank == 1) ? tx_base : (rx_base + 1 * rx_slot_stride);
    const uint8_t *b2 = (rank == 2) ? tx_base : (rx_base + 2 * rx_slot_stride);
    const uint8_t *b3 = (rank == 3) ? tx_base : (rx_base + 3 * rx_slot_stride);

    /* Each warp reduces 2 consecutive 128-elem blocks (256 elems = 32 lanes x 8 elems) */
    const size_t wid = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const size_t total_warps = ((size_t)gridDim.x * blockDim.x) >> 5;
    const int lane = threadIdx.x & 31;
    const int hi_half = (lane >> 4) & 1; /* 0 -> even block, 1 -> odd block */
    const size_t total_pairs = shard_rows * 32ULL;

    for (size_t rp = wid; rp < total_pairs; rp += total_warps) {
        const size_t row = rp >> 5;
        const size_t pair = rp & 31ULL;
        const size_t row_off = row * (size_t)ERGO_RDMA_FP8B128H_ROW_BYTES;

        uint32_t sw0 = 0u, sw1 = 0u, sw2 = 0u, sw3 = 0u;
        if (lane == 0) {
            const size_t sc_off = row_off + 8192ULL + pair * 4ULL;
            sw0 = __ldcg(reinterpret_cast<const uint32_t *>(b0 + sc_off));
            sw1 = __ldcg(reinterpret_cast<const uint32_t *>(b1 + sc_off));
            sw2 = __ldcg(reinterpret_cast<const uint32_t *>(b2 + sc_off));
            sw3 = __ldcg(reinterpret_cast<const uint32_t *>(b3 + sc_off));
        }
        sw0 = __shfl_sync(0xffffffffu, sw0, 0);
        sw1 = __shfl_sync(0xffffffffu, sw1, 0);
        sw2 = __shfl_sync(0xffffffffu, sw2, 0);
        sw3 = __shfl_sync(0xffffffffu, sw3, 0);

        const float sc0 = __half2float(__ushort_as_half((uint16_t)(hi_half ? (sw0 >> 16) : (sw0 & 0xffffu))));
        const float sc1 = __half2float(__ushort_as_half((uint16_t)(hi_half ? (sw1 >> 16) : (sw1 & 0xffffu))));
        const float sc2 = __half2float(__ushort_as_half((uint16_t)(hi_half ? (sw2 >> 16) : (sw2 & 0xffffu))));
        const float sc3 = __half2float(__ushort_as_half((uint16_t)(hi_half ? (sw3 >> 16) : (sw3 & 0xffffu))));

        const size_t q_off = row_off + pair * 256ULL + (size_t)lane * 8ULL;
        const uint2 q0 = __ldcg(reinterpret_cast<const uint2 *>(b0 + q_off));
        const uint2 q1 = __ldcg(reinterpret_cast<const uint2 *>(b1 + q_off));
        const uint2 q2 = __ldcg(reinterpret_cast<const uint2 *>(b2 + q_off));
        const uint2 q3 = __ldcg(reinterpret_cast<const uint2 *>(b3 + q_off));

        float acc[8];
        float tmp[4];

        /* Peer 0 */
        unpack_e4m3x4_hw(q0.x, tmp);
        #pragma unroll
        for (int j = 0; j < 4; ++j) acc[j] = __fmul_rn(tmp[j], sc0);
        unpack_e4m3x4_hw(q0.y, tmp);
        #pragma unroll
        for (int j = 0; j < 4; ++j) acc[4 + j] = __fmul_rn(tmp[j], sc0);

        /* Peer 1 */
        unpack_e4m3x4_hw(q1.x, tmp);
        #pragma unroll
        for (int j = 0; j < 4; ++j) acc[j] = __fadd_rn(acc[j], __fmul_rn(tmp[j], sc1));
        unpack_e4m3x4_hw(q1.y, tmp);
        #pragma unroll
        for (int j = 0; j < 4; ++j) acc[4 + j] = __fadd_rn(acc[4 + j], __fmul_rn(tmp[j], sc1));

        /* Peer 2 */
        unpack_e4m3x4_hw(q2.x, tmp);
        #pragma unroll
        for (int j = 0; j < 4; ++j) acc[j] = __fadd_rn(acc[j], __fmul_rn(tmp[j], sc2));
        unpack_e4m3x4_hw(q2.y, tmp);
        #pragma unroll
        for (int j = 0; j < 4; ++j) acc[4 + j] = __fadd_rn(acc[4 + j], __fmul_rn(tmp[j], sc2));

        /* Peer 3 */
        unpack_e4m3x4_hw(q3.x, tmp);
        #pragma unroll
        for (int j = 0; j < 4; ++j) acc[j] = __fadd_rn(acc[j], __fmul_rn(tmp[j], sc3));
        unpack_e4m3x4_hw(q3.y, tmp);
        #pragma unroll
        for (int j = 0; j < 4; ++j) acc[4 + j] = __fadd_rn(acc[4 + j], __fmul_rn(tmp[j], sc3));

        __nv_bfloat162 b01 = __floats2bfloat162_rn(acc[0], acc[1]);
        __nv_bfloat162 b23 = __floats2bfloat162_rn(acc[2], acc[3]);
        __nv_bfloat162 b45 = __floats2bfloat162_rn(acc[4], acc[5]);
        __nv_bfloat162 b67 = __floats2bfloat162_rn(acc[6], acc[7]);
        uint4 out_u4 = make_uint4(
            *reinterpret_cast<const uint32_t *>(&b01),
            *reinterpret_cast<const uint32_t *>(&b23),
            *reinterpret_cast<const uint32_t *>(&b45),
            *reinterpret_cast<const uint32_t *>(&b67));
        *reinterpret_cast<uint4 *>(out_bf16 + row * 8192ULL + pair * 256ULL + (size_t)lane * 8ULL) = out_u4;
    }
}

/* Fused pack BF16 [total_rows, 8192] -> NVFP4B16E8 (4672 B base / 4704 B with FP32 outlier sideband,
 * bit-exact with engine/prefill_fast_ops.cuh) directly into UMA TX slot and ring proxy doorbell. */
__global__ void __launch_bounds__(256, 4) k_pack_nvfp4b16e8_and_ring_graph(
    const __nv_bfloat16 *__restrict__ src_bf16,
    uint8_t *__restrict__ uma_dev,
    size_t slot_stride,
    size_t total_rows,
    const int32_t *__restrict__ d_outlier_ch,
    int n_outliers,
    ControlBlock *ctrl,
    uint32_t *d_gpu_sync,
    uint32_t op_kind,
    uint32_t nbytes,
    uint32_t nu_row_bytes,
    uint32_t nu_total_toks,
    uint32_t nu_slots
) {
    __shared__ uint32_t s_next_seq;
    __shared__ int s_ol_ch[ERGO_MAX_OUTLIERS];
    if (threadIdx.x == 0) {
        uint32_t cur;
        asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(cur) : "l"(&d_gpu_sync[1]));
        s_next_seq = cur + 1u;
    }
    if (threadIdx.x < ERGO_MAX_OUTLIERS) {
        s_ol_ch[threadIdx.x] = (threadIdx.x < n_outliers && d_outlier_ch) ? (int)d_outlier_ch[threadIdx.x] : 0;
    }
    __syncthreads();

    const uint32_t next_seq = s_next_seq;
    const uint32_t slot = next_seq & (ERGO_SLOTS - 1u);
    uint8_t *dst_base = uma_dev + (size_t)slot * slot_stride;
    const size_t row_bytes = (n_outliers > 0) ? (size_t)ERGO_NVFP4B16E8_SIDEBAND_ROW_BYTES
                                              : (size_t)ERGO_NVFP4B16E8_BASE_ROW_BYTES;

    const size_t wid = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const size_t total_warps = ((size_t)gridDim.x * blockDim.x) >> 5;
    const int lane = threadIdx.x & 31;
    const size_t total_blks = total_rows * 64ULL;

    for (size_t rb = wid; rb < total_blks; rb += total_warps) {
        const size_t row = rb >> 6;
        const int blk = (int)(rb & 63ULL);
        const int n0 = blk * 128;
        uint8_t *dst_row = dst_base + row * row_bytes;

        const uint2 raw = *reinterpret_cast<const uint2 *>(src_bf16 + row * 8192ULL + (size_t)(n0 + lane * 4));
        float x0 = __uint_as_float(raw.x << 16);
        float x1 = __uint_as_float(raw.x & 0xffff0000u);
        float x2 = __uint_as_float(raw.y << 16);
        float x3 = __uint_as_float(raw.y & 0xffff0000u);

        if (n_outliers > 0) {
            float *side = reinterpret_cast<float *>(dst_row + ERGO_NVFP4B16E8_BASE_ROW_BYTES);
            #pragma unroll 1
            for (int k = 0; k < n_outliers; ++k) {
                const int d = s_ol_ch[k] - n0;
                if ((unsigned)d < 128u && (d >> 2) == lane) {
                    const int j = d & 3;
                    side[k] = (j == 0) ? x0 : (j == 1) ? x1 : (j == 2) ? x2 : x3;
                    if (j == 0) x0 = 0.0f;
                    if (j == 1) x1 = 0.0f;
                    if (j == 2) x2 = 0.0f;
                    if (j == 3) x3 = 0.0f;
                }
            }
            if (blk == 0 && lane >= n_outliers && lane < ERGO_MAX_OUTLIERS) side[lane] = 0.0f;
        }

        float bmax = fmaxf(fmaxf(fabsf(x0), fabsf(x1)), fmaxf(fabsf(x2), fabsf(x3)));
        bmax = fmaxf(bmax, __shfl_xor_sync(0xffffffffu, bmax, 1)); /* 4 lanes = 16-elem block */
        bmax = fmaxf(bmax, __shfl_xor_sync(0xffffffffu, bmax, 2));
        float gmax = bmax;
        gmax = fmaxf(gmax, __shfl_xor_sync(0xffffffffu, gmax, 4));
        gmax = fmaxf(gmax, __shfl_xor_sync(0xffffffffu, gmax, 8));
        gmax = fmaxf(gmax, __shfl_xor_sync(0xffffffffu, gmax, 16));

        const uint32_t r = __float_as_uint(rdma_div_markstein(gmax, 2688.0f, 0x1.861862p-12f));
        const uint32_t e = max((r >> 23) + ((r & 0x7fffffu) ? 1u : 0u), 1u);
        const float gs = __uint_as_float(e << 23);
        const float rcp_6g = __fmul_rn(0x1.555556p-3f, __uint_as_float((254u - e) << 23));
        const uint32_t sb = f32_to_e4m3_hw(rdma_div_markstein(bmax, __fmul_rn(gs, 6.0f), rcp_6g));
        const float eff = __fmul_rn(e4m3_to_f32_hw(sb), gs);
        const float inv = (eff > 0.0f) ? rdma_rcp_short(eff) : 0.0f;
        const uint32_t code = e2m1_pack4_auto(__fmul_rn(x0, inv), __fmul_rn(x1, inv),
                                              __fmul_rn(x2, inv), __fmul_rn(x3, inv));

        reinterpret_cast<uint16_t *>(dst_row + (n0 >> 1))[lane] = (uint16_t)code;
        if ((lane & 3) == 0) dst_row[4096 + (n0 >> 4) + (lane >> 2)] = (uint8_t)sb;
        if (lane == 0) dst_row[4608 + blk] = (uint8_t)e;
    }

    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence_system();
        uint32_t prev = atomicAdd(&d_gpu_sync[2], 1u);
        if (prev + 1u == gridDim.x) {
            atomicExch(&d_gpu_sync[2], 0u);
            asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(&d_gpu_sync[1]), "r"(next_seq));
            ctrl->dev_seq = next_seq;
            ctrl->op_kind = op_kind;
            ctrl->nbytes = nbytes;
            ctrl->slot = slot;
            ctrl->nu_row_bytes = nu_row_bytes;
            ctrl->nu_total_toks = nu_total_toks;
            ctrl->nu_slots = nu_slots;
            asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(&ctrl->req_seq), "r"(next_seq));
        }
    }
}

/* Fused Block-0 wait (with optional paced L2 prefetch on follower CTAs) + deterministic
 * 4-peer NVFP4B16E8 decode-and-reduce (((r0+r1)+r2)+r3) + FP32 outlier sideband -> BF16 [shard_rows, 8192]. */
__global__ void __launch_bounds__(256, 2) k_reduce4_nvfp4b16e8_to_bf16_graph(
    const ControlBlock *ctrl,
    uint32_t *d_gpu_sync,
    const uint8_t *__restrict__ uma_tx_dev,
    size_t tx_slot_stride,
    const uint8_t *__restrict__ uma_rx_dev,
    size_t rx_slot_stride,
    int rank,
    size_t self_tx_byte_off,
    __nv_bfloat16 *__restrict__ out_bf16,
    size_t shard_rows,
    const int32_t *__restrict__ d_outlier_ch,
    int n_outliers,
    const void *pf_ptr1,
    size_t pf_bytes1,
    const void *pf_ptr2,
    size_t pf_bytes2,
    uint32_t pf_sleep_ns
) {
    __shared__ uint32_t s_slot;
    __shared__ int s_ol_ch[ERGO_MAX_OUTLIERS];
    if (n_outliers > 0 && threadIdx.x < ERGO_MAX_OUTLIERS) {
        s_ol_ch[threadIdx.x] = (threadIdx.x < n_outliers && d_outlier_ch) ? (int)d_outlier_ch[threadIdx.x] : 0;
    }
    const uint32_t slot = gpu_wait_decode_ack_prefetch(
        ctrl, d_gpu_sync, pf_ptr1, pf_bytes1, pf_ptr2, pf_bytes2, pf_sleep_ns, s_slot);
    if (shard_rows == 0) return;

    const uint8_t *tx_base = uma_tx_dev + (size_t)slot * tx_slot_stride + self_tx_byte_off;
    const uint8_t *rx_base = uma_rx_dev + (size_t)slot * ERGO_MAX_WORLD * rx_slot_stride;
    const uint8_t *b0 = (rank == 0) ? tx_base : (rx_base + 0 * rx_slot_stride);
    const uint8_t *b1 = (rank == 1) ? tx_base : (rx_base + 1 * rx_slot_stride);
    const uint8_t *b2 = (rank == 2) ? tx_base : (rx_base + 2 * rx_slot_stride);
    const uint8_t *b3 = (rank == 3) ? tx_base : (rx_base + 3 * rx_slot_stride);

    const size_t row_bytes = (n_outliers > 0) ? (size_t)ERGO_NVFP4B16E8_SIDEBAND_ROW_BYTES
                                              : (size_t)ERGO_NVFP4B16E8_BASE_ROW_BYTES;
    const size_t wid = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const size_t total_warps = ((size_t)gridDim.x * blockDim.x) >> 5;
    const int lane = threadIdx.x & 31;
    const int sub_grp = lane >> 3;
    const int sb_shift = (lane & 3) * 8;
    const size_t total_chunks = shard_rows * 16ULL;

    for (size_t rc = wid; rc < total_chunks; rc += total_warps) {
        const size_t row = rc >> 4;
        const size_t chunk = rc & 15ULL;
        const size_t row_off = row * row_bytes;
        const int g = (int)(chunk * 32ULL + (size_t)lane);

        /* 1. Coalesced 32-bit UE8M0 group exponent loads (1 load/rank/warp on lane 0) */
        uint32_t ew0 = 0u, ew1 = 0u, ew2 = 0u, ew3 = 0u;
        if (lane == 0) {
            const size_t e_off = row_off + 4608ULL + chunk * 4ULL;
            ew0 = __ldcg(reinterpret_cast<const uint32_t *>(b0 + e_off));
            ew1 = __ldcg(reinterpret_cast<const uint32_t *>(b1 + e_off));
            ew2 = __ldcg(reinterpret_cast<const uint32_t *>(b2 + e_off));
            ew3 = __ldcg(reinterpret_cast<const uint32_t *>(b3 + e_off));
        }
        ew0 = __shfl_sync(0xffffffffu, ew0, 0);
        ew1 = __shfl_sync(0xffffffffu, ew1, 0);
        ew2 = __shfl_sync(0xffffffffu, ew2, 0);
        ew3 = __shfl_sync(0xffffffffu, ew3, 0);

        /* 2. Coalesced 32-bit UE4M3 block scale loads (1 load/rank per 4 lanes) */
        uint32_t sw0 = 0u, sw1 = 0u, sw2 = 0u, sw3 = 0u;
        if ((lane & 3) == 0) {
            const size_t sb_off4 = row_off + 4096ULL + (size_t)(g & ~3);
            sw0 = __ldcg(reinterpret_cast<const uint32_t *>(b0 + sb_off4));
            sw1 = __ldcg(reinterpret_cast<const uint32_t *>(b1 + sb_off4));
            sw2 = __ldcg(reinterpret_cast<const uint32_t *>(b2 + sb_off4));
            sw3 = __ldcg(reinterpret_cast<const uint32_t *>(b3 + sb_off4));
        }
        const uint32_t sb0 = (__shfl_sync(0xffffffffu, sw0, lane & ~3) >> sb_shift) & 0xffu;
        const uint32_t sb1 = (__shfl_sync(0xffffffffu, sw1, lane & ~3) >> sb_shift) & 0xffu;
        const uint32_t sb2 = (__shfl_sync(0xffffffffu, sw2, lane & ~3) >> sb_shift) & 0xffu;
        const uint32_t sb3 = (__shfl_sync(0xffffffffu, sw3, lane & ~3) >> sb_shift) & 0xffu;

        /* 3. Coalesced 64-bit E2M1 nibble loads (256 B/rank/warp) */
        const size_t q_off = row_off + (size_t)g * 8ULL;
        const uint2 q0 = __ldcg(reinterpret_cast<const uint2 *>(b0 + q_off));
        const uint2 q1 = __ldcg(reinterpret_cast<const uint2 *>(b1 + q_off));
        const uint2 q2 = __ldcg(reinterpret_cast<const uint2 *>(b2 + q_off));
        const uint2 q3 = __ldcg(reinterpret_cast<const uint2 *>(b3 + q_off));

        const uint32_t e0 = (ew0 >> (8 * sub_grp)) & 0xffu;
        const uint32_t e1 = (ew1 >> (8 * sub_grp)) & 0xffu;
        const uint32_t e2 = (ew2 >> (8 * sub_grp)) & 0xffu;
        const uint32_t e3 = (ew3 >> (8 * sub_grp)) & 0xffu;
        const float eff0 = __fmul_rn(e4m3_to_f32_hw(sb0), e0 ? __uint_as_float(e0 << 23) : 0x1p-127f);
        const float eff1 = __fmul_rn(e4m3_to_f32_hw(sb1), e1 ? __uint_as_float(e1 << 23) : 0x1p-127f);
        const float eff2 = __fmul_rn(e4m3_to_f32_hw(sb2), e2 ? __uint_as_float(e2 << 23) : 0x1p-127f);
        const float eff3 = __fmul_rn(e4m3_to_f32_hw(sb3), e3 ? __uint_as_float(e3 << 23) : 0x1p-127f);

        uint32_t own = 0u;
        if (n_outliers > 0) {
            #pragma unroll
            for (int k = 0; k < ERGO_MAX_OUTLIERS; ++k) {
                if (k < n_outliers && (s_ol_ch[k] >> 4) == g) own |= (1u << k);
            }
        }

        float acc[16];
        float tmp[8];

        /* Peer 0 */
        e2m1_unpack8_auto(q0.x, tmp);
        #pragma unroll
        for (int j = 0; j < 8; ++j) acc[j] = __fmul_rn(tmp[j], eff0);
        e2m1_unpack8_auto(q0.y, tmp);
        #pragma unroll
        for (int j = 0; j < 8; ++j) acc[8 + j] = __fmul_rn(tmp[j], eff0);

        /* Peer 1 */
        e2m1_unpack8_auto(q1.x, tmp);
        #pragma unroll
        for (int j = 0; j < 8; ++j) acc[j] = __fadd_rn(acc[j], __fmul_rn(tmp[j], eff1));
        e2m1_unpack8_auto(q1.y, tmp);
        #pragma unroll
        for (int j = 0; j < 8; ++j) acc[8 + j] = __fadd_rn(acc[8 + j], __fmul_rn(tmp[j], eff1));

        /* Peer 2 */
        e2m1_unpack8_auto(q2.x, tmp);
        #pragma unroll
        for (int j = 0; j < 8; ++j) acc[j] = __fadd_rn(acc[j], __fmul_rn(tmp[j], eff2));
        e2m1_unpack8_auto(q2.y, tmp);
        #pragma unroll
        for (int j = 0; j < 8; ++j) acc[8 + j] = __fadd_rn(acc[8 + j], __fmul_rn(tmp[j], eff2));

        /* Peer 3 */
        e2m1_unpack8_auto(q3.x, tmp);
        #pragma unroll
        for (int j = 0; j < 8; ++j) acc[j] = __fadd_rn(acc[j], __fmul_rn(tmp[j], eff3));
        e2m1_unpack8_auto(q3.y, tmp);
        #pragma unroll
        for (int j = 0; j < 8; ++j) acc[8 + j] = __fadd_rn(acc[8 + j], __fmul_rn(tmp[j], eff3));

        /* Cold exact FP32 outlier sideband restoration (taken by <= 1/512 of groups) */
        if (__builtin_expect(own != 0u, 0)) {
            const size_t sb_base = row_off + (size_t)ERGO_NVFP4B16E8_BASE_ROW_BYTES;
            const float *s0 = reinterpret_cast<const float *>(b0 + sb_base);
            const float *s1 = reinterpret_cast<const float *>(b1 + sb_base);
            const float *s2 = reinterpret_cast<const float *>(b2 + sb_base);
            const float *s3 = reinterpret_cast<const float *>(b3 + sb_base);
            #pragma unroll 1
            for (int k = 0; k < n_outliers; ++k) {
                if (own & (1u << k)) {
                    const int d = s_ol_ch[k] & 15;
                    const float sumk = __fadd_rn(
                        __fadd_rn(
                            __fadd_rn(__ldcg(s0 + k), __ldcg(s1 + k)),
                            __ldcg(s2 + k)),
                        __ldcg(s3 + k));
                    #pragma unroll
                    for (int j = 0; j < 16; ++j) {
                        if (j == d) acc[j] = sumk;
                    }
                }
            }
        }

        __nv_bfloat162 out_vec[8];
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            out_vec[k] = __floats2bfloat162_rn(acc[2 * k], acc[2 * k + 1]);
        }
        uint4 *dst4 = reinterpret_cast<uint4 *>(out_bf16 + row * 8192ULL + (size_t)g * 16ULL);
        const uint4 *src4 = reinterpret_cast<const uint4 *>(out_vec);
        dst4[0] = src4[0];
        dst4[1] = src4[1];
    }
}

int ergo_rdma_allreduce_fp8b128h_bf16_pf2(
    ergo_rdma_t *r,
    const void *d_in_bf16,
    void *d_out_bf16,
    size_t M,
    const void *pf_ptr1,
    size_t pf_bytes1,
    const void *pf_ptr2,
    size_t pf_bytes2,
    cudaStream_t stream
) {
    if (!r || !d_in_bf16 || !d_out_bf16) return -1;
    if (M == 0) return 0;
    const size_t nbytes = M * (size_t)ERGO_RDMA_FP8B128H_ROW_BYTES;
    if (nbytes > r->max_bytes) return -1;

    const size_t total_blks = M * 64ULL;
    int pblocks = (int)((total_blks + 15ULL) / 16ULL);
    if (pblocks > 32) pblocks = 32;
    if (pblocks < 1) pblocks = 1;

    k_pack_fp8b128h_and_ring_graph<<<pblocks, 256, 0, stream>>>(
        (const __nv_bfloat16 *)d_in_bf16, r->uma_dev, r->tx_slot_stride, M,
        r->ctrl_dev, r->d_gpu_ack_seq, OP_ALLREDUCE, (uint32_t)nbytes, 0u, 0u, 0u);

    int rblocks = (int)((M * 32ULL + 7ULL) / 8ULL);
    if (rblocks > 32) rblocks = 32;
    if (rblocks < 1) rblocks = 1;
    const int has_pf = ((pf_ptr1 && pf_bytes1 > 0) || (pf_ptr2 && pf_bytes2 > 0)) ? 1 : 0;
    if (has_pf && rblocks < 17) rblocks = 17;

    k_reduce4_fp8b128h_to_bf16_graph<<<rblocks, 256, 0, stream>>>(
        r->ctrl_dev, r->d_gpu_ack_seq, r->uma_dev, r->tx_slot_stride,
        r->uma_rx_dev, r->rx_slot_stride, r->rank, 0,
        (__nv_bfloat16 *)d_out_bf16, M, pf_ptr1, pf_bytes1, pf_ptr2, pf_bytes2,
        decode_l2_pf_sleep_ns());
    return 0;
}

int ergo_rdma_allreduce_fp8b128h_bf16(
    ergo_rdma_t *r,
    const void *d_in_bf16,
    void *d_out_bf16,
    size_t M,
    const void *prefetch_ptr,
    size_t prefetch_bytes,
    cudaStream_t stream
) {
    return ergo_rdma_allreduce_fp8b128h_bf16_pf2(r, d_in_bf16, d_out_bf16, M, prefetch_ptr, prefetch_bytes, NULL, 0, stream);
}

int ergo_rdma_reducescatter_fp8b128h_nonuniform(
    ergo_rdma_t *r,
    const void *d_in_bf16,
    void *d_out_bf16,
    size_t M,
    size_t slots_per_tok,
    const void *prefetch_ptr,
    size_t prefetch_bytes,
    cudaStream_t stream
) {
    if (!r || !d_in_bf16) return -1;
    if (M == 0 || slots_per_tok == 0) return 0;
    const size_t total_rows = M * slots_per_tok;
    const size_t total_bytes = total_rows * (size_t)ERGO_RDMA_FP8B128H_ROW_BYTES;
    const size_t max_rx_bytes = ((M + (size_t)ERGO_MAX_WORLD - 1ULL) / (size_t)ERGO_MAX_WORLD) *
                                slots_per_tok * (size_t)ERGO_RDMA_FP8B128H_ROW_BYTES;
    if (total_bytes > r->tx_max_bytes || max_rx_bytes > r->max_bytes) return -1;

    int my_tok_off = 0, my_tok_cnt = 0;
    nonuniform_slice_inline(r->rank, (int)M, &my_tok_off, &my_tok_cnt);
    if (my_tok_cnt > 0 && !d_out_bf16) return -1;

    const size_t total_blks = total_rows * 64ULL;
    int pblocks = (int)((total_blks + 15ULL) / 16ULL);
    if (pblocks > 32) pblocks = 32;
    if (pblocks < 1) pblocks = 1;

    k_pack_fp8b128h_and_ring_graph<<<pblocks, 256, 0, stream>>>(
        (const __nv_bfloat16 *)d_in_bf16, r->uma_dev, r->tx_slot_stride, total_rows,
        r->ctrl_dev, r->d_gpu_ack_seq, OP_REDUCESCATTER_NU, (uint32_t)total_bytes,
        (uint32_t)ERGO_RDMA_FP8B128H_ROW_BYTES, (uint32_t)M, (uint32_t)slots_per_tok);

    const size_t my_rows = (size_t)my_tok_cnt * slots_per_tok;
    const size_t self_tx_off = (size_t)my_tok_off * slots_per_tok * (size_t)ERGO_RDMA_FP8B128H_ROW_BYTES;
    int rblocks = (int)((my_rows * 32ULL + 7ULL) / 8ULL);
    if (rblocks > 32) rblocks = 32;
    if (rblocks < 1) rblocks = 1;
    if (prefetch_ptr && prefetch_bytes > 0 && rblocks < 17) rblocks = 17;

    k_reduce4_fp8b128h_to_bf16_graph<<<rblocks, 256, 0, stream>>>(
        r->ctrl_dev, r->d_gpu_ack_seq, r->uma_dev, r->tx_slot_stride,
        r->uma_rx_dev, r->rx_slot_stride, r->rank, self_tx_off,
        (__nv_bfloat16 *)d_out_bf16, my_rows, prefetch_ptr, prefetch_bytes, NULL, 0,
        decode_l2_pf_sleep_ns());
    return 0;
}

int ergo_rdma_reducescatter_nvfp4b16e8_nonuniform(
    ergo_rdma_t *r,
    const void *d_in_bf16,
    void *d_out_bf16,
    size_t M,
    size_t slots_per_tok,
    const int32_t *d_outlier_ch,
    int n_outliers,
    const void *prefetch_ptr,
    size_t prefetch_bytes,
    cudaStream_t stream
) {
    if (!r || !d_in_bf16 || n_outliers < 0 || n_outliers > ERGO_MAX_OUTLIERS) return -1;
    if (n_outliers > 0 && !d_outlier_ch) return -1;
    if (M == 0 || slots_per_tok == 0) return 0;

    const size_t row_bytes = ergo_rdma_nvfp4b16e8_row_bytes(n_outliers);
    const size_t total_rows = M * slots_per_tok;
    const size_t total_bytes = total_rows * row_bytes;
    const size_t max_rx_bytes = ((M + (size_t)ERGO_MAX_WORLD - 1ULL) / (size_t)ERGO_MAX_WORLD) *
                                slots_per_tok * row_bytes;
    if (total_bytes > r->tx_max_bytes || max_rx_bytes > r->max_bytes) return -1;

    int my_tok_off = 0, my_tok_cnt = 0;
    nonuniform_slice_inline(r->rank, (int)M, &my_tok_off, &my_tok_cnt);
    if (my_tok_cnt > 0 && !d_out_bf16) return -1;

    const size_t total_blks = total_rows * 64ULL;
    int pblocks = (int)((total_blks + 7ULL) / 8ULL);
    if (pblocks > 32) pblocks = 32;
    if (pblocks < 1) pblocks = 1;

    k_pack_nvfp4b16e8_and_ring_graph<<<pblocks, 256, 0, stream>>>(
        (const __nv_bfloat16 *)d_in_bf16, r->uma_dev, r->tx_slot_stride, total_rows,
        d_outlier_ch, n_outliers, r->ctrl_dev, r->d_gpu_ack_seq, OP_REDUCESCATTER_NU,
        (uint32_t)total_bytes, (uint32_t)row_bytes, (uint32_t)M, (uint32_t)slots_per_tok);

    const size_t my_rows = (size_t)my_tok_cnt * slots_per_tok;
    const size_t self_tx_off = (size_t)my_tok_off * slots_per_tok * row_bytes;
    int rblocks = (int)((my_rows * 16ULL + 7ULL) / 8ULL);
    if (rblocks > 32) rblocks = 32;
    if (rblocks < 1) rblocks = 1;
    if (prefetch_ptr && prefetch_bytes > 0 && rblocks < 17) rblocks = 17;

    k_reduce4_nvfp4b16e8_to_bf16_graph<<<rblocks, 256, 0, stream>>>(
        r->ctrl_dev, r->d_gpu_ack_seq, r->uma_dev, r->tx_slot_stride,
        r->uma_rx_dev, r->rx_slot_stride, r->rank, self_tx_off,
        (__nv_bfloat16 *)d_out_bf16, my_rows, d_outlier_ch, n_outliers,
        prefetch_ptr, prefetch_bytes, NULL, 0, decode_l2_pf_sleep_ns());
    return 0;
}

/* Bit-exact match with grouped_prefill_fp8_v4.cu store_nvfp4b16e8_warp for hidden=8192, slot 0 of [M, 9, row_bytes] */
__global__ void k_pack_bf16_to_nvfp4b16e8_slot0(
    const __nv_bfloat16 *__restrict__ src_bf16,
    uint8_t *__restrict__ dst_routes9,
    ErgoOutliers ol
) {
    const size_t tok = (size_t)blockIdx.x;
    const int warp_in_blk = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int grp = (int)blockIdx.y * 8 + warp_in_blk; /* 0..63, each covers 128 elements */
    const int n0 = grp * 128;

    const size_t row_bytes = (ol.n > 0) ? (size_t)ERGO_NVFP4B16E8_SIDEBAND_ROW_BYTES
                                        : (size_t)ERGO_NVFP4B16E8_BASE_ROW_BYTES;
    uint8_t *dst_row = dst_routes9 + tok * 9ULL * row_bytes;

    const uint2 raw = *reinterpret_cast<const uint2 *>(src_bf16 + tok * 8192ULL + (size_t)(n0 + lane * 4));
    const __nv_bfloat162 p0 = *reinterpret_cast<const __nv_bfloat162 *>(&raw.x);
    const __nv_bfloat162 p1 = *reinterpret_cast<const __nv_bfloat162 *>(&raw.y);
    float2 f0 = __bfloat1622float2(p0);
    float2 f1 = __bfloat1622float2(p1);
    float x0 = f0.x, x1 = f0.y, x2 = f1.x, x3 = f1.y;

    if (ol.n > 0) {
        float *side = reinterpret_cast<float *>(dst_row + ERGO_NVFP4B16E8_BASE_ROW_BYTES);
        #pragma unroll
        for (int k = 0; k < ERGO_MAX_OUTLIERS; ++k) {
            if (k < ol.n) {
                const int d = ol.ch[k] - n0;
                if ((unsigned)d < 128u && (d >> 2) == lane) {
                    const int j = d & 3;
                    side[k] = (j == 0) ? x0 : (j == 1) ? x1 : (j == 2) ? x2 : x3;
                    if (j == 0) x0 = 0.0f;
                    if (j == 1) x1 = 0.0f;
                    if (j == 2) x2 = 0.0f;
                    if (j == 3) x3 = 0.0f;
                }
            }
        }
        if (n0 == 0 && lane >= ol.n && lane < ERGO_MAX_OUTLIERS) side[lane] = 0.0f;
    }

    float bmax = fmaxf(fmaxf(fabsf(x0), fabsf(x1)), fmaxf(fabsf(x2), fabsf(x3)));
    bmax = fmaxf(bmax, __shfl_xor_sync(0xffffffffu, bmax, 1)); /* 4 lanes = 16-elem block */
    bmax = fmaxf(bmax, __shfl_xor_sync(0xffffffffu, bmax, 2));
    float gmax = bmax;
    gmax = fmaxf(gmax, __shfl_xor_sync(0xffffffffu, gmax, 4));
    gmax = fmaxf(gmax, __shfl_xor_sync(0xffffffffu, gmax, 8));
    gmax = fmaxf(gmax, __shfl_xor_sync(0xffffffffu, gmax, 16));

    const uint32_t r = __float_as_uint(__fdiv_rn(gmax, 2688.0f));
    const uint32_t e = max((r >> 23) + ((r & 0x7fffffu) ? 1u : 0u), 1u);
    const float g = __uint_as_float(e << 23);
    const uint32_t sb = f32_to_e4m3_hw(__fdiv_rn(bmax, __fmul_rn(g, 6.0f)));
    const float eff = __fmul_rn(e4m3_to_f32_hw(sb), g);
    const float inv = eff > 0.0f ? __frcp_rn(eff) : 0.0f;
    const uint32_t code = e2m1_pack4_auto(__fmul_rn(x0, inv), __fmul_rn(x1, inv),
                                          __fmul_rn(x2, inv), __fmul_rn(x3, inv));

    reinterpret_cast<uint16_t *>(dst_row + (n0 >> 1))[lane] = (uint16_t)code;
    if ((lane & 3) == 0) dst_row[4096 + (n0 >> 4) + (lane >> 2)] = (uint8_t)sb;
    if (lane == 0) dst_row[4608 + (n0 >> 7)] = (uint8_t)e;
}

int ergo_rdma_pack_bf16_to_nvfp4b16e8_slot0(
    const void *d_in_bf16,
    void *d_routes9_nvfp4,
    size_t M,
    const int32_t *outlier_ch,
    int n_outliers,
    cudaStream_t stream
) {
    if (!d_in_bf16 || !d_routes9_nvfp4 || n_outliers < 0 || n_outliers > ERGO_MAX_OUTLIERS) return -1;
    if (M == 0) return 0;
    ErgoOutliers ol = make_outliers(outlier_ch, n_outliers);
    dim3 grid((unsigned)M, 8);
    k_pack_bf16_to_nvfp4b16e8_slot0<<<grid, 256, 0, stream>>>(
        (const __nv_bfloat16 *)d_in_bf16, (uint8_t *)d_routes9_nvfp4, ol);
    return 0;
}

__global__ void k_big_copy_and_ring(
    const uint4 *__restrict__ src,
    uint4 *__restrict__ dst,
    size_t n_vec4,
    ControlBlock *ctrl,
    uint32_t op_kind,
    uint32_t nbytes,
    uint32_t bank,
    uint32_t bseq
) {
    if (src && n_vec4 > 0) {
        size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
        size_t stride = (size_t)gridDim.x * blockDim.x;
        for (size_t i = idx; i < n_vec4; i += stride) dst[i] = src[i];
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence_system();
        uint32_t prev = atomicAdd(&ctrl->big_done_counter, 1u);
        if (prev + 1u == gridDim.x) {
            ctrl->big_done_counter = 0u;
            ctrl->big_op_kind = op_kind;
            ctrl->big_nbytes = nbytes;
            ctrl->big_slot = bseq & 1u;
            ctrl->big_bank = normalize_big_tx_bank(bank);
            asm volatile("st.release.sys.global.u32 [%0], %1;" :: "l"(&ctrl->big_req_seq), "r"(bseq));
        }
    }
}

/* Fallback 1-CTA wait kernel when !use_stream_memops: spins on ld.acquire.sys(big_ack_seq) and exits
 * so SM L1 flushes cleanly before the subsequent high-bandwidth reduce/gather kernel reads via __ldcv! */
__global__ void k_big_wait_only(const ControlBlock *ctrl, uint32_t target_bseq, uint32_t *out_slot) {
    if (threadIdx.x == 0) {
        while (true) {
            uint32_t ack;
            asm volatile("ld.acquire.sys.global.u32 %0, [%1];" : "=r"(ack) : "l"(&ctrl->big_ack_seq));
            if ((int32_t)(ack - target_bseq) >= 0) break;
            __nanosleep(32);
        }
        *out_slot = target_bseq & 1u;
        __threadfence_system();
    }
}

__global__ void k_big_wait_reduce4_bf16(
    const uint32_t *__restrict__ d_slot,
    const uint8_t *__restrict__ big_dev,
    int rank,
    uint32_t bank,
    size_t self_tx_off,
    __nv_bfloat162 *__restrict__ out,
    size_t n_pairs
) {
    uint32_t s_slot = ld_sys_u32(d_slot);
    const uint8_t *tx_base = big_dev + (size_t)((uint32_t)bank % ERGO_BIG_TX_BANKS) * ERGO_RDMA_BIG_TX_BANK_STRIDE + self_tx_off;
    const uint8_t *rx_base = big_dev + ERGO_RDMA_BIG_TX_TOTAL_BYTES + (size_t)s_slot * ERGO_MAX_WORLD * ERGO_RDMA_BIG_RX_STRIDE;
    const uint4 *v0 = reinterpret_cast<const uint4 *>(rank == 0 ? tx_base : (rx_base + 0 * ERGO_RDMA_BIG_RX_STRIDE));
    const uint4 *v1 = reinterpret_cast<const uint4 *>(rank == 1 ? tx_base : (rx_base + 1 * ERGO_RDMA_BIG_RX_STRIDE));
    const uint4 *v2 = reinterpret_cast<const uint4 *>(rank == 2 ? tx_base : (rx_base + 2 * ERGO_RDMA_BIG_RX_STRIDE));
    const uint4 *v3 = reinterpret_cast<const uint4 *>(rank == 3 ? tx_base : (rx_base + 3 * ERGO_RDMA_BIG_RX_STRIDE));
    uint4 *vo = reinterpret_cast<uint4 *>(out);
    size_t n4 = n_pairs >> 2;
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = idx; i < n4; i += stride) {
        uint4 r0 = v0[i];
        uint4 r1 = v1[i];
        uint4 r2 = v2[i];
        uint4 r3 = v3[i];
        uint4 res;
        const __nv_bfloat162 *p0 = reinterpret_cast<const __nv_bfloat162 *>(&r0);
        const __nv_bfloat162 *p1 = reinterpret_cast<const __nv_bfloat162 *>(&r1);
        const __nv_bfloat162 *p2 = reinterpret_cast<const __nv_bfloat162 *>(&r2);
        const __nv_bfloat162 *p3 = reinterpret_cast<const __nv_bfloat162 *>(&r3);
        __nv_bfloat162 *po = reinterpret_cast<__nv_bfloat162 *>(&res);
        #pragma unroll
        for (int k = 0; k < 4; k++) {
            float2 a = __bfloat1622float2(p0[k]);
            float2 b = __bfloat1622float2(p1[k]);
            float2 c = __bfloat1622float2(p2[k]);
            float2 d = __bfloat1622float2(p3[k]);
            po[k] = __floats2bfloat162_rn(((a.x + b.x) + c.x) + d.x, ((a.y + b.y) + c.y) + d.y);
        }
        vo[i] = res;
    }
}

/* High-bandwidth 128-bit L2-coherent (__ldcv) FP8B128 4-way reduce with warp-broadcast scales */
__global__ void k_big_wait_reduce4_fp8b128(
    const uint32_t *__restrict__ d_slot,
    const uint8_t *__restrict__ big_dev,
    int rank,
    uint32_t bank,
    size_t self_tx_off,
    __nv_bfloat16 *__restrict__ out_bf16,
    size_t shard_rows
) {
    uint32_t s_slot = ld_sys_u32(d_slot);
    const uint8_t *tx_base = big_dev + (size_t)((uint32_t)bank % ERGO_BIG_TX_BANKS) * ERGO_RDMA_BIG_TX_BANK_STRIDE + self_tx_off;
    const uint8_t *rx_base = big_dev + ERGO_RDMA_BIG_TX_TOTAL_BYTES + (size_t)s_slot * ERGO_MAX_WORLD * ERGO_RDMA_BIG_RX_STRIDE;
    const uint8_t *b0 = (rank == 0) ? tx_base : (rx_base + 0 * ERGO_RDMA_BIG_RX_STRIDE);
    const uint8_t *b1 = (rank == 1) ? tx_base : (rx_base + 1 * ERGO_RDMA_BIG_RX_STRIDE);
    const uint8_t *b2 = (rank == 2) ? tx_base : (rx_base + 2 * ERGO_RDMA_BIG_RX_STRIDE);
    const uint8_t *b3 = (rank == 3) ? tx_base : (rx_base + 3 * ERGO_RDMA_BIG_RX_STRIDE);

    const size_t ROW_BYTES = 8448;
    size_t wid = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    size_t total_warps = ((size_t)gridDim.x * blockDim.x) >> 5;
    int lane = threadIdx.x & 31;
    int sub_blk = lane >> 3; /* 0..3 */
    size_t total_groups = shard_rows * 16;

    for (size_t rg = wid; rg < total_groups; rg += total_warps) {
        size_t row = rg >> 4;
        size_t grp = rg & 15;
        size_t row_off = row * ROW_BYTES;
        float sc0_l = 0.0f, sc1_l = 0.0f, sc2_l = 0.0f, sc3_l = 0.0f;
        if (lane < 4) {
            size_t sc_off = row_off + 8192 + (grp * 4 + lane) * 4;
            sc0_l = __ldcv(reinterpret_cast<const float *>(b0 + sc_off));
            sc1_l = __ldcv(reinterpret_cast<const float *>(b1 + sc_off));
            sc2_l = __ldcv(reinterpret_cast<const float *>(b2 + sc_off));
            sc3_l = __ldcv(reinterpret_cast<const float *>(b3 + sc_off));
        }
        float sc0 = __shfl_sync(0xffffffffu, sc0_l, sub_blk);
        float sc1 = __shfl_sync(0xffffffffu, sc1_l, sub_blk);
        float sc2 = __shfl_sync(0xffffffffu, sc2_l, sub_blk);
        float sc3 = __shfl_sync(0xffffffffu, sc3_l, sub_blk);

        size_t q_off = row_off + grp * 512 + (size_t)lane * 16;
        uint4 q0 = __ldcv(reinterpret_cast<const uint4 *>(b0 + q_off));
        uint4 q1 = __ldcv(reinterpret_cast<const uint4 *>(b1 + q_off));
        uint4 q2 = __ldcv(reinterpret_cast<const uint4 *>(b2 + q_off));
        uint4 q3 = __ldcv(reinterpret_cast<const uint4 *>(b3 + q_off));

        const __nv_fp8_e4m3 *p0 = reinterpret_cast<const __nv_fp8_e4m3 *>(&q0);
        const __nv_fp8_e4m3 *p1 = reinterpret_cast<const __nv_fp8_e4m3 *>(&q1);
        const __nv_fp8_e4m3 *p2 = reinterpret_cast<const __nv_fp8_e4m3 *>(&q2);
        const __nv_fp8_e4m3 *p3 = reinterpret_cast<const __nv_fp8_e4m3 *>(&q3);

        __nv_bfloat162 out_vec[8];
        #pragma unroll
        for (int k = 0; k < 8; k++) {
            int j0 = k * 2, j1 = k * 2 + 1;
            float v0 = (((float)p0[j0] * sc0 + (float)p1[j0] * sc1) + (float)p2[j0] * sc2) + (float)p3[j0] * sc3;
            float v1 = (((float)p0[j1] * sc0 + (float)p1[j1] * sc1) + (float)p2[j1] * sc2) + (float)p3[j1] * sc3;
            out_vec[k] = __floats2bfloat162_rn(v0, v1);
        }
        uint4 *dst4 = reinterpret_cast<uint4 *>(out_bf16 + row * 8192 + grp * 512 + (size_t)lane * 16);
        const uint4 *src4 = reinterpret_cast<const uint4 *>(out_vec);
        dst4[0] = src4[0];
        dst4[1] = src4[1];
    }
}

/* High-bandwidth coherent (__ldcv) NVFP4B16E8 (out_fmt=4, 4672 or 4704 B/row) 4-way reduce -> BF16 [shard_rows, 8192].
 * Bit-exact decode of grouped_prefill_fp8_v4.cu / prefill_comm_kernels_v3.cu NVFP4B16E8 + FP32 outlier sideband,
 * summed in deterministic rank order (((r0 + r1) + r2) + r3). */
__global__ void k_big_wait_reduce4_nvfp4b16e8(
    const uint32_t *__restrict__ d_slot,
    const uint8_t *__restrict__ big_dev,
    int rank,
    uint32_t bank,
    size_t self_tx_off,
    __nv_bfloat16 *__restrict__ out_bf16,
    size_t shard_rows,
    ErgoOutliers ol
) {
    uint32_t s_slot = ld_sys_u32(d_slot);
    const uint8_t *tx_base = big_dev + (size_t)((uint32_t)bank % ERGO_BIG_TX_BANKS) * ERGO_RDMA_BIG_TX_BANK_STRIDE + self_tx_off;
    const uint8_t *rx_base = big_dev + ERGO_RDMA_BIG_TX_TOTAL_BYTES + (size_t)s_slot * ERGO_MAX_WORLD * ERGO_RDMA_BIG_RX_STRIDE;
    const uint8_t *b0 = (rank == 0) ? tx_base : (rx_base + 0 * ERGO_RDMA_BIG_RX_STRIDE);
    const uint8_t *b1 = (rank == 1) ? tx_base : (rx_base + 1 * ERGO_RDMA_BIG_RX_STRIDE);
    const uint8_t *b2 = (rank == 2) ? tx_base : (rx_base + 2 * ERGO_RDMA_BIG_RX_STRIDE);
    const uint8_t *b3 = (rank == 3) ? tx_base : (rx_base + 3 * ERGO_RDMA_BIG_RX_STRIDE);

    const size_t row_bytes = (ol.n > 0) ? (size_t)ERGO_NVFP4B16E8_SIDEBAND_ROW_BYTES
                                        : (size_t)ERGO_NVFP4B16E8_BASE_ROW_BYTES;
    const size_t wid = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const size_t total_warps = ((size_t)gridDim.x * blockDim.x) >> 5;
    const int lane = threadIdx.x & 31;
    const int sub_grp = lane >> 3; /* 0..3: which 128-elem group inside this 512-elem warp chunk */
    const size_t total_chunks = shard_rows * 16; /* 16 chunks of 512 elements per 8192-elem row */

    for (size_t rc = wid; rc < total_chunks; rc += total_warps) {
        const size_t row = rc >> 4;
        const size_t chunk = rc & 15;
        const size_t row_off = row * row_bytes;
        const int g = (int)(chunk * 32 + (size_t)lane); /* 0..511: 16-element block index */

        /* 1. Coherent load of 4 UE8M0 group exponents (1 u32 load per rank on lane 0, broadcast to warp) */
        uint32_t ew0 = 0, ew1 = 0, ew2 = 0, ew3 = 0;
        if (lane == 0) {
            const size_t e_off = row_off + 4608 + chunk * 4;
            ew0 = __ldcv(reinterpret_cast<const uint32_t *>(b0 + e_off));
            ew1 = __ldcv(reinterpret_cast<const uint32_t *>(b1 + e_off));
            ew2 = __ldcv(reinterpret_cast<const uint32_t *>(b2 + e_off));
            ew3 = __ldcv(reinterpret_cast<const uint32_t *>(b3 + e_off));
        }
        ew0 = __shfl_sync(0xffffffffu, ew0, 0);
        ew1 = __shfl_sync(0xffffffffu, ew1, 0);
        ew2 = __shfl_sync(0xffffffffu, ew2, 0);
        ew3 = __shfl_sync(0xffffffffu, ew3, 0);

        const uint32_t e0 = (ew0 >> (8 * sub_grp)) & 0xffu;
        const uint32_t e1 = (ew1 >> (8 * sub_grp)) & 0xffu;
        const uint32_t e2 = (ew2 >> (8 * sub_grp)) & 0xffu;
        const uint32_t e3 = (ew3 >> (8 * sub_grp)) & 0xffu;
        const float gs0 = e0 ? __uint_as_float(e0 << 23) : 0x1p-127f;
        const float gs1 = e1 ? __uint_as_float(e1 << 23) : 0x1p-127f;
        const float gs2 = e2 ? __uint_as_float(e2 << 23) : 0x1p-127f;
        const float gs3 = e3 ? __uint_as_float(e3 << 23) : 0x1p-127f;

        /* 2. Coherent load of UE4M3 block scales (32 contiguous bytes/warp) + E2M1 nibbles (256 contiguous bytes/warp) */
        const size_t sb_off = row_off + 4096 + (size_t)g;
        const uint8_t sb0 = __ldcv(b0 + sb_off);
        const uint8_t sb1 = __ldcv(b1 + sb_off);
        const uint8_t sb2 = __ldcv(b2 + sb_off);
        const uint8_t sb3 = __ldcv(b3 + sb_off);

        const size_t q_off = row_off + (size_t)g * 8;
        const uint2 q0 = __ldcv(reinterpret_cast<const uint2 *>(b0 + q_off));
        const uint2 q1 = __ldcv(reinterpret_cast<const uint2 *>(b1 + q_off));
        const uint2 q2 = __ldcv(reinterpret_cast<const uint2 *>(b2 + q_off));
        const uint2 q3 = __ldcv(reinterpret_cast<const uint2 *>(b3 + q_off));

        const float eff0 = __fmul_rn(e4m3_to_f32_hw(sb0), gs0);
        const float eff1 = __fmul_rn(e4m3_to_f32_hw(sb1), gs1);
        const float eff2 = __fmul_rn(e4m3_to_f32_hw(sb2), gs2);
        const float eff3 = __fmul_rn(e4m3_to_f32_hw(sb3), gs3);

        /* Check if this 16-element block owns any outlier channel (taken by <= 1/512 of groups) */
        uint32_t own = 0u;
        if (ol.n > 0) {
            #pragma unroll
            for (int k = 0; k < ERGO_MAX_OUTLIERS; ++k) {
                if (k < ol.n && (ol.ch[k] >> 4) == g) own |= (1u << k);
            }
        }

        /* 3. Decode & accumulate in deterministic rank order (((r0 + r1) + r2) + r3) */
        float acc[16];
        float tmp[16];

        e2m1_unpack8_auto(q0.x, tmp);
        e2m1_unpack8_auto(q0.y, tmp + 8);
        #pragma unroll
        for (int j = 0; j < 16; ++j) acc[j] = __fmul_rn(tmp[j], eff0);
        if (own) {
            const float *side0 = reinterpret_cast<const float *>(b0 + row_off + ERGO_NVFP4B16E8_BASE_ROW_BYTES);
            #pragma unroll
            for (int k = 0; k < ERGO_MAX_OUTLIERS; ++k) {
                if (own & (1u << k)) {
                    const int d = ol.ch[k] & 15;
                    const float sv = __ldcv(side0 + k);
                    #pragma unroll
                    for (int j = 0; j < 16; ++j) if (j == d) acc[j] = sv;
                }
            }
        }

        e2m1_unpack8_auto(q1.x, tmp);
        e2m1_unpack8_auto(q1.y, tmp + 8);
        #pragma unroll
        for (int j = 0; j < 16; ++j) tmp[j] = __fmul_rn(tmp[j], eff1);
        if (own) {
            const float *side1 = reinterpret_cast<const float *>(b1 + row_off + ERGO_NVFP4B16E8_BASE_ROW_BYTES);
            #pragma unroll
            for (int k = 0; k < ERGO_MAX_OUTLIERS; ++k) {
                if (own & (1u << k)) {
                    const int d = ol.ch[k] & 15;
                    const float sv = __ldcv(side1 + k);
                    #pragma unroll
                    for (int j = 0; j < 16; ++j) if (j == d) tmp[j] = sv;
                }
            }
        }
        #pragma unroll
        for (int j = 0; j < 16; ++j) acc[j] = __fadd_rn(acc[j], tmp[j]);

        e2m1_unpack8_auto(q2.x, tmp);
        e2m1_unpack8_auto(q2.y, tmp + 8);
        #pragma unroll
        for (int j = 0; j < 16; ++j) tmp[j] = __fmul_rn(tmp[j], eff2);
        if (own) {
            const float *side2 = reinterpret_cast<const float *>(b2 + row_off + ERGO_NVFP4B16E8_BASE_ROW_BYTES);
            #pragma unroll
            for (int k = 0; k < ERGO_MAX_OUTLIERS; ++k) {
                if (own & (1u << k)) {
                    const int d = ol.ch[k] & 15;
                    const float sv = __ldcv(side2 + k);
                    #pragma unroll
                    for (int j = 0; j < 16; ++j) if (j == d) tmp[j] = sv;
                }
            }
        }
        #pragma unroll
        for (int j = 0; j < 16; ++j) acc[j] = __fadd_rn(acc[j], tmp[j]);

        e2m1_unpack8_auto(q3.x, tmp);
        e2m1_unpack8_auto(q3.y, tmp + 8);
        #pragma unroll
        for (int j = 0; j < 16; ++j) tmp[j] = __fmul_rn(tmp[j], eff3);
        if (own) {
            const float *side3 = reinterpret_cast<const float *>(b3 + row_off + ERGO_NVFP4B16E8_BASE_ROW_BYTES);
            #pragma unroll
            for (int k = 0; k < ERGO_MAX_OUTLIERS; ++k) {
                if (own & (1u << k)) {
                    const int d = ol.ch[k] & 15;
                    const float sv = __ldcv(side3 + k);
                    #pragma unroll
                    for (int j = 0; j < 16; ++j) if (j == d) tmp[j] = sv;
                }
            }
        }
        #pragma unroll
        for (int j = 0; j < 16; ++j) acc[j] = __fadd_rn(acc[j], tmp[j]);

        __nv_bfloat162 out_vec[8];
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            out_vec[k] = __floats2bfloat162_rn(acc[2 * k], acc[2 * k + 1]);
        }
        uint4 *dst4 = reinterpret_cast<uint4 *>(out_bf16 + row * 8192ULL + (size_t)g * 16);
        const uint4 *src4 = reinterpret_cast<const uint4 *>(out_vec);
        dst4[0] = src4[0];
        dst4[1] = src4[1];
    }
}

__global__ void k_big_wait_gather4_u4(
    const uint32_t *__restrict__ d_slot,
    const uint8_t *__restrict__ big_dev,
    int rank,
    uint32_t bank,
    uint4 *__restrict__ out,
    size_t shard_vec4
) {
    uint32_t s_slot = ld_sys_u32(d_slot);
    const uint8_t *tx_base = big_dev + (size_t)((uint32_t)bank % ERGO_BIG_TX_BANKS) * ERGO_RDMA_BIG_TX_BANK_STRIDE;
    const uint8_t *rx_base = big_dev + ERGO_RDMA_BIG_TX_TOTAL_BYTES + (size_t)s_slot * ERGO_MAX_WORLD * ERGO_RDMA_BIG_RX_STRIDE;
    const uint4 *p0 = reinterpret_cast<const uint4 *>(rank == 0 ? tx_base : (rx_base + 0 * ERGO_RDMA_BIG_RX_STRIDE));
    const uint4 *p1 = reinterpret_cast<const uint4 *>(rank == 1 ? tx_base : (rx_base + 1 * ERGO_RDMA_BIG_RX_STRIDE));
    const uint4 *p2 = reinterpret_cast<const uint4 *>(rank == 2 ? tx_base : (rx_base + 2 * ERGO_RDMA_BIG_RX_STRIDE));
    const uint4 *p3 = reinterpret_cast<const uint4 *>(rank == 3 ? tx_base : (rx_base + 3 * ERGO_RDMA_BIG_RX_STRIDE));
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = idx; i < shard_vec4; i += stride) {
        out[0 * shard_vec4 + i] = __ldcg(p0 + i);
        out[1 * shard_vec4 + i] = __ldcg(p1 + i);
        out[2 * shard_vec4 + i] = __ldcg(p2 + i);
        out[3 * shard_vec4 + i] = __ldcg(p3 + i);
    }
}

static __device__ __forceinline__ void gather4_shard_bytes(
    const uint8_t *p0,
    const uint8_t *p1,
    const uint8_t *p2,
    const uint8_t *p3,
    int skip_rank,
    uint8_t *out,
    size_t off,
    size_t nbytes,
    size_t idx,
    size_t stride
) {
    if (nbytes == 0 || !out) return;
    const uint8_t *s0 = p0 + off;
    const uint8_t *s1 = p1 + off;
    const uint8_t *s2 = p2 + off;
    const uint8_t *s3 = p3 + off;
    if ((((uintptr_t)out & 15u) == 0u) && ((nbytes & 15u) == 0u)) {
        const size_t n4 = nbytes >> 4;
        const uint4 *v0 = reinterpret_cast<const uint4 *>(s0);
        const uint4 *v1 = reinterpret_cast<const uint4 *>(s1);
        const uint4 *v2 = reinterpret_cast<const uint4 *>(s2);
        const uint4 *v3 = reinterpret_cast<const uint4 *>(s3);
        uint4 *vo = reinterpret_cast<uint4 *>(out);
        for (size_t i = idx; i < n4; i += stride) {
            if (skip_rank != 0) vo[0 * n4 + i] = __ldcg(v0 + i);
            if (skip_rank != 1) vo[1 * n4 + i] = __ldcg(v1 + i);
            if (skip_rank != 2) vo[2 * n4 + i] = __ldcg(v2 + i);
            if (skip_rank != 3) vo[3 * n4 + i] = __ldcg(v3 + i);
        }
    } else if ((((uintptr_t)out & 3u) == 0u) && ((nbytes & 3u) == 0u)) {
        const size_t n1 = nbytes >> 2;
        const uint32_t *v0 = reinterpret_cast<const uint32_t *>(s0);
        const uint32_t *v1 = reinterpret_cast<const uint32_t *>(s1);
        const uint32_t *v2 = reinterpret_cast<const uint32_t *>(s2);
        const uint32_t *v3 = reinterpret_cast<const uint32_t *>(s3);
        uint32_t *vo = reinterpret_cast<uint32_t *>(out);
        for (size_t i = idx; i < n1; i += stride) {
            if (skip_rank != 0) vo[0 * n1 + i] = __ldcg(v0 + i);
            if (skip_rank != 1) vo[1 * n1 + i] = __ldcg(v1 + i);
            if (skip_rank != 2) vo[2 * n1 + i] = __ldcg(v2 + i);
            if (skip_rank != 3) vo[3 * n1 + i] = __ldcg(v3 + i);
        }
    } else {
        for (size_t i = idx; i < nbytes; i += stride) {
            if (skip_rank != 0) out[0 * nbytes + i] = __ldcg(s0 + i);
            if (skip_rank != 1) out[1 * nbytes + i] = __ldcg(s1 + i);
            if (skip_rank != 2) out[2 * nbytes + i] = __ldcg(s2 + i);
            if (skip_rank != 3) out[3 * nbytes + i] = __ldcg(s3 + i);
        }
    }
}

__global__ void __launch_bounds__(256, 4) k_big_wait_gather4_piggyback(
    const uint32_t *__restrict__ d_slot,
    const uint8_t *__restrict__ big_dev,
    int rank,
    uint32_t bank,
    int skip_self,
    uint8_t *__restrict__ out0, size_t off0, size_t bytes0,
    uint8_t *__restrict__ out1, size_t off1, size_t bytes1,
    uint8_t *__restrict__ out2, size_t off2, size_t bytes2
) {
    const uint32_t s_slot = ld_sys_u32(d_slot);
    const uint8_t *tx_base = big_dev + big_tx_bank_offset(bank);
    const uint8_t *rx_base = big_dev + ERGO_RDMA_BIG_TX_TOTAL_BYTES + (size_t)s_slot * ERGO_MAX_WORLD * ERGO_RDMA_BIG_RX_STRIDE;
    const uint8_t *p0 = (rank == 0) ? tx_base : (rx_base + 0 * ERGO_RDMA_BIG_RX_STRIDE);
    const uint8_t *p1 = (rank == 1) ? tx_base : (rx_base + 1 * ERGO_RDMA_BIG_RX_STRIDE);
    const uint8_t *p2 = (rank == 2) ? tx_base : (rx_base + 2 * ERGO_RDMA_BIG_RX_STRIDE);
    const uint8_t *p3 = (rank == 3) ? tx_base : (rx_base + 3 * ERGO_RDMA_BIG_RX_STRIDE);
    const int skip_rank = skip_self ? rank : -1;
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t stride = (size_t)gridDim.x * blockDim.x;
    #pragma unroll 1
    for (int s = 0; s < 3; ++s) {
        uint8_t *o = (s == 0) ? out0 : (s == 1) ? out1 : out2;
        const size_t off = (s == 0) ? off0 : (s == 1) ? off1 : off2;
        const size_t len = (s == 0) ? bytes0 : (s == 1) ? bytes1 : bytes2;
        gather4_shard_bytes(p0, p1, p2, p3, skip_rank, o, off, len, idx, stride);
    }
}

/* ---- Zero-SM StreamMemOp Helpers (with automatic kernel fallback if !use_stream_memops) ---- */

static int big_ring_doorbell(
    ergo_rdma_t *r,
    const void *d_in_or_null,
    size_t copy_bytes,
    uint32_t op_kind,
    uint32_t nbytes,
    uint32_t bank,
    cudaStream_t stream
) {
    uint32_t b = normalize_big_tx_bank(bank);
    uint32_t bseq = ++r->host_big_seq;
    uint32_t bslot = bseq & 1u;
    uint8_t *tx_bank_dev = r->big_dev + big_tx_bank_offset(b);

    if (r->use_stream_memops) {
        if (d_in_or_null && copy_bytes > 0) {
            /* Hardware Copy Engine (CE) DMA copy: 0 SMs, never blocked by compute on main_stream! */
            if (cudaMemcpyAsync(tx_bank_dev, d_in_or_null, copy_bytes, cudaMemcpyDefault, stream) != cudaSuccess) {
                return -1;
            }
        }
        CUstreamBatchMemOpParams ops[5];
        memset(ops, 0, sizeof(ops));
        ops[0].writeValue.operation = CU_STREAM_MEM_OP_WRITE_VALUE_32;
        ops[0].writeValue.address   = (CUdeviceptr)(uintptr_t)&r->ctrl_dev->big_op_kind;
        ops[0].writeValue.value     = op_kind;
        ops[0].writeValue.flags     = CU_STREAM_WRITE_VALUE_DEFAULT;

        ops[1].writeValue.operation = CU_STREAM_MEM_OP_WRITE_VALUE_32;
        ops[1].writeValue.address   = (CUdeviceptr)(uintptr_t)&r->ctrl_dev->big_nbytes;
        ops[1].writeValue.value     = nbytes;
        ops[1].writeValue.flags     = CU_STREAM_WRITE_VALUE_DEFAULT;

        ops[2].writeValue.operation = CU_STREAM_MEM_OP_WRITE_VALUE_32;
        ops[2].writeValue.address   = (CUdeviceptr)(uintptr_t)&r->ctrl_dev->big_slot;
        ops[2].writeValue.value     = bslot;
        ops[2].writeValue.flags     = CU_STREAM_WRITE_VALUE_DEFAULT;

        ops[3].writeValue.operation = CU_STREAM_MEM_OP_WRITE_VALUE_32;
        ops[3].writeValue.address   = (CUdeviceptr)(uintptr_t)&r->ctrl_dev->big_bank;
        ops[3].writeValue.value     = b;
        ops[3].writeValue.flags     = CU_STREAM_WRITE_VALUE_DEFAULT;

        ops[4].writeValue.operation = CU_STREAM_MEM_OP_WRITE_VALUE_32;
        ops[4].writeValue.address   = (CUdeviceptr)(uintptr_t)&r->ctrl_dev->big_req_seq;
        ops[4].writeValue.value     = bseq;
        ops[4].writeValue.flags     = CU_STREAM_WRITE_VALUE_DEFAULT;

        if (cuStreamBatchMemOp((CUstream)stream, 5u, ops, 0u) != CUDA_SUCCESS) {
            return -1;
        }
    } else {
        if (d_in_or_null && copy_bytes > 0) {
            size_t n_vec4 = copy_bytes / 16;
            k_big_copy_and_ring<<<64, 256, 0, stream>>>(
                (const uint4 *)d_in_or_null, (uint4 *)tx_bank_dev, n_vec4,
                r->ctrl_dev, op_kind, nbytes, b, bseq);
        } else {
            k_big_copy_and_ring<<<1, 32, 0, stream>>>(
                NULL, NULL, 0, r->ctrl_dev, op_kind, nbytes, b, bseq);
        }
    }
    return 0;
}

static int big_wait_doorbell(
    ergo_rdma_t *r,
    const uint32_t **out_d_slot,
    cudaStream_t stream
) {
    uint32_t bseq = r->host_big_seq;
    uint32_t bslot = bseq & 1u;
    if (r->use_stream_memops) {
        CUresult cr = cuStreamWaitValue32(
            (CUstream)stream,
            (CUdeviceptr)(uintptr_t)&r->ctrl_dev->big_ack_seq,
            bseq,
            CU_STREAM_WAIT_VALUE_GEQ | r->wait_flush_flag
        );
        if (cr != CUDA_SUCCESS) return -1;
        if (out_d_slot) *out_d_slot = &r->ctrl_dev->big_wait_slot_val[bslot];
    } else {
        uint32_t *d_slot = &r->ctrl_dev->big_wait_slot;
        k_big_wait_only<<<1, 32, 0, stream>>>(r->ctrl_dev, bseq, d_slot);
        if (out_d_slot) *out_d_slot = d_slot;
    }
    return 0;
}

/* ---- Non-Blocking Split Async Big Collectives (Begin + Finish) ---- */

int ergo_rdma_big_rs_begin(
    ergo_rdma_t *r,
    const void *d_in_or_null,
    size_t shard_bytes,
    int bank,
    cudaStream_t stream
) {
    if (!r || (shard_bytes & 15) != 0 || shard_bytes > ERGO_RDMA_BIG_RX_STRIDE) return -1;
    size_t total_bytes = shard_bytes * 4;
    if (total_bytes > ERGO_RDMA_BIG_TX_BANK_STRIDE) return -1;
    if (shard_bytes == 0) return 0;
    return big_ring_doorbell(r, d_in_or_null, total_bytes, OP_BIG_RS, (uint32_t)shard_bytes, (uint32_t)bank % ERGO_BIG_TX_BANKS, stream);
}

int ergo_rdma_big_rs_bf16_finish(
    ergo_rdma_t *r,
    void *d_out,
    size_t n_elems,
    int bank,
    cudaStream_t stream
) {
    if (!r || !d_out || (n_elems % 32) != 0) return -1;
    if (n_elems == 0) return 0;
    size_t shard_elems = n_elems / 4;
    size_t shard_bytes = shard_elems * 2;
    if (shard_bytes > ERGO_RDMA_BIG_RX_STRIDE || shard_bytes * 4 > ERGO_RDMA_BIG_TX_BANK_STRIDE) return -1;
    uint32_t b = (uint32_t)bank % ERGO_BIG_TX_BANKS;
    const uint32_t *d_slot = NULL;
    if (big_wait_doorbell(r, &d_slot, stream) != 0) return -1;
    k_big_wait_reduce4_bf16<<<96, 256, 0, stream>>>(
        d_slot, r->big_dev, r->rank, b, (size_t)r->rank * shard_bytes, (__nv_bfloat162 *)d_out, shard_elems / 2);
    return 0;
}

int ergo_rdma_big_rs_fp8b128_finish(
    ergo_rdma_t *r,
    void *d_out_bf16,
    size_t total_rows,
    int bank,
    cudaStream_t stream
) {
    const size_t ROW_BYTES = 8448;
    if (!r || !d_out_bf16 || (total_rows % 4) != 0) return -1;
    if (total_rows == 0) return 0;
    size_t shard_rows = total_rows / 4;
    size_t shard_bytes = shard_rows * ROW_BYTES;
    if (shard_bytes > ERGO_RDMA_BIG_RX_STRIDE || shard_bytes * 4 > ERGO_RDMA_BIG_TX_BANK_STRIDE) return -1;
    uint32_t b = (uint32_t)bank % ERGO_BIG_TX_BANKS;
    const uint32_t *d_slot = NULL;
    if (big_wait_doorbell(r, &d_slot, stream) != 0) return -1;
    k_big_wait_reduce4_fp8b128<<<128, 256, 0, stream>>>(
        d_slot, r->big_dev, r->rank, b, (size_t)r->rank * shard_bytes, (__nv_bfloat16 *)d_out_bf16, shard_rows);
    return 0;
}

int ergo_rdma_big_rs_nvfp4b16e8_finish(
    ergo_rdma_t *r,
    void *d_out_bf16,
    size_t total_rows,
    const int32_t *outlier_ch,
    int n_outliers,
    int bank,
    cudaStream_t stream
) {
    if (!r || !d_out_bf16 || (total_rows % 4) != 0 || n_outliers < 0 || n_outliers > ERGO_MAX_OUTLIERS) return -1;
    if (total_rows == 0) return 0;
    size_t row_bytes = ergo_rdma_nvfp4b16e8_row_bytes(n_outliers);
    size_t shard_rows = total_rows / 4;
    size_t shard_bytes = shard_rows * row_bytes;
    if (shard_bytes > ERGO_RDMA_BIG_RX_STRIDE || shard_bytes * 4 > ERGO_RDMA_BIG_TX_BANK_STRIDE) return -1;
    uint32_t b = (uint32_t)bank % ERGO_BIG_TX_BANKS;
    ErgoOutliers ol = make_outliers(outlier_ch, n_outliers);
    const uint32_t *d_slot = NULL;
    if (big_wait_doorbell(r, &d_slot, stream) != 0) return -1;
    k_big_wait_reduce4_nvfp4b16e8<<<128, 256, 0, stream>>>(
        d_slot, r->big_dev, r->rank, b, (size_t)r->rank * shard_bytes, (__nv_bfloat16 *)d_out_bf16, shard_rows, ol);
    return 0;
}

int ergo_rdma_big_allgather_begin(
    ergo_rdma_t *r,
    const void *d_in_or_null,
    size_t shard_bytes,
    int bank,
    cudaStream_t stream
) {
    if (!r || (shard_bytes & 15) != 0 || shard_bytes > ERGO_RDMA_BIG_RX_STRIDE) return -1;
    if (shard_bytes == 0) return 0;
    return big_ring_doorbell(r, d_in_or_null, shard_bytes, OP_BIG_AG, (uint32_t)shard_bytes, (uint32_t)bank % ERGO_BIG_TX_BANKS, stream);
}

int ergo_rdma_big_allgather_finish(
    ergo_rdma_t *r,
    void *d_out,
    size_t shard_bytes,
    int bank,
    cudaStream_t stream
) {
    if (!r || !d_out || (shard_bytes & 15) != 0 || shard_bytes > ERGO_RDMA_BIG_RX_STRIDE) return -1;
    if (shard_bytes == 0) return 0;
    uint32_t b = (uint32_t)bank % ERGO_BIG_TX_BANKS;
    const uint32_t *d_slot = NULL;
    if (big_wait_doorbell(r, &d_slot, stream) != 0) return -1;
    if (r->use_stream_memops) {
        /* 0-SM Hardware Copy Engine (CE) gather: never steals SMs from gp_v4 on main_stream! */
        uint32_t bslot = r->host_big_seq & 1u;
        const uint8_t *tx_bank_dev = r->big_dev + (size_t)b * ERGO_RDMA_BIG_TX_BANK_STRIDE;
        const uint8_t *rx_slot_base = r->big_dev + ERGO_RDMA_BIG_TX_TOTAL_BYTES +
                                      (size_t)bslot * ERGO_MAX_WORLD * ERGO_RDMA_BIG_RX_STRIDE;
        uint8_t *out_bytes = (uint8_t *)d_out;
        for (int p = 0; p < r->world_size; p++) {
            const uint8_t *src = (p == r->rank)
                               ? tx_bank_dev
                               : (rx_slot_base + (size_t)p * ERGO_RDMA_BIG_RX_STRIDE);
            if (cudaMemcpyAsync(out_bytes + (size_t)p * shard_bytes, src, shard_bytes,
                                cudaMemcpyDefault, stream) != cudaSuccess) {
                return -1;
            }
        }
    } else {
        size_t n_vec4 = shard_bytes / 16;
        k_big_wait_gather4_u4<<<96, 256, 0, stream>>>(d_slot, r->big_dev, r->rank, b, (uint4 *)d_out, n_vec4);
    }
    return 0;
}

int ergo_rdma_big_wait_only_ptrs(
    ergo_rdma_t *r,
    const uint32_t **out_d_slot,
    const uint8_t **out_big_dev,
    cudaStream_t stream
) {
    if (!r) return -1;
    const uint32_t *d_slot = NULL;
    if (big_wait_doorbell(r, &d_slot, stream) != 0) return -1;
    if (out_d_slot) *out_d_slot = d_slot;
    if (out_big_dev) *out_big_dev = r->big_dev;
    return 0;
}

/* ---- Synchronous-on-stream Explicit-Bank & Legacy Big Collectives ---- */

int ergo_rdma_big_allreduce_bf16(ergo_rdma_t *r, const void *d_in, void *d_out, size_t n_elems, cudaStream_t stream) {
    if (!r || !d_in || !d_out || (n_elems & 7) != 0) return -1;
    if (n_elems == 0) return 0;
    size_t nbytes = n_elems * 2;
    if (nbytes > ERGO_RDMA_BIG_RX_STRIDE) return -1;
    if (big_ring_doorbell(r, d_in, nbytes, OP_BIG_AR, (uint32_t)nbytes, 0u, stream) != 0) return -1;
    const uint32_t *d_slot = NULL;
    if (big_wait_doorbell(r, &d_slot, stream) != 0) return -1;
    k_big_wait_reduce4_bf16<<<96, 256, 0, stream>>>(
        d_slot, r->big_dev, r->rank, 0, 0, (__nv_bfloat162 *)d_out, n_elems / 2);
    return 0;
}

int ergo_rdma_big_rs_bf16_bank(
    ergo_rdma_t *r, const void *d_in, void *d_out, size_t n_elems, int bank, cudaStream_t stream
) {
    if (!r || !d_in || !d_out || (n_elems % 32) != 0) return -1;
    if (n_elems == 0) return 0;
    size_t shard_bytes = (n_elems / 4) * 2;
    if (ergo_rdma_big_rs_begin(r, d_in, shard_bytes, bank, stream) != 0) return -1;
    return ergo_rdma_big_rs_bf16_finish(r, d_out, n_elems, bank, stream);
}

int ergo_rdma_big_rs_bf16(ergo_rdma_t *r, const void *d_in, void *d_out, size_t n_elems, cudaStream_t stream) {
    return ergo_rdma_big_rs_bf16_bank(r, d_in, d_out, n_elems, 0, stream);
}

int ergo_rdma_big_rs_fp8b128_zerocopy_bank(
    ergo_rdma_t *r, void *d_out_bf16, size_t total_rows, int bank, cudaStream_t stream
) {
    if (!r || !d_out_bf16 || (total_rows % 4) != 0) return -1;
    if (total_rows == 0) return 0;
    size_t shard_bytes = (total_rows / 4) * 8448ULL;
    if (ergo_rdma_big_rs_begin(r, NULL, shard_bytes, bank, stream) != 0) return -1;
    return ergo_rdma_big_rs_fp8b128_finish(r, d_out_bf16, total_rows, bank, stream);
}

int ergo_rdma_big_rs_fp8b128_zerocopy(ergo_rdma_t *r, void *d_out_bf16, size_t total_rows, cudaStream_t stream) {
    return ergo_rdma_big_rs_fp8b128_zerocopy_bank(r, d_out_bf16, total_rows, 0, stream);
}

int ergo_rdma_big_rs_nvfp4b16e8_zerocopy_bank(
    ergo_rdma_t *r,
    void *d_out_bf16,
    size_t total_rows,
    const int32_t *outlier_ch,
    int n_outliers,
    int bank,
    cudaStream_t stream
) {
    if (!r || !d_out_bf16 || (total_rows % 4) != 0 || n_outliers < 0 || n_outliers > ERGO_MAX_OUTLIERS) return -1;
    if (total_rows == 0) return 0;
    size_t shard_bytes = (total_rows / 4) * ergo_rdma_nvfp4b16e8_row_bytes(n_outliers);
    if (ergo_rdma_big_rs_begin(r, NULL, shard_bytes, bank, stream) != 0) return -1;
    return ergo_rdma_big_rs_nvfp4b16e8_finish(r, d_out_bf16, total_rows, outlier_ch, n_outliers, bank, stream);
}

int ergo_rdma_big_rs_nvfp4b16e8_zerocopy(
    ergo_rdma_t *r,
    void *d_out_bf16,
    size_t total_rows,
    const int32_t *outlier_ch,
    int n_outliers,
    cudaStream_t stream
) {
    return ergo_rdma_big_rs_nvfp4b16e8_zerocopy_bank(r, d_out_bf16, total_rows, outlier_ch, n_outliers, 0, stream);
}

int ergo_rdma_big_allgather_bytes_bank(
    ergo_rdma_t *r, const void *d_in, void *d_out, size_t shard_bytes, int bank, cudaStream_t stream
) {
    if (!r || !d_in || !d_out || (shard_bytes & 15) != 0) return -1;
    if (shard_bytes == 0) return 0;
    if (ergo_rdma_big_allgather_begin(r, d_in, shard_bytes, bank, stream) != 0) return -1;
    return ergo_rdma_big_allgather_finish(r, d_out, shard_bytes, bank, stream);
}

int ergo_rdma_big_allgather_bytes(ergo_rdma_t *r, const void *d_in, void *d_out, size_t shard_bytes, cudaStream_t stream) {
    return ergo_rdma_big_allgather_bytes_bank(r, d_in, d_out, shard_bytes, 0, stream);
}

int ergo_rdma_big_allgather_piggyback_bank(
    ergo_rdma_t *r,
    const void *d_in0, void *d_out0, size_t bytes0,
    const void *d_in1, void *d_out1, size_t bytes1,
    const void *d_in2, void *d_out2, size_t bytes2,
    int bank,
    cudaStream_t stream
) {
    if (!r) return -1;
    if (bytes0 == 0 && bytes1 == 0 && bytes2 == 0) return 0;
    if ((bytes0 > 0 && (!d_in0 || !d_out0)) ||
        (bytes1 > 0 && (!d_in1 || !d_out1)) ||
        (bytes2 > 0 && (!d_in2 || !d_out2))) {
        return -1;
    }

    const size_t off0 = 0;
    const size_t off1 = ergo_rdma_big_piggyback_align16(bytes0);
    const size_t off2 = off1 + ergo_rdma_big_piggyback_align16(bytes1);
    const size_t total_bytes = ergo_rdma_big_piggyback_align16(off2 + bytes2);
    if (total_bytes > ERGO_RDMA_BIG_RX_STRIDE) return -1;

    /* Auto-select disjoint AG-TX bank if any shard already resides in ergo_rdma_big_ag_tx_bank_ptr(r, bank) */
    const uint32_t ab = (uint32_t)bank % (uint32_t)ERGO_RDMA_BIG_AG_TX_BANKS;
    const uint32_t ag_bank_id = (uint32_t)ERGO_BIG_TX_BANKS + ab;
    uint8_t *ag_tx_dev = r->big_dev + big_tx_bank_offset(ag_bank_id);
    const int in_ag_bank =
        (bytes0 > 0 && (const uint8_t *)d_in0 == ag_tx_dev + off0) ||
        (bytes1 > 0 && (const uint8_t *)d_in1 == ag_tx_dev + off1) ||
        (bytes2 > 0 && (const uint8_t *)d_in2 == ag_tx_dev + off2);
    if (in_ag_bank && total_bytes > ERGO_RDMA_BIG_AG_TX_BANK_STRIDE) return -1;

    const uint32_t tx_bank_id = in_ag_bank ? ag_bank_id : ((uint32_t)bank % (uint32_t)ERGO_BIG_TX_BANKS);
    uint8_t *tx_bank_dev = r->big_dev + big_tx_bank_offset(tx_bank_id);

    /* 1. Pack up to 3 device shards into Big-MR TX bank via 0-SM CE (skip any shard already in-place!) */
    if (bytes0 > 0 && (const uint8_t *)d_in0 != tx_bank_dev + off0 &&
        cudaMemcpyAsync(tx_bank_dev + off0, d_in0, bytes0, cudaMemcpyDefault, stream) != cudaSuccess) return -1;
    if (bytes1 > 0 && (const uint8_t *)d_in1 != tx_bank_dev + off1 &&
        cudaMemcpyAsync(tx_bank_dev + off1, d_in1, bytes1, cudaMemcpyDefault, stream) != cudaSuccess) return -1;
    if (bytes2 > 0 && (const uint8_t *)d_in2 != tx_bank_dev + off2 &&
        cudaMemcpyAsync(tx_bank_dev + off2, d_in2, bytes2, cudaMemcpyDefault, stream) != cudaSuccess) return -1;

    /* 2. Kick off ONE 0-SM zero-incast Big-AG over the combined piggyback payload */
    if (big_ring_doorbell(r, NULL, 0, OP_BIG_AG, (uint32_t)total_bytes, tx_bank_id, stream) != 0) return -1;

    /* 2B. While RDMA is in flight over the wire, overlap local rank's 25% shard directly from fast
     * GPU memory (d_in -> d_out[rank], skipping copy completely if aliased, zero slow sysmem read!). */
    if (r->use_stream_memops) {
        if (bytes0 > 0) {
            uint8_t *self0 = (uint8_t *)d_out0 + (size_t)r->rank * bytes0;
            if (self0 != (const uint8_t *)d_in0 &&
                cudaMemcpyAsync(self0, d_in0, bytes0, cudaMemcpyDefault, stream) != cudaSuccess) return -1;
        }
        if (bytes1 > 0) {
            uint8_t *self1 = (uint8_t *)d_out1 + (size_t)r->rank * bytes1;
            if (self1 != (const uint8_t *)d_in1 &&
                cudaMemcpyAsync(self1, d_in1, bytes1, cudaMemcpyDefault, stream) != cudaSuccess) return -1;
        }
        if (bytes2 > 0) {
            uint8_t *self2 = (uint8_t *)d_out2 + (size_t)r->rank * bytes2;
            if (self2 != (const uint8_t *)d_in2 &&
                cudaMemcpyAsync(self2, d_in2, bytes2, cudaMemcpyDefault, stream) != cudaSuccess) return -1;
        }
    }

    const uint32_t *d_slot = NULL;
    if (big_wait_doorbell(r, &d_slot, stream) != 0) return -1;

    /* 3. Unpack only the 3 remote peers' shards into d_out0 / d_out1 / d_out2 */
    if (r->use_stream_memops) {
        /* 0-SM Copy Engine unpack: never steals SMs from gp_v6 on compute stream! */
        const uint32_t bslot = r->host_big_seq & 1u;
        const uint8_t *rx_slot_base = r->big_dev + ERGO_RDMA_BIG_TX_TOTAL_BYTES +
                                      (size_t)bslot * ERGO_MAX_WORLD * ERGO_RDMA_BIG_RX_STRIDE;
        for (int p = 0; p < r->world_size; p++) {
            if (p == r->rank) continue; /* Already copied while RDMA was in flight! */
            const uint8_t *src_p = rx_slot_base + (size_t)p * ERGO_RDMA_BIG_RX_STRIDE;
            if (bytes0 > 0 &&
                cudaMemcpyAsync((uint8_t *)d_out0 + (size_t)p * bytes0, src_p + off0, bytes0,
                                cudaMemcpyDefault, stream) != cudaSuccess) {
                return -1;
            }
            if (bytes1 > 0 &&
                cudaMemcpyAsync((uint8_t *)d_out1 + (size_t)p * bytes1, src_p + off1, bytes1,
                                cudaMemcpyDefault, stream) != cudaSuccess) {
                return -1;
            }
            if (bytes2 > 0 &&
                cudaMemcpyAsync((uint8_t *)d_out2 + (size_t)p * bytes2, src_p + off2, bytes2,
                                cudaMemcpyDefault, stream) != cudaSuccess) {
                return -1;
            }
        }
    } else {
        k_big_wait_gather4_piggyback<<<96, 256, 0, stream>>>(
            d_slot, r->big_dev, r->rank, tx_bank_id, 0,
            (uint8_t *)d_out0, off0, bytes0,
            (uint8_t *)d_out1, off1, bytes1,
            (uint8_t *)d_out2, off2, bytes2);
    }
    return 0;
}

int ergo_rdma_big_allgather_piggyback_zerocopy_bank(
    ergo_rdma_t *r,
    void *d_out0, size_t bytes0,
    void *d_out1, size_t bytes1,
    void *d_out2, size_t bytes2,
    int bank,
    int self_already_written,
    cudaStream_t stream
) {
    if (!r) return -1;
    if (bytes0 == 0 && bytes1 == 0 && bytes2 == 0) return 0;
    if ((bytes0 > 0 && !d_out0) ||
        (bytes1 > 0 && !d_out1) ||
        (bytes2 > 0 && !d_out2)) {
        return -1;
    }

    const size_t off0 = 0;
    const size_t off1 = ergo_rdma_big_piggyback_align16(bytes0);
    const size_t off2 = off1 + ergo_rdma_big_piggyback_align16(bytes1);
    const size_t total_bytes = ergo_rdma_big_piggyback_align16(off2 + bytes2);
    if (total_bytes > ERGO_RDMA_BIG_AG_TX_BANK_STRIDE || total_bytes > ERGO_RDMA_BIG_RX_STRIDE) return -1;

    const uint32_t ab = (uint32_t)bank % (uint32_t)ERGO_RDMA_BIG_AG_TX_BANKS;
    const uint32_t tx_bank_id = (uint32_t)ERGO_BIG_TX_BANKS + ab;
    const uint8_t *tx_bank_dev = r->big_dev + big_tx_bank_offset(tx_bank_id);

    /* Step 1 TX copy SKIPPED: SM producer already wrote packed shards to ag_tx_bank[bank] at off0/off1/off2! */
    if (big_ring_doorbell(r, NULL, 0, OP_BIG_AG, (uint32_t)total_bytes, tx_bank_id, stream) != 0) return -1;

    /* Step 2B: If self shard was not already dual-written by SM producer, overlap self copy while RDMA runs */
    if (!self_already_written && r->use_stream_memops) {
        if (bytes0 > 0 &&
            cudaMemcpyAsync((uint8_t *)d_out0 + (size_t)r->rank * bytes0, tx_bank_dev + off0, bytes0,
                            cudaMemcpyDefault, stream) != cudaSuccess) return -1;
        if (bytes1 > 0 &&
            cudaMemcpyAsync((uint8_t *)d_out1 + (size_t)r->rank * bytes1, tx_bank_dev + off1, bytes1,
                            cudaMemcpyDefault, stream) != cudaSuccess) return -1;
        if (bytes2 > 0 &&
            cudaMemcpyAsync((uint8_t *)d_out2 + (size_t)r->rank * bytes2, tx_bank_dev + off2, bytes2,
                            cudaMemcpyDefault, stream) != cudaSuccess) return -1;
    }

    const uint32_t *d_slot = NULL;
    if (big_wait_doorbell(r, &d_slot, stream) != 0) return -1;

    /* Step 3: Unpack ONLY the 3 remote peers' shards into d_out0 / d_out1 / d_out2 */
    if (r->use_stream_memops) {
        const uint32_t bslot = r->host_big_seq & 1u;
        const uint8_t *rx_slot_base = r->big_dev + ERGO_RDMA_BIG_TX_TOTAL_BYTES +
                                      (size_t)bslot * ERGO_MAX_WORLD * ERGO_RDMA_BIG_RX_STRIDE;
        for (int p = 0; p < r->world_size; p++) {
            if (p == r->rank) continue;
            const uint8_t *src_p = rx_slot_base + (size_t)p * ERGO_RDMA_BIG_RX_STRIDE;
            if (bytes0 > 0 &&
                cudaMemcpyAsync((uint8_t *)d_out0 + (size_t)p * bytes0, src_p + off0, bytes0,
                                cudaMemcpyDefault, stream) != cudaSuccess) {
                return -1;
            }
            if (bytes1 > 0 &&
                cudaMemcpyAsync((uint8_t *)d_out1 + (size_t)p * bytes1, src_p + off1, bytes1,
                                cudaMemcpyDefault, stream) != cudaSuccess) {
                return -1;
            }
            if (bytes2 > 0 &&
                cudaMemcpyAsync((uint8_t *)d_out2 + (size_t)p * bytes2, src_p + off2, bytes2,
                                cudaMemcpyDefault, stream) != cudaSuccess) {
                return -1;
            }
        }
    } else {
        k_big_wait_gather4_piggyback<<<96, 256, 0, stream>>>(
            d_slot, r->big_dev, r->rank, tx_bank_id, self_already_written ? 1 : 0,
            (uint8_t *)d_out0, off0, bytes0,
            (uint8_t *)d_out1, off1, bytes1,
            (uint8_t *)d_out2, off2, bytes2);
    }
    return 0;
}

static uint64_t read_u64_file(const char *path) {
    FILE *f = fopen(path, "r");
    if (!f) return 0;
    unsigned long long v = 0;
    if (fscanf(f, "%llu", &v) != 1) v = 0;
    fclose(f);
    return (uint64_t)v;
}

void ergo_rdma_read_hw_errors(const ergo_rdma_t *r, uint64_t *oos_out, uint64_t *seq_err_out) {
    uint64_t oos = 0, seq = 0;
    for (int rail = 0; rail < r->num_rails; rail++) {
        char p1[256], p2[256];
        snprintf(p1, sizeof(p1), "/sys/class/infiniband/%s/ports/1/hw_counters/out_of_sequence", r->rails[rail].hca_name);
        snprintf(p2, sizeof(p2), "/sys/class/infiniband/%s/ports/1/hw_counters/packet_seq_err", r->rails[rail].hca_name);
        oos += read_u64_file(p1);
        seq += read_u64_file(p2);
    }
    if (oos_out) *oos_out = oos;
    if (seq_err_out) *seq_err_out = seq;
}
