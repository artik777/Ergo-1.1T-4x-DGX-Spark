#pragma once
/*
 * cluster_rpc.h — Ultra-low-latency (~10us) TCP_NODELAY lockstep RPC between Rank 0 (head)
 * and Ranks 1..3 (workers) over the 200G 10.0.0.x interface.
 */
#include <arpa/inet.h>
#include <errno.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
#include <sys/socket.h>
#include <unistd.h>

enum ErgoRpcCmd : uint32_t {
    RPC_CMD_NONE     = 0,
    RPC_CMD_PREFILL  = 1,
    RPC_CMD_DECODE   = 2,
    RPC_CMD_SEQ_FREE = 3,
    RPC_CMD_SHUTDOWN = 99,
};

struct ErgoRpcMsg {
    uint32_t cmd;
    int32_t  seq_id;
    int32_t  pos_offset;
    int32_t  num_tokens;
    int32_t  last_token_id;
    float    temperature;
    float    top_p;
    uint32_t pad0;
    uint64_t rng_seed;
};

struct ErgoClusterRpc {
    int rank;
    int world_size;
    int peer_fds[4]; /* rank 0 uses [1..3]; workers use [0] */
};

static int rpc_send_all(int fd, const void *buf, size_t n) {
    const uint8_t *p = (const uint8_t *)buf;
    while (n > 0) {
        ssize_t r = send(fd, p, n, MSG_NOSIGNAL);
        if (r <= 0) {
            if (r < 0 && errno == EINTR) continue;
            return -1;
        }
        p += r;
        n -= (size_t)r;
    }
    return 0;
}

static int rpc_recv_all(int fd, void *buf, size_t n) {
    uint8_t *p = (uint8_t *)buf;
    while (n > 0) {
        ssize_t r = recv(fd, p, n, 0);
        if (r <= 0) {
            if (r < 0 && errno == EINTR) continue;
            return -1;
        }
        p += r;
        n -= (size_t)r;
    }
    return 0;
}

static void rpc_set_nodelay(int fd) {
    int one = 1;
    setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
}

static int ergo_rpc_init(ErgoClusterRpc *rpc, int rank, int world_size, const char *head_ip, int port) {
    memset(rpc, 0, sizeof(*rpc));
    rpc->rank = rank;
    rpc->world_size = world_size;
    for (int i = 0; i < 4; i++) rpc->peer_fds[i] = -1;

    if (rank == 0) {
        int srv = socket(AF_INET, SOCK_STREAM, 0);
        if (srv < 0) return -1;
        int one = 1;
        setsockopt(srv, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
        struct sockaddr_in addr;
        memset(&addr, 0, sizeof(addr));
        addr.sin_family = AF_INET;
        addr.sin_port = htons((uint16_t)port);
        addr.sin_addr.s_addr = INADDR_ANY;
        if (bind(srv, (struct sockaddr *)&addr, sizeof(addr)) != 0 || listen(srv, 8) != 0) {
            close(srv);
            return -1;
        }
        for (int i = 1; i < world_size; i++) {
            int cfd = accept(srv, NULL, NULL);
            if (cfd < 0) { close(srv); return -1; }
            rpc_set_nodelay(cfd);
            int32_t wrank = -1;
            if (rpc_recv_all(cfd, &wrank, sizeof(wrank)) != 0 || wrank <= 0 || wrank >= world_size) {
                close(cfd); close(srv); return -1;
            }
            rpc->peer_fds[wrank] = cfd;
        }
        close(srv);
    } else {
        int cfd = -1;
        for (int attempt = 0; attempt < 1200; attempt++) {
            cfd = socket(AF_INET, SOCK_STREAM, 0);
            struct sockaddr_in addr;
            memset(&addr, 0, sizeof(addr));
            addr.sin_family = AF_INET;
            addr.sin_port = htons((uint16_t)port);
            inet_pton(AF_INET, head_ip, &addr.sin_addr);
            if (connect(cfd, (struct sockaddr *)&addr, sizeof(addr)) == 0) break;
            close(cfd);
            cfd = -1;
            usleep(50000);
        }
        if (cfd < 0) return -1;
        rpc_set_nodelay(cfd);
        int32_t my_rank = rank;
        if (rpc_send_all(cfd, &my_rank, sizeof(my_rank)) != 0) { close(cfd); return -1; }
        rpc->peer_fds[0] = cfd;
    }
    return 0;
}

static void ergo_rpc_bcast(ErgoClusterRpc *rpc, const ErgoRpcMsg *msg, const void *extra, size_t extra_bytes) {
    if (rpc->rank != 0) return;
    for (int r = 1; r < rpc->world_size; r++) {
        if (rpc->peer_fds[r] >= 0) {
            rpc_send_all(rpc->peer_fds[r], msg, sizeof(*msg));
            if (extra && extra_bytes > 0) rpc_send_all(rpc->peer_fds[r], extra, extra_bytes);
        }
    }
}

static int ergo_rpc_recv(ErgoClusterRpc *rpc, ErgoRpcMsg *msg) {
    if (rpc->rank == 0 || rpc->peer_fds[0] < 0) return -1;
    return rpc_recv_all(rpc->peer_fds[0], msg, sizeof(*msg));
}

static void ergo_rpc_destroy(ErgoClusterRpc *rpc) {
    for (int i = 0; i < 4; i++) {
        if (rpc->peer_fds[i] >= 0) { close(rpc->peer_fds[i]); rpc->peer_fds[i] = -1; }
    }
}
