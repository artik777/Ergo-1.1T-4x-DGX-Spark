/*
 * test_generate_cli.cpp — Standalone 4-Spark TP4 generation & C1 speculative benchmark driver
 * for libergo_fast.so (zero Python, zero PyTorch).
 *
 * Usage:
 *   ./build/test_generate_cli <rank 0..3> <pack_path> [max_tokens=128] [kv_tokens=524288] [dspark_pack_path]
 */
#include "../include/ergo_fast.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static double now_s() {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

int main(int argc, char **argv) {
    if (argc < 3) {
        fprintf(stderr, "Usage: %s <rank 0..3> <pack_path> [max_tokens=128] [kv_tokens=524288] [dspark_pack]\n", argv[0]);
        return 1;
    }
    int rank = atoi(argv[1]);
    const char *pack_path = argv[2];
    int max_tokens = (argc >= 4) ? atoi(argv[3]) : 128;
    uint32_t kv_toks = (argc >= 5) ? (uint32_t)atoi(argv[4]) : 524288u;
    const char *dspark_path = (argc >= 6 && argv[5][0]) ? argv[5] : NULL;
    const char *eagle3_env = getenv("ERGO_EAGLE3_PACK");
    const char *eagle3_path = (eagle3_env && eagle3_env[0]) ? eagle3_env : NULL;

    ergo_config_t cfg = {};
    cfg.abi_version = ERGO_FAST_ABI_VERSION;
    cfg.rank = rank;
    cfg.world_size = 4;
    cfg.pack_path = pack_path;
    cfg.dspark_path = dspark_path;
    cfg.eagle3_pack_path = eagle3_path;
    cfg.peer_addrs = "10.0.0.1,10.0.0.2,10.0.0.3,10.0.0.4";
    cfg.roce_hcas = "rocep1s0f1,roceP2p1s0f1";
    cfg.roce_tc = 106; /* DSCP 26 + ECT(0) */
    cfg.roce_sl = 3;   /* PFC prio 3 */
    cfg.max_model_len = kv_toks;
    cfg.kv_cache_tokens = kv_toks;
    cfg.max_batch_size = 1;
    cfg.spec_k = (dspark_path || eagle3_path) ? 7 : 0;
    cfg.spec_tree_width = 1;
    cfg.flags = 1;

    char err[512] = {0};
    ergo_engine_t *eng = NULL;
    double t0 = now_s();
    if (ergo_init(&cfg, &eng, err, sizeof(err)) != 0) {
        fprintf(stderr, "[rank %d] ergo_init failed: %s\n", rank, err);
        return 1;
    }
    double load_s = now_s() - t0;
    if (rank == 0) {
        printf("[ergo-fast] rank 0 initialized in %.2fs (pack=%s, drafter=%s, kv=%u)\n",
               load_s, pack_path,
               eagle3_path ? eagle3_path : (dspark_path ? dspark_path : "OFF"),
               kv_toks);
        fflush(stdout);
    }

    int32_t prompt[512] = {2, 1120, 5339, 544, 8630, 593};
    int plen = 6;
    const char *env_ids = getenv("ERGO_PROMPT_IDS");
    if (env_ids && *env_ids) {
        plen = 0;
        const char *p = env_ids;
        while (*p && plen < 512) {
            prompt[plen++] = atoi(p);
            const char *c = strchr(p, ',');
            p = c ? c + 1 : "";
        }
    }

    ergo_stats_t st0 = {}, st1 = {};
    ergo_get_stats(eng, &st0);

    ergo_prefill_req_t preq = {};
    preq.num_tokens = plen;
    preq.token_ids = prompt;
    preq.seq_id = 0;
    preq.pos_offset = 0;
    int32_t tok = 0;
    float pf_ms = 0.0f;
    ergo_prefill(eng, &preq, &tok, &pf_ms);

    if (rank == 0) {
        printf("[ergo-fast] prefill(%d tok): %.2f ms -> first_tok=%d\n", plen, pf_ms, tok);
        printf("tokens: %d", tok);
        fflush(stdout);
    }

    int generated = 1;
    int steps = 0;
    double total_ms = 0.0;
    double total_draft_ms = 0.0;
    double warm_ms = 0.0;
    int warm_toks = 0;
    int warm_steps = 0;

    while (generated < max_tokens) {
        ergo_decode_req_t dreq = {};
        dreq.seq_id = 0;
        dreq.last_token_id = tok;
        dreq.temperature = 0.0f;
        dreq.top_p = 1.0f;
        ergo_decode_out_t dout = {};
        ergo_decode_step(eng, &dreq, &dout);
        int n = dout.num_accepted;
        for (int i = 0; i < n && generated < max_tokens; i++) {
            tok = dout.tokens[i];
            generated++;
            if (rank == 0) printf(" %d", tok);
        }
        if (rank == 0) fflush(stdout);
        total_ms += dout.step_ms;
        total_draft_ms += dout.rdma_ms;
        if (steps >= 2) {
            warm_ms += dout.step_ms;
            warm_toks += n;
            warm_steps++;
        }
        steps++;
    }

    ergo_get_stats(eng, &st1);
    if (rank == 0) {
        double tps = (warm_ms > 0.0) ? (warm_toks * 1000.0 / warm_ms) : ((generated - 1) * 1000.0 / total_ms);
        double avg_step = (warm_steps > 0) ? (warm_ms / warm_steps) : (total_ms / (steps ? steps : 1));
        double avg_emit = (warm_steps > 0) ? ((double)warm_toks / warm_steps) : ((double)(generated - 1) / (steps ? steps : 1));
        double avg_draft = steps ? (total_draft_ms / steps) : 0.0;
        double acc_rate = st1.total_spec_drafted ? (100.0 * st1.total_spec_accepted / st1.total_spec_drafted) : 0.0;
        printf("\n[ergo-fast] C1 %s: %.2f tok/s | %.2f ms/step (draft=%.2f ms) | %.2f tok/step (acc=%.1f%%, %llu/%llu) | "
               "steps=%d toks=%d | RoCE err: OOS=+%llu SEQ=+%llu\n",
               eagle3_path ? "EAGLE3+SAM" : (dspark_path ? "DSpark+SAM" : "K=0"),
               tps, avg_step, avg_draft, avg_emit, acc_rate,
               (unsigned long long)st1.total_spec_accepted,
               (unsigned long long)st1.total_spec_drafted,
               steps, generated,
               (unsigned long long)(st1.roce_oos_errors - st0.roce_oos_errors),
               (unsigned long long)(st1.roce_seq_errors - st0.roce_seq_errors));
        fflush(stdout);
    }

    ergo_destroy(eng);
    return 0;
}
