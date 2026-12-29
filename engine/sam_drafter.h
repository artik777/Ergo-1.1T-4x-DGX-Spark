#pragma once
/*
 * sam_drafter_v4.h — Wave 4B Zero-Cost O(1) 2-Tier Suffix Automaton (Seq + Rolling Session SAM)
 * + Trigram/Unigram Token-Recycling Drafter (100% lossless, deterministic lockstep across TP4).
 *
 * Upgrades over `engine/sam_drafter.h`:
 *   1. Fixes long-context suffix-link propagation truncation (`hops < 32` while `len >= 3` vs old `8`),
 *      preventing missed matches on 8K–100K prompts.
 *   2. 2-Tier SAM:
 *        - Tier 1 (`seq_`): per-sequence exact SAM (reset on `reset_seq()` / `ergo_seq_free()`).
 *        - Tier 2 (`session_`): bounded 32K-token rolling cross-request Session SAM (persists across
 *          multi-turn requests / tool calls / repeated code & prose idioms, rebuilt in <0.5 ms when
 *          exceeding 48K tokens to keep memory bounded at <8 MiB).
 *   3. Cache-hot O(1) Trigram `(t_{n-2}, t_{n-1}) -> top-2` table (8192-slot open-addressed array,
 *      128 KiB L2-resident) alongside MRU Unigram Top-4 recycling, with unified `propose_graft()`
 *      for Wave 4B Hybrid Spine-First FastTree grafting!
 */
#include <array>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <unordered_map>
#include <vector>

#include "../kernels/dspark_drafter_v4.cuh"

class SamCore {
public:
    struct State {
        int link = -1;
        int len = 0;
        int last_pos = -1;
        int prev_pos = -1;
        std::unordered_map<int32_t, int> next;
    };

    SamCore() { reset(); }

    void reset() {
        history_.clear();
        states_.clear();
        states_.reserve(16384);
        states_.push_back(State{});
        last_ = 0;
    }

    void push(int32_t tok) {
        int pos = (int)history_.size();
        history_.push_back(tok);

        int cur = (int)states_.size();
        states_.push_back(State{-1, states_[last_].len + 1, pos, -1, {}});
        int p = last_;
        while (p != -1 && states_[p].next.find(tok) == states_[p].next.end()) {
            states_[p].next[tok] = cur;
            p = states_[p].link;
        }
        if (p == -1) {
            states_[cur].link = 0;
        } else {
            int q = states_[p].next[tok];
            if (states_[p].len + 1 == states_[q].len) {
                states_[cur].link = q;
            } else {
                int clone = (int)states_.size();
                State cs = states_[q];
                cs.len = states_[p].len + 1;
                states_.push_back(cs);
                while (p != -1) {
                    auto it = states_[p].next.find(tok);
                    if (it == states_[p].next.end() || it->second != q) break;
                    it->second = clone;
                    p = states_[p].link;
                }
                states_[q].link = clone;
                states_[cur].link = clone;
            }
        }
        /* Fix: propagate up to 32 hops while len >= 3 so long contexts (8K-100K) retain recent matches! */
        int u = states_[cur].link;
        for (int hops = 0; u > 0 && hops < 32 && states_[u].len >= 3; hops++, u = states_[u].link) {
            if (states_[u].last_pos < pos) {
                states_[u].prev_pos = states_[u].last_pos;
                states_[u].last_pos = pos;
            }
        }
        last_ = cur;
    }

    /* Match longest suffix >= min_match in this automaton; returns drafted tokens + match_len_out */
    int propose_impl(int32_t *out_draft, int max_k, int min_match, int min_emit, int *match_len_out = nullptr) const {
        if (match_len_out) *match_len_out = 0;
        if (!out_draft || max_k <= 0 || min_match <= 0) return 0;
        if ((int)history_.size() < min_match + min_emit) return 0;
        const int cur_end = (int)history_.size() - 1;
        int u = states_[last_].link;
        while (u > 0 && states_[u].len >= min_match) {
            const int prev_end = (states_[u].last_pos < cur_end)
                ? states_[u].last_pos
                : states_[u].prev_pos;
            if (prev_end >= 0 && prev_end < cur_end) {
                const int avail = cur_end - prev_end;
                const int k = avail < max_k ? avail : max_k;
                if (k >= min_emit) {
                    for (int i = 0; i < k; i++) {
                        out_draft[i] = history_[prev_end + 1 + i];
                    }
                    if (match_len_out) *match_len_out = states_[u].len;
                    return k;
                }
            }
            u = states_[u].link;
        }
        return 0;
    }

    /*
     * Wave 11 Zero-Cost SAM Suffix Probe (read-only, O(suffix_len), 100% deterministic across TP4):
     * Probes the automaton with an external suffix (e.g. Pass-1 spine `[s1..s7]` or `(s4,s5,s6,s7)`)
     * without mutating the SAM. If a suffix of length >= `min_match` matches an earlier occurrence
     * that has continuation tokens in `history_`, writes up to `max_k` continuation tokens into
     * `out_ext` and returns the count (and sets `*match_len_out` to the matched suffix length).
     */
    int probe_suffix(
        const int32_t *suffix,
        int suffix_len,
        int32_t *out_ext,
        int max_k,
        int min_match = 4,
        int *match_len_out = nullptr
    ) const {
        if (match_len_out) *match_len_out = 0;
        if (!suffix || suffix_len < min_match || !out_ext || max_k <= 0 || min_match <= 0) return 0;
        const int hist_n = (int)history_.size();
        if (hist_n < min_match + 1) return 0;

        int u = 0;
        int matched = 0;
        for (int i = 0; i < suffix_len; ++i) {
            const int32_t tok = suffix[i];
            if (tok < 0) {
                u = 0;
                matched = 0;
                continue;
            }
            while (u > 0 && states_[u].next.find(tok) == states_[u].next.end()) {
                u = states_[u].link;
                matched = (u > 0) ? states_[u].len : 0;
            }
            auto it = states_[u].next.find(tok);
            if (it != states_[u].next.end()) {
                u = it->second;
                matched++;
            } else {
                u = 0;
                matched = 0;
            }
        }

        int cur_len = matched;
        while (u > 0 && cur_len >= min_match) {
            const int end_pos = states_[u].last_pos;
            if (end_pos >= 0 && end_pos + 1 < hist_n) {
                const int avail = hist_n - 1 - end_pos;
                const int k = (avail < max_k) ? avail : max_k;
                if (k > 0) {
                    for (int i = 0; i < k; ++i) {
                        out_ext[i] = history_[end_pos + 1 + i];
                    }
                    if (match_len_out) *match_len_out = cur_len;
                    return k;
                }
            }
            u = states_[u].link;
            cur_len = (u > 0) ? states_[u].len : 0;
        }
        return 0;
    }

    size_t size() const { return history_.size(); }
    const std::vector<int32_t> &history() const { return history_; }

    /* Compact to keep only the most recent `keep_n` tokens (bounded memory for rolling session SAM) */
    void compact_tail(size_t keep_n) {
        if (history_.size() <= keep_n) return;
        std::vector<int32_t> tail(history_.end() - (ptrdiff_t)keep_n, history_.end());
        reset();
        for (int32_t t : tail) push(t);
    }

private:
    std::vector<int32_t> history_;
    std::vector<State> states_;
    int last_ = 0;
};

class SamDrafterV4 {
public:
    static constexpr size_t   kSessionCap     = 49152;
    static constexpr size_t   kSessionKeep    = 32768;
    static constexpr uint32_t kTriSlots       = 8192; /* power of 2; 8192 * 16B = 128 KiB L2-hot */
    static constexpr uint32_t kTargetAdjSlots = 8192; /* power of 2; 4-probe deterministic LRU, ~608 KiB */
    static constexpr uint32_t kTargetBiSlots  = 8192; /* power of 2; 4-probe deterministic LRU, ~384 KiB */

    struct TriEntry {
        uint64_t key;   /* ((uint64_t)(uint32_t)(t0+1) << 32) | (uint32_t)(t1+1), 0 = empty */
        int32_t top0;   /* MRU next token */
        int32_t top1;   /* 2nd MRU next token */
    };

    /* Lockstep deterministic Target Unigram Adjacency: cur_tok -> top-8 candidates */
    struct TargetAdjEntry {
        uint32_t key_p1; /* cur_tok + 1, 0 = empty */
        uint32_t tick;   /* deterministic monotonic obs_tick_ for 4-way LRU eviction */
        int32_t  count;  /* 0..8 */
        int32_t  ids[8];
        float    rel[8]; /* relative target logit (val - val0 <= 0, decayed on re-observation) */
    };

    /* Lockstep deterministic Target Bigram Adjacency: (prev_tok, cur_tok) -> top-4 candidates */
    struct TargetBiEntry {
        uint64_t key;    /* ((uint64_t)(uint32_t)(prev+1) << 32) | (uint32_t)(cur+1), 0 = empty */
        uint32_t tick;   /* deterministic monotonic obs_tick_ for 4-way LRU eviction */
        int32_t  count;  /* 0..4 */
        int32_t  ids[4];
        float    rel[4]; /* relative target logit */
    };

    SamDrafterV4() {
        const char *env = getenv("ERGO_SESSION_SAM");
        keep_session_ = (env && atoi(env) == 1) ? 1 : 0;
        reset_all();
    }

    /* Reset per-sequence state (and session SAM unless ERGO_SESSION_SAM=1, guaranteeing 100% det_diffs=0!) */
    void reset() {
        if (!keep_session_) {
            reset_all();
            return;
        }
        seq_.reset();
        /* Insert a sentinel separator (-2) into session SAM so cross-request matches don't bridge raw boundaries */
        if (session_.size() > 0) {
            if (session_.size() >= kSessionCap) session_.compact_tail(kSessionKeep);
            session_.push(-2);
        }
        prev2_ = -1;
        prev1_ = -1;
    }

    void reset_all() {
        seq_.reset();
        if (keep_session_ || session_.size() > 0) {
            session_.reset();
        }
        recycle_.clear();
        recycle_.reserve(4096);
        memset(tri_, 0, sizeof(tri_));
        memset(target_adj_, 0, sizeof(target_adj_));
        memset(target_bi_, 0, sizeof(target_bi_));
        obs_tick_ = 0u;
        prev2_ = -1;
        prev1_ = -1;
    }

    void push(int32_t tok) {
        if (tok < 0) return;
        if (prev1_ >= 0) {
            update_recycle(prev1_, tok);
            if (prev2_ >= 0) {
                update_trigram(prev2_, prev1_, tok);
            }
        }
        seq_.push(tok);
        /* Only build rolling 49K-state session SAM when ERGO_SESSION_SAM=1 (saves 100K prefill CPU!) */
        if (keep_session_) {
            if (session_.size() >= kSessionCap) {
                session_.compact_tail(kSessionKeep);
            }
            session_.push(tok);
        }
        prev2_ = prev1_;
        prev1_ = tok;
    }

    void push_batch(const int32_t *toks, int n) {
        for (int i = 0; i < n; i++) push(toks[i]);
    }

    /*
     * Wave 5A-2 Target-Logit Token Recycling (100% lockstep deterministic across all 4 TP4 ranks!):
     * Called for ALL M verified positions (both accepted AND rejected draft tokens!) with the
     * target model's exact Top-4 next-token logits at position `cur_tok` (preceded by `prev_tok`).
     * Populates both `target_adj_[cur_tok]` (top-8) and `target_bi_[(prev_tok, cur_tok)]` (top-4).
     */
    void observe_target_top4(
        int prev_tok,
        int cur_tok,
        const int32_t *top4_ids,
        const float *top4_vals,
        int n_valid
    ) {
        if (cur_tok < 0 || !top4_ids || n_valid <= 0) return;
        if (n_valid > 4) n_valid = 4;

        /* Deduplicate & sort descending by target logit with deterministic tie-break (id asc) */
        int32_t c_ids[4];
        float   c_vals[4];
        int nc = 0;
        for (int i = 0; i < n_valid; ++i) {
            int32_t id = top4_ids[i];
            if (id < 0) continue;
            bool dup = false;
            for (int j = 0; j < nc; ++j) {
                if (c_ids[j] == id) { dup = true; break; }
            }
            if (dup) continue;
            float v = top4_vals ? top4_vals[i] : (float)(-i);
            c_ids[nc]  = id;
            c_vals[nc] = v;
            nc++;
        }
        if (nc == 0) return;

        for (int i = 1; i < nc; ++i) {
            int32_t ki = c_ids[i];
            float   kv = c_vals[i];
            int j = i - 1;
            while (j >= 0 && (kv > c_vals[j] || (kv == c_vals[j] && ki < c_ids[j]))) {
                c_ids[j + 1]  = c_ids[j];
                c_vals[j + 1] = c_vals[j];
                j--;
            }
            c_ids[j + 1]  = ki;
            c_vals[j + 1] = kv;
        }

        float c_rel[4];
        const float v0 = c_vals[0];
        for (int i = 0; i < nc; ++i) {
            float d = top4_vals ? (c_vals[i] - v0) : (-0.75f * (float)i);
            if (d > 0.0f) d = 0.0f;
            if (d < -12.0f) d = -12.0f;
            c_rel[i] = d;
        }

        ++obs_tick_;
        update_target_adj((int32_t)cur_tok, c_ids, c_rel, nc);
        if (prev_tok >= 0) {
            update_target_bi((int32_t)prev_tok, (int32_t)cur_tok, c_ids, c_rel, nc);
        }
    }

    /*
     * Strong copy-draft proposal (0.0 ms GPU draft!), supporting extended `max_k <= 15`:
     *   Gated by match length: mlen=5 -> up to 8, mlen=6..7 -> up to 11, mlen>=8 -> up to 15!
     *   1. Checks Tier-1 per-sequence SAM first (min_match=5).
     *   2. Falls back to Tier-2 rolling Session SAM (only if ERGO_SESSION_SAM=1, min_match>=6).
     */
    int propose(int32_t *out_draft, int max_k, int min_match = 5) const {
        if (!out_draft || max_k <= 0) return 0;
        const int cap_req  = (max_k > 15) ? 15 : max_k;
        const int min_emit = (cap_req >= 3) ? 3 : 1;

        int mlen = 0;
        int k = seq_.propose_impl(out_draft, cap_req, min_match, min_emit, &mlen);
        if (k > 0) {
            const int allowed = (mlen >= 8) ? 15 : ((mlen >= 6) ? 11 : 8);
            if (k > allowed) k = allowed;
            return k;
        }
        if (keep_session_ && session_.size() > 0) {
            const int sess_min = (min_match + 1 > 6) ? (min_match + 1) : 6;
            mlen = 0;
            k = session_.propose_impl(out_draft, cap_req, sess_min, min_emit, &mlen);
            /* Reject if continuation hits cross-request sentinel (-2) */
            for (int i = 0; i < k; ++i) {
                if (out_draft[i] < 0) { k = i; break; }
            }
            if (k >= min_emit) {
                const int allowed = (mlen >= 8) ? 15 : ((mlen >= 6) ? 11 : 8);
                if (k > allowed) k = allowed;
                return k;
            }
        }
        return 0;
    }

    /*
     * Wave 5A-2 Unified Grafting Proposal returning `dspark_v4::DsSamGraft` (for `dspark_propose_fasttree`!):
     * Pass `exclude_tok0 = -1, exclude_tok1 = -1` BEFORE running DSpark so `ds_build_hybrid_spine_first_plan`
     * can apply cross-agreement boost when `SamGraft` matches `alt0` AND still pick distinct `g0/g1`!
     *
     * Priority order (100% deterministic across all 4 TP4 ranks):
     *   (1) Seq-SAM `len >= 3`               (chain, prior_p = 0.22..0.34)
     *   (2) Session-SAM `len >= 4`           (chain, prior_p = 0.18..0.26, only if keep_session_)
     *   (3) Target Bigram `target_bi_`       (siblings, logit-scaled up to 0.24)
     *   (4) L2-hot Trigram `tri_`            (siblings, 0.17 / 0.11)
     *   (5) Target Unigram `target_adj_`     (siblings, logit-scaled up to 0.14)
     *   (6) MRU Unigram `recycle_`           (siblings, 0.09 / 0.06)
     */
    dspark_v4::DsSamGraft propose_graft_v4(
        int32_t exclude_tok0 = -1,
        int32_t exclude_tok1 = -1
    ) const {
        dspark_v4::DsSamGraft g;
        memset(&g, 0, sizeof(g));
        for (int i = 0; i < 4; ++i) g.toks[i] = -1;

        /* (1) Seq-SAM len >= 3 */
        {
            int32_t buf[4];
            int mlen = 0;
            int k = seq_.propose_impl(buf, 4, 3, 1, &mlen);
            if (k > 0 && buf[0] >= 0 && buf[0] != exclude_tok0 && buf[0] != exclude_tok1) {
                const float p0 = (mlen >= 4) ? 0.34f : 0.22f;
                const float p1 = (mlen >= 4) ? 0.65f : 0.50f;
                g.num_toks = k;
                g.is_chain = 1;
                g.source   = 1;
                g.prior_p  = p0;
                for (int i = 0; i < k; ++i) {
                    g.toks[i]   = buf[i];
                    g.priors[i] = (i == 0) ? p0 : p1;
                }
                return g;
            }
        }

        /* (2) Session-SAM len >= 4 (only when ERGO_SESSION_SAM=1) */
        if (keep_session_ && session_.size() > 0) {
            int32_t buf[4];
            int mlen = 0;
            int k = session_.propose_impl(buf, 4, 4, 1, &mlen);
            for (int i = 0; i < k; ++i) {
                if (buf[i] < 0) { k = i; break; }
            }
            if (k > 0 && buf[0] >= 0 && buf[0] != exclude_tok0 && buf[0] != exclude_tok1) {
                const float p0 = (mlen >= 5) ? 0.26f : 0.18f;
                const float p1 = (mlen >= 5) ? 0.55f : 0.45f;
                g.num_toks = k;
                g.is_chain = 1;
                g.source   = 2;
                g.prior_p  = p0;
                for (int i = 0; i < k; ++i) {
                    g.toks[i]   = buf[i];
                    g.priors[i] = (i == 0) ? p0 : p1;
                }
                return g;
            }
        }

        /* Tiers (3)-(6): cascade into up to 4 unique ranked depth-1 candidates */
        auto push_cand = [&](int32_t tok, float pr, int32_t src) {
            if (g.num_toks >= 4 || tok < 0 || tok == exclude_tok0 || tok == exclude_tok1) return;
            for (int i = 0; i < g.num_toks; ++i) {
                if (g.toks[i] == tok) return;
            }
            if (g.source == 0) g.source = src;
            g.toks[g.num_toks]   = tok;
            g.priors[g.num_toks] = pr;
            g.num_toks++;
        };

        /* (3) Target Bigram adjacency target_bi_[(prev2_, prev1_)] */
        if (prev2_ >= 0 && prev1_ >= 0) {
            static constexpr float kBiBase[4] = {0.24f, 0.15f, 0.10f, 0.07f};
            const TargetBiEntry *be = find_target_bi(prev2_, prev1_);
            if (be) {
                for (int i = 0; i < be->count && g.num_toks < 4; ++i) {
                    float d = be->rel[i];
                    if (d < -4.0f) d = -4.0f;
                    if (d > 0.0f)  d = 0.0f;
                    float pr = kBiBase[i] * expf(d * 0.25f);
                    push_cand(be->ids[i], pr, 3);
                }
            }
        }

        /* (4) L2-hot Trigram tri_[(prev2_, prev1_)] */
        if (prev2_ >= 0 && prev1_ >= 0 && g.num_toks < 4) {
            int32_t t2[2];
            int nt = get_trigram(prev2_, prev1_, t2);
            for (int i = 0; i < nt && g.num_toks < 4; ++i) {
                push_cand(t2[i], (i == 0) ? 0.17f : 0.11f, 4);
            }
        }

        /* (5) Target Unigram adjacency target_adj_[prev1_] (top-8) */
        if (prev1_ >= 0 && g.num_toks < 4) {
            static constexpr float kAdjBase[8] = {0.14f, 0.10f, 0.07f, 0.05f, 0.04f, 0.03f, 0.025f, 0.02f};
            const TargetAdjEntry *ae = find_target_adj(prev1_);
            if (ae) {
                for (int i = 0; i < ae->count && g.num_toks < 4; ++i) {
                    float d = ae->rel[i];
                    if (d < -4.0f) d = -4.0f;
                    if (d > 0.0f)  d = 0.0f;
                    float pr = kAdjBase[i] * expf(d * 0.25f);
                    push_cand(ae->ids[i], pr, 5);
                }
            }
        }

        /* (6) MRU Unigram recycle_[prev1_] */
        if (prev1_ >= 0 && g.num_toks < 4) {
            static constexpr float kMruBase[4] = {0.09f, 0.06f, 0.04f, 0.03f};
            int32_t u4[4];
            int nu = get_recycled(prev1_, u4, 4);
            for (int i = 0; i < nu && g.num_toks < 4; ++i) {
                push_cand(u4[i], kMruBase[i], 6);
            }
        }

        g.is_chain = 0;
        g.prior_p  = (g.num_toks > 0) ? g.priors[0] : 0.0f;
        return g;
    }

    /*
     * Wave 10 Extended Grafting Proposal (up to 8-token Seq-SAM / Session-SAM chains + ranked depth-1 siblings).
     * Writes directly into caller buffers (works cleanly with `DsSamGraftExt` without header coupling).
     * 100% deterministic across all 4 TP4 ranks.
     */
    int propose_graft_v10(
        int32_t *out_toks,
        float   *out_priors,
        int      max_k,
        int32_t *out_is_chain,
        int32_t *out_source,
        float   *out_prior_p = nullptr,
        int32_t  exclude_tok0 = -1,
        int32_t  exclude_tok1 = -1
    ) const {
        if (out_is_chain) *out_is_chain = 0;
        if (out_source)   *out_source   = 0;
        if (out_prior_p)  *out_prior_p  = 0.0f;
        if (!out_toks || !out_priors || max_k <= 0) return 0;

        const int chain_cap = (max_k > 8) ? 8 : max_k;
        const int sib_cap   = (max_k > 4) ? 4 : max_k;

        /* (1) Seq-SAM len >= 3 (Wave 10: extended chain cap 4 -> 8 tokens!) */
        {
            int32_t buf[8];
            int mlen = 0;
            int k = seq_.propose_impl(buf, chain_cap, 3, 1, &mlen);
            if (k > 0 && buf[0] >= 0 && buf[0] != exclude_tok0 && buf[0] != exclude_tok1) {
                const float p0 = (mlen >= 4) ? 0.34f : 0.22f;
                const float p1 = (mlen >= 4) ? 0.65f : 0.50f;
                for (int i = 0; i < k; ++i) {
                    out_toks[i]   = buf[i];
                    out_priors[i] = (i == 0) ? p0 : p1;
                }
                if (out_is_chain) *out_is_chain = 1;
                if (out_source)   *out_source   = 1;
                if (out_prior_p)  *out_prior_p  = p0;
                return k;
            }
        }

        /* (2) Session-SAM len >= 4 (only when ERGO_SESSION_SAM=1, up to 8 tokens) */
        if (keep_session_ && session_.size() > 0) {
            int32_t buf[8];
            int mlen = 0;
            int k = session_.propose_impl(buf, chain_cap, 4, 1, &mlen);
            for (int i = 0; i < k; ++i) {
                if (buf[i] < 0) { k = i; break; }
            }
            if (k > 0 && buf[0] >= 0 && buf[0] != exclude_tok0 && buf[0] != exclude_tok1) {
                const float p0 = (mlen >= 5) ? 0.26f : 0.18f;
                const float p1 = (mlen >= 5) ? 0.55f : 0.45f;
                for (int i = 0; i < k; ++i) {
                    out_toks[i]   = buf[i];
                    out_priors[i] = (i == 0) ? p0 : p1;
                }
                if (out_is_chain) *out_is_chain = 1;
                if (out_source)   *out_source   = 2;
                if (out_prior_p)  *out_prior_p  = p0;
                return k;
            }
        }

        /* Tiers (3)-(6): cascade into up to sib_cap unique ranked depth-1 siblings */
        int n = 0;
        int32_t src_first = 0;
        auto push_cand = [&](int32_t tok, float pr, int32_t src) {
            if (n >= sib_cap || tok < 0 || tok == exclude_tok0 || tok == exclude_tok1) return;
            for (int i = 0; i < n; ++i) {
                if (out_toks[i] == tok) return;
            }
            if (src_first == 0) src_first = src;
            out_toks[n]   = tok;
            out_priors[n] = pr;
            n++;
        };

        /* (3) Target Bigram adjacency target_bi_[(prev2_, prev1_)] */
        if (prev2_ >= 0 && prev1_ >= 0) {
            static constexpr float kBiBase[4] = {0.24f, 0.15f, 0.10f, 0.07f};
            const TargetBiEntry *be = find_target_bi(prev2_, prev1_);
            if (be) {
                for (int i = 0; i < be->count && n < sib_cap; ++i) {
                    float d = be->rel[i];
                    if (d < -4.0f) d = -4.0f;
                    if (d > 0.0f)  d = 0.0f;
                    float pr = kBiBase[i] * expf(d * 0.25f);
                    push_cand(be->ids[i], pr, 3);
                }
            }
        }

        /* (4) L2-hot Trigram tri_[(prev2_, prev1_)] */
        if (prev2_ >= 0 && prev1_ >= 0 && n < sib_cap) {
            int32_t t2[2];
            int nt = get_trigram(prev2_, prev1_, t2);
            for (int i = 0; i < nt && n < sib_cap; ++i) {
                push_cand(t2[i], (i == 0) ? 0.17f : 0.11f, 4);
            }
        }

        /* (5) Target Unigram adjacency target_adj_[prev1_] (top-8) */
        if (prev1_ >= 0 && n < sib_cap) {
            static constexpr float kAdjBase[8] = {0.14f, 0.10f, 0.07f, 0.05f, 0.04f, 0.03f, 0.025f, 0.02f};
            const TargetAdjEntry *ae = find_target_adj(prev1_);
            if (ae) {
                for (int i = 0; i < ae->count && n < sib_cap; ++i) {
                    float d = ae->rel[i];
                    if (d < -4.0f) d = -4.0f;
                    if (d > 0.0f)  d = 0.0f;
                    float pr = kAdjBase[i] * expf(d * 0.25f);
                    push_cand(ae->ids[i], pr, 5);
                }
            }
        }

        /* (6) MRU Unigram recycle_[prev1_] */
        if (prev1_ >= 0 && n < sib_cap) {
            static constexpr float kMruBase[4] = {0.09f, 0.06f, 0.04f, 0.03f};
            int32_t u4[4];
            int nu = get_recycled(prev1_, u4, 4);
            for (int i = 0; i < nu && n < sib_cap; ++i) {
                push_cand(u4[i], kMruBase[i], 6);
            }
        }

        if (out_is_chain) *out_is_chain = 0;
        if (out_source)   *out_source   = src_first;
        if (out_prior_p)  *out_prior_p  = (n > 0) ? out_priors[0] : 0.0f;
        return n;
    }

    /*
     * Wave 10 Depth-2/3 Target-Bigram + Trigram + Target-Unigram Lookahead (< 1 us CPU, 100% deterministic!):
     * Injects high-prior target-recycled alternatives at depth 2 (conditioned on `(anchor, s1)`)
     * and depth 3 (conditioned on `(s1, s2)`).
     */
    void propose_depth23_siblings(
        int32_t anchor,
        int32_t s1,
        int32_t s2,
        int32_t *out_d2_toks,
        float   *out_d2_priors,
        int      max_d2,
        int     *out_n_d2,
        int32_t *out_d3_toks,
        float   *out_d3_priors,
        int      max_d3,
        int     *out_n_d3,
        int32_t  exclude_d2 = -1,
        int32_t  exclude_d3 = -1
    ) const {
        auto collect = [&](int32_t p_tok, int32_t c_tok, int32_t excl,
                           int32_t *toks, float *priors, int cap) -> int {
            if (!toks || !priors || cap <= 0 || c_tok < 0) return 0;
            if (cap > 4) cap = 4;
            int n = 0;
            auto push_c = [&](int32_t t, float pr) {
                if (n >= cap || t < 0 || t == excl || pr <= 0.01f) return;
                for (int i = 0; i < n; ++i) {
                    if (toks[i] == t) return;
                }
                toks[n]   = t;
                priors[n] = pr;
                n++;
            };

            /* (1) Target Bigram (p_tok, c_tok) — highest precision */
            if (p_tok >= 0) {
                static constexpr float kBiBase[4] = {0.24f, 0.15f, 0.10f, 0.07f};
                const TargetBiEntry *be = find_target_bi(p_tok, c_tok);
                if (be) {
                    for (int i = 0; i < be->count && n < cap; ++i) {
                        float d = be->rel[i];
                        if (d < -4.0f) d = -4.0f;
                        if (d > 0.0f)  d = 0.0f;
                        push_c(be->ids[i], kBiBase[i] * expf(d * 0.25f));
                    }
                }
            }

            /* (2) L2-hot Trigram (p_tok, c_tok) */
            if (p_tok >= 0 && n < cap) {
                int32_t t2[2];
                int nt = get_trigram(p_tok, c_tok, t2);
                for (int i = 0; i < nt && n < cap; ++i) {
                    push_c(t2[i], (i == 0) ? 0.17f : 0.11f);
                }
            }

            /* (3) Target Unigram (c_tok) */
            if (n < cap) {
                static constexpr float kAdjBase[4] = {0.14f, 0.10f, 0.07f, 0.05f};
                const TargetAdjEntry *ae = find_target_adj(c_tok);
                if (ae) {
                    for (int i = 0; i < ae->count && i < 4 && n < cap; ++i) {
                        float d = ae->rel[i];
                        if (d < -4.0f) d = -4.0f;
                        if (d > 0.0f)  d = 0.0f;
                        push_c(ae->ids[i], kAdjBase[i] * expf(d * 0.25f));
                    }
                }
            }
            return n;
        };

        if (out_n_d2) *out_n_d2 = collect(anchor, s1, exclude_d2, out_d2_toks, out_d2_priors, max_d2);
        if (out_n_d3) *out_n_d3 = collect(s1, s2, exclude_d3, out_d3_toks, out_d3_priors, max_d3);
    }

    /*
     * Wave 11 Zero-Cost CPU SAM Spine Extension (probes Seq-SAM and optional Session-SAM with
     * Pass-1 spine suffix e.g. `(s4, s5, s6, s7)` to extend `s8..s15` on CPU and skip GPU Pass-2!).
     */
    int propose_spine_ext(
        const int32_t *suffix,
        int suffix_len,
        int32_t *out_ext,
        int max_k = 8,
        int min_match = 4,
        int *match_len_out = nullptr
    ) const {
        if (match_len_out) *match_len_out = 0;
        if (!suffix || !out_ext || max_k <= 0 || suffix_len < min_match) return 0;
        const int cap = (max_k > 8) ? 8 : max_k;
        int mlen = 0;
        int k = seq_.probe_suffix(suffix, suffix_len, out_ext, cap, min_match, &mlen);
        if (k > 0 && mlen >= min_match) {
            if (match_len_out) *match_len_out = mlen;
            return k;
        }
        if (keep_session_ && session_.size() > 0) {
            const int sess_min = (min_match + 1 > 5) ? (min_match + 1) : 5;
            mlen = 0;
            k = session_.probe_suffix(suffix, suffix_len, out_ext, cap, sess_min, &mlen);
            for (int i = 0; i < k; ++i) {
                if (out_ext[i] < 0) { k = i; break; }
            }
            if (k > 0 && mlen >= sess_min) {
                if (match_len_out) *match_len_out = mlen;
                return k;
            }
        }
        return 0;
    }

    /* Static C-ABI trampoline for optional wiring into `dspark_propose_tree_v10` */
    static int spine_ext_trampoline(
        void *ctx,
        const int32_t *suffix,
        int suffix_len,
        int32_t *out_ext,
        int max_k,
        int *match_len_out
    ) {
        if (!ctx) {
            if (match_len_out) *match_len_out = 0;
            return 0;
        }
        return static_cast<const SamDrafterV4 *>(ctx)->propose_spine_ext(
            suffix, suffix_len, out_ext, max_k, 4, match_len_out);
    }

    /* Static C-ABI trampoline matching `dspark_depth23_fn_t` for 1-line wiring into `dspark_propose_tree_v10` */
    static void depth23_trampoline(
        void *ctx,
        int32_t anchor,
        int32_t s1,
        int32_t s2,
        int32_t *out_d2_toks,
        float   *out_d2_priors,
        int      max_d2,
        int     *out_n_d2,
        int32_t *out_d3_toks,
        float   *out_d3_priors,
        int      max_d3,
        int     *out_n_d3
    ) {
        if (!ctx) {
            if (out_n_d2) *out_n_d2 = 0;
            if (out_n_d3) *out_n_d3 = 0;
            return;
        }
        static_cast<const SamDrafterV4 *>(ctx)->propose_depth23_siblings(
            anchor, s1, s2,
            out_d2_toks, out_d2_priors, max_d2, out_n_d2,
            out_d3_toks, out_d3_priors, max_d3, out_n_d3);
    }

    /* Backwards-compatible wrapper writing into raw `out_toks[max_k]` + `prior_p_out` */
    int propose_graft(
        int32_t exclude_tok0,
        int32_t exclude_tok1,
        int32_t *out_toks,
        int max_k,
        float *prior_p_out
    ) const {
        if (prior_p_out) *prior_p_out = 0.0f;
        if (!out_toks || max_k <= 0) return 0;
        const dspark_v4::DsSamGraft g = propose_graft_v4(exclude_tok0, exclude_tok1);
        if (g.num_toks <= 0) return 0;
        int n = g.num_toks;
        if (n > max_k) n = max_k;
        for (int i = 0; i < n; ++i) out_toks[i] = g.toks[i];
        if (prior_p_out) *prior_p_out = g.prior_p;
        return n;
    }

    int propose_weak(int32_t *out_draft, int max_k = 8, int min_match = 3) const {
        return seq_.propose_impl(out_draft, max_k, min_match, max_k >= 2 ? 2 : 1);
    }

    int get_recycled(int32_t prev_tok, int32_t *out4, int max_n = 4) const {
        if (!out4 || max_n <= 0) return 0;
        auto it = recycle_.find(prev_tok);
        if (it == recycle_.end()) return 0;
        const auto &arr = it->second;
        const int cap = max_n < 4 ? max_n : 4;
        int n = 0;
        for (int i = 0; i < cap; ++i) {
            if (arr[i] < 0) break;
            out4[n++] = arr[i];
        }
        return n;
    }

    size_t history_size() const { return seq_.size(); }
    size_t session_size() const { return session_.size(); }
    size_t recycle_size() const { return recycle_.size(); }

private:
    static inline uint32_t hash_u64(uint64_t k) {
        k ^= k >> 33;
        k *= 0xff51afd7ed558ccdULL;
        k ^= k >> 33;
        k *= 0xc4ceb9fe1a85ec53ULL;
        k ^= k >> 33;
        return (uint32_t)k;
    }

    static inline uint32_t hash_tri(uint64_t k) {
        return hash_u64(k) & (kTriSlots - 1u);
    }

    void update_target_adj(int32_t cur_tok, const int32_t *c_ids, const float *c_rel, int nc) {
        const uint32_t kp1 = (uint32_t)(cur_tok + 1);
        const uint32_t base = hash_u64((uint64_t)kp1) & (kTargetAdjSlots - 1u);
        int chosen = -1;
        int empty_slot = -1;
        int oldest_slot = (int)base;
        uint32_t oldest_tick = 0xffffffffu;

        for (uint32_t p = 0; p < 4; ++p) {
            const uint32_t idx = (base + p) & (kTargetAdjSlots - 1u);
            const TargetAdjEntry &e = target_adj_[idx];
            if (e.key_p1 == kp1) { chosen = (int)idx; break; }
            if (e.key_p1 == 0u) {
                if (empty_slot < 0) empty_slot = (int)idx;
            } else if (e.tick < oldest_tick) {
                oldest_tick = e.tick;
                oldest_slot = (int)idx;
            }
        }
        if (chosen < 0) chosen = (empty_slot >= 0) ? empty_slot : oldest_slot;

        TargetAdjEntry &dst = target_adj_[chosen];
        const bool is_hit = (dst.key_p1 == kp1);
        int32_t new_ids[8];
        float   new_rel[8];
        int out_n = 0;

        for (int i = 0; i < nc && out_n < 8; ++i) {
            new_ids[out_n] = c_ids[i];
            new_rel[out_n] = c_rel[i];
            out_n++;
        }
        if (is_hit) {
            for (int i = 0; i < dst.count && out_n < 8; ++i) {
                int32_t oid = dst.ids[i];
                bool dup = false;
                for (int j = 0; j < out_n; ++j) {
                    if (new_ids[j] == oid) { dup = true; break; }
                }
                if (!dup) {
                    float d = dst.rel[i] - 0.5f;
                    if (d < -12.0f) d = -12.0f;
                    new_ids[out_n] = oid;
                    new_rel[out_n] = d;
                    out_n++;
                }
            }
        }
        dst.key_p1 = kp1;
        dst.tick   = obs_tick_;
        dst.count  = out_n;
        for (int i = 0; i < out_n; ++i) {
            dst.ids[i] = new_ids[i];
            dst.rel[i] = new_rel[i];
        }
    }

    const TargetAdjEntry *find_target_adj(int32_t cur_tok) const {
        if (cur_tok < 0) return nullptr;
        const uint32_t kp1  = (uint32_t)(cur_tok + 1);
        const uint32_t base = hash_u64((uint64_t)kp1) & (kTargetAdjSlots - 1u);
        for (uint32_t p = 0; p < 4; ++p) {
            const uint32_t idx = (base + p) & (kTargetAdjSlots - 1u);
            if (target_adj_[idx].key_p1 == kp1) return &target_adj_[idx];
        }
        return nullptr;
    }

    void update_target_bi(int32_t prev_tok, int32_t cur_tok, const int32_t *c_ids, const float *c_rel, int nc) {
        const uint64_t key  = ((uint64_t)(uint32_t)(prev_tok + 1) << 32) | (uint32_t)(cur_tok + 1);
        const uint32_t base = hash_u64(key) & (kTargetBiSlots - 1u);
        int chosen = -1;
        int empty_slot = -1;
        int oldest_slot = (int)base;
        uint32_t oldest_tick = 0xffffffffu;

        for (uint32_t p = 0; p < 4; ++p) {
            const uint32_t idx = (base + p) & (kTargetBiSlots - 1u);
            const TargetBiEntry &e = target_bi_[idx];
            if (e.key == key) { chosen = (int)idx; break; }
            if (e.key == 0ULL) {
                if (empty_slot < 0) empty_slot = (int)idx;
            } else if (e.tick < oldest_tick) {
                oldest_tick = e.tick;
                oldest_slot = (int)idx;
            }
        }
        if (chosen < 0) chosen = (empty_slot >= 0) ? empty_slot : oldest_slot;

        TargetBiEntry &dst = target_bi_[chosen];
        const bool is_hit = (dst.key == key);
        int32_t new_ids[4];
        float   new_rel[4];
        int out_n = 0;

        for (int i = 0; i < nc && out_n < 4; ++i) {
            new_ids[out_n] = c_ids[i];
            new_rel[out_n] = c_rel[i];
            out_n++;
        }
        if (is_hit) {
            for (int i = 0; i < dst.count && out_n < 4; ++i) {
                int32_t oid = dst.ids[i];
                bool dup = false;
                for (int j = 0; j < out_n; ++j) {
                    if (new_ids[j] == oid) { dup = true; break; }
                }
                if (!dup) {
                    float d = dst.rel[i] - 0.5f;
                    if (d < -12.0f) d = -12.0f;
                    new_ids[out_n] = oid;
                    new_rel[out_n] = d;
                    out_n++;
                }
            }
        }
        dst.key   = key;
        dst.tick  = obs_tick_;
        dst.count = out_n;
        for (int i = 0; i < out_n; ++i) {
            dst.ids[i] = new_ids[i];
            dst.rel[i] = new_rel[i];
        }
    }

    const TargetBiEntry *find_target_bi(int32_t prev_tok, int32_t cur_tok) const {
        if (prev_tok < 0 || cur_tok < 0) return nullptr;
        const uint64_t key  = ((uint64_t)(uint32_t)(prev_tok + 1) << 32) | (uint32_t)(cur_tok + 1);
        const uint32_t base = hash_u64(key) & (kTargetBiSlots - 1u);
        for (uint32_t p = 0; p < 4; ++p) {
            const uint32_t idx = (base + p) & (kTargetBiSlots - 1u);
            if (target_bi_[idx].key == key) return &target_bi_[idx];
        }
        return nullptr;
    }

    void update_trigram(int32_t t0, int32_t t1, int32_t nxt) {
        uint64_t key = ((uint64_t)(uint32_t)(t0 + 1) << 32) | (uint32_t)(t1 + 1);
        uint32_t slot = hash_tri(key);
        TriEntry &e = tri_[slot];
        if (e.key != key) {
            e.key = key;
            e.top0 = nxt;
            e.top1 = -1;
        } else if (e.top0 != nxt) {
            e.top1 = e.top0;
            e.top0 = nxt;
        }
    }

    int get_trigram(int32_t t0, int32_t t1, int32_t out2[2]) const {
        uint64_t key = ((uint64_t)(uint32_t)(t0 + 1) << 32) | (uint32_t)(t1 + 1);
        const TriEntry &e = tri_[hash_tri(key)];
        if (e.key != key) return 0;
        int n = 0;
        if (e.top0 >= 0) out2[n++] = e.top0;
        if (e.top1 >= 0) out2[n++] = e.top1;
        return n;
    }

    void update_recycle(int32_t prev_tok, int32_t next_tok) {
        if (next_tok < 0) return;
        auto it = recycle_.find(prev_tok);
        if (it == recycle_.end()) {
            recycle_.emplace(prev_tok, std::array<int32_t, 4>{next_tok, -1, -1, -1});
            return;
        }
        auto &arr = it->second;
        int pos = 3;
        for (int i = 0; i < 4; ++i) {
            if (arr[i] == next_tok) { pos = i; break; }
        }
        for (int i = pos; i > 0; --i) arr[i] = arr[i - 1];
        arr[0] = next_tok;
    }

    int keep_session_ = 0;
    uint32_t obs_tick_ = 0u;
    SamCore seq_;
    SamCore session_;
    std::unordered_map<int32_t, std::array<int32_t, 4>> recycle_;
    TriEntry       tri_[kTriSlots];
    TargetAdjEntry target_adj_[kTargetAdjSlots];
    TargetBiEntry  target_bi_[kTargetBiSlots];
    int32_t prev2_ = -1;
    int32_t prev1_ = -1;
};

using SamDrafter = SamDrafterV4;
