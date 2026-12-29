#include <assert.h>
#include <stdio.h>
#include "sam_drafter_v4.h"
#include "dspark_drafter_v4.cuh"

int main() {
    // 1. Test SamDrafterV4: per-seq SAM, persistent Session SAM, trigram, unigram
    SamDrafterV4 sam;
    int32_t seq1[] = {10, 20, 30, 40, 50, 60, 70, 80, 90, 100};
    sam.push_batch(seq1, 10);
    sam.reset();
    assert(sam.history_size() == 0);
    assert(sam.session_size() == 11);

    int32_t q1[] = {10, 20, 30, 40, 50, 60};
    sam.push_batch(q1, 6);
    int32_t out[8] = {0};
    int k = sam.propose(out, 7, 5);
    assert(k == 4 && out[0] == 70 && out[1] == 80 && out[2] == 90 && out[3] == 100);

    sam.reset();
    int32_t q2[] = {999, 20, 30};
    sam.push_batch(q2, 3);
    float prior_p = 0.0f;
    int gk = sam.propose_graft(1234, 5678, out, 2, &prior_p);
    assert(gk == 1 && out[0] == 40 && prior_p >= 0.15f);

    // 2. Test DsRenewalTracker + pick_adaptive_k_v4
    dspark_v4::DsRenewalTracker rr;
    rr.observe(3, 5, 256, false, 4.3f);
    float lam_short = rr.lambda();
    float conf_easy[7] = {0.93f, 0.87f, 0.81f, 0.74f, 0.68f, 0.62f, 0.56f};
    float conf_hard[7] = {0.42f, 0.58f, 0.55f, 0.52f, 0.48f, 0.45f, 0.42f};
    int k_easy = dspark_v4::pick_adaptive_k_v4(conf_easy, 256, 4.3f, 7, lam_short);
    int k_hard = dspark_v4::pick_adaptive_k_v4(conf_hard, 256, 4.3f, 7, lam_short);
    assert(k_easy >= 6 && k_hard <= 2);
    printf("[test] Renewal-Reward k*: easy=%d hard=%d (lambda=%.4f tok/ms) PASS\n", k_easy, k_hard, lam_short);

    // 3. Test Hybrid Spine-First FastTree Planner
    dspark_v4::DsFastTreeOut ft_conf = {};
    for (int i = 0; i < 7; ++i) { ft_conf.spine_toks[i] = 100 + i; ft_conf.spine_conf[i] = 0.90f; }
    ft_conf.alt0_tok = 999; ft_conf.alt1_tok = 998;
    ft_conf.alt0_p_ratio = 0.40f; ft_conf.alt0_p_mono = 0.05f; ft_conf.alt1_conf = 0.50f;
    auto plan_a = dspark_v4::ds_build_hybrid_spine_first_plan(50, ft_conf, 256, 4.3f, 8, lam_short, nullptr, 0, 0.0f);
    assert(!plan_a.use_tree && plan_a.linear_k >= 6);
    printf("[test] Case A (confident): use_tree=%d linear_k=%d PASS\n", plan_a.use_tree, plan_a.linear_k);

    dspark_v4::DsFastTreeOut ft_unc = {};
    for (int i = 0; i < 7; ++i) { ft_unc.spine_toks[i] = 200 + i; ft_unc.spine_conf[i] = conf_hard[i]; }
    ft_unc.alt0_tok = 777; ft_unc.alt1_tok = 778;
    ft_unc.alt0_p_ratio = 0.72f; ft_unc.alt0_p_mono = 0.85f; ft_unc.alt1_conf = 0.65f;
    auto plan_b = dspark_v4::ds_build_hybrid_spine_first_plan(50, ft_unc, 65536, 4.3f, 8, 0.030f, nullptr, 0, 0.0f);
    assert(plan_b.use_tree && plan_b.num_nodes >= 3 && plan_b.num_nodes <= 8);
    assert(plan_b.tokens[0] == 50 && plan_b.parent[0] == -1);
    assert(plan_b.tokens[1] == 200 && plan_b.parent[1] == 0);
    for (int m = 1; m < plan_b.num_nodes; ++m) {
        assert(plan_b.parent[m] >= 0 && plan_b.parent[m] < m);
        assert((plan_b.ancestor_mask[m] & (1u << m)) != 0u);
        assert((plan_b.ancestor_mask[m] & (1u << plan_b.parent[m])) != 0u);
    }
    printf("[test] Case B (uncertain prose @64K): use_tree=%d M=%d spine_first=OK PASS\n", plan_b.use_tree, plan_b.num_nodes);
    printf("[test] ALL Wave 4B drafter_v4 unit tests PASSED (0 warnings)!\n");
    return 0;
}
