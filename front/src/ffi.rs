use std::os::raw::{c_char, c_int};

pub const ERGO_FAST_ABI_VERSION: u32 = 1;

#[repr(C)]
pub struct ErgoEngine {
    _private: [u8; 0],
}

#[repr(C)]
pub struct ErgoConfig {
    pub abi_version: u32,
    pub rank: i32,
    pub world_size: i32,
    pub pack_path: *const c_char,
    pub dspark_path: *const c_char,
    pub peer_addrs: *const c_char,
    pub roce_hcas: *const c_char,
    pub roce_tc: u8,
    pub roce_sl: u8,
    pub reserved0: u16,
    pub max_model_len: u32,
    pub kv_cache_tokens: u32,
    pub max_batch_size: u32,
    pub spec_k: u32,
    pub spec_tree_width: u32,
    pub flags: u32,
    pub eagle3_pack_path: *const c_char,
}

const _: () = assert!(std::mem::size_of::<ErgoConfig>() == 88);

#[repr(C)]
pub struct ErgoPrefillReq {
    pub num_tokens: i32,
    pub token_ids: *const i32,
    pub seq_id: i32,
    pub pos_offset: i32,
}

#[repr(C)]
pub struct ErgoDecodeReq {
    pub seq_id: i32,
    pub last_token_id: i32,
    pub temperature: f32,
    pub top_p: f32,
    pub rng_seed: u64,
}

#[repr(C)]
pub struct ErgoDecodeOut {
    pub num_accepted: i32,
    pub tokens: [i32; 16],
    pub step_ms: f32,
    pub rdma_ms: f32,
}

#[repr(C)]
#[derive(Default, Clone, Copy)]
pub struct ErgoStats {
    pub weights_bytes: u64,
    pub kv_cache_bytes: u64,
    pub kv_blocks_total: u32,
    pub kv_blocks_used: u32,
    pub total_prefill_tokens: u64,
    pub total_decode_tokens: u64,
    pub total_spec_drafted: u64,
    pub total_spec_accepted: u64,
    pub roce_oos_errors: u64,
    pub roce_seq_errors: u64,
}

extern "C" {
    pub fn ergo_init(
        cfg: *const ErgoConfig,
        out_engine: *mut *mut ErgoEngine,
        err_buf: *mut c_char,
        err_cap: usize,
    ) -> c_int;
    pub fn ergo_destroy(engine: *mut ErgoEngine);
    pub fn ergo_worker_loop(engine: *mut ErgoEngine) -> c_int;
    pub fn ergo_prefill(
        engine: *mut ErgoEngine,
        req: *const ErgoPrefillReq,
        first_token_out: *mut i32,
        prefill_ms_out: *mut f32,
    ) -> c_int;
    pub fn ergo_decode_step(
        engine: *mut ErgoEngine,
        req: *const ErgoDecodeReq,
        out: *mut ErgoDecodeOut,
    ) -> c_int;
    pub fn ergo_seq_free(engine: *mut ErgoEngine, seq_id: i32) -> c_int;
    pub fn ergo_get_stats(engine: *mut ErgoEngine, out_stats: *mut ErgoStats) -> c_int;
}
