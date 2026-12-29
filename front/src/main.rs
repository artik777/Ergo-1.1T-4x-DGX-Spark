//! ergo-serve — Standalone, zero-dependency Rust OpenAI HTTP/SSE server & TP4 worker
//! linked directly to `libergo_fast.so` (zero Python, zero PyTorch, zero vLLM).

mod chat_template;
mod ffi;
mod json;
mod tokenizer;

use chat_template::{render_ergo_chat_prompt, ErgoResponseParser, ParsedToolCall};
use ffi::{
    ergo_decode_step, ergo_destroy, ergo_get_stats, ergo_init, ergo_prefill, ergo_seq_free,
    ergo_worker_loop, ErgoConfig, ErgoDecodeOut, ErgoDecodeReq, ErgoEngine, ErgoPrefillReq,
    ErgoStats, ERGO_FAST_ABI_VERSION,
};
use json::{json_str, parse_json, JsonVal};
use tokenizer::{ErgoTokenizer, TOK_CTRL100, TOK_EOS};

use std::ffi::{CStr, CString};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::atomic::{AtomicI64, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

const PREFIX_CACHE_MIN_LCP: usize = 64;
const PREFIX_CACHE_SWA_MAX_REWIND: usize = 8192 - 512; // local_slots(8192) - SWA window(512) = 7680
const PREFIX_CACHE_DSPARK_SW_SLOTS: usize = 32_768;
const STATS_SYNC_INTERVAL: Duration = Duration::from_secs(2);

struct LiveMetrics {
    reqs_running: AtomicI64,
    reqs_waiting: AtomicI64,
    prompt_tokens: AtomicU64,
    gen_tokens: AtomicU64,
    spec_drafted: AtomicU64,
    spec_accepted: AtomicU64,
    kv_used_tokens: AtomicU64,
    kv_total_tokens: u64,
    roce_oos: AtomicU64,
    roce_seq: AtomicU64,
    base_roce_oos: u64,
    base_roce_seq: u64,
}

struct EngineBox {
    ptr: *mut ErgoEngine,
    cached_tokens: Vec<i32>,   // Exact tokens committed to KV [0 .. cached_tokens.len() - 1]
    dirty_end_pos: usize,      // High-water KV position (+1) written since last ergo_seq_free (incl. rejected drafts)
    dspark_valid_start: usize, // Earliest position guaranteed intact in DSpark's 32768-slot sliding window
    prefix_cache_enabled: bool,
    spec_enabled: bool,
    last_stats_sync: Instant,
}
unsafe impl Send for EngineBox {}

struct AppState {
    engine: Mutex<EngineBox>,
    tokenizer: ErgoTokenizer,
    model_name: String,
    max_model_len: u32,
    metrics: LiveMetrics,
    req_counter: AtomicU64,
}

fn unix_secs() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn usage_str() -> &'static str {
    "Usage: ergo-serve --rank <0..3> --pack <rank.ergo> [--dspark <dspark.ergo>] \
     [--eagle3 <eagle3.ergo>] [--tokenizer <tokenizer.json>] \
     [--peers 10.0.0.1,10.0.0.2,10.0.0.3,10.0.0.4] \
     [--hcas rocep1s0f1,roceP2p1s0f1] [--kv-tokens 524288] [--spec-k 7] \
     [--host 0.0.0.0] [--port 8000] [--model amazon-ergo-tp4-ring-exl3-250] [--worker]"
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let mut rank: i32 = 0;
    let mut world_size: i32 = 4;
    let mut pack_path = String::new();
    let mut dspark_path = String::new();
    let mut eagle3_path = String::new();
    let mut tokenizer_path = String::new();
    let mut peers = "10.0.0.1,10.0.0.2,10.0.0.3,10.0.0.4".to_string();
    let mut hcas = "rocep1s0f1,roceP2p1s0f1".to_string();
    let mut kv_tokens: u32 = 524_288;
    let mut spec_k: u32 = 7;
    let mut host = "0.0.0.0".to_string();
    let mut port: u16 = 8000;
    let mut model_name = "amazon-ergo-tp4-ring-exl3-250".to_string();
    let mut worker_mode = false;
    let mut self_test_tok: Option<String> = None;

    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--rank" => { i += 1; rank = args[i].parse().expect("bad --rank"); }
            "--world-size" => { i += 1; world_size = args[i].parse().expect("bad --world-size"); }
            "--pack" => { i += 1; pack_path = args[i].clone(); }
            "--dspark" => { i += 1; dspark_path = args[i].clone(); }
            "--eagle3" => { i += 1; eagle3_path = args[i].clone(); }
            "--tokenizer" => { i += 1; tokenizer_path = args[i].clone(); }
            "--peers" => { i += 1; peers = args[i].clone(); }
            "--hcas" => { i += 1; hcas = args[i].clone(); }
            "--kv-tokens" => { i += 1; kv_tokens = args[i].parse().expect("bad --kv-tokens"); }
            "--spec-k" => { i += 1; spec_k = args[i].parse().expect("bad --spec-k"); }
            "--host" => { i += 1; host = args[i].clone(); }
            "--port" => { i += 1; port = args[i].parse().expect("bad --port"); }
            "--model" | "--served-model-name" => { i += 1; model_name = args[i].clone(); }
            "--worker" => { worker_mode = true; }
            "--self-test-tok" => { i += 1; self_test_tok = Some(args[i].clone()); }
            "-h" | "--help" => {
                println!("{}", usage_str());
                return;
            }
            other => {
                eprintln!("Unknown arg: {}\n{}", other, usage_str());
                std::process::exit(1);
            }
        }
        i += 1;
    }

    // Fast offline tokenizer parity test mode
    if let Some(sample) = self_test_tok {
        let tok = ErgoTokenizer::from_tokenizer_json(&tokenizer_path)
            .expect("failed to load tokenizer.json");
        let ids = tok.encode(&sample, true);
        let mut pb = Vec::new();
        let mut dec = String::new();
        for &id in &ids {
            dec.push_str(&tok.push_decode_token(id, &mut pb, false));
        }
        dec.push_str(&ErgoTokenizer::flush_pending_bytes(&mut pb));
        println!("IDS={:?}", ids);
        println!("DEC={:?}", dec);
        return;
    }

    if pack_path.is_empty() {
        eprintln!("Missing --pack\n{}", usage_str());
        std::process::exit(1);
    }

    // Load tokenizer on rank 0 BEFORE engine init (runs in ~0.3s while workers start)
    let tok_opt = if !worker_mode && rank == 0 {
        if tokenizer_path.is_empty() {
            eprintln!("Rank 0 requires --tokenizer <path/to/tokenizer.json>");
            std::process::exit(1);
        }
        Some(ErgoTokenizer::from_tokenizer_json(&tokenizer_path).expect("tokenizer load failed"))
    } else {
        None
    };

    let c_pack = CString::new(pack_path).unwrap();
    let c_dspark = if dspark_path.is_empty() {
        None
    } else {
        Some(CString::new(dspark_path).unwrap())
    };
    let c_eagle3 = if eagle3_path.is_empty() {
        None
    } else {
        Some(CString::new(eagle3_path).unwrap())
    };
    let has_eagle3_env = std::env::var("ERGO_EAGLE3_PACK")
        .map(|v| !v.trim().is_empty())
        .unwrap_or(false);
    let has_spec_drafter = c_dspark.is_some() || c_eagle3.is_some() || has_eagle3_env;
    let c_peers = CString::new(peers).unwrap();
    let c_hcas = CString::new(hcas).unwrap();

    let cfg = ErgoConfig {
        abi_version: ERGO_FAST_ABI_VERSION,
        rank,
        world_size,
        pack_path: c_pack.as_ptr(),
        dspark_path: c_dspark.as_ref().map_or(std::ptr::null(), |s| s.as_ptr()),
        peer_addrs: c_peers.as_ptr(),
        roce_hcas: c_hcas.as_ptr(),
        roce_tc: 106, // DSCP 26 + ECT(0) -> zero RoCE drops
        roce_sl: 3,   // PFC priority 3
        reserved0: 0,
        max_model_len: kv_tokens,
        kv_cache_tokens: kv_tokens,
        max_batch_size: 1,
        spec_k: if has_spec_drafter { spec_k } else { 0 },
        spec_tree_width: 1,
        flags: 1 | 2, // Bit 0: CUDA Graphs, Bit 1: Cluster TCP Lockstep RPC!
        eagle3_pack_path: c_eagle3.as_ref().map_or(std::ptr::null(), |s| s.as_ptr()),
    };

    let t0 = Instant::now();
    let mut eng_ptr: *mut ErgoEngine = std::ptr::null_mut();
    let mut err_buf = [0 as std::os::raw::c_char; 512];
    let rc = unsafe { ergo_init(&cfg, &mut eng_ptr, err_buf.as_mut_ptr(), err_buf.len()) };
    if rc != 0 || eng_ptr.is_null() {
        let msg = unsafe { CStr::from_ptr(err_buf.as_ptr()).to_string_lossy() };
        eprintln!("[ergo-serve rank {}] ergo_init failed: {}", rank, msg);
        std::process::exit(1);
    }
    eprintln!(
        "[ergo-serve rank {}] engine ready in {:.2}s (kv_tokens={}, spec_k={})",
        rank,
        t0.elapsed().as_secs_f64(),
        kv_tokens,
        cfg.spec_k
    );

    if worker_mode || rank != 0 {
        eprintln!("[ergo-serve rank {}] entering lockstep RPC worker loop...", rank);
        unsafe {
            ergo_worker_loop(eng_ptr);
            ergo_destroy(eng_ptr);
        }
        return;
    }

    let prefix_cache_enabled = std::env::var("ERGO_PREFIX_CACHE")
        .map(|v| v.trim() != "0")
        .unwrap_or(true);
    let spec_enabled = cfg.spec_k > 0;

    let mut st0 = ErgoStats::default();
    unsafe { ergo_get_stats(eng_ptr, &mut st0); }

    let state = Arc::new(AppState {
        engine: Mutex::new(EngineBox {
            ptr: eng_ptr,
            cached_tokens: Vec::new(),
            dirty_end_pos: 0,
            dspark_valid_start: 0,
            prefix_cache_enabled,
            spec_enabled,
            last_stats_sync: Instant::now(),
        }),
        tokenizer: tok_opt.unwrap(),
        model_name,
        max_model_len: kv_tokens,
        metrics: LiveMetrics {
            reqs_running: AtomicI64::new(0),
            reqs_waiting: AtomicI64::new(0),
            prompt_tokens: AtomicU64::new(0),
            gen_tokens: AtomicU64::new(0),
            spec_drafted: AtomicU64::new(0),
            spec_accepted: AtomicU64::new(0),
            kv_used_tokens: AtomicU64::new(0),
            kv_total_tokens: kv_tokens as u64,
            roce_oos: AtomicU64::new(0),
            roce_seq: AtomicU64::new(0),
            base_roce_oos: st0.roce_oos_errors,
            base_roce_seq: st0.roce_seq_errors,
        },
        req_counter: AtomicU64::new(1),
    });

    let bind_addr = format!("{}:{}", host, port);
    let listener = TcpListener::bind(&bind_addr).expect("failed to bind HTTP listener");
    eprintln!(
        "[ergo-serve] OpenAI HTTP/SSE server listening on http://{} (model={}, prefix_cache={})",
        bind_addr,
        state.model_name,
        if prefix_cache_enabled { "ON" } else { "OFF" }
    );

    for stream in listener.incoming() {
        if let Ok(stream) = stream {
            let _ = stream.set_nodelay(true);
            let st = Arc::clone(&state);
            thread::spawn(move || {
                handle_connection(stream, st);
            });
        }
    }
}

struct HttpRequest {
    method: String,
    path: String,
    body: String,
}

fn read_http_request(stream: &TcpStream) -> Option<HttpRequest> {
    let mut reader = BufReader::new(stream.try_clone().ok()?);
    let mut req_line = String::new();
    if reader.read_line(&mut req_line).ok()? == 0 {
        return None;
    }
    let mut parts = req_line.split_whitespace();
    let method = parts.next()?.to_string();
    let full_path = parts.next()?.to_string();
    let path = full_path.split('?').next().unwrap_or(&full_path).to_string();

    let mut content_len: usize = 0;
    let mut chunked = false;
    loop {
        let mut line = String::new();
        if reader.read_line(&mut line).ok()? == 0 {
            break;
        }
        let trimmed = line.trim();
        if trimmed.is_empty() {
            break;
        }
        if let Some((k, v)) = trimmed.split_once(':') {
            let kl = k.trim().to_ascii_lowercase();
            let vl = v.trim();
            if kl == "content-length" {
                content_len = vl.parse().unwrap_or(0);
            } else if kl == "transfer-encoding" && vl.to_ascii_lowercase().contains("chunked") {
                chunked = true;
            }
        }
    }

    let body = if chunked {
        let mut out = Vec::new();
        loop {
            let mut sz_line = String::new();
            if reader.read_line(&mut sz_line).ok()? == 0 {
                break;
            }
            let sz_hex = sz_line.trim().split(';').next().unwrap_or("0");
            let sz = usize::from_str_radix(sz_hex, 16).unwrap_or(0);
            if sz == 0 {
                let mut trail = String::new();
                let _ = reader.read_line(&mut trail);
                break;
            }
            let mut chunk = vec![0u8; sz];
            reader.read_exact(&mut chunk).ok()?;
            out.extend_from_slice(&chunk);
            let mut crlf = [0u8; 2];
            let _ = reader.read_exact(&mut crlf);
        }
        String::from_utf8_lossy(&out).into_owned()
    } else if content_len > 0 {
        let mut buf = vec![0u8; content_len];
        reader.read_exact(&mut buf).ok()?;
        String::from_utf8_lossy(&buf).into_owned()
    } else {
        String::new()
    };

    Some(HttpRequest { method, path, body })
}

fn send_http(stream: &mut TcpStream, status: &str, content_type: &str, body: &str) {
    let resp = format!(
        "HTTP/1.1 {}\r\n\
         Content-Type: {}\r\n\
         Content-Length: {}\r\n\
         Access-Control-Allow-Origin: *\r\n\
         Access-Control-Allow-Headers: *\r\n\
         Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n\
         Connection: close\r\n\r\n{}",
        status,
        content_type,
        body.len(),
        body
    );
    let _ = stream.write_all(resp.as_bytes());
    let _ = stream.flush();
}

fn send_sse_headers(stream: &mut TcpStream) -> std::io::Result<()> {
    let hdr = "HTTP/1.1 200 OK\r\n\
               Content-Type: text/event-stream; charset=utf-8\r\n\
               Cache-Control: no-cache\r\n\
               X-Accel-Buffering: no\r\n\
               Access-Control-Allow-Origin: *\r\n\
               Connection: close\r\n\r\n";
    stream.write_all(hdr.as_bytes())?;
    stream.flush()
}

fn send_sse_data(stream: &mut TcpStream, json_body: &str) -> std::io::Result<()> {
    stream.write_all(b"data: ")?;
    stream.write_all(json_body.as_bytes())?;
    stream.write_all(b"\n\n")?;
    stream.flush()
}

fn handle_connection(mut stream: TcpStream, state: Arc<AppState>) {
    let Some(req) = read_http_request(&stream) else {
        return;
    };

    if req.method == "OPTIONS" {
        send_http(&mut stream, "204 No Content", "text/plain", "");
        return;
    }

    match (req.method.as_str(), req.path.as_str()) {
        ("GET", "/health") | ("GET", "/") => {
            send_http(&mut stream, "200 OK", "application/json", "{\"status\":\"ok\"}");
        }
        ("GET", "/v1/models") => {
            let body = format!(
                "{{\"object\":\"list\",\"data\":[{{\"id\":{},\"object\":\"model\",\"created\":{},\"owned_by\":\"ergo-fast\",\"max_model_len\":{}}}]}}",
                json_str(&state.model_name),
                unix_secs(),
                state.max_model_len
            );
            send_http(&mut stream, "200 OK", "application/json", &body);
        }
        ("GET", "/metrics") => {
            if let Ok(mut eng) = state.engine.try_lock() {
                if eng.last_stats_sync.elapsed() >= STATS_SYNC_INTERVAL {
                    let cur_pos = eng.cached_tokens.len();
                    sync_live_metrics(&mut eng, &state.metrics, cur_pos);
                }
            }
            let m = &state.metrics;
            let running = m.reqs_running.load(Ordering::Relaxed);
            let waiting = m.reqs_waiting.load(Ordering::Relaxed);
            let kv_used = m.kv_used_tokens.load(Ordering::Relaxed) as f64;
            let kv_perc = if m.kv_total_tokens > 0 {
                (kv_used / m.kv_total_tokens as f64).min(1.0)
            } else {
                0.0
            };
            let pt = m.prompt_tokens.load(Ordering::Relaxed);
            let gt = m.gen_tokens.load(Ordering::Relaxed);
            let sd = m.spec_drafted.load(Ordering::Relaxed);
            let sa = m.spec_accepted.load(Ordering::Relaxed);
            let oos = m.roce_oos.load(Ordering::Relaxed);
            let seq = m.roce_seq.load(Ordering::Relaxed);
            let lbl = format!("model_name={}", json_str(&state.model_name));
            let body = format!(
                "# HELP vllm:num_requests_running Number of requests currently running.\n\
                 # TYPE vllm:num_requests_running gauge\n\
                 vllm:num_requests_running{{{lbl}}} {running}\n\
                 # HELP vllm:num_requests_waiting Number of requests waiting.\n\
                 # TYPE vllm:num_requests_waiting gauge\n\
                 vllm:num_requests_waiting{{{lbl}}} {waiting}\n\
                 # HELP vllm:kv_cache_usage_perc KV-cache usage fraction.\n\
                 # TYPE vllm:kv_cache_usage_perc gauge\n\
                 vllm:kv_cache_usage_perc{{{lbl}}} {kv_perc:.6}\n\
                 # HELP vllm:prompt_tokens_total Total prefill tokens processed.\n\
                 # TYPE vllm:prompt_tokens_total counter\n\
                 vllm:prompt_tokens_total{{{lbl}}} {pt}\n\
                 # HELP vllm:generation_tokens_total Total generated tokens.\n\
                 # TYPE vllm:generation_tokens_total counter\n\
                 vllm:generation_tokens_total{{{lbl}}} {gt}\n\
                 # HELP vllm:spec_decode_num_draft_tokens_total Total speculative draft tokens.\n\
                 # TYPE vllm:spec_decode_num_draft_tokens_total counter\n\
                 vllm:spec_decode_num_draft_tokens_total{{{lbl}}} {sd}\n\
                 # HELP vllm:spec_decode_num_accepted_tokens_total Total accepted draft tokens.\n\
                 # TYPE vllm:spec_decode_num_accepted_tokens_total counter\n\
                 vllm:spec_decode_num_accepted_tokens_total{{{lbl}}} {sa}\n\
                 # HELP ergo_roce_oos_errors_total RoCE out-of-sequence errors since start.\n\
                 # TYPE ergo_roce_oos_errors_total counter\n\
                 ergo_roce_oos_errors_total {oos}\n\
                 # HELP ergo_roce_seq_errors_total RoCE packet sequence errors since start.\n\
                 # TYPE ergo_roce_seq_errors_total counter\n\
                 ergo_roce_seq_errors_total {seq}\n"
            );
            send_http(&mut stream, "200 OK", "text/plain; version=0.0.4", &body);
        }
        ("POST", "/v1/chat/completions") => handle_chat_completions(&mut stream, &req.body, &state),
        ("POST", "/v1/completions") => handle_completions(&mut stream, &req.body, &state),
        _ => {
            send_http(
                &mut stream,
                "404 Not Found",
                "application/json",
                "{\"error\":{\"message\":\"not found\"}}",
            );
        }
    }
}

fn extract_stops(val: Option<&JsonVal>) -> Vec<String> {
    match val {
        Some(JsonVal::Str(s)) if !s.is_empty() => vec![s.clone()],
        Some(JsonVal::Arr(arr)) => arr
            .iter()
            .filter_map(|v| v.as_str().filter(|s| !s.is_empty()).map(|s| s.to_string()))
            .collect(),
        _ => Vec::new(),
    }
}

fn prepare_prefill(eng: &mut EngineBox, prompt_ids: &[i32]) -> (i32, usize) {
    let mut lcp = 0usize;
    if eng.prefix_cache_enabled && !eng.cached_tokens.is_empty() && prompt_ids.len() > 1 {
        // Always evaluate at least the final prompt token so first_tok is produced cleanly.
        let max_lcp = eng.cached_tokens.len().min(prompt_ids.len() - 1);
        while lcp < max_lcp && eng.cached_tokens[lcp] == prompt_ids[lcp] {
            lcp += 1;
        }
    }

    // 100% lossless Tier-1 prefix cache exactness guards:
    //  1) lcp >= 64 tokens (and skip exact-replay short prompts <512 tok so Run-1 M=P vs Run-2 M=1
    //     floating-point reduction order stays 100% bit-deterministic with det_diffs=0!)
    //  2) dirty_end_pos - lcp <= 7680 (local_slots=8192 - SWA window=512), guaranteeing all 48
    //     SWA-512 ring slots [lcp-512..lcp-1] and all 16 Global KV slots [0..lcp-1] are untouched
    //     (dirty_end_pos tracks the high-water write end since last ergo_seq_free, incl. rejected drafts).
    //  3) prompt_ids.len().saturating_sub(32768) >= dspark_valid_start, guaranteeing DSpark's
    //     32K sliding window KV is also 100% intact for [max(0, P-32768)..lcp-1].
    let is_short_exact_replay = prompt_ids.len() < 512
        && lcp == prompt_ids.len() - 1
        && eng.cached_tokens.len() >= prompt_ids.len()
        && eng.cached_tokens[prompt_ids.len() - 1] == prompt_ids[prompt_ids.len() - 1];
    let reuse_prefix = !is_short_exact_replay
        && lcp >= PREFIX_CACHE_MIN_LCP
        && eng.dirty_end_pos.saturating_sub(lcp) <= PREFIX_CACHE_SWA_MAX_REWIND
        && (!eng.spec_enabled
            || prompt_ids.len().saturating_sub(PREFIX_CACHE_DSPARK_SW_SLOTS)
                >= eng.dspark_valid_start);

    let pos_offset = if reuse_prefix {
        lcp
    } else {
        unsafe { ergo_seq_free(eng.ptr, 0); }
        eng.cached_tokens.clear();
        eng.dirty_end_pos = 0;
        eng.dspark_valid_start = 0;
        0
    };

    let preq = ErgoPrefillReq {
        num_tokens: prompt_ids.len() as i32,
        token_ids: prompt_ids.as_ptr(),
        seq_id: 0,
        pos_offset: pos_offset as i32,
    };
    let mut first_tok: i32 = 0;
    let mut pf_ms: f32 = 0.0;
    unsafe { ergo_prefill(eng.ptr, &preq, &mut first_tok, &mut pf_ms); }

    // Keep cached_tokens strictly equal to the exact tokens committed in KV [0..prompt_ids.len()-1].
    if pos_offset > 0 {
        eng.cached_tokens.truncate(pos_offset);
        eng.cached_tokens.extend_from_slice(&prompt_ids[pos_offset..]);
    } else {
        eng.cached_tokens.clear();
        eng.cached_tokens.extend_from_slice(prompt_ids);
    }
    if prompt_ids.len() > eng.dirty_end_pos {
        eng.dirty_end_pos = prompt_ids.len();
    }
    let ds_start = prompt_ids.len().saturating_sub(PREFIX_CACHE_DSPARK_SW_SLOTS);
    if ds_start > eng.dspark_valid_start {
        eng.dspark_valid_start = ds_start;
    }

    (first_tok, prompt_ids.len() - pos_offset)
}

fn record_decode_step(eng: &mut EngineBox, anchor_tok: i32, dout: &ErgoDecodeOut) {
    let n = dout.num_accepted.max(0) as usize;
    if n == 0 {
        return;
    }
    let step_start_pos = eng.cached_tokens.len();
    // ergo_decode_step commits `anchor_tok` at step_start_pos and `dout.tokens[0..n-1]` (accepted drafts)
    // at step_start_pos+1..step_start_pos+n-1. The final bonus token `dout.tokens[n-1]` is not yet in KV.
    eng.cached_tokens.push(anchor_tok);
    let accepted_drafts = (n - 1).min(dout.tokens.len());
    if accepted_drafts > 0 {
        eng.cached_tokens.extend_from_slice(&dout.tokens[..accepted_drafts]);
    }
    // Speculative verify forward writes up to M <= 16 target KV slots (OPT-Tree incl. rejected branches).
    let step_dirty_end = step_start_pos + if eng.spec_enabled { 16 } else { n };
    if step_dirty_end > eng.dirty_end_pos {
        eng.dirty_end_pos = step_dirty_end;
    }
    let ds_start = eng.cached_tokens.len().saturating_sub(PREFIX_CACHE_DSPARK_SW_SLOTS);
    if ds_start > eng.dspark_valid_start {
        eng.dspark_valid_start = ds_start;
    }
}

fn sync_live_metrics(eng: &mut EngineBox, m: &LiveMetrics, cur_pos: usize) {
    let mut st = ErgoStats::default();
    unsafe { ergo_get_stats(eng.ptr, &mut st); }
    m.prompt_tokens.store(st.total_prefill_tokens, Ordering::Relaxed);
    m.gen_tokens.store(st.total_decode_tokens, Ordering::Relaxed);
    m.spec_drafted.store(st.total_spec_drafted, Ordering::Relaxed);
    m.spec_accepted.store(st.total_spec_accepted, Ordering::Relaxed);
    m.kv_used_tokens.store(cur_pos as u64, Ordering::Relaxed);
    m.roce_oos.store(st.roce_oos_errors.saturating_sub(m.base_roce_oos), Ordering::Relaxed);
    m.roce_seq.store(st.roce_seq_errors.saturating_sub(m.base_roce_seq), Ordering::Relaxed);
    eng.last_stats_sync = Instant::now();
}

fn format_tool_calls_json(calls: &[ParsedToolCall], include_index: bool) -> String {
    let mut out = String::from("[");
    for (i, c) in calls.iter().enumerate() {
        if i > 0 { out.push(','); }
        out.push('{');
        if include_index {
            out.push_str(&format!("\"index\":{},", c.index));
        }
        out.push_str(&format!(
            "\"id\":{},\"type\":\"function\",\"function\":{{\"name\":{},\"arguments\":{}}}",
            json_str(&c.id),
            json_str(&c.name),
            json_str(&c.arguments)
        ));
        out.push('}');
    }
    out.push(']');
    out
}

fn handle_chat_completions(stream: &mut TcpStream, body: &str, state: &AppState) {
    let Ok(root) = parse_json(body) else {
        send_http(stream, "400 Bad Request", "application/json", "{\"error\":{\"message\":\"invalid JSON\"}}");
        return;
    };
    let Some(messages) = root.get("messages").and_then(|v| v.as_arr()) else {
        send_http(stream, "400 Bad Request", "application/json", "{\"error\":{\"message\":\"missing messages\"}}");
        return;
    };
    let tools = root.get("tools").and_then(|v| v.as_arr());
    let enable_thinking = root
        .get("chat_template_kwargs")
        .and_then(|v| v.get("enable_thinking"))
        .and_then(|v| v.as_bool())
        .unwrap_or(true);
    let max_tokens = root
        .get("max_completion_tokens")
        .or_else(|| root.get("max_tokens"))
        .and_then(|v| v.as_i64())
        .unwrap_or(4096)
        .clamp(1, 131072) as usize;
    let temperature = root.get("temperature").and_then(|v| v.as_f64()).unwrap_or(0.0) as f32;
    let top_p = root.get("top_p").and_then(|v| v.as_f64()).unwrap_or(1.0) as f32;
    let seed = root
        .get("seed")
        .and_then(|v| v.as_i64())
        .map(|s| s as u64)
        .unwrap_or_else(|| unix_secs().wrapping_mul(6364136223846793005));
    let is_stream = root.get("stream").and_then(|v| v.as_bool()).unwrap_or(false);
    let include_usage = root
        .get("stream_options")
        .and_then(|v| v.get("include_usage"))
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    let stops = extract_stops(root.get("stop"));

    let prompt_str = match render_ergo_chat_prompt(messages, tools, enable_thinking) {
        Ok(s) => s,
        Err(e) => {
            let err = format!("{{\"error\":{{\"message\":{}}}}}", json_str(&e));
            send_http(stream, "400 Bad Request", "application/json", &err);
            return;
        }
    };
    let prompt_ids = state.tokenizer.encode(&prompt_str, true);
    if prompt_ids.is_empty() {
        send_http(stream, "400 Bad Request", "application/json", "{\"error\":{\"message\":\"empty prompt\"}}");
        return;
    }

    let req_id = format!("chatcmpl-ergo-{}", state.req_counter.fetch_add(1, Ordering::Relaxed));
    let created = unix_secs();
    state.metrics.reqs_waiting.fetch_add(1, Ordering::Relaxed);
    let mut eng = state.engine.lock().unwrap();
    state.metrics.reqs_waiting.fetch_sub(1, Ordering::Relaxed);
    state.metrics.reqs_running.fetch_add(1, Ordering::Relaxed);

    let (first_tok, pf_new) = prepare_prefill(&mut eng, &prompt_ids);
    state.metrics.prompt_tokens.fetch_add(pf_new as u64, Ordering::Relaxed);
    state.metrics.kv_used_tokens.store(eng.cached_tokens.len() as u64, Ordering::Relaxed);
    eng.last_stats_sync = Instant::now();
    let mut gen_ids: Vec<i32> = Vec::with_capacity(max_tokens.min(4096));
    let mut parser = ErgoResponseParser::new(enable_thinking);
    let mut finish_reason = "length";

    if is_stream {
        if send_sse_headers(stream).is_err() {
            let cur_pos = eng.cached_tokens.len();
            sync_live_metrics(&mut eng, &state.metrics, cur_pos);
            state.metrics.reqs_running.fetch_sub(1, Ordering::Relaxed);
            return;
        }
        // Emit initial role chunk
        let init_chunk = format!(
            "{{\"id\":{},\"object\":\"chat.completion.chunk\",\"created\":{},\"model\":{},\"choices\":[{{\"index\":0,\"delta\":{{\"role\":\"assistant\"}},\"finish_reason\":null}}]}}",
            json_str(&req_id), created, json_str(&state.model_name)
        );
        let _ = send_sse_data(stream, &init_chunk);
    }

    let mut cur_tok = first_tok;
    let emit_one = |tid: i32,
                        parser: &mut ErgoResponseParser,
                        stream: &mut TcpStream|
     -> bool {
        let d = parser.push_token(tid, &state.tokenizer);
        if is_stream {
            if !d.reasoning_delta.is_empty() || !d.content_delta.is_empty() || !d.new_tool_calls.is_empty() {
                let mut df = Vec::new();
                if !d.reasoning_delta.is_empty() {
                    df.push(format!("\"reasoning_content\":{}", json_str(&d.reasoning_delta)));
                }
                if !d.content_delta.is_empty() {
                    df.push(format!("\"content\":{}", json_str(&d.content_delta)));
                }
                if !d.new_tool_calls.is_empty() {
                    df.push(format!("\"tool_calls\":{}", format_tool_calls_json(&d.new_tool_calls, true)));
                }
                let chunk = format!(
                    "{{\"id\":{},\"object\":\"chat.completion.chunk\",\"created\":{},\"model\":{},\"choices\":[{{\"index\":0,\"delta\":{{{}}},\"finish_reason\":null}}]}}",
                    json_str(&req_id), created, json_str(&state.model_name), df.join(",")
                );
                let _ = send_sse_data(stream, &chunk);
            }
        }
        if d.finished {
            return true;
        }
        for s in &stops {
            if parser.content_full.ends_with(s.as_str()) {
                return true;
            }
        }
        false
    };

    gen_ids.push(cur_tok);
    let mut done = emit_one(cur_tok, &mut parser, stream);
    if done {
        finish_reason = if !parser.tool_calls.is_empty() { "tool_calls" } else { "stop" };
    }

    while !done && gen_ids.len() < max_tokens {
        let dreq = ErgoDecodeReq {
            seq_id: 0,
            last_token_id: cur_tok,
            temperature,
            top_p,
            rng_seed: seed,
        };
        let mut dout = ErgoDecodeOut {
            num_accepted: 0,
            tokens: [0; 16],
            step_ms: 0.0,
            rdma_ms: 0.0,
        };
        unsafe { ergo_decode_step(eng.ptr, &dreq, &mut dout); }
        record_decode_step(&mut eng, dreq.last_token_id, &dout);
        let n = dout.num_accepted.max(0) as usize;
        state.metrics.gen_tokens.fetch_add(n as u64, Ordering::Relaxed);
        state.metrics.kv_used_tokens.store(eng.cached_tokens.len() as u64, Ordering::Relaxed);
        for j in 0..n {
            if gen_ids.len() >= max_tokens {
                break;
            }
            cur_tok = dout.tokens[j];
            gen_ids.push(cur_tok);
            if emit_one(cur_tok, &mut parser, stream) {
                done = true;
                finish_reason = if !parser.tool_calls.is_empty() { "tool_calls" } else { "stop" };
                break;
            }
        }
        if !done && gen_ids.len() < max_tokens && eng.last_stats_sync.elapsed() >= STATS_SYNC_INTERVAL {
            let cur_pos = eng.cached_tokens.len();
            sync_live_metrics(&mut eng, &state.metrics, cur_pos);
        }
    }

    let cur_pos = eng.cached_tokens.len();
    sync_live_metrics(&mut eng, &state.metrics, cur_pos);
    state.metrics.reqs_running.fetch_sub(1, Ordering::Relaxed);
    drop(eng);

    let pt = prompt_ids.len();
    let ct = gen_ids.len();

    if is_stream {
        let fin_chunk = format!(
            "{{\"id\":{},\"object\":\"chat.completion.chunk\",\"created\":{},\"model\":{},\"choices\":[{{\"index\":0,\"delta\":{{}},\"finish_reason\":{}}}]}}",
            json_str(&req_id), created, json_str(&state.model_name), json_str(finish_reason)
        );
        let _ = send_sse_data(stream, &fin_chunk);
        if include_usage {
            let u_chunk = format!(
                "{{\"id\":{},\"object\":\"chat.completion.chunk\",\"created\":{},\"model\":{},\"choices\":[],\"usage\":{{\"prompt_tokens\":{},\"completion_tokens\":{},\"total_tokens\":{}}}}}",
                json_str(&req_id), created, json_str(&state.model_name), pt, ct, pt + ct
            );
            let _ = send_sse_data(stream, &u_chunk);
        }
        let _ = send_sse_data(stream, "[DONE]");
    } else {
        let mut msg_fields = vec![
            "\"role\":\"assistant\"".to_string(),
            format!(
                "\"content\":{}",
                if parser.content_full.is_empty() && !parser.tool_calls.is_empty() {
                    "null".to_string()
                } else {
                    json_str(&parser.content_full)
                }
            ),
        ];
        if !parser.reasoning_full.is_empty() {
            msg_fields.push(format!("\"reasoning_content\":{}", json_str(&parser.reasoning_full)));
        }
        if !parser.tool_calls.is_empty() {
            msg_fields.push(format!("\"tool_calls\":{}", format_tool_calls_json(&parser.tool_calls, false)));
        }
        let resp = format!(
            "{{\"id\":{},\"object\":\"chat.completion\",\"created\":{},\"model\":{},\"choices\":[{{\"index\":0,\"message\":{{{}}},\"finish_reason\":{}}}],\"usage\":{{\"prompt_tokens\":{},\"completion_tokens\":{},\"total_tokens\":{}}}}}",
            json_str(&req_id),
            created,
            json_str(&state.model_name),
            msg_fields.join(","),
            json_str(finish_reason),
            pt,
            ct,
            pt + ct
        );
        send_http(stream, "200 OK", "application/json", &resp);
    }
}

fn handle_completions(stream: &mut TcpStream, body: &str, state: &AppState) {
    let Ok(root) = parse_json(body) else {
        send_http(stream, "400 Bad Request", "application/json", "{\"error\":{\"message\":\"invalid JSON\"}}");
        return;
    };
    let prompt_ids: Vec<i32> = match root.get("prompt") {
        Some(JsonVal::Str(s)) => state.tokenizer.encode(s, true),
        Some(JsonVal::Arr(arr)) => {
            if arr.first().and_then(|v| v.as_i64()).is_some() {
                arr.iter().filter_map(|v| v.as_i64().map(|x| x as i32)).collect()
            } else if let Some(s) = arr.first().and_then(|v| v.as_str()) {
                state.tokenizer.encode(s, true)
            } else {
                Vec::new()
            }
        }
        _ => Vec::new(),
    };
    if prompt_ids.is_empty() {
        send_http(stream, "400 Bad Request", "application/json", "{\"error\":{\"message\":\"missing prompt\"}}");
        return;
    }

    let max_tokens = root
        .get("max_tokens")
        .and_then(|v| v.as_i64())
        .unwrap_or(256)
        .clamp(1, 131072) as usize;
    let temperature = root.get("temperature").and_then(|v| v.as_f64()).unwrap_or(0.0) as f32;
    let top_p = root.get("top_p").and_then(|v| v.as_f64()).unwrap_or(1.0) as f32;
    let seed = root
        .get("seed")
        .and_then(|v| v.as_i64())
        .map(|s| s as u64)
        .unwrap_or_else(|| unix_secs().wrapping_mul(6364136223846793005));
    let is_stream = root.get("stream").and_then(|v| v.as_bool()).unwrap_or(false);
    let include_usage = root
        .get("stream_options")
        .and_then(|v| v.get("include_usage"))
        .and_then(|v| v.as_bool())
        .unwrap_or(false);
    let stops = extract_stops(root.get("stop"));

    let req_id = format!("cmpl-ergo-{}", state.req_counter.fetch_add(1, Ordering::Relaxed));
    let created = unix_secs();

    state.metrics.reqs_waiting.fetch_add(1, Ordering::Relaxed);
    let mut eng = state.engine.lock().unwrap();
    state.metrics.reqs_waiting.fetch_sub(1, Ordering::Relaxed);
    state.metrics.reqs_running.fetch_add(1, Ordering::Relaxed);

    let (first_tok, pf_new) = prepare_prefill(&mut eng, &prompt_ids);
    state.metrics.prompt_tokens.fetch_add(pf_new as u64, Ordering::Relaxed);
    state.metrics.kv_used_tokens.store(eng.cached_tokens.len() as u64, Ordering::Relaxed);
    eng.last_stats_sync = Instant::now();
    let mut gen_ids: Vec<i32> = Vec::with_capacity(max_tokens.min(4096));
    let mut pending_bytes: Vec<u8> = Vec::new();
    let mut text_full = String::new();
    let mut finish_reason = "length";

    if is_stream && send_sse_headers(stream).is_err() {
        let cur_pos = eng.cached_tokens.len();
        sync_live_metrics(&mut eng, &state.metrics, cur_pos);
        state.metrics.reqs_running.fetch_sub(1, Ordering::Relaxed);
        return;
    }

    let mut cur_tok = first_tok;
    let emit_raw = |tid: i32,
                        pb: &mut Vec<u8>,
                        full: &mut String,
                        stream: &mut TcpStream|
     -> bool {
        if tid == TOK_CTRL100 || tid == TOK_EOS {
            let tail = ErgoTokenizer::flush_pending_bytes(pb);
            if !tail.is_empty() {
                full.push_str(&tail);
                if is_stream {
                    let chunk = format!(
                        "{{\"id\":{},\"object\":\"text_completion\",\"created\":{},\"model\":{},\"choices\":[{{\"index\":0,\"text\":{},\"finish_reason\":null}}]}}",
                        json_str(&req_id), created, json_str(&state.model_name), json_str(&tail)
                    );
                    let _ = send_sse_data(stream, &chunk);
                }
            }
            return true;
        }
        let piece = state.tokenizer.push_decode_token(tid, pb, true);
        if !piece.is_empty() {
            full.push_str(&piece);
            if is_stream {
                let chunk = format!(
                    "{{\"id\":{},\"object\":\"text_completion\",\"created\":{},\"model\":{},\"choices\":[{{\"index\":0,\"text\":{},\"finish_reason\":null}}]}}",
                    json_str(&req_id), created, json_str(&state.model_name), json_str(&piece)
                );
                let _ = send_sse_data(stream, &chunk);
            }
        }
        for s in &stops {
            if full.ends_with(s.as_str()) {
                return true;
            }
        }
        false
    };

    gen_ids.push(cur_tok);
    let mut done = emit_raw(cur_tok, &mut pending_bytes, &mut text_full, stream);
    if done {
        finish_reason = "stop";
    }

    while !done && gen_ids.len() < max_tokens {
        let dreq = ErgoDecodeReq {
            seq_id: 0,
            last_token_id: cur_tok,
            temperature,
            top_p,
            rng_seed: seed,
        };
        let mut dout = ErgoDecodeOut {
            num_accepted: 0,
            tokens: [0; 16],
            step_ms: 0.0,
            rdma_ms: 0.0,
        };
        unsafe { ergo_decode_step(eng.ptr, &dreq, &mut dout); }
        record_decode_step(&mut eng, dreq.last_token_id, &dout);
        let n = dout.num_accepted.max(0) as usize;
        state.metrics.gen_tokens.fetch_add(n as u64, Ordering::Relaxed);
        state.metrics.kv_used_tokens.store(eng.cached_tokens.len() as u64, Ordering::Relaxed);
        for j in 0..n {
            if gen_ids.len() >= max_tokens {
                break;
            }
            cur_tok = dout.tokens[j];
            gen_ids.push(cur_tok);
            if emit_raw(cur_tok, &mut pending_bytes, &mut text_full, stream) {
                done = true;
                finish_reason = "stop";
                break;
            }
        }
        if !done && gen_ids.len() < max_tokens && eng.last_stats_sync.elapsed() >= STATS_SYNC_INTERVAL {
            let cur_pos = eng.cached_tokens.len();
            sync_live_metrics(&mut eng, &state.metrics, cur_pos);
        }
    }

    let cur_pos = eng.cached_tokens.len();
    sync_live_metrics(&mut eng, &state.metrics, cur_pos);
    state.metrics.reqs_running.fetch_sub(1, Ordering::Relaxed);
    drop(eng);

    let pt = prompt_ids.len();
    let ct = gen_ids.len();

    if is_stream {
        let fin_chunk = format!(
            "{{\"id\":{},\"object\":\"text_completion\",\"created\":{},\"model\":{},\"choices\":[{{\"index\":0,\"text\":\"\",\"finish_reason\":{}}}]}}",
            json_str(&req_id), created, json_str(&state.model_name), json_str(finish_reason)
        );
        let _ = send_sse_data(stream, &fin_chunk);
        if include_usage {
            let u_chunk = format!(
                "{{\"id\":{},\"object\":\"text_completion\",\"created\":{},\"model\":{},\"choices\":[],\"usage\":{{\"prompt_tokens\":{},\"completion_tokens\":{},\"total_tokens\":{}}}}}",
                json_str(&req_id), created, json_str(&state.model_name), pt, ct, pt + ct
            );
            let _ = send_sse_data(stream, &u_chunk);
        }
        let _ = send_sse_data(stream, "[DONE]");
    } else {
        let resp = format!(
            "{{\"id\":{},\"object\":\"text_completion\",\"created\":{},\"model\":{},\"choices\":[{{\"index\":0,\"text\":{},\"finish_reason\":{}}}],\"usage\":{{\"prompt_tokens\":{},\"completion_tokens\":{},\"total_tokens\":{}}}}}",
            json_str(&req_id),
            created,
            json_str(&state.model_name),
            json_str(&text_full),
            json_str(finish_reason),
            pt,
            ct,
            pt + ct
        );
        send_http(stream, "200 OK", "application/json", &resp);
    }
}
