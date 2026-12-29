//! Exact Ergo chat_template.jinja renderer & <ctrl1>/<ctrl2>/<ctrl3>/<ctrl4>/<ctrl100> response parser.

use crate::json::{json_str, parse_json, JsonVal};
use crate::tokenizer::{
    ErgoTokenizer, TOK_CTRL100, TOK_CTRL2, TOK_CTRL3, TOK_CTRL4, TOK_EOS,
};

const DEFAULT_SYSTEM_PROMPT: &str = "You are Ergo, a model built by Amazon. You are a helpful agent that is good at everything. Do not present yourself as a real human being; act as a helpful assistant.";

fn role_label(role: &str) -> Result<&'static str, String> {
    match role {
        "system" | "developer" => Ok("System"),
        "user" => Ok("User"),
        "assistant" => Ok("Assistant"),
        "tool" | "function" => Ok("CodeExecutor"),
        other => Err(format!("Unsupported Ergo chat role: {}", other)),
    }
}

fn text_of(val: Option<&JsonVal>) -> String {
    match val {
        None | Some(JsonVal::Null) => String::new(),
        Some(JsonVal::Str(s)) => s.clone(),
        Some(JsonVal::Arr(parts)) => {
            let mut out = String::new();
            for p in parts {
                if let Some(s) = p.as_str() {
                    out.push_str(s);
                } else if p.get("type").and_then(|v| v.as_str()) == Some("text") {
                    if let Some(t) = p.get("text").and_then(|v| v.as_str()) {
                        out.push_str(t);
                    }
                }
            }
            out
        }
        _ => String::new(),
    }
}

fn format_tool_definitions(tools: &[JsonVal]) -> String {
    let mut defs = Vec::with_capacity(tools.len());
    for tool in tools {
        let func = match tool.get("function") {
            Some(f) => f,
            None => continue,
        };
        let name = func.get("name").and_then(|v| v.as_str()).unwrap_or("");
        let desc = func.get("description").and_then(|v| v.as_str()).unwrap_or("");
        let params_obj = func.get("parameters").and_then(|v| v.as_obj());

        let mut schema_entries: Vec<(String, JsonVal)> = Vec::new();
        let has_type = params_obj.map(|o| o.iter().any(|(k, _)| k == "type")).unwrap_or(false);
        let has_props = params_obj.map(|o| o.iter().any(|(k, _)| k == "properties")).unwrap_or(false);

        if !has_type {
            schema_entries.push(("type".into(), JsonVal::Str("object".into())));
            if !has_props {
                schema_entries.push(("properties".into(), JsonVal::Obj(Vec::new())));
            }
        }
        if let Some(entries) = params_obj {
            for (k, v) in entries {
                schema_entries.push((k.clone(), v.clone()));
                if k == "type" && !has_props {
                    schema_entries.push(("properties".into(), JsonVal::Obj(Vec::new())));
                }
            }
        }

        let fn_obj = JsonVal::Obj(vec![
            ("name".into(), JsonVal::Str(name.into())),
            ("description".into(), JsonVal::Str(desc.into())),
            ("parameters".into(), JsonVal::Obj(schema_entries)),
        ]);
        defs.push(JsonVal::Obj(vec![
            ("type".into(), JsonVal::Str("function".into())),
            ("function".into(), fn_obj),
        ]));
    }

    let arr_json = JsonVal::Arr(defs).to_json_string();
    format!("\nThe tool definition is:\n\n```json\n{}\n```", arr_json)
}

fn write_turn(
    out: &mut String,
    started: &mut bool,
    pending_tools: &mut Option<&[JsonVal]>,
    msg: &JsonVal,
) -> Result<(), String> {
    let role = msg.get("role").and_then(|v| v.as_str()).unwrap_or("user");
    let label = role_label(role)?;
    if *started {
        out.push('\n');
    }
    *started = true;
    out.push_str(label);
    out.push_str("<ctrl0>");

    if role == "assistant" {
        out.push_str("<ctrl1>");
        out.push_str(&text_of(msg.get("reasoning_content")));
        out.push_str("<ctrl2>");
        out.push_str(&text_of(msg.get("content")));
        if let Some(calls) = msg.get("tool_calls").and_then(|v| v.as_arr()) {
            for call in calls {
                if let Some(func) = call.get("function") {
                    let name = func.get("name").and_then(|v| v.as_str()).unwrap_or("");
                    out.push_str("<ctrl3>{\"name\":");
                    out.push_str(&json_str(name));
                    out.push_str(",\"arguments\":");
                    match func.get("arguments") {
                        Some(JsonVal::Str(arg_s)) if !arg_s.is_empty() => out.push_str(arg_s),
                        Some(other) if !matches!(other, JsonVal::Null) => other.write_json(out),
                        _ => out.push_str("{}"),
                    }
                    out.push_str("}<ctrl4>");
                }
            }
        }
    } else {
        out.push_str(&text_of(msg.get("content")));
        if label == "System" {
            if let Some(tools) = pending_tools.take() {
                if !tools.is_empty() {
                    out.push_str(&format_tool_definitions(tools));
                }
            }
        }
    }

    out.push_str("<ctrl100>");
    Ok(())
}

pub fn render_ergo_chat_prompt(
    messages: &[JsonVal],
    tools: Option<&[JsonVal]>,
    enable_thinking: bool,
) -> Result<String, String> {
    let mut out = String::with_capacity(1024);
    let mut started = false;
    let mut pending_tools = tools.filter(|t| !t.is_empty());

    let has_system = messages.iter().any(|m| {
        matches!(
            m.get("role").and_then(|v| v.as_str()),
            Some("system") | Some("developer")
        )
    });
    if !has_system {
        let sys_msg = JsonVal::Obj(vec![
            ("role".into(), JsonVal::Str("system".into())),
            ("content".into(), JsonVal::Str(DEFAULT_SYSTEM_PROMPT.into())),
        ]);
        write_turn(&mut out, &mut started, &mut pending_tools, &sys_msg)?;
    }

    let mut answered = false;
    for (idx, msg) in messages.iter().enumerate() {
        let role = msg.get("role").and_then(|v| v.as_str()).unwrap_or("user");
        if matches!(role, "tool" | "function") && answered {
            continue;
        }
        answered = false;
        write_turn(&mut out, &mut started, &mut pending_tools, msg)?;

        if role == "assistant" {
            if let Some(calls) = msg.get("tool_calls").and_then(|v| v.as_arr()) {
                if !calls.is_empty() {
                    answered = true;
                    let mut results: Vec<&JsonVal> = Vec::new();
                    for res in &messages[idx + 1..] {
                        let rr = res.get("role").and_then(|v| v.as_str()).unwrap_or("");
                        if !matches!(rr, "tool" | "function") {
                            break;
                        }
                        results.push(res);
                    }
                    let mut call_ids: Vec<&str> = Vec::new();
                    for c in calls {
                        if let Some(cid) = c.get("id").and_then(|v| v.as_str()) {
                            if !call_ids.contains(&cid) {
                                call_ids.push(cid);
                            }
                        }
                    }
                    for cid in &call_ids {
                        for res in &results {
                            if res.get("tool_call_id").and_then(|v| v.as_str()) == Some(*cid) {
                                write_turn(&mut out, &mut started, &mut pending_tools, res)?;
                            }
                        }
                    }
                    for res in &results {
                        let tid = res.get("tool_call_id").and_then(|v| v.as_str());
                        if !tid.map(|t| call_ids.contains(&t)).unwrap_or(false) {
                            write_turn(&mut out, &mut started, &mut pending_tools, res)?;
                        }
                    }
                }
            }
        }
    }

    out.push_str("\nAssistant<ctrl0><ctrl1>");
    if !enable_thinking {
        out.push_str("<ctrl2>");
    }
    Ok(out)
}

#[derive(Debug, Clone)]
pub struct ParsedToolCall {
    pub index: usize,
    pub id: String,
    pub name: String,
    pub arguments: String,
}

#[derive(Debug, Default)]
pub struct StreamDelta {
    pub reasoning_delta: String,
    pub content_delta: String,
    pub new_tool_calls: Vec<ParsedToolCall>,
    pub finished: bool,
}

#[derive(PartialEq, Eq)]
enum ParseState {
    Reasoning,
    Content,
    ToolCall,
}

pub struct ErgoResponseParser {
    state: ParseState,
    pending_bytes: Vec<u8>,
    tool_buf: String,
    pub reasoning_full: String,
    pub content_full: String,
    pub tool_calls: Vec<ParsedToolCall>,
}

impl ErgoResponseParser {
    pub fn new(enable_thinking: bool) -> Self {
        Self {
            state: if enable_thinking {
                ParseState::Reasoning
            } else {
                ParseState::Content
            },
            pending_bytes: Vec::new(),
            tool_buf: String::new(),
            reasoning_full: String::new(),
            content_full: String::new(),
            tool_calls: Vec::new(),
        }
    }

    pub fn push_token(&mut self, tok_id: i32, tok: &ErgoTokenizer) -> StreamDelta {
        let mut delta = StreamDelta::default();

        if tok_id == TOK_CTRL100 || tok_id == TOK_EOS {
            let tail = ErgoTokenizer::flush_pending_bytes(&mut self.pending_bytes);
            self.append_text(&tail, &mut delta);
            delta.finished = true;
            return delta;
        }
        if tok_id == TOK_CTRL2 {
            let tail = ErgoTokenizer::flush_pending_bytes(&mut self.pending_bytes);
            self.append_text(&tail, &mut delta);
            self.state = ParseState::Content;
            return delta;
        }
        if tok_id == TOK_CTRL3 {
            let tail = ErgoTokenizer::flush_pending_bytes(&mut self.pending_bytes);
            self.append_text(&tail, &mut delta);
            self.tool_buf.clear();
            self.state = ParseState::ToolCall;
            return delta;
        }
        if tok_id == TOK_CTRL4 {
            let tail = ErgoTokenizer::flush_pending_bytes(&mut self.pending_bytes);
            self.tool_buf.push_str(&tail);
            if let Some(tc) = self.finalize_tool_call() {
                delta.new_tool_calls.push(tc.clone());
                self.tool_calls.push(tc);
            }
            self.tool_buf.clear();
            self.state = ParseState::Content;
            return delta;
        }

        let piece = tok.push_decode_token(tok_id, &mut self.pending_bytes, true);
        if !piece.is_empty() {
            self.append_text(&piece, &mut delta);
        }
        delta
    }

    fn append_text(&mut self, s: &str, delta: &mut StreamDelta) {
        if s.is_empty() {
            return;
        }
        match self.state {
            ParseState::Reasoning => {
                self.reasoning_full.push_str(s);
                delta.reasoning_delta.push_str(s);
            }
            ParseState::Content => {
                self.content_full.push_str(s);
                delta.content_delta.push_str(s);
            }
            ParseState::ToolCall => {
                self.tool_buf.push_str(s);
            }
        }
    }

    fn finalize_tool_call(&self) -> Option<ParsedToolCall> {
        let trimmed = self.tool_buf.trim();
        let val = parse_json(trimmed).ok()?;
        let name = val.get("name")?.as_str()?.to_string();
        let args_val = val
            .get("arguments")
            .or_else(|| val.get("parameters"))
            .or_else(|| val.get("args"));
        let args = match args_val {
            Some(JsonVal::Str(s)) => s.clone(),
            Some(other) => other.to_json_string(),
            None => "{}".to_string(),
        };
        let index = self.tool_calls.len();
        Some(ParsedToolCall {
            index,
            id: format!("call_ergo_{}", index),
            name,
            arguments: args,
        })
    }
}
