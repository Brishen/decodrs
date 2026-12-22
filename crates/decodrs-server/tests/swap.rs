//! Model swapping: the real binary as a router over `--mock` model servers.

use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpStream;
use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

const MODELS: &str = "mock_delay_ms: 5\nmodels:\n  alpha:\n    model: /x/alpha.gguf\n    mock: true\n  beta:\n    model: /x/beta.gguf\n    mock: true\n    ctx: 2048\n";

fn cfg(tag: &str, text: &str) -> String {
    let p = std::env::temp_dir().join(format!("decodrs-swap-{tag}-{}.yaml", std::process::id()));
    std::fs::write(&p, text).unwrap();
    p.display().to_string()
}

fn free_port() -> u16 {
    std::net::TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().port()
}

/// The router; stopped (with its model server) on drop.
struct Router(Child, u16);

impl Router {
    fn start(tag: &str, text: &str, extra: &[&str]) -> Router {
        let port = free_port();
        let f = cfg(tag, text);
        let mut args = vec!["--config", &f, "--port"];
        let p = port.to_string();
        args.push(&p);
        args.extend(extra);
        let child = Command::new(env!("CARGO_BIN_EXE_decodrs-server")).args(&args).env_remove("DECODRS_API_KEY").stderr(Stdio::null()).spawn().unwrap();
        let r = Router(child, port);
        let t = Instant::now();
        while TcpStream::connect(("127.0.0.1", port)).is_err() {
            assert!(t.elapsed() < Duration::from_secs(20), "router did not start");
            std::thread::sleep(Duration::from_millis(50));
        }
        r
    }

    /// `(status, body)` of one request (HTTP/1.0, so the body ends at close).
    fn call(&self, method: &str, path: &str, body: Option<&str>) -> (u16, String) {
        let mut s = TcpStream::connect(("127.0.0.1", self.1)).unwrap();
        let b = body.unwrap_or("");
        write!(s, "{method} {path} HTTP/1.0\r\nHost: x\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{b}", b.len()).unwrap();
        let mut out = String::new();
        s.read_to_string(&mut out).unwrap();
        let status = out[9..12].parse().unwrap();
        (status, out.split_once("\r\n\r\n").map(|(_, b)| b.to_string()).unwrap_or_default())
    }

    fn status(&self) -> Vec<(String, String)> {
        let v: serde_json::Value = serde_json::from_str(&self.call("GET", "/v1/models", None).1).unwrap();
        v["data"].as_array().unwrap().iter().map(|m| (m["id"].as_str().unwrap().into(), m["status"]["value"].as_str().unwrap().into())).collect()
    }
}

impl Drop for Router {
    fn drop(&mut self) {
        // SIGTERM: the router stops its model server first
        let _ = Command::new("kill").arg(self.0.id().to_string()).status();
        let _ = self.0.wait();
    }
}

fn chat(model: &str, max_tokens: usize) -> String {
    format!(r#"{{"model":"{model}","messages":[{{"role":"user","content":"hi"}}],"max_tokens":{max_tokens}}}"#)
}

fn loaded(r: &Router) -> Vec<String> {
    r.status().into_iter().filter(|(_, s)| s == "loaded").map(|(n, _)| n).collect()
}

#[test]
fn requests_swap_and_endpoints_load_and_unload() {
    let r = Router::start("a", MODELS, &[]);
    assert_eq!(r.status(), vec![("alpha".into(), "unloaded".into()), ("beta".into(), "unloaded".into())]);
    // no model named: the first entry
    let (s, b) = r.call("POST", "/v1/chat/completions", Some(r#"{"messages":[{"role":"user","content":"hi"}],"max_tokens":2}"#));
    assert_eq!(s, 200, "{b}");
    assert!(b.contains(r#""model":"alpha""#), "{b}");
    let (s, b) = r.call("POST", "/v1/chat/completions", Some(&chat("beta", 2)));
    assert!(s == 200 && b.contains(r#""model":"beta""#), "{b}");
    assert_eq!(loaded(&r), ["beta"]);
    // the entry's own ctx reached its server
    assert!(r.call("GET", "/props", None).1.contains(r#""n_ctx":2048"#));
    assert!(r.call("GET", "/props?model=alpha", None).1.contains(r#""n_ctx":4096"#));
    assert_eq!(loaded(&r), ["alpha"]);
    let (s, b) = r.call("POST", "/v1/chat/completions", Some(&chat("gamma", 2)));
    assert!(s == 404 && b.contains("alpha, beta"), "{b}");
    assert_eq!(r.call("POST", "/models/load", Some(r#"{"model":"beta"}"#)), (200, r#"{"success":true}"#.into()));
    assert_eq!(loaded(&r), ["beta"]);
    assert_eq!(r.call("POST", "/models/unload", Some("{}")).0, 200);
    assert!(loaded(&r).is_empty());
    assert_eq!(r.call("POST", "/models/load", Some("{}")).0, 400);
    let m = r.call("GET", "/metrics", None).1;
    assert!(m.contains("decodrs_model_loads_total 4") && m.contains(r#"decodrs_model_loaded{model="beta"} 0"#), "{m}");
}

#[test]
fn a_swap_waits_for_the_stream_in_flight() {
    let r = Router::start("b", MODELS, &["-m", "alpha"]);
    assert_eq!(loaded(&r), ["alpha"]);
    let port = r.1;
    let stream = std::thread::spawn(move || {
        let mut s = TcpStream::connect(("127.0.0.1", port)).unwrap();
        let b = r#"{"model":"alpha","stream":true,"messages":[{"role":"user","content":"hi"}],"max_tokens":40}"#;
        write!(s, "POST /v1/chat/completions HTTP/1.0\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{b}", b.len()).unwrap();
        let lines: Vec<String> = BufReader::new(s).lines().map_while(Result::ok).collect();
        (lines.iter().filter(|l| l.starts_with("data: {")).count(), lines.iter().any(|l| l == "data: [DONE]"), Instant::now())
    });
    std::thread::sleep(Duration::from_millis(60));
    let (s, _) = r.call("POST", "/v1/completions", Some(r#"{"model":"beta","prompt":"x","max_tokens":1}"#));
    let swapped = Instant::now();
    assert_eq!(s, 200);
    let (chunks, done, ended) = stream.join().unwrap();
    assert!(done && chunks >= 40, "stream cut: {chunks} chunks, [DONE] {done}");
    assert!(ended <= swapped, "the swap did not wait for the stream");
}

#[test]
fn router_settings_in_an_entry_are_refused() {
    let f = cfg("c", "models:\n  a:\n    model: /x/a.gguf\n    port: 9000\n");
    let o = Command::new(env!("CARGO_BIN_EXE_decodrs-server")).args(["--config", &f]).output().unwrap();
    assert_eq!(o.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&o.stderr).contains("'port' is a setting of the router"), "{}", String::from_utf8_lossy(&o.stderr));
    let f = cfg("d", "models:\n  a:\n    mock: true\n");
    let o = Command::new(env!("CARGO_BIN_EXE_decodrs-server")).args(["--config", &f]).output().unwrap();
    assert!(String::from_utf8_lossy(&o.stderr).contains("'model' (the GGUF path) is required"));
}

#[test]
fn an_idle_model_is_unloaded() {
    let r = Router::start("e", MODELS, &["-m", "alpha", "--model-idle-timeout", "0.6"]);
    assert_eq!(loaded(&r), ["alpha"]);
    // a stream longer than the timeout keeps the model (5 ms x 200 tokens = 1 s)
    let (s, b) = r.call("POST", "/v1/chat/completions", Some(r#"{"model":"alpha","stream":true,"messages":[{"role":"user","content":"hi"}],"max_tokens":200}"#));
    assert!(s == 200 && b.contains("[DONE]"), "{b}");
    assert_eq!(loaded(&r), ["alpha"], "unloaded during or right after a request");
    let t = Instant::now();
    while !loaded(&r).is_empty() {
        assert!(t.elapsed() < Duration::from_secs(5), "never unloaded");
        std::thread::sleep(Duration::from_millis(50));
    }
    assert!(t.elapsed() >= Duration::from_millis(400), "unloaded too early: {:?}", t.elapsed());
    assert!(r.call("GET", "/metrics", None).1.contains("decodrs_model_idle_unloads_total 1"));
    // the next request loads it again
    let (s, b) = r.call("POST", "/v1/chat/completions", Some(&chat("alpha", 2)));
    assert!(s == 200 && b.contains(r#""model":"alpha""#), "{b}");
}
