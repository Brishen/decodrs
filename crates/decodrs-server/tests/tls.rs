//! Native TLS (HTTPS), HTTP/2 ALPN, mTLS, hot-reload, CLI/config, and router
//! integration tests.

use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::Arc;
use std::time::{Duration, Instant};

use axum::Router;
use decodrs_server::mock::{MockEngine, Script};
use decodrs_server::tls::{self, TlsConfig, TlsServer};
use decodrs_server::{router, ServerConfig};
use http_body_util::{BodyExt, Full};
use hyper::body::Bytes;
use hyper::Request;
use hyper_util::rt::{TokioExecutor, TokioIo};
use rcgen::{
    BasicConstraints, CertificateParams, DistinguishedName, ExtendedKeyUsagePurpose, IsCa,
    Issuer, KeyPair, KeyUsagePurpose,
};
use rustls::pki_types::pem::PemObject;
use rustls::pki_types::{CertificateDer, PrivateKeyDer, ServerName};
use rustls::{ClientConfig, RootCertStore};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::oneshot;
use tokio_rustls::TlsConnector;

struct TempDir {
    path: PathBuf,
}

impl TempDir {
    fn new(tag: &str) -> Self {
        use std::sync::atomic::{AtomicU64, Ordering};
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let n = SEQ.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "decodrs-tls-{tag}-{}-{n}",
            std::process::id()
        ));
        std::fs::create_dir_all(&path).unwrap();
        Self { path }
    }

    fn write(&self, name: &str, contents: &str) -> PathBuf {
        let p = self.path.join(name);
        std::fs::write(&p, contents).unwrap();
        #[cfg(unix)]
        if name.contains("key") {
            use std::os::unix::fs::PermissionsExt;
            let _ = std::fs::set_permissions(&p, std::fs::Permissions::from_mode(0o600));
        }
        p
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.path);
    }
}

struct TestPki {
    ca_pem: String,
    ca_params: CertificateParams,
    ca_key: KeyPair,
    server_cert_pem: String,
    server_key_pem: String,
}

impl TestPki {
    fn new(cn: &str) -> Self {
        Self::with_alg(cn, &rcgen::PKCS_ECDSA_P256_SHA256)
    }

    fn with_alg(cn: &str, alg: &'static rcgen::SignatureAlgorithm) -> Self {
        let mut ca_params = CertificateParams::default();
        ca_params.is_ca = IsCa::Ca(BasicConstraints::Unconstrained);
        ca_params.key_usages = vec![
            KeyUsagePurpose::KeyCertSign,
            KeyUsagePurpose::DigitalSignature,
            KeyUsagePurpose::CrlSign,
        ];
        ca_params.distinguished_name = DistinguishedName::new();
        ca_params
            .distinguished_name
            .push(rcgen::DnType::CommonName, format!("{cn} Root CA"));
        let ca_key = KeyPair::generate_for(alg).unwrap();
        let ca_cert = ca_params.self_signed(&ca_key).unwrap();
        let ca_pem = ca_cert.pem();

        let issuer = Issuer::from_params(&ca_params, &ca_key);
        let mut srv_params = CertificateParams::new(vec![
            "localhost".into(),
            "127.0.0.1".into(),
        ])
        .unwrap();
        srv_params.extended_key_usages = vec![ExtendedKeyUsagePurpose::ServerAuth];
        let srv_key = KeyPair::generate_for(alg).unwrap();
        let srv_cert = srv_params.signed_by(&srv_key, &issuer).unwrap();
        let server_cert_pem = format!("{}{}", srv_cert.pem(), ca_pem);

        Self {
            ca_pem,
            ca_params,
            ca_key,
            server_cert_pem,
            server_key_pem: srv_key.serialize_pem(),
        }
    }

    fn sign_client(&self, cn: &str) -> (String, String) {
        let issuer = Issuer::from_params(&self.ca_params, &self.ca_key);
        let mut params = CertificateParams::default();
        params.distinguished_name = DistinguishedName::new();
        params
            .distinguished_name
            .push(rcgen::DnType::CommonName, cn);
        params.extended_key_usages = vec![ExtendedKeyUsagePurpose::ClientAuth];
        let key = KeyPair::generate().unwrap();
        let cert = params.signed_by(&key, &issuer).unwrap();
        (cert.pem(), key.serialize_pem())
    }
}

#[allow(deprecated)]
fn client_config(
    ca_pem: &str,
    client_auth: Option<(&str, &str)>,
    alpn: &[&[u8]],
) -> Arc<ClientConfig> {
    let mut roots = RootCertStore::empty();
    let certs: Vec<_> = CertificateDer::pem_slice_iter(ca_pem.as_bytes())
        .map(|r| r.unwrap())
        .collect();
    roots.add_parsable_certificates(certs);

    let provider = Arc::new(rustls::crypto::ring::default_provider());
    let builder = ClientConfig::builder_with_provider(provider)
        .with_safe_default_protocol_versions()
        .unwrap()
        .with_root_certificates(roots);

    let mut cfg = match client_auth {
        Some((cert_pem, key_pem)) => {
            let chain: Vec<_> = CertificateDer::pem_slice_iter(cert_pem.as_bytes())
                .map(|r| r.unwrap())
                .collect();
            let key = PrivateKeyDer::from_pem_slice(key_pem.as_bytes()).unwrap();
            builder.with_client_auth_cert(chain, key).unwrap()
        }
        None => builder.with_no_client_auth(),
    };
    cfg.alpn_protocols = alpn.iter().map(|p| p.to_vec()).collect();
    Arc::new(cfg)
}

async fn start_tls_server(
    app: Router,
    tls_cfg: TlsConfig,
) -> (SocketAddr, oneshot::Sender<()>, tokio::task::JoinHandle<()>) {
    let tls = TlsServer::load(tls_cfg).unwrap();
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let (tx, rx) = oneshot::channel::<()>();
    let handle = tokio::spawn(async move {
        tls::serve(listener, app, tls, async move {
            let _ = rx.await;
        })
        .await
        .unwrap();
    });
    (addr, tx, handle)
}

async fn https_h1_request(
    addr: SocketAddr,
    cfg: Arc<ClientConfig>,
    method: &str,
    path: &str,
    auth: Option<&str>,
    body: &str,
) -> Result<(u16, String), String> {
    let connector = TlsConnector::from(cfg);
    let tcp = TcpStream::connect(addr).await.map_err(|e| e.to_string())?;
    let tls = connector
        .connect(ServerName::try_from("localhost").unwrap(), tcp)
        .await
        .map_err(|e| e.to_string())?;
    let io = TokioIo::new(tls);
    let (mut sender, conn) = hyper::client::conn::http1::handshake(io)
        .await
        .map_err(|e| e.to_string())?;
    tokio::spawn(async move {
        let _ = conn.await;
    });
    let mut builder = Request::builder()
        .method(method)
        .uri(path)
        .header("host", "localhost")
        .header("content-type", "application/json");
    if let Some(a) = auth {
        builder = builder.header("authorization", a);
    }
    let req = builder
        .body(Full::new(Bytes::from(body.to_owned())))
        .unwrap();
    let res = sender.send_request(req).await.map_err(|e| e.to_string())?;
    let status = res.status().as_u16();
    let bytes = res
        .into_body()
        .collect()
        .await
        .map_err(|e| e.to_string())?
        .to_bytes();
    Ok((status, String::from_utf8_lossy(&bytes).into_owned()))
}

#[tokio::test]
async fn https_http1_auth_and_sse_streaming() {
    let dir = TempDir::new("h1");
    let pki = TestPki::new("h1");
    let cert_path = dir.write("cert.pem", &pki.server_cert_pem);
    let key_path = dir.write("key.pem", &pki.server_key_pem);

    let cfg = ServerConfig {
        api_keys: vec!["alice:sk-tls-test".into()],
        ..ServerConfig::default()
    };
    let app = router(Arc::new(MockEngine::new(Script::Fixed("hello over tls".into()))), cfg).unwrap();
    let (addr, shutdown, handle) = start_tls_server(
        app,
        TlsConfig { cert_path, key_path, client_ca_path: None },
    )
    .await;

    let ccfg = client_config(&pki.ca_pem, None, &[b"http/1.1"]);

    // /health is open over HTTPS
    let (status, body) = https_h1_request(addr, ccfg.clone(), "GET", "/health", None, "")
        .await
        .unwrap();
    assert_eq!(status, 200, "{body}");

    // /v1/models requires API key
    let (status, _) = https_h1_request(addr, ccfg.clone(), "GET", "/v1/models", None, "")
        .await
        .unwrap();
    assert_eq!(status, 401);

    let (status, body) = https_h1_request(
        addr,
        ccfg.clone(),
        "GET",
        "/v1/models",
        Some("Bearer sk-tls-test"),
        "",
    )
    .await
    .unwrap();
    assert_eq!(status, 200, "{body}");

    // Non-streaming chat completion over HTTPS
    let (status, body) = https_h1_request(
        addr,
        ccfg.clone(),
        "POST",
        "/v1/chat/completions",
        Some("Bearer sk-tls-test"),
        r#"{"messages":[{"role":"user","content":"hi"}],"max_tokens":16}"#,
    )
    .await
    .unwrap();
    assert_eq!(status, 200, "{body}");
    assert!(body.contains("hello over tls"), "{body}");

    // Streaming SSE chat completion over HTTPS
    let (status, body) = https_h1_request(
        addr,
        ccfg.clone(),
        "POST",
        "/v1/chat/completions",
        Some("Bearer sk-tls-test"),
        r#"{"messages":[{"role":"user","content":"hi"}],"stream":true,"max_tokens":16}"#,
    )
    .await
    .unwrap();
    assert_eq!(status, 200, "{body}");
    assert!(body.contains("data: {"), "{body}");
    assert!(body.contains("data: [DONE]"), "{body}");

    let _ = shutdown.send(());
    tokio::time::timeout(Duration::from_secs(5), handle)
        .await
        .expect("server did not shut down cleanly")
        .unwrap();
}

#[tokio::test]
async fn https_http2_alpn_negotiation() {
    let dir = TempDir::new("h2");
    let pki = TestPki::new("h2");
    let cert_path = dir.write("cert.pem", &pki.server_cert_pem);
    let key_path = dir.write("key.pem", &pki.server_key_pem);

    let app = router(
        Arc::new(MockEngine::new(Script::Fixed("h2 reply".into()))),
        ServerConfig::default(),
    )
    .unwrap();
    let (addr, shutdown, handle) = start_tls_server(
        app,
        TlsConfig { cert_path, key_path, client_ca_path: None },
    )
    .await;

    let ccfg = client_config(&pki.ca_pem, None, &[b"h2"]);
    let connector = TlsConnector::from(ccfg);
    let tcp = TcpStream::connect(addr).await.unwrap();
    let tls = connector
        .connect(ServerName::try_from("localhost").unwrap(), tcp)
        .await
        .unwrap();
    assert_eq!(tls.get_ref().1.alpn_protocol(), Some(b"h2".as_slice()));

    let io = TokioIo::new(tls);
    let (mut sender, conn) = hyper::client::conn::http2::handshake(TokioExecutor::new(), io)
        .await
        .unwrap();
    tokio::spawn(async move {
        let _ = conn.await;
    });

    let req = Request::builder()
        .method("POST")
        .uri("https://localhost/v1/chat/completions")
        .header("content-type", "application/json")
        .body(Full::new(Bytes::from(
            r#"{"messages":[{"role":"user","content":"hi"}],"max_tokens":16}"#,
        )))
        .unwrap();
    let res = sender.send_request(req).await.unwrap();
    assert_eq!(res.status(), 200);
    let body = String::from_utf8_lossy(&res.into_body().collect().await.unwrap().to_bytes()).into_owned();
    assert!(body.contains("h2 reply"), "{body}");

    let _ = shutdown.send(());
    tokio::time::timeout(Duration::from_secs(5), handle)
        .await
        .unwrap()
        .unwrap();
}

#[tokio::test]
async fn plain_http_rejected_without_breaking_server() {
    let dir = TempDir::new("plain");
    let pki = TestPki::new("plain");
    let cert_path = dir.write("cert.pem", &pki.server_cert_pem);
    let key_path = dir.write("key.pem", &pki.server_key_pem);

    let app = router(
        Arc::new(MockEngine::new(Script::Fixed("ok".into()))),
        ServerConfig::default(),
    )
    .unwrap();
    let (addr, shutdown, handle) = start_tls_server(
        app,
        TlsConfig { cert_path, key_path, client_ca_path: None },
    )
    .await;

    // Send plaintext HTTP to the TLS port.
    let mut raw = TcpStream::connect(addr).await.unwrap();
    raw.write_all(b"GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n")
        .await
        .unwrap();
    let mut resp = Vec::new();
    let _ = tokio::time::timeout(Duration::from_secs(2), raw.read_to_end(&mut resp)).await;
    assert!(
        !String::from_utf8_lossy(&resp).starts_with("HTTP/1.1 200"),
        "plain HTTP must not succeed on TLS port"
    );

    // Server must still serve valid HTTPS requests right after.
    let ccfg = client_config(&pki.ca_pem, None, &[b"http/1.1"]);
    let (status, _) = https_h1_request(addr, ccfg, "GET", "/health", None, "")
        .await
        .unwrap();
    assert_eq!(status, 200);

    let _ = shutdown.send(());
    handle.await.unwrap();
}

#[test]
fn key_algorithms_and_validation_errors() {
    let dir = TempDir::new("validate");

    // ECDSA P-256 and Ed25519 both load and pass key-match checks.
    for (name, alg) in [
        ("ecdsa", &rcgen::PKCS_ECDSA_P256_SHA256),
        ("ed25519", &rcgen::PKCS_ED25519),
    ] {
        let pki = TestPki::with_alg(name, alg);
        let cert_path = dir.write(&format!("{name}-cert.pem"), &pki.server_cert_pem);
        let key_path = dir.write(&format!("{name}-key.pem"), &pki.server_key_pem);
        TlsServer::load(TlsConfig {
            cert_path,
            key_path,
            client_ca_path: None,
        })
        .unwrap_or_else(|e| panic!("{name} failed to load: {e}"));
    }

    // Mismatched certificate and private key must fail at load time.
    let pki_a = TestPki::new("a");
    let pki_b = TestPki::new("b");
    let cert_a = dir.write("a-cert.pem", &pki_a.server_cert_pem);
    let key_b = dir.write("b-key.pem", &pki_b.server_key_pem);
    let err = TlsServer::load(TlsConfig {
        cert_path: cert_a.clone(),
        key_path: key_b.clone(),
        client_ca_path: None,
    })
    .err()
    .expect("mismatched cert/key must fail");
    assert!(err.contains("does not match private key"), "{err}");

    // Empty / invalid PEM files must fail with clear messages.
    let empty = dir.write("empty.pem", "");
    assert!(TlsServer::load(TlsConfig {
        cert_path: empty.clone(),
        key_path: key_b.clone(),
        client_ca_path: None,
    })
    .is_err());

    let key_a = dir.write("a-key.pem", &pki_a.server_key_pem);
    assert!(TlsServer::load(TlsConfig {
        cert_path: cert_a,
        key_path: key_a,
        client_ca_path: Some(empty),
    })
    .is_err());

    // Missing files must fail.
    assert!(TlsServer::load(TlsConfig {
        cert_path: PathBuf::from("/nonexistent/cert.pem"),
        key_path: key_b,
        client_ca_path: None,
    })
    .is_err());
}

#[tokio::test]
async fn mtls_requires_and_verifies_client_certificate() {
    let dir = TempDir::new("mtls");
    let pki = TestPki::new("mtls-trusted");
    let untrusted = TestPki::new("mtls-untrusted");

    let cert_path = dir.write("cert.pem", &pki.server_cert_pem);
    let key_path = dir.write("key.pem", &pki.server_key_pem);
    let ca_path = dir.write("client-ca.pem", &pki.ca_pem);

    let app = router(
        Arc::new(MockEngine::new(Script::Fixed("mtls ok".into()))),
        ServerConfig::default(),
    )
    .unwrap();
    let (addr, shutdown, handle) = start_tls_server(
        app,
        TlsConfig {
            cert_path,
            key_path,
            client_ca_path: Some(ca_path),
        },
    )
    .await;

    // 1. Client without certificate must be rejected.
    let no_cert = client_config(&pki.ca_pem, None, &[b"http/1.1"]);
    assert!(
        https_h1_request(addr, no_cert, "GET", "/health", None, "")
            .await
            .is_err(),
        "client without cert must fail mTLS"
    );

    // 2. Client with cert from untrusted CA must be rejected.
    let (bad_cert, bad_key) = untrusted.sign_client("eve");
    let bad_client = client_config(&pki.ca_pem, Some((&bad_cert, &bad_key)), &[b"http/1.1"]);
    assert!(
        https_h1_request(addr, bad_client, "GET", "/health", None, "")
            .await
            .is_err(),
        "client signed by untrusted CA must fail mTLS"
    );

    // 3. Client with cert signed by trusted CA succeeds.
    let (good_cert, good_key) = pki.sign_client("alice");
    let good_client = client_config(&pki.ca_pem, Some((&good_cert, &good_key)), &[b"http/1.1"]);
    let (status, _) = https_h1_request(addr, good_client, "GET", "/health", None, "")
        .await
        .unwrap();
    assert_eq!(status, 200);

    let _ = shutdown.send(());
    handle.await.unwrap();
}

#[tokio::test]
async fn hot_reloads_certificate_and_survives_partial_write() {
    let dir = TempDir::new("reload");
    let pki_a = TestPki::new("gen-a");
    let pki_b = TestPki::new("gen-b");

    let cert_path = dir.write("cert.pem", &pki_a.server_cert_pem);
    let key_path = dir.write("key.pem", &pki_a.server_key_pem);

    let app = router(
        Arc::new(MockEngine::new(Script::Fixed("ok".into()))),
        ServerConfig::default(),
    )
    .unwrap();
    let (addr, shutdown, handle) = start_tls_server(
        app,
        TlsConfig {
            cert_path: cert_path.clone(),
            key_path: key_path.clone(),
            client_ca_path: None,
        },
    )
    .await;

    let client_a = client_config(&pki_a.ca_pem, None, &[b"http/1.1"]);
    let client_b = client_config(&pki_b.ca_pem, None, &[b"http/1.1"]);

    // Initially serving cert A.
    assert_eq!(
        https_h1_request(addr, client_a.clone(), "GET", "/health", None, "")
            .await
            .unwrap()
            .0,
        200
    );
    assert!(https_h1_request(addr, client_b.clone(), "GET", "/health", None, "")
        .await
        .is_err());

    // Partial update: replace cert with B while key is still A (mismatched).
    // Server must keep serving valid cert A without failing!
    std::fs::write(&cert_path, &pki_b.server_cert_pem).unwrap();
    assert_eq!(
        https_h1_request(addr, client_a.clone(), "GET", "/health", None, "")
            .await
            .unwrap()
            .0,
        200
    );

    // Complete the renewal: write matching key B.
    std::fs::write(&key_path, &pki_b.server_key_pem).unwrap();
    assert_eq!(
        https_h1_request(addr, client_b.clone(), "GET", "/health", None, "")
            .await
            .unwrap()
            .0,
        200
    );
    // A fresh client trusting only CA A (no cached TLS session ticket) now fails.
    let fresh_client_a = client_config(&pki_a.ca_pem, None, &[b"http/1.1"]);
    assert!(https_h1_request(addr, fresh_client_a, "GET", "/health", None, "")
        .await
        .is_err());

    let _ = shutdown.send(());
    handle.await.unwrap();
}

fn bin_cmd(args: &[&str], envs: &[(&str, &str)]) -> Command {
    let mut c = Command::new(env!("CARGO_BIN_EXE_decodrs-server"));
    c.args(args)
        .env_remove("DECODRS_CONFIG")
        .env_remove("DECODRS_API_KEY")
        .env_remove("DECODRS_TLS_CERT")
        .env_remove("DECODRS_TLS_KEY")
        .env_remove("DECODRS_TLS_CLIENT_CA")
        .env("XDG_CONFIG_HOME", "/nonexistent")
        .env("HOME", "/nonexistent");
    for (k, v) in envs {
        c.env(k, v);
    }
    c
}

#[test]
fn binary_cli_config_and_error_handling() {
    let dir = TempDir::new("cli");
    let pki_a = TestPki::new("cli-a");
    let pki_b = TestPki::new("cli-b");
    let cert_a = dir.write("cert-a.pem", &pki_a.server_cert_pem);
    let key_b = dir.write("key-b.pem", &pki_b.server_key_pem);

    // --tls-cert without --tls-key exits 2
    let o = bin_cmd(&["--mock", "--tls-cert", cert_a.to_str().unwrap()], &[])
        .output()
        .unwrap();
    assert_eq!(o.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&o.stderr).contains("--tls-key"));

    // --tls-key without --tls-cert exits 2
    let o = bin_cmd(&["--mock", "--tls-key", key_b.to_str().unwrap()], &[])
        .output()
        .unwrap();
    assert_eq!(o.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&o.stderr).contains("--tls-cert"));

    // --tls-client-ca without cert/key exits 2
    let o = bin_cmd(&["--mock", "--tls-client-ca", cert_a.to_str().unwrap()], &[])
        .output()
        .unwrap();
    assert_eq!(o.status.code(), Some(2));

    // Mismatched cert/key fails fast before trying to load a nonexistent model
    let o = bin_cmd(
        &[
            "-m",
            "/nonexistent/huge.gguf",
            "--tls-cert",
            cert_a.to_str().unwrap(),
            "--tls-key",
            key_b.to_str().unwrap(),
        ],
        &[],
    )
    .output()
    .unwrap();
    assert_eq!(o.status.code(), Some(1));
    let stderr = String::from_utf8_lossy(&o.stderr);
    assert!(stderr.contains("does not match private key"), "{stderr}");

    // Config YAML supports llama-server ssl_cert_file / ssl_key_file aliases
    let cfg_path = dir.write(
        "config.yaml",
        &format!(
            "ssl_cert_file: {}\nssl_key_file: {}\n",
            cert_a.display(),
            key_b.display()
        ),
    );
    let o = bin_cmd(&["--config", cfg_path.to_str().unwrap(), "--print-config"], &[])
        .output()
        .unwrap();
    assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
    let stdout = String::from_utf8_lossy(&o.stdout);
    assert!(stdout.contains("tls_cert:"), "{stdout}");
    assert!(stdout.contains("tls_key:"), "{stdout}");

    // Environment variables work
    let o = bin_cmd(
        &["--print-config"],
        &[
            ("DECODRS_TLS_CERT", "/env/cert.pem"),
            ("DECODRS_TLS_KEY", "/env/key.pem"),
        ],
    )
    .output()
    .unwrap();
    assert!(o.status.success());
    let stdout = String::from_utf8_lossy(&o.stdout);
    assert!(stdout.contains("tls_cert: /env/cert.pem"), "{stdout}");
    assert!(stdout.contains("tls_key: /env/key.pem"), "{stdout}");

    // Router rejects tls_cert inside a models: entry (ROUTER_ONLY)
    let bad_router = dir.write(
        "bad-router.yaml",
        &format!(
            "models:\n  alpha:\n    model: /x/a.gguf\n    mock: true\n    tls_cert: {}\n",
            cert_a.display()
        ),
    );
    let o = bin_cmd(&["--config", bad_router.to_str().unwrap()], &[])
        .output()
        .unwrap();
    assert_eq!(o.status.code(), Some(2));
    assert!(
        String::from_utf8_lossy(&o.stderr).contains("setting of the router"),
        "{}",
        String::from_utf8_lossy(&o.stderr)
    );
}

struct ChildGuard(Child);

impl Drop for ChildGuard {
    fn drop(&mut self) {
        if matches!(self.0.try_wait(), Ok(None)) {
            let _ = Command::new("kill").arg(self.0.id().to_string()).status();
            let _ = self.0.wait();
        }
    }
}

fn free_port() -> u16 {
    std::net::TcpListener::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap()
        .port()
}

async fn wait_for_port(port: u16) {
    let t = Instant::now();
    while TcpStream::connect(("127.0.0.1", port)).await.is_err() {
        assert!(t.elapsed() < Duration::from_secs(15), "server did not start on port {port}");
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
}

#[tokio::test]
async fn binary_serves_single_model_and_router_over_https() {
    let dir = TempDir::new("bin");
    let pki = TestPki::new("bin");
    let cert_path = dir.write("cert.pem", &pki.server_cert_pem);
    let key_path = dir.write("key.pem", &pki.server_key_pem);
    let ccfg = client_config(&pki.ca_pem, None, &[b"http/1.1"]);

    // 1. Single-model binary with --mock and TLS
    let port = free_port();
    let p_str = port.to_string();
    let stderr_file = dir.path.join("single.stderr");
    let child = bin_cmd(
        &[
            "--mock",
            "--port",
            &p_str,
            "--tls-cert",
            cert_path.to_str().unwrap(),
            "--tls-key",
            key_path.to_str().unwrap(),
        ],
        &[],
    )
    .stderr(Stdio::from(std::fs::File::create(&stderr_file).unwrap()))
    .spawn()
    .unwrap();
    let mut guard = ChildGuard(child);
    wait_for_port(port).await;

    let addr: SocketAddr = format!("127.0.0.1:{port}").parse().unwrap();
    let (status, body) = https_h1_request(addr, ccfg.clone(), "GET", "/v1/models", None, "")
        .await
        .unwrap();
    assert_eq!(status, 200, "{body}");

    // Stop cleanly via SIGTERM
    let _ = Command::new("kill").arg(guard.0.id().to_string()).status();
    let status = guard.0.wait().unwrap();
    assert!(status.success(), "server did not exit cleanly on SIGTERM: {status}");
    let log = std::fs::read_to_string(&stderr_file).unwrap();
    assert!(log.contains(&format!("listening on https://127.0.0.1:{port}")), "{log}");

    // 2. Model-swap router over HTTPS (using env vars DECODRS_TLS_CERT / DECODRS_TLS_KEY
    //    to also verify children do NOT inherit TLS env vars and serve plain HTTP on loopback)
    let rport = free_port();
    let rp_str = rport.to_string();
    let router_cfg = dir.write(
        "router.yaml",
        "models:\n  alpha:\n    model: /x/alpha.gguf\n    mock: true\n  beta:\n    model: /x/beta.gguf\n    mock: true\n",
    );
    let rchild = bin_cmd(
        &["--config", router_cfg.to_str().unwrap(), "--port", &rp_str],
        &[
            ("DECODRS_TLS_CERT", Path::new(&cert_path).to_str().unwrap()),
            ("DECODRS_TLS_KEY", Path::new(&key_path).to_str().unwrap()),
        ],
    )
    .stderr(Stdio::null())
    .spawn()
    .unwrap();
    let _rguard = ChildGuard(rchild);
    wait_for_port(rport).await;

    let raddr: SocketAddr = format!("127.0.0.1:{rport}").parse().unwrap();
    let (s, b) = https_h1_request(
        raddr,
        ccfg.clone(),
        "POST",
        "/v1/chat/completions",
        None,
        r#"{"model":"alpha","messages":[{"role":"user","content":"hi"}],"max_tokens":2}"#,
    )
    .await
    .unwrap();
    assert_eq!(s, 200, "{b}");
    assert!(b.contains(r#""model":"alpha""#), "{b}");

    let (s, b) = https_h1_request(
        raddr,
        ccfg,
        "POST",
        "/v1/chat/completions",
        None,
        r#"{"model":"beta","messages":[{"role":"user","content":"hi"}],"max_tokens":2}"#,
    )
    .await
    .unwrap();
    assert_eq!(s, 200, "{b}");
    assert!(b.contains(r#""model":"beta""#), "{b}");
}
