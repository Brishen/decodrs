//! Native TLS (HTTPS) support over `rustls` / `tokio-rustls`.
//!
//! - Loads PEM certificate chains (`--tls-cert` / `--ssl-cert-file`) and PEM
//!   private keys (`--tls-key` / `--ssl-key-file`; PKCS#8, PKCS#1 RSA, or SEC1 EC).
//! - Validates the certificate chain and private key match at startup (before
//!   loading any model) and warns on overly permissive key file permissions.
//! - Hot-reloads certificates on disk without restarting the server (e.g. after
//!   ACME / certbot renewal); transient errors or mid-write mismatches keep the
//!   previous valid certificate until both files are consistent.
//! - Optional mutual TLS (`--tls-client-ca`) requires and verifies client
//!   certificates against a PEM CA bundle.
//! - Negotiates HTTP/2 (`h2`) and HTTP/1.1 via ALPN and supports graceful
//!   shutdown draining active requests and SSE streams.

use std::fmt;
use std::future::Future;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::{Duration, SystemTime};

use axum::Router;
use hyper_util::rt::{TokioExecutor, TokioIo};
use hyper_util::server::conn::auto::Builder as AutoBuilder;
use hyper_util::server::graceful::GracefulShutdown;
use hyper_util::service::TowerToHyperService;
use rustls::crypto::CryptoProvider;
use rustls::server::{ClientHello, ResolvesServerCert, WebPkiClientVerifier};
use rustls::sign::CertifiedKey;
use rustls::{RootCertStore, ServerConfig};
use rustls_pki_types::pem::PemObject;
use rustls_pki_types::{CertificateDer, PrivateKeyDer};
use tokio::net::TcpListener;
use tokio::sync::{watch, Semaphore};
use tokio_rustls::TlsAcceptor;

/// Maximum time allowed for a client to complete the TLS handshake.
const HANDSHAKE_TIMEOUT: Duration = Duration::from_secs(10);

/// Maximum number of concurrent in-flight TLS handshakes.
const MAX_CONCURRENT_HANDSHAKES: usize = 256;

/// TLS file paths configured on the command line, environment, or YAML file.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TlsConfig {
    /// PEM-encoded certificate chain (leaf first, followed by intermediates).
    pub cert_path: PathBuf,
    /// PEM-encoded private key (PKCS#8, PKCS#1 RSA, or SEC1 EC).
    pub key_path: PathBuf,
    /// Optional PEM-encoded CA bundle for verifying client certificates (mTLS).
    pub client_ca_path: Option<PathBuf>,
}

impl TlsConfig {
    /// Validate and assemble a [`TlsConfig`] from optional CLI/config paths.
    ///
    /// Returns `Ok(None)` when no TLS options were given, `Ok(Some(_))` when
    /// both cert and key are present, or an error describing the missing flag.
    pub fn from_options(
        cert_path: Option<PathBuf>,
        key_path: Option<PathBuf>,
        client_ca_path: Option<PathBuf>,
    ) -> Result<Option<Self>, String> {
        match (cert_path, key_path, client_ca_path) {
            (None, None, None) => Ok(None),
            (Some(_), None, _) => Err("--tls-cert requires --tls-key".into()),
            (None, Some(_), _) => Err("--tls-key requires --tls-cert".into()),
            (None, None, Some(_)) => Err("--tls-client-ca requires --tls-cert and --tls-key".into()),
            (Some(cert_path), Some(key_path), client_ca_path) => Ok(Some(Self {
                cert_path,
                key_path,
                client_ca_path,
            })),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct FileStamp {
    mtime: Option<SystemTime>,
    len: u64,
    #[cfg(unix)]
    dev: u64,
    #[cfg(unix)]
    ino: u64,
    #[cfg(unix)]
    ctime: i64,
    #[cfg(unix)]
    ctime_nsec: i64,
}

impl FileStamp {
    fn from_meta(meta: &std::fs::Metadata) -> Self {
        #[cfg(unix)]
        {
            use std::os::unix::fs::MetadataExt;
            Self {
                mtime: meta.modified().ok(),
                len: meta.len(),
                dev: meta.dev(),
                ino: meta.ino(),
                ctime: meta.ctime(),
                ctime_nsec: meta.ctime_nsec(),
            }
        }
        #[cfg(not(unix))]
        {
            Self {
                mtime: meta.modified().ok(),
                len: meta.len(),
            }
        }
    }
}

fn check_key_permissions(path: &Path, meta: &std::fs::Metadata) {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mode = meta.permissions().mode();
        if mode & 0o077 != 0 {
            crate::log_always!(
                "srv  tls: warning: tls-key {} has permissions {:04o}; recommend chmod 600",
                path.display(),
                mode & 0o777
            );
        }
    }
    #[cfg(not(unix))]
    {
        let _ = (path, meta);
    }
}

fn load_cert_chain(path: &Path) -> Result<Vec<CertificateDer<'static>>, String> {
    let iter = CertificateDer::pem_file_iter(path)
        .map_err(|e| format!("cannot read TLS certificate {}: {e}", path.display()))?;
    let mut certs = Vec::new();
    for item in iter {
        let cert = item.map_err(|e| format!("invalid PEM in TLS certificate {}: {e}", path.display()))?;
        certs.push(cert);
    }
    if certs.is_empty() {
        return Err(format!("TLS certificate {} contains no certificates", path.display()));
    }
    Ok(certs)
}

fn load_private_key(path: &Path) -> Result<PrivateKeyDer<'static>, String> {
    PrivateKeyDer::from_pem_file(path)
        .map_err(|e| format!("cannot read TLS private key {}: {e}", path.display()))
}

fn load_certified_key(
    cert_path: &Path,
    key_path: &Path,
    provider: &CryptoProvider,
) -> Result<CertifiedKey, String> {
    let certs = load_cert_chain(cert_path)?;
    let key = load_private_key(key_path)?;
    CertifiedKey::from_der(certs, key, provider).map_err(|e| match e {
        rustls::Error::InconsistentKeys(_) => format!(
            "TLS certificate {} does not match private key {}: {e}",
            cert_path.display(),
            key_path.display()
        ),
        other => format!(
            "invalid TLS certificate/key pair ({}, {}): {other}",
            cert_path.display(),
            key_path.display()
        ),
    })
}

fn load_client_ca(path: &Path) -> Result<RootCertStore, String> {
    let certs = load_cert_chain(path)
        .map_err(|e| e.replace("TLS certificate", "TLS client CA"))?;
    let mut store = RootCertStore::empty();
    let (added, ignored) = store.add_parsable_certificates(certs);
    if added == 0 {
        return Err(format!(
            "TLS client CA {} contains no valid CA certificates ({ignored} ignored)",
            path.display()
        ));
    }
    Ok(store)
}

struct CertState {
    cert_stamp: FileStamp,
    key_stamp: FileStamp,
    certified_key: Arc<CertifiedKey>,
    last_error_stamps: Option<(FileStamp, FileStamp)>,
}

struct ReloadingCertResolver {
    cert_path: PathBuf,
    key_path: PathBuf,
    provider: Arc<CryptoProvider>,
    state: Mutex<CertState>,
}

impl fmt::Debug for ReloadingCertResolver {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ReloadingCertResolver")
            .field("cert_path", &self.cert_path)
            .field("key_path", &self.key_path)
            .finish()
    }
}

impl ReloadingCertResolver {
    fn load(
        cert_path: PathBuf,
        key_path: PathBuf,
        provider: Arc<CryptoProvider>,
    ) -> Result<Self, String> {
        let cert_meta = std::fs::metadata(&cert_path)
            .map_err(|e| format!("cannot read TLS certificate {}: {e}", cert_path.display()))?;
        let key_meta = std::fs::metadata(&key_path)
            .map_err(|e| format!("cannot read TLS private key {}: {e}", key_path.display()))?;
        check_key_permissions(&key_path, &key_meta);
        let ck = load_certified_key(&cert_path, &key_path, &provider)?;
        Ok(Self {
            cert_path,
            key_path,
            provider,
            state: Mutex::new(CertState {
                cert_stamp: FileStamp::from_meta(&cert_meta),
                key_stamp: FileStamp::from_meta(&key_meta),
                certified_key: Arc::new(ck),
                last_error_stamps: None,
            }),
        })
    }

    /// Re-read the certificate and private key if either file's metadata stamp
    /// changed. Transient errors or mid-renewal mismatches keep the previous
    /// valid certificate intact.
    fn maybe_reload(&self) {
        let (Ok(cert_meta), Ok(key_meta)) = (
            std::fs::metadata(&self.cert_path),
            std::fs::metadata(&self.key_path),
        ) else {
            return;
        };
        let cert_stamp = FileStamp::from_meta(&cert_meta);
        let key_stamp = FileStamp::from_meta(&key_meta);
        {
            let guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
            if guard.cert_stamp == cert_stamp && guard.key_stamp == key_stamp {
                return;
            }
            if guard
                .last_error_stamps
                .as_ref()
                .is_some_and(|(cs, ks)| *cs == cert_stamp && *ks == key_stamp)
            {
                return;
            }
        }
        match load_certified_key(&self.cert_path, &self.key_path, &self.provider) {
            Ok(ck) => {
                check_key_permissions(&self.key_path, &key_meta);
                let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
                guard.certified_key = Arc::new(ck);
                guard.cert_stamp = cert_stamp;
                guard.key_stamp = key_stamp;
                guard.last_error_stamps = None;
                crate::log_always!(
                    "srv  tls: reloaded TLS certificate from {}",
                    self.cert_path.display()
                );
            }
            Err(e) => {
                let mut guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
                guard.last_error_stamps = Some((cert_stamp, key_stamp));
                crate::log_always!(
                    "srv  tls: error reloading certificate: {e} (keeping previous certificate)"
                );
            }
        }
    }
}

impl ResolvesServerCert for ReloadingCertResolver {
    fn resolve(&self, _client_hello: ClientHello<'_>) -> Option<Arc<CertifiedKey>> {
        let guard = self.state.lock().unwrap_or_else(|e| e.into_inner());
        Some(Arc::clone(&guard.certified_key))
    }
}

/// Construct the rustls crypto provider explicitly (avoids global default
/// races and keeps builds free of heavy C/cmake dependencies like aws-lc-sys).
#[allow(deprecated)]
fn crypto_provider() -> Arc<CryptoProvider> {
    Arc::new(rustls::crypto::ring::default_provider())
}

/// Validated, hot-reloading TLS acceptor ready to serve HTTPS connections.
#[derive(Clone)]
pub struct TlsServer {
    acceptor: TlsAcceptor,
    resolver: Arc<ReloadingCertResolver>,
    cfg: TlsConfig,
}

impl TlsServer {
    /// Load and validate certificates, private key, and optional client CA.
    pub fn load(cfg: TlsConfig) -> Result<Self, String> {
        let provider = crypto_provider();
        let resolver = Arc::new(ReloadingCertResolver::load(
            cfg.cert_path.clone(),
            cfg.key_path.clone(),
            Arc::clone(&provider),
        )?);

        let builder = ServerConfig::builder_with_provider(Arc::clone(&provider))
            .with_safe_default_protocol_versions()
            .map_err(|e| format!("failed to configure TLS protocol versions: {e}"))?;

        let mut server_config = if let Some(ref ca_path) = cfg.client_ca_path {
            let roots = load_client_ca(ca_path)?;
            let verifier = WebPkiClientVerifier::builder_with_provider(Arc::new(roots), provider)
                .build()
                .map_err(|e| format!("failed to build TLS client verifier: {e}"))?;
            builder
                .with_client_cert_verifier(verifier)
                .with_cert_resolver(Arc::clone(&resolver) as Arc<dyn ResolvesServerCert>)
        } else {
            builder
                .with_no_client_auth()
                .with_cert_resolver(Arc::clone(&resolver) as Arc<dyn ResolvesServerCert>)
        };

        server_config.alpn_protocols = vec![b"h2".to_vec(), b"http/1.1".to_vec()];
        let acceptor = TlsAcceptor::from(Arc::new(server_config));
        Ok(Self {
            acceptor,
            resolver,
            cfg,
        })
    }

    /// The underlying TLS paths.
    pub fn config(&self) -> &TlsConfig {
        &self.cfg
    }

    /// True when mutual TLS client certificate verification is enabled.
    pub fn mtls_enabled(&self) -> bool {
        self.cfg.client_ca_path.is_some()
    }

    async fn maybe_reload(&self) {
        let resolver = Arc::clone(&self.resolver);
        let _ = tokio::task::spawn_blocking(move || resolver.maybe_reload()).await;
    }
}

fn is_connection_error(e: &io::Error) -> bool {
    matches!(
        e.kind(),
        io::ErrorKind::ConnectionRefused
            | io::ErrorKind::ConnectionAborted
            | io::ErrorKind::ConnectionReset
    )
}

/// Serve an [`axum::Router`] over TLS on `listener` until `shutdown` resolves,
/// draining active HTTP/1.1 and HTTP/2 connections (including SSE streams) on
/// shutdown.
pub async fn serve<F>(
    listener: TcpListener,
    app: Router,
    tls: TlsServer,
    shutdown: F,
) -> io::Result<()>
where
    F: Future<Output = ()> + Send + 'static,
{
    let graceful = GracefulShutdown::new();
    let (shutdown_tx, shutdown_rx) = watch::channel(false);
    let handshake_sem = Arc::new(Semaphore::new(MAX_CONCURRENT_HANDSHAKES));
    tokio::pin!(shutdown);

    loop {
        let (stream, peer) = tokio::select! {
            _ = &mut shutdown => {
                let _ = shutdown_tx.send(true);
                break;
            }
            accepted = listener.accept() => match accepted {
                Ok(pair) => pair,
                Err(e) if is_connection_error(&e) => continue,
                Err(e) => {
                    crate::log_always!("srv  tls: accept error: {e}");
                    tokio::time::sleep(Duration::from_millis(100)).await;
                    continue;
                }
            }
        };

        let _ = stream.set_nodelay(true);

        let permit = match handshake_sem.clone().try_acquire_owned() {
            Ok(p) => p,
            Err(_) => {
                crate::log_debug!("srv  tls: too many concurrent handshakes; dropping {peer}");
                continue;
            }
        };

        let tls = tls.clone();
        let app = app.clone();
        let mut rx = shutdown_rx.clone();
        let watcher = graceful.watcher();

        tokio::spawn(async move {
            if *rx.borrow() {
                return;
            }
            tls.maybe_reload().await;

            let tls_stream = tokio::select! {
                _ = rx.wait_for(|&v| v) => return,
                res = tokio::time::timeout(HANDSHAKE_TIMEOUT, tls.acceptor.accept(stream)) => match res {
                    Ok(Ok(s)) => s,
                    Ok(Err(e)) => {
                        crate::log_debug!("srv  tls: handshake with {peer} failed: {e}");
                        return;
                    }
                    Err(_) => {
                        crate::log_debug!("srv  tls: handshake with {peer} timed out");
                        return;
                    }
                }
            };
            drop(permit);

            let io = TokioIo::new(tls_stream);
            let service = TowerToHyperService::new(app);
            let builder = AutoBuilder::new(TokioExecutor::new());
            let conn = builder.serve_connection_with_upgrades(io, service);
            if let Err(e) = watcher.watch(conn).await {
                crate::log_debug!("srv  tls: connection error from {peer}: {e}");
            }
        });
    }

    graceful.shutdown().await;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn from_options_validates_combinations() {
        let c = Some(PathBuf::from("cert.pem"));
        let k = Some(PathBuf::from("key.pem"));
        let ca = Some(PathBuf::from("ca.pem"));

        assert_eq!(TlsConfig::from_options(None, None, None).unwrap(), None);
        assert!(TlsConfig::from_options(c.clone(), None, None).is_err());
        assert!(TlsConfig::from_options(None, k.clone(), None).is_err());
        assert!(TlsConfig::from_options(None, None, ca.clone()).is_err());
        assert!(TlsConfig::from_options(c.clone(), None, ca.clone()).is_err());
        assert!(TlsConfig::from_options(None, k.clone(), ca.clone()).is_err());

        let cfg = TlsConfig::from_options(c.clone(), k.clone(), None).unwrap().unwrap();
        assert_eq!(cfg.cert_path, PathBuf::from("cert.pem"));
        assert_eq!(cfg.key_path, PathBuf::from("key.pem"));
        assert_eq!(cfg.client_ca_path, None);

        let mtls = TlsConfig::from_options(c, k, ca).unwrap().unwrap();
        assert_eq!(mtls.client_ca_path, Some(PathBuf::from("ca.pem")));
    }
}
