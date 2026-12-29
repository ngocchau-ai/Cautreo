//! Cautreo desktop shell: starts `cautreo-server` on a loopback port, serves one embedded
//! web page (no CDN, no external assets) and opens it in the system browser.
//! Std only; a native shell (eframe/Tauri) needs dependency approval, see
//! `docs/specs/DESKTOP_UI.md`.
use cautreo_formats::chat::{ChatFamily, Message, Role};
use cautreo_formats::gguf::GgufFile;
use cautreo_formats::hf::HfDir;
use cautreo_formats::tokenizer::BpeTokenizer;
use cautreo_formats::{MetaValue, ModelSource, TensorInfo};
use cautreo_models::testutil::{SynthModel, SynthSpec};
use cautreo_models::DecoderModel;
use cautreo_server::{
    chatml, ByteTokenizer, ChatMessage, ChatTemplate, LoadedModel, ModelEntry, ModelProvider,
    RingSink, Server, ServerConfig, ServerHandle, Tokenizer,
};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Arc;

/// The single-page UI, embedded in the binary.
pub const UI_HTML: &str = include_str!("ui.html");

/// How many ledger events the UI can look back on.
const LEDGER_CAP: usize = 500;

#[derive(Clone, Debug, Default)]
pub struct Options {
    /// A model file (GGUF) or Hugging Face directory to load at start.
    pub model: Option<PathBuf>,
    /// A folder scanned (one level) for `*.gguf` files and Hugging Face directories.
    pub models_dir: Option<PathBuf>,
    /// Offer the synthetic random-weight demo models.
    pub synth: bool,
    /// Open the system browser once the server is up.
    pub open_browser: bool,
    /// Loopback port; 0 picks a free one.
    pub port: u16,
    /// Bind address (default `127.0.0.1`). Use `0.0.0.0` with `--token-file` for LAN access.
    pub bind: Option<String>,
    /// Optional path to a file containing an auth token (`Authorization: Bearer`, `?token=`, cookie).
    pub token_file: Option<PathBuf>,
    /// RAM budget for model weights in bytes (`u64::MAX` = none); the UI can change it per load.
    pub ram_limit: Option<u64>,
    /// Optional directory for sparse SSD-backed KV cache (`mmap` + cold eviction).
    pub kv_dir: Option<PathBuf>,
}

pub struct Desktop {
    handle: ServerHandle,
    pub url: String,
}

impl Desktop {
    pub fn addr(&self) -> std::net::SocketAddr {
        self.handle.local_addr()
    }

    pub fn shutdown(self) {
        self.handle.shutdown();
    }
}

/// Starts the server and (optionally) the browser.
pub fn start(opts: &Options) -> Result<Desktop, String> {
    if let Some(b) = opts.ram_limit {
        cautreo_models::residency::set_ram_limit(b);
    }
    if let Some(ref d) = opts.kv_dir {
        std::fs::create_dir_all(d)
            .map_err(|e| format!("cannot create --kv-dir `{}`: {e}", d.display()))?;
        cautreo_models::kv_store::set_kv_dir(Some(d.clone()));
        eprintln!(
            "cautreo-desktop: SSD KV cache enabled at {} (keep_tail={} tokens)",
            d.display(),
            cautreo_models::kv_store::kv_keep_tail_tokens()
        );
    }
    let provider = Arc::new(FsProvider::new(opts));
    let first = match &opts.model {
        Some(p) => provider.load_path(&entry_id_for_path(p), p)?,
        None => {
            let list = provider.list();
            let e = list.first().ok_or(
                "no model: pass --model <file|dir>, --models-dir <folder> with models, or --synth",
            )?;
            provider.load(&e.id)?
        }
    };
    let auth_token = match &opts.token_file {
        Some(p) => {
            let s = std::fs::read_to_string(p)
                .map_err(|e| format!("cannot read --token-file `{}`: {e}", p.display()))?;
            let t = s.trim().to_string();
            if t.is_empty() {
                return Err(format!("--token-file `{}` is empty", p.display()));
            }
            Some(t)
        }
        None => None,
    };
    let server = Server::with_model(
        first,
        Arc::new(RingSink::new(LEDGER_CAP)),
        ServerConfig {
            default_max_tokens: 64,
            auth_token,
            ..ServerConfig::default()
        },
    )
    .with_provider(provider.clone())
    .with_ui(UI_HTML);
    let host = opts.bind.as_deref().unwrap_or("127.0.0.1");
    let handle = server
        .bind((host, opts.port))
        .map_err(|e| format!("cannot bind {host}:{}: {e}", opts.port))?;
    let url = format!("http://{}/", handle.local_addr());
    if opts.open_browser {
        if let Err(e) = open_browser(&url) {
            eprintln!("could not open the browser ({e}); open {url} by hand");
        }
    }
    Ok(Desktop { handle, url })
}

/// Opens `url` with the platform launcher.
pub fn open_browser(url: &str) -> std::io::Result<()> {
    let mut cmd = if cfg!(windows) {
        let mut c = Command::new("cmd");
        c.args(["/C", "start", "", url]);
        c
    } else if cfg!(target_os = "macos") {
        let mut c = Command::new("open");
        c.arg(url);
        c
    } else {
        let mut c = Command::new("xdg-open");
        c.arg(url);
        c
    };
    cmd.spawn().map(|_| ())
}

// ---- model provider ---------------------------------------------------------------------

const SYNTH_ARCHS: [&str; 3] = ["llama", "qwen2", "qwen3"];

struct FsProvider {
    model: Option<PathBuf>,
    dir: Option<PathBuf>,
    synth: bool,
}

fn entry_id_for_path(p: &Path) -> String {
    format!("file:{}", label(p))
}

fn label(p: &Path) -> String {
    let abs = p.canonicalize().unwrap_or_else(|_| p.to_path_buf());
    abs.file_name()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| "model".into())
}

fn is_hf_dir(p: &Path) -> bool {
    p.is_dir() && p.join("config.json").is_file()
}

impl FsProvider {
    fn new(o: &Options) -> Self {
        Self {
            model: o.model.clone(),
            dir: o.models_dir.clone(),
            synth: o.synth,
        }
    }

    /// (entry, path) for everything selectable.
    fn scan(&self) -> Vec<(ModelEntry, Option<PathBuf>)> {
        let mut out = Vec::new();
        if let Some(p) = &self.model {
            let kind = if p.is_dir() { "hf" } else { "gguf" };
            out.push((
                ModelEntry {
                    id: entry_id_for_path(p),
                    name: label(p),
                    kind: kind.into(),
                },
                Some(p.clone()),
            ));
        }
        if let Some(d) = &self.dir {
            let model_canon = self.model.as_ref().and_then(|p| std::fs::canonicalize(p).ok());
            let mut found: Vec<(ModelEntry, Option<PathBuf>)> = Vec::new();
            if let Ok(rd) = std::fs::read_dir(d) {
                for e in rd.flatten() {
                    let p = e.path();
                    if model_canon.is_some() && std::fs::canonicalize(&p).ok() == model_canon {
                        continue;
                    }
                    let name = e.file_name().to_string_lossy().into_owned();
                    let kind = if is_hf_dir(&p) {
                        "hf"
                    } else if p.is_file() && name.to_ascii_lowercase().ends_with(".gguf") {
                        "gguf"
                    } else {
                        continue;
                    };
                    found.push((
                        ModelEntry {
                            id: format!("dir:{name}"),
                            name,
                            kind: kind.into(),
                        },
                        Some(p),
                    ));
                }
            }
            found.sort_by(|a, b| a.0.id.cmp(&b.0.id));
            out.extend(found);
        }
        if self.synth {
            for a in SYNTH_ARCHS {
                out.push((
                    ModelEntry {
                        id: format!("synth-{a}"),
                        name: format!("synth-{a} (demo, random weights)"),
                        kind: "synth".into(),
                    },
                    None,
                ));
            }
        }
        out
    }

    fn load_path(&self, id: &str, path: &Path) -> Result<LoadedModel, String> {
        let src = open_source(path)?;
        let tok = src.tokenizer()?;
        let family = ChatFamily::detect(&src);
        let sha = fast_model_id(path, &src);
        // Qwen4 (`qwen4exp`) has its own model type; both run on all cores (CAUTREO_THREADS).
        let is_q4 = matches!(src.meta("general.architecture"), Some(MetaValue::Str(a)) if a == "qwen4exp");
        let model: Arc<dyn cautreo_models::Model> = if is_q4 {
            Arc::new(cautreo_models::Qwen4Model::load_with_backend(src, par_backend())?)
        } else {
            Arc::new(DecoderModel::load_with_backend(src, par_backend())?)
        };
        let template: ChatTemplate = Arc::new(move |msgs: &[ChatMessage]| match family {
            Some(f) => f.render(&to_messages(msgs), true),
            None => chatml(msgs),
        });
        let tokenizer: Arc<dyn Tokenizer> = match tok {
            Some(t) => Arc::new(BpeAdapter(t)),
            None => {
                return Err(format!(
                    "{}: the model carries no tokenizer",
                    path.display()
                ))
            }
        };
        Ok(LoadedModel {
            id: id.to_string(),
            name: label(path),
            sha256: sha,
            model,
            tokenizer,
            template,
        })
    }

    fn load_synth(&self, arch: &str) -> Result<LoadedModel, String> {
        let spec = SynthSpec::tiny(arch);
        let vocab = spec.vocab;
        let model = DecoderModel::load_with_backend(
            SynthModel::build(&spec),
            Box::new(cautreo_kernels::scalar::Scalar),
        )?;
        Ok(LoadedModel {
            id: format!("synth-{arch}"),
            name: format!("synth-{arch}"),
            sha256: format!("synth-{arch}"),
            model: Arc::new(model),
            tokenizer: Arc::new(ByteTokenizer { vocab }),
            template: Arc::new(chatml),
        })
    }
}

impl ModelProvider for FsProvider {
    fn list(&self) -> Vec<ModelEntry> {
        self.scan().into_iter().map(|(e, _)| e).collect()
    }

    fn load(&self, id: &str) -> Result<LoadedModel, String> {
        let (entry, path) = self
            .scan()
            .into_iter()
            .find(|(e, _)| e.id == id)
            .ok_or_else(|| format!("unknown model id `{id}`"))?;
        match path {
            Some(p) => self.load_path(&entry.id, &p),
            None => self.load_synth(id.strip_prefix("synth-").unwrap_or("llama")),
        }
    }
}

fn to_messages(msgs: &[ChatMessage]) -> Vec<Message> {
    msgs.iter()
        .map(|m| {
            let role = match m.role.as_str() {
                "system" => Role::System,
                "assistant" => Role::Assistant,
                _ => Role::User,
            };
            Message::new(role, &m.content)
        })
        .collect()
}

struct BpeAdapter(BpeTokenizer);

impl Tokenizer for BpeAdapter {
    fn encode(&self, text: &str) -> Vec<u32> {
        self.0.encode(text).unwrap_or_default()
    }

    fn decode(&self, tokens: &[u32]) -> String {
        self.0.decode(tokens).unwrap_or_default()
    }

    fn eos(&self) -> Option<u32> {
        self.0.eos
    }
}

/// A GGUF file or a Hugging Face directory.
enum AnySource {
    Gguf(GgufFile),
    Hf(Box<HfDir>),
}

impl AnySource {
    fn inner(&self) -> &dyn ModelSource {
        match self {
            AnySource::Gguf(g) => g,
            AnySource::Hf(h) => h.as_ref(),
        }
    }

    fn tokenizer(&self) -> Result<Option<BpeTokenizer>, String> {
        match self {
            AnySource::Gguf(g) => BpeTokenizer::from_source(g)
                .map(Some)
                .map_err(|e| e.to_string()),
            AnySource::Hf(h) => h.tokenizer().map_err(|e| e.to_string()),
        }
    }
}

impl ModelSource for AnySource {
    fn tensors(&self) -> &[TensorInfo] {
        self.inner().tensors()
    }
    fn meta(&self, key: &str) -> Option<&MetaValue> {
        self.inner().meta(key)
    }
    fn tensor_bytes(&self, info: &TensorInfo) -> std::io::Result<&[u8]> {
        self.inner().tensor_bytes(info)
    }
    fn weights_sha256(&self) -> &str {
        self.inner().weights_sha256()
    }
}

struct Par {
    inner: Box<dyn cautreo_kernels::Backend>,
    threads: usize,
}

impl cautreo_kernels::Backend for Par {
    fn name(&self) -> &'static str {
        self.inner.name()
    }
    fn threads(&self) -> usize {
        self.threads.max(1)
    }
    fn kquant_mode(&self) -> Option<bool> {
        self.inner.kquant_mode()
    }
    fn matvec(&self, w: &cautreo_tensor::WeightView<'_>, x: &[f32], y: &mut [f32]) {
        cautreo_kernels::parallel::matvec_parallel(self.inner.as_ref(), w, x, y, self.threads);
    }
    unsafe fn matmul(&self, w: &cautreo_tensor::WeightView<'_>, xs: &[f32], n: usize, ys: *mut f32, ld: usize) {
        // SAFETY: forwarded contract.
        unsafe { cautreo_kernels::parallel::matmul_parallel(self.inner.as_ref(), w, xs, n, ys, ld, self.threads) }
    }
    unsafe fn matvec_many(&self, jobs: &[cautreo_kernels::MvJob<'_>]) {
        // SAFETY: forwarded contract.
        unsafe { cautreo_kernels::parallel::matvec_many_parallel(self.inner.as_ref(), jobs, self.threads) }
    }
    fn rmsnorm(&self, x: &[f32], weight: &[f32], eps: f32, out: &mut [f32]) {
        self.inner.rmsnorm(x, weight, eps, out)
    }
    fn softmax(&self, x: &mut [f32]) {
        self.inner.softmax(x)
    }
    fn silu_mul(&self, gate: &mut [f32], up: &[f32]) {
        self.inner.silu_mul(gate, up)
    }
    fn rope(&self, head: &mut [f32], pos: usize, theta: f32) {
        self.inner.rope(head, pos, theta)
    }
}

fn par_backend() -> Box<dyn cautreo_kernels::Backend> {
    let threads = std::env::var("CAUTREO_THREADS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or_else(|| std::thread::available_parallelism().map_or(1, |n| n.get()));
    let be = cautreo_kernels::detect();
    if threads > 1 { Box::new(Par { inner: be, threads }) } else { be }
}

fn open_source(path: &Path) -> Result<AnySource, String> {
    if path.is_dir() {
        return HfDir::open(path)
            .map(|h| AnySource::Hf(Box::new(h)))
            .map_err(|e| format!("{}: {e}", path.display()));
    }
    GgufFile::open(path)
        .map(AnySource::Gguf)
        .map_err(|e| format!("{}: {e}", path.display()))
}

fn fnv1a_update(mut h: u64, data: &[u8]) -> u64 {
    const PRIME: u64 = 0x1000_0000_01b3;
    for &b in data {
        h ^= b as u64;
        h = h.wrapping_mul(PRIME);
    }
    h
}

/// Fast fingerprint for large GGUF files (> 512 MiB) so startup does not read gigabytes of cold
/// weights into the page cache just to compute an identity hash. Set `CAUTREO_FULL_SHA256=1` for
/// the full SHA-256.
fn fast_model_id(path: &Path, src: &dyn ModelSource) -> String {
    if std::env::var("CAUTREO_FULL_SHA256").as_deref() == Ok("1") {
        return src.weights_sha256().to_string();
    }
    const LARGE_THRESHOLD: u64 = 512 * 1024 * 1024;
    const EDGE: usize = 64 * 1024;
    if let Ok(meta) = std::fs::metadata(path) {
        if meta.is_file() && meta.len() > LARGE_THRESHOLD {
            use std::io::{Read, Seek, SeekFrom};
            if let Ok(mut f) = std::fs::File::open(path) {
                let len = meta.len();
                let mut head = vec![0u8; EDGE];
                let mut tail = vec![0u8; EDGE];
                let hn = f.read(&mut head).unwrap_or(0);
                let tn = if f.seek(SeekFrom::End(-(EDGE as i64))).is_ok() {
                    f.read(&mut tail).unwrap_or(0)
                } else {
                    0
                };
                let mut h1 = 0xcbf2_9ce4_8422_2325u64;
                let mut h2 = 0x8422_2325_cbf2_9ce4u64;
                let lb = len.to_le_bytes();
                h1 = fnv1a_update(fnv1a_update(fnv1a_update(h1, &lb), &head[..hn]), &tail[..tn]);
                h2 = fnv1a_update(fnv1a_update(fnv1a_update(h2, &tail[..tn]), &lb), &head[..hn]);
                return format!("fast:{h1:016x}{h2:016x}:{len}");
            }
        }
    }
    src.weights_sha256().to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scan_lists_synth_and_folder_models() {
        let dir = std::env::temp_dir().join(format!("cautreo-desktop-scan-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("hfmodel")).unwrap();
        std::fs::write(dir.join("hfmodel").join("config.json"), "{}").unwrap();
        std::fs::write(dir.join("a.gguf"), b"x").unwrap();
        std::fs::write(dir.join("notes.txt"), b"x").unwrap();
        let p = FsProvider::new(&Options {
            models_dir: Some(dir.clone()),
            synth: true,
            ..Options::default()
        });
        let ids: Vec<String> = p.list().into_iter().map(|e| e.id).collect();
        assert_eq!(
            ids,
            [
                "dir:a.gguf",
                "dir:hfmodel",
                "synth-llama",
                "synth-qwen2",
                "synth-qwen3"
            ]
        );
        assert!(p.load("nope").is_err());
        let _ = std::fs::remove_dir_all(&dir);
    }
}
