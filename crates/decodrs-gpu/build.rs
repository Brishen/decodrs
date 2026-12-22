//! Build script: expands the tiny macro layer used by `kernels/*.ptx`, then
//! assembles each file with `ptxas -arch=sm_86 -O3` into a SASS cubin that
//! `src/nv` embeds with `include_bytes!`.
//!
//! * A line `// ptxas: -O0` in a kernel file replaces the default `-O3`.
//! * `PTXAS` overrides the assembler path (default `/opt/cuda/bin/ptxas`,
//!   then `ptxas` on `PATH`).
//! * If no assembler is found the expanded PTX text is embedded instead and
//!   the driver JIT-compiles it in `cuModuleLoadData` (slower start-up, same
//!   kernels).
//!
//! # Macro layer (pure text, expanded before ptxas ever sees the file)
//!
//! PTX has no macros, and unrolled kernels are unreadable without them.
//! Lines whose first non-blank character is `#` are directives:
//!
//! ```text
//! #def NAME expr            integer (or text) constant
//! #rep i A B  ...  #endrep  repeat body with i = A .. B-1 (nestable)
//! #macro NAME a b c ... #endmacro   define; body may use $(a) ...
//! #NAME x, y, z             expand macro NAME (args split on top-level commas)
//! #if expr ... #else ... #endif
//! #include "file.inc"       textual include (relative to kernels/)
//! ```
//!
//! Everywhere else `$(...)` is substituted: identifiers bound by `#def`,
//! `#rep` or macro parameters are replaced, then, if what is left is an
//! integer expression (`+ - * / % << >> & | ^ ~ == != < <= > >= ( )`), it is
//! evaluated. `$(f32 1.5)` emits a PTX hex float literal (`0f3FC00000`).
//! `$(UID)` is unique per macro expansion (for local labels).

use std::collections::HashMap;
use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

// ---------------------------------------------------------------- expression

struct Parser<'a> {
    s: &'a [u8],
    p: usize,
}

impl<'a> Parser<'a> {
    fn ws(&mut self) {
        while self.p < self.s.len() && (self.s[self.p] as char).is_whitespace() {
            self.p += 1;
        }
    }
    fn eat(&mut self, t: &str) -> bool {
        self.ws();
        if self.s[self.p..].starts_with(t.as_bytes()) {
            self.p += t.len();
            true
        } else {
            false
        }
    }
    fn peek2(&mut self, t: &str) -> bool {
        self.ws();
        self.s[self.p..].starts_with(t.as_bytes())
    }
    fn primary(&mut self) -> Option<i64> {
        self.ws();
        if self.eat("(") {
            let v = self.cmp()?;
            if !self.eat(")") {
                return None;
            }
            return Some(v);
        }
        if self.eat("-") {
            return Some(self.primary()?.wrapping_neg());
        }
        if self.eat("~") {
            return Some(!self.primary()?);
        }
        let st = self.p;
        if self.s[self.p..].starts_with(b"0x") {
            self.p += 2;
            let h = self.p;
            while self.p < self.s.len() && (self.s[self.p] as char).is_ascii_hexdigit() {
                self.p += 1;
            }
            return i64::from_str_radix(std::str::from_utf8(&self.s[h..self.p]).ok()?, 16).ok();
        }
        while self.p < self.s.len() && (self.s[self.p] as char).is_ascii_digit() {
            self.p += 1;
        }
        if self.p == st {
            return None;
        }
        std::str::from_utf8(&self.s[st..self.p]).ok()?.parse().ok()
    }
    fn mul(&mut self) -> Option<i64> {
        let mut v = self.primary()?;
        loop {
            if self.eat("*") {
                v = v.wrapping_mul(self.primary()?);
            } else if self.eat("/") {
                let d = self.primary()?;
                if d == 0 {
                    return None;
                }
                v /= d;
            } else if self.eat("%") {
                let d = self.primary()?;
                if d == 0 {
                    return None;
                }
                v %= d;
            } else {
                return Some(v);
            }
        }
    }
    fn add(&mut self) -> Option<i64> {
        let mut v = self.mul()?;
        loop {
            if self.eat("+") {
                v = v.wrapping_add(self.mul()?);
            } else if self.eat("-") {
                v = v.wrapping_sub(self.mul()?);
            } else {
                return Some(v);
            }
        }
    }
    fn shift(&mut self) -> Option<i64> {
        let mut v = self.add()?;
        loop {
            if self.eat("<<") {
                v <<= self.add()?;
            } else if self.eat(">>") {
                v >>= self.add()?;
            } else {
                return Some(v);
            }
        }
    }
    fn bits(&mut self) -> Option<i64> {
        let mut v = self.shift()?;
        loop {
            if self.peek2("&&") || self.peek2("||") {
                return Some(v);
            }
            if self.eat("&") {
                v &= self.shift()?;
            } else if self.eat("|") {
                v |= self.shift()?;
            } else if self.eat("^") {
                v ^= self.shift()?;
            } else {
                return Some(v);
            }
        }
    }
    fn cmp(&mut self) -> Option<i64> {
        let mut v = self.bits()?;
        loop {
            if self.eat("==") {
                v = (v == self.bits()?) as i64;
            } else if self.eat("!=") {
                v = (v != self.bits()?) as i64;
            } else if self.eat("<=") {
                v = (v <= self.bits()?) as i64;
            } else if self.eat(">=") {
                v = (v >= self.bits()?) as i64;
            } else if self.eat("<") {
                v = (v < self.bits()?) as i64;
            } else if self.eat(">") {
                v = (v > self.bits()?) as i64;
            } else if self.eat("&&") {
                let r = self.bits()?;
                v = (v != 0 && r != 0) as i64;
            } else if self.eat("||") {
                let r = self.bits()?;
                v = (v != 0 || r != 0) as i64;
            } else {
                return Some(v);
            }
        }
    }
}

fn eval_int(s: &str) -> Option<i64> {
    let mut p = Parser { s: s.as_bytes(), p: 0 };
    let v = p.cmp()?;
    p.ws();
    if p.p == s.len() {
        Some(v)
    } else {
        None
    }
}

// --------------------------------------------------------------- expansion

type Env = HashMap<String, String>;

#[derive(Clone)]
struct Macro {
    params: Vec<String>,
    body: Vec<String>,
}

struct Pp {
    macros: HashMap<String, Macro>,
    uid: u64,
    file: String,
    dir: PathBuf,
}

fn subst_idents(s: &str, env: &Env) -> String {
    let b = s.as_bytes();
    let mut out = String::new();
    let mut i = 0;
    while i < b.len() {
        let c = b[i] as char;
        if c.is_ascii_alphabetic() || c == '_' {
            let st = i;
            while i < b.len() && ((b[i] as char).is_ascii_alphanumeric() || b[i] == b'_') {
                i += 1;
            }
            let id = &s[st..i];
            // hex literal prefix "0x.." never reaches here (starts with digit)
            match env.get(id) {
                Some(v) => out.push_str(v),
                None => out.push_str(id),
            }
        } else if c.is_ascii_digit() {
            // skip numbers (incl. 0x..) untouched
            let st = i;
            while i < b.len() && ((b[i] as char).is_ascii_alphanumeric()) {
                i += 1;
            }
            out.push_str(&s[st..i]);
        } else {
            out.push(c);
            i += 1;
        }
    }
    out
}

impl Pp {
    fn fail(&self, line: &str, msg: &str) -> ! {
        panic!("{}: {}\n  in line: {}", self.file, msg, line)
    }

    /// Substitute every `$(...)` in a line.
    fn subst(&self, line: &str, env: &Env) -> String {
        let b = line.as_bytes();
        let mut out = String::with_capacity(line.len());
        let mut i = 0;
        while i < b.len() {
            if b[i] == b'$' && i + 1 < b.len() && b[i + 1] == b'(' {
                let mut depth = 1;
                let mut j = i + 2;
                while j < b.len() && depth > 0 {
                    if b[j] == b'(' {
                        depth += 1;
                    } else if b[j] == b')' {
                        depth -= 1;
                    }
                    j += 1;
                }
                if depth != 0 {
                    self.fail(line, "unbalanced $(");
                }
                let inner = &line[i + 2..j - 1];
                // nested $(..) inside first
                let inner = self.subst(inner, env);
                let t = inner.trim();
                if let Some(rest) = t.strip_prefix("f32 ") {
                    let rest = subst_idents(rest, env);
                    let v: f32 = rest.trim().parse().unwrap_or_else(|_| self.fail(line, "bad f32 literal"));
                    out.push_str(&format!("0f{:08X}", v.to_bits()));
                } else {
                    let s = subst_idents(t, env);
                    match eval_int(&s) {
                        Some(v) => out.push_str(&v.to_string()),
                        None => out.push_str(&s),
                    }
                }
                i = j;
            } else {
                out.push(b[i] as char);
                i += 1;
            }
        }
        out
    }

    fn eval(&self, line: &str, expr: &str, env: &Env) -> i64 {
        let s = subst_idents(&self.subst(expr, env), env);
        eval_int(&s).unwrap_or_else(|| self.fail(line, &format!("not an integer expression: `{}`", s)))
    }

    /// Find the index of the directive closing the block opened at `start`
    /// (lines[start] is the opener). Returns (else_idx, end_idx).
    fn block_end(&self, lines: &[String], start: usize, open: &[&str], close: &str) -> (Option<usize>, usize) {
        let mut depth = 0usize;
        let mut els = None;
        for (i, l) in lines.iter().enumerate().skip(start) {
            let t = l.trim_start();
            if let Some(d) = t.strip_prefix('#') {
                let word = d.split_whitespace().next().unwrap_or("");
                if open.contains(&word) {
                    depth += 1;
                } else if word == close {
                    depth -= 1;
                    if depth == 0 {
                        return (els, i);
                    }
                } else if word == "else" && depth == 1 && close == "endif" {
                    els = Some(i);
                }
            }
        }
        self.fail(&lines[start], &format!("missing #{}", close))
    }

    fn expand(&mut self, lines: &[String], env: &mut Env, out: &mut Vec<String>) {
        let mut i = 0;
        while i < lines.len() {
            let line = &lines[i];
            let t = line.trim_start();
            if let Some(d) = t.strip_prefix('#') {
                let mut it = d.splitn(2, char::is_whitespace);
                let word = it.next().unwrap_or("");
                let rest = it.next().unwrap_or("").trim();
                match word {
                    "def" => {
                        let mut p = rest.splitn(2, char::is_whitespace);
                        let name = p.next().unwrap().to_string();
                        let val = p.next().unwrap_or("").trim();
                        let s = subst_idents(&self.subst(val, env), env);
                        let v = match eval_int(&s) {
                            Some(v) => v.to_string(),
                            None => s,
                        };
                        env.insert(name, v);
                        i += 1;
                    }
                    "rep" => {
                        let (_, end) = self.block_end(lines, i, &["rep"], "endrep");
                        let parts: Vec<&str> = rest.split_whitespace().collect();
                        if parts.len() < 3 {
                            self.fail(line, "#rep VAR A B");
                        }
                        let var = parts[0].to_string();
                        let a = self.eval(line, parts[1], env);
                        let b = self.eval(line, &parts[2..].join(" "), env);
                        let body: Vec<String> = lines[i + 1..end].to_vec();
                        let saved = env.get(&var).cloned();
                        for v in a..b {
                            env.insert(var.clone(), v.to_string());
                            self.expand(&body, env, out);
                        }
                        match saved {
                            Some(s) => env.insert(var, s),
                            None => env.remove(&var),
                        };
                        i = end + 1;
                    }
                    "if" => {
                        let (els, end) = self.block_end(lines, i, &["if"], "endif");
                        let c = self.eval(line, rest, env);
                        let (a, b) = match els {
                            Some(e) => (lines[i + 1..e].to_vec(), lines[e + 1..end].to_vec()),
                            None => (lines[i + 1..end].to_vec(), Vec::new()),
                        };
                        if c != 0 {
                            self.expand(&a, env, out);
                        } else {
                            self.expand(&b, env, out);
                        }
                        i = end + 1;
                    }
                    "include" => {
                        let name = rest.trim_matches('"');
                        let path = self.dir.join(name);
                        println!("cargo:rerun-if-changed={}", path.display());
                        let src = fs::read_to_string(&path).unwrap_or_else(|e| self.fail(line, &format!("include {}: {}", path.display(), e)));
                        let inc: Vec<String> = src.lines().map(|s| s.to_string()).collect();
                        self.expand(&inc, env, out);
                        i += 1;
                    }
                    "macro" => {
                        let (_, end) = self.block_end(lines, i, &["macro"], "endmacro");
                        let mut parts = rest.split_whitespace().map(|s| s.trim_end_matches(',').to_string());
                        let name = parts.next().unwrap_or_else(|| self.fail(line, "#macro NAME"));
                        let params: Vec<String> = parts.collect();
                        self.macros.insert(name, Macro { params, body: lines[i + 1..end].to_vec() });
                        i = end + 1;
                    }
                    _ => {
                        let m = match self.macros.get(word) {
                            Some(m) => m.clone(),
                            None => self.fail(line, &format!("unknown directive/macro #{}", word)),
                        };
                        // split args on top-level commas
                        let rest = self.subst(rest, env);
                        let mut args = Vec::new();
                        let mut depth = 0i32;
                        let mut cur = String::new();
                        for ch in rest.chars() {
                            match ch {
                                '(' | '{' | '[' => {
                                    depth += 1;
                                    cur.push(ch)
                                }
                                ')' | '}' | ']' => {
                                    depth -= 1;
                                    cur.push(ch)
                                }
                                ',' if depth == 0 => {
                                    args.push(cur.trim().to_string());
                                    cur.clear();
                                }
                                _ => cur.push(ch),
                            }
                        }
                        if !cur.trim().is_empty() {
                            args.push(cur.trim().to_string());
                        }
                        if args.len() != m.params.len() {
                            self.fail(line, &format!("macro {} wants {} args, got {}", word, m.params.len(), args.len()));
                        }
                        let mut saved = Vec::new();
                        for (p, a) in m.params.iter().zip(args) {
                            saved.push((p.clone(), env.insert(p.clone(), a)));
                        }
                        self.uid += 1;
                        saved.push(("UID".to_string(), env.insert("UID".to_string(), self.uid.to_string())));
                        self.expand(&m.body, env, out);
                        for (p, s) in saved.into_iter().rev() {
                            match s {
                                Some(s) => env.insert(p, s),
                                None => env.remove(&p),
                            };
                        }
                        i += 1;
                    }
                }
            } else {
                out.push(self.subst(line, env));
                i += 1;
            }
        }
    }
}

fn preprocess(path: &Path) -> String {
    let src = fs::read_to_string(path).unwrap_or_else(|e| panic!("read {}: {}", path.display(), e));
    let lines: Vec<String> = src.lines().map(|s| s.to_string()).collect();
    let mut pp = Pp { macros: HashMap::new(), uid: 0, file: path.display().to_string(), dir: path.parent().unwrap().to_path_buf() };
    let mut env = Env::new();
    let mut out = Vec::new();
    pp.expand(&lines, &mut env, &mut out);
    let mut s = out.join("\n");
    s.push('\n');
    s
}

fn find_ptxas() -> Option<PathBuf> {
    if let Ok(p) = env::var("PTXAS") {
        if p.is_empty() || p == "none" {
            return None;
        }
        return Some(PathBuf::from(p));
    }
    let def = PathBuf::from("/opt/cuda/bin/ptxas");
    if def.exists() {
        return Some(def);
    }
    for dir in env::var("PATH").unwrap_or_default().split(':') {
        let c = Path::new(dir).join("ptxas");
        if c.exists() {
            return Some(c);
        }
    }
    None
}

fn main() {
    println!("cargo:rerun-if-env-changed=PTXAS");
    println!("cargo:rerun-if-changed=build.rs");
    println!("cargo:rerun-if-changed=kernels");
    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());
    let kdir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap()).join("kernels");
    let ptxas = find_ptxas();
    let mut names: Vec<String> = fs::read_dir(&kdir)
        .expect("kernels dir")
        .filter_map(|e| e.ok())
        .map(|e| e.file_name().to_string_lossy().to_string())
        .filter(|n| n.ends_with(".ptx"))
        .collect();
    names.sort();

    let mut gen = String::from("// generated by build.rs\n");
    gen.push_str("pub struct KernelModule { pub name: &'static str, pub image: &'static [u8], pub is_ptx: bool }\n");
    gen.push_str("pub static MODULES: &[KernelModule] = &[\n");

    // Preprocess and assemble kernels in parallel across available CPU cores.
    // Collect per-kernel output in sorted order for deterministic `kernels_gen.rs`.
    let n_threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1).min(names.len().max(1));
    let next = std::sync::atomic::AtomicUsize::new(0);
    let results: Vec<std::sync::Mutex<Option<(String, PathBuf, bool, Vec<String>)>>> =
        (0..names.len()).map(|_| std::sync::Mutex::new(None)).collect();

    std::thread::scope(|s| {
        for _ in 0..n_threads {
            let next = &next;
            let results = &results;
            let names = &names;
            let kdir = &kdir;
            let out_dir = &out_dir;
            let ptxas = &ptxas;
            s.spawn(move || loop {
                let idx = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                if idx >= names.len() {
                    break;
                }
                let n = &names[idx];
                let stem = n.trim_end_matches(".ptx").to_string();
                let expanded = preprocess(&kdir.join(n));
                let ptx_path = out_dir.join(format!("{}.ptx", stem));
                fs::write(&ptx_path, &expanded).unwrap();
                let mut embedded = None;
                let mut warnings = Vec::new();
                if let Some(ptxas) = ptxas {
                    let cubin = out_dir.join(format!("{}.cubin", stem));
                    // `// ptxas: -O0` in a kernel file overrides the optimisation
                    // level (ptxas -O1 and up sink loads down to their first use,
                    // which undoes software pipelining of shared loads)
                    let opt = expanded
                        .lines()
                        .find_map(|l| l.trim().strip_prefix("// ptxas: "))
                        .map(|o| o.trim().to_string())
                        .unwrap_or_else(|| "-O3".to_string());
                    let res = Command::new(ptxas)
                        .arg("-arch=sm_86")
                        .args(opt.split_whitespace())
                        .arg("-m64")
                        .arg(&ptx_path)
                        .arg("-o")
                        .arg(&cubin)
                        .output();
                    match res {
                        Ok(o) if o.status.success() => {
                            embedded = Some((cubin, false));
                        }
                        Ok(o) => {
                            panic!(
                                "ptxas failed on {} (expanded: {}):\n{}{}",
                                n,
                                ptx_path.display(),
                                String::from_utf8_lossy(&o.stdout),
                                String::from_utf8_lossy(&o.stderr)
                            );
                        }
                        Err(e) => {
                            warnings.push(format!("cargo:warning=could not run ptxas ({}); embedding PTX text for driver JIT", e));
                        }
                    }
                }
                let (path, is_ptx) = embedded.unwrap_or_else(|| {
                    // NUL-terminated PTX text for cuModuleLoadData
                    let p = out_dir.join(format!("{}.ptx0", stem));
                    let mut b = expanded.into_bytes();
                    b.push(0);
                    fs::write(&p, b).unwrap();
                    (p, true)
                });
                *results[idx].lock().unwrap() = Some((stem, path, is_ptx, warnings));
            });
        }
    });

    for (n, slot) in names.iter().zip(results) {
        println!("cargo:rerun-if-changed=kernels/{}", n);
        let (stem, path, is_ptx, warnings) = slot.into_inner().unwrap().expect("kernel built");
        for w in warnings {
            println!("{w}");
        }
        gen.push_str(&format!(
            "    KernelModule {{ name: {:?}, image: include_bytes!({:?}), is_ptx: {} }},\n",
            stem,
            path.display().to_string(),
            is_ptx
        ));
    }
    gen.push_str("];\n");
    if ptxas.is_none() {
        println!("cargo:warning=ptxas not found: embedding PTX text, the driver will JIT it at load");
    }
    fs::write(out_dir.join("kernels_gen.rs"), gen).unwrap();
}
