//! Config-file defaults for any clap command, without a second option list.
//!
//! Precedence: command line > environment variable (clap `env = ...`) >
//! config file > built-in default.
//!
//! Design: the YAML file is a flat map whose keys are long option names
//! (dashes or underscores). [`merge_argv`] does a tolerant first parse of the
//! real arguments (`ignore_errors`) to learn which options were already given
//! by the command line or the environment, turns every other file entry into
//! synthetic `--key value` arguments placed right after the program name, and
//! returns the combined argv for the normal clap parse. Nothing here knows the
//! options: new clap arguments are configurable the day they are added, type
//! errors come out of clap itself, and an unknown key is the one error this
//! module raises (naming the key and the file).
//!
//! A few top-level keys are sections, not options ([`SECTIONS`]: `models`,
//! the router's model list): they are returned as they are in
//! [`Loaded::sections`], and [`map_args`] turns such a nested map of options
//! into arguments the same way.
//!
//! [`effective_yaml`] is the reverse: the effective settings of a parse as
//! YAML, for `--print-config`.

use std::path::{Path, PathBuf};

use clap::parser::ValueSource;
use clap::{ArgMatches, Command};
use serde_yaml_ng::{Mapping, Value};

/// Options that make no sense inside the file.
const NOT_CONFIGURABLE: &[&str] = &["config", "print-config", "help", "version"];

/// Whether `arg` is one of [`NOT_CONFIGURABLE`] (clap derive ids use underscores).
fn excluded(arg: &clap::Arg) -> bool {
    NOT_CONFIGURABLE.contains(&arg.get_id().as_str().replace('_', "-").as_str())
}

/// Top-level keys of the file that hold a map of their own rather than an
/// option value (`models`: the models a router serves, see `decodrs_server::swap`).
pub const SECTIONS: &[&str] = &["models"];

/// Where the settings came from.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Loaded {
    /// The file that was read, if any.
    pub file: Option<PathBuf>,
    /// The argv to hand to clap (program name, synthetic args, real args).
    pub argv: Vec<String>,
    /// The file's [`SECTIONS`] entries, untouched.
    pub sections: Mapping,
}

/// Default search path: `./config.yaml`, then `$XDG_CONFIG_HOME/decodrs/config.yaml`
/// or `~/.config/decodrs/config.yaml`. The first that exists wins.
pub fn default_paths(xdg: Option<&str>, home: Option<&str>) -> Vec<PathBuf> {
    let mut v = vec![PathBuf::from("config.yaml")];
    match (xdg.filter(|s| !s.is_empty()), home.filter(|s| !s.is_empty())) {
        (Some(x), _) => v.push(Path::new(x).join("decodrs/config.yaml")),
        (None, Some(h)) => v.push(Path::new(h).join(".config/decodrs/config.yaml")),
        _ => {}
    }
    v
}

fn env_default_paths() -> Vec<PathBuf> {
    default_paths(
        std::env::var("XDG_CONFIG_HOME").ok().as_deref(),
        std::env::var("HOME").ok().as_deref(),
    )
}

/// Apply the config file (explicit via `--config` / `DECODRS_CONFIG`, else the
/// default search path) to `argv`. `cmd` must declare a `config` option.
pub fn merge_argv(cmd: &Command, argv: Vec<String>) -> Result<Loaded, String> {
    merge_argv_in(cmd, argv, &env_default_paths())
}

/// [`merge_argv`] with an explicit search path (for tests).
pub fn merge_argv_in(cmd: &Command, argv: Vec<String>, search: &[PathBuf]) -> Result<Loaded, String> {
    let first = cmd.clone().ignore_errors(true).try_get_matches_from(argv.clone()).map_err(|e| e.to_string())?;
    let explicit = first.try_get_one::<String>("config").ok().flatten().map(PathBuf::from);
    let file = match explicit {
        Some(p) if p.is_file() => Some(p),
        Some(p) => return Err(format!("config file {} not found", p.display())),
        None => search.iter().find(|p| p.is_file()).cloned(),
    };
    let Some(path) = file else { return Ok(Loaded { file: None, argv, sections: Mapping::new() }) };
    let text = std::fs::read_to_string(&path).map_err(|e| format!("cannot read config file {}: {e}", path.display()))?;
    let (synthetic, sections) = synthetic_args(cmd, &first, &text, &path)?;
    let mut out = Vec::with_capacity(argv.len() + synthetic.len());
    let mut it = argv.into_iter();
    out.extend(it.next()); // program name
    out.extend(synthetic);
    out.extend(it);
    Ok(Loaded { file: Some(path), argv: out, sections })
}

/// `--key value` arguments for the file entries not already set elsewhere,
/// and the file's [`SECTIONS`].
fn synthetic_args(cmd: &Command, first: &ArgMatches, text: &str, path: &Path) -> Result<(Vec<String>, Mapping), String> {
    let at = |msg: String| format!("config file {}: {msg}", path.display());
    let doc: Value = serde_yaml_ng::from_str(text).map_err(|e| at(e.to_string()))?;
    let mut map = match doc {
        Value::Null => return Ok((Vec::new(), Mapping::new())),
        Value::Mapping(m) => m,
        _ => return Err(at("expected a flat map of option: value".into())),
    };
    let mut sections = Mapping::new();
    for s in SECTIONS {
        if let Some(v) = map.remove(*s) {
            sections.insert(Value::String(s.to_string()), v);
        }
    }
    let mut out = Vec::new();
    for (id, args) in map_args(cmd, &map, &at)? {
        if !matches!(first.value_source(&id), Some(ValueSource::CommandLine | ValueSource::EnvVariable)) {
            out.extend(args);
        }
    }
    Ok((out, sections))
}

/// The arguments for a map of `option: value` entries (keys are long option
/// names or aliases, dashes or underscores), each with the id of its option,
/// in the map's order. `at` decorates error messages with where the map is.
pub fn map_args(cmd: &Command, map: &Mapping, at: &dyn Fn(String) -> String) -> Result<Vec<(String, Vec<String>)>, String> {
    let mut out = Vec::new();
    for (k, v) in map {
        let Value::String(key) = k else { return Err(at(format!("key {k:?} is not a string"))) };
        let name = key.replace('_', "-");
        let arg = cmd
            .get_arguments()
            .find(|a| a.get_long() == Some(name.as_str()) || a.get_all_aliases().is_some_and(|al| al.contains(&name.as_str())));
        let Some(arg) = arg.filter(|a| !excluded(a)) else {
            return Err(at(format!("unknown key '{key}'")));
        };
        let flag = !arg.get_action().takes_values();
        let flag_name = format!("--{}", arg.get_long().unwrap_or(&name));
        let mut args = Vec::new();
        match v {
            Value::Null => {}
            Value::Sequence(items) => {
                for item in items {
                    args.extend([flag_name.clone(), scalar(item).ok_or_else(|| at(format!("'{key}': list items must be scalars")))?]);
                }
            }
            v => {
                let s = scalar(v).ok_or_else(|| at(format!("'{key}': expected a scalar or a list")))?;
                if flag {
                    match s.as_str() {
                        "true" => args.push(flag_name),
                        "false" => {}
                        _ => return Err(at(format!("'{key}': expected true or false, got '{s}'"))),
                    }
                } else {
                    args.extend([flag_name, s]);
                }
            }
        }
        out.push((arg.get_id().as_str().to_string(), args));
    }
    Ok(out)
}

fn scalar(v: &Value) -> Option<String> {
    match v {
        Value::Bool(b) => Some(b.to_string()),
        Value::Number(n) => Some(n.to_string()),
        Value::String(s) => Some(s.clone()),
        _ => None,
    }
}

/// The effective settings of a parse as YAML (defaults included), keyed by
/// long option name. `secret` options are left out with a comment, and hidden
/// options are skipped.
pub fn effective_yaml(cmd: &Command, m: &ArgMatches, secret: &[&str]) -> String {
    let mut out = String::new();
    for a in cmd.get_arguments().filter(|a| !a.is_hide_set()) {
        let id = a.get_id().as_str();
        let Some(long) = a.get_long().filter(|_| !excluded(a)) else { continue };
        let key = long.replace('-', "_");
        if secret.contains(&id) {
            if m.value_source(id).is_some_and(|s| s != ValueSource::DefaultValue) {
                out.push_str(&format!("# {key}: <set, not printed>\n"));
            }
            continue;
        }
        let vals: Vec<String> = m.get_raw(id).map(|r| r.map(|s| s.to_string_lossy().into_owned()).collect()).unwrap_or_default();
        let value = if !a.get_action().takes_values() {
            Value::Bool(m.get_flag(id))
        } else if vals.is_empty() {
            continue;
        } else if vals.len() > 1 || a.get_value_delimiter().is_some() {
            Value::Sequence(vals.iter().map(|s| yaml_scalar(s)).collect())
        } else {
            yaml_scalar(&vals[0])
        };
        let doc = serde_yaml_ng::to_string(&Value::Mapping([(Value::String(key), value)].into_iter().collect())).unwrap_or_default();
        out.push_str(&doc);
    }
    out
}

/// Numbers and booleans stay unquoted, everything else is a string.
fn yaml_scalar(s: &str) -> Value {
    if let Ok(i) = s.parse::<i64>() {
        Value::Number(i.into())
    } else if let Some(f) = s.parse::<f64>().ok().filter(|f| f.is_finite() && !s.contains(['e', 'E', 'n', 'N', 'i', 'I'])) {
        Value::Number(f.into())
    } else {
        Value::String(s.to_string())
    }
}
