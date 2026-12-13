//! Gemma 4 26B A4B QAT (`general.architecture = gemma4`) forward passes:
//! - [`hparams::Gemma4Hparams`]: GGUF metadata loader
//! - [`cpu::Gemma4Cpu`]: plain-Rust CPU reference forward pass (oracle)
//! - [`cpu_moe`]: multi-threaded AVX2+FMA Q4_0 CPU MoE executor
//! - [`gpu::Gemma4Gpu`]: GPU + Hybrid CPU/GPU + Paged-Experts forward pass (`Forward`)

pub mod cpu;
pub mod cpu_moe;
pub mod gpu;
pub mod hparams;

pub use cpu::Gemma4Cpu;
pub use gpu::{Gemma4Gpu, Gemma4Placement};
pub use hparams::{Gemma4Hparams, ARCH};
