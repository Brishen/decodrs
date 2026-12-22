//! GBNF grammar & JSON Schema constrained token decoding.
//!
//! - [`gbnf::CompiledGrammar`]: parses and desugars llama.cpp-compatible GBNF grammars.
//! - [`json_schema::json_object_grammar`] / [`json_schema::json_schema_to_gbnf`]: compiles
//!   OpenAI `response_format` (`json_object` / `json_schema`) into GBNF.
//! - [`matcher::GrammarVocab`] / [`matcher::GrammarMatcher`]: fast UTF-8 pushdown stack
//!   automaton with first-byte pre-filtering and optional lazy trigger activation.

pub mod gbnf;
pub mod json_schema;
pub mod matcher;

pub use gbnf::CompiledGrammar;
pub use json_schema::{json_object_grammar, json_schema_to_gbnf};
pub use matcher::{GrammarMatcher, GrammarVocab};
