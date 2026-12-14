//! The console's GPU (a Maxwell GM20B) as data: how its surfaces are laid out in memory
//! ([`surface`]), its 3D engine's macro processor ([`mme`]) and its shader programs, translated
//! to SPIR-V ([`shader`]).

pub mod blit;
pub mod extract;
pub mod mme;
pub mod shader;
pub mod surface;
pub mod texture;
