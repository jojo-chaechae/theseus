//! The console key file (`prod.keys`: `name = hex` per line). Key values are never printed: errors
//! name the missing key, not its contents.

use crate::{Result, err};
use std::collections::HashMap;
use std::path::Path;

pub struct Keys {
    map: HashMap<String, Vec<u8>>,
}

impl Keys {
    pub fn load(path: &Path) -> Result<Keys> {
        let text = std::fs::read_to_string(path).map_err(|e| crate::Error(format!("{}: {e}", path.display())))?;
        Keys::parse(&text)
    }

    pub fn parse(text: &str) -> Result<Keys> {
        let mut map = HashMap::new();
        for (i, line) in text.lines().enumerate() {
            let line = line.trim();
            if line.is_empty() || line.starts_with(';') || line.starts_with('#') {
                continue;
            }
            let Some((k, v)) = line.split_once('=') else {
                return err(format!("key file line {}: expected `name = hex`", i + 1));
            };
            let v = hex(v.trim()).ok_or_else(|| crate::Error(format!("key file line {}: bad hex", i + 1)))?;
            map.insert(k.trim().to_ascii_lowercase(), v);
        }
        Ok(Keys { map })
    }

    pub fn get<const N: usize>(&self, name: &str) -> Result<[u8; N]> {
        match self.map.get(name) {
            Some(v) if v.len() == N => Ok(v.as_slice().try_into().unwrap()),
            Some(v) => err(format!("key {name} has {} bytes, expected {N}", v.len())),
            None => err(format!("key {name} is not in the key file")),
        }
    }

    /// A key that comes in generations: `name_XX`, XX in lowercase hex.
    pub fn generation<const N: usize>(&self, name: &str, generation: u8) -> Result<[u8; N]> {
        self.get(&format!("{name}_{generation:02x}"))
    }
}

pub(crate) fn hex(s: &str) -> Option<Vec<u8>> {
    if !s.len().is_multiple_of(2) {
        return None;
    }
    (0..s.len()).step_by(2).map(|i| u8::from_str_radix(s.get(i..i + 2)?, 16).ok()).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse() {
        let k = Keys::parse("; comment\nheader_key = 00112233445566778899aabbccddeeff00112233445566778899aabbccddeeff\ntitlekek_0a = 0F0E0D0C0B0A09080706050403020100\n").unwrap();
        let h: [u8; 32] = k.get("header_key").unwrap();
        assert_eq!(h[1], 0x11);
        let t: [u8; 16] = k.generation("titlekek", 10).unwrap();
        assert_eq!(t[0], 0x0f);
        assert!(k.get::<16>("header_key").is_err());
        assert!(k.get::<16>("missing").is_err());
    }
}
