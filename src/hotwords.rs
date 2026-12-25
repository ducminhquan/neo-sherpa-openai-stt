//! Key words from the request's `prompt`, encoded for sherpa-onnx's contextual biasing.
//!
//! sherpa-onnx takes phrases already split into the model's own tokens ("▁MA P P I NG").
//! Splitting them here needs only `tokens.txt`, and one phrase the model cannot spell is
//! skipped instead of making sherpa-onnx drop the whole list.

use std::collections::{HashMap, HashSet};
use std::path::Path;

use anyhow::{Context, Result};

/// Characters read and phrases used from one prompt; the rest is ignored.
const MAX_PROMPT: usize = 10_000;
const MAX_PHRASES: usize = 100;
/// A longer entry is a sentence, not a key word.
const MAX_WORDS: usize = 5;
const MAX_CHARS: usize = 50;
/// Marks the start of a word in sentencepiece vocabularies.
const WORD_START: char = '▁';

pub struct Vocab {
    /// Token → cost. Lower is more frequent.
    costs: HashMap<String, f32>,
    longest: usize,
    uppercase: bool,
}

impl Vocab {
    /// `uppercase`: the vocabulary is upper-case, so key words are upper-cased first.
    pub fn load(tokens: &Path, uppercase: bool) -> Result<Self> {
        let text = std::fs::read_to_string(tokens)
            .with_context(|| format!("cannot read {}", tokens.display()))?;
        Ok(Self::parse(&text, uppercase))
    }

    fn parse(tokens: &str, uppercase: bool) -> Self {
        // sentencepiece orders its vocabulary by falling probability, so the position gives a
        // close enough cost (log probabilities run from about -4 to -11 over 2 000 tokens).
        let costs: HashMap<_, _> = tokens
            .lines()
            .enumerate()
            .filter_map(|(i, line)| {
                let token = line.rsplit_once([' ', '\t'])?.0;
                (!token.starts_with('<')).then(|| (token.to_string(), 4.0 + i as f32 * 0.0035))
            })
            .collect();
        let longest = costs.keys().map(|t| t.chars().count()).max().unwrap_or(0);
        Self {
            costs,
            longest,
            uppercase,
        }
    }

    /// The likeliest split of one word into tokens, or `None` when it has a character the
    /// model does not know (digits, for the Vietnamese presets).
    fn split(&self, word: &str) -> Option<Vec<String>> {
        let chars: Vec<char> = std::iter::once(WORD_START).chain(word.chars()).collect();
        // best[j] = (cost, start of the last token) of the cheapest split of chars[..j]
        let mut best: Vec<Option<(f32, usize)>> = vec![None; chars.len() + 1];
        best[0] = Some((0.0, 0));
        for end in 1..=chars.len() {
            for start in end.saturating_sub(self.longest)..end {
                let Some((so_far, _)) = best[start] else {
                    continue;
                };
                let token: String = chars[start..end].iter().collect();
                let Some(cost) = self.costs.get(&token) else {
                    continue;
                };
                if best[end].is_none_or(|(c, _)| so_far + cost < c) {
                    best[end] = Some((so_far + cost, start));
                }
            }
        }
        let mut out = Vec::new();
        let mut end = chars.len();
        while end > 0 {
            let start = best[end]?.1;
            out.push(chars[start..end].iter().collect());
            end = start;
        }
        out.reverse();
        Some(out)
    }

    /// The prompt's key words as sherpa-onnx hotwords, `/`-separated; empty when it has none.
    ///
    /// Key words are the entries of a list separated by commas, semicolons, slashes or lines. Prose is ignored.
    pub fn encode(&self, prompt: &str) -> String {
        let mut seen = HashSet::new();
        let prompt: String = prompt.chars().take(MAX_PROMPT).collect();
        prompt
            .split([',', ';', '/', '\n'])
            .filter_map(|entry| self.encode_phrase(entry))
            .filter(|p| seen.insert(p.clone()))
            .take(MAX_PHRASES)
            .collect::<Vec<_>>()
            .join("/")
    }

    fn encode_phrase(&self, entry: &str) -> Option<String> {
        let entry = if self.uppercase {
            entry.trim().to_uppercase()
        } else {
            entry.trim().to_string()
        };
        if entry.chars().count() > MAX_CHARS {
            return None;
        }
        let words: Vec<&str> = entry
            .split(|c: char| !c.is_alphanumeric())
            .filter(|w| !w.is_empty())
            .collect();
        if words.len() > MAX_WORDS {
            return None;
        }
        // "PHASE 2" still helps as "PHASE"; a lone letter would match far too much.
        let known: Vec<_> = words
            .iter()
            .filter_map(|w| Some((w, self.split(w)?)))
            .collect();
        let letters: usize = known.iter().map(|(w, _)| w.chars().count()).sum();
        (letters >= 2).then(|| {
            known
                .into_iter()
                .flat_map(|(_, tokens)| tokens)
                .collect::<Vec<_>>()
                .join(" ")
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn vocab() -> Vocab {
        let tokens = "<blk> 0\n<unk> 1\n▁LONG 2\n▁CHÂU 3\n▁R 4\nSA 5\n▁O 6\nM 7\nNI 8\n▁B 9\nU 10\n\
                      ▁PHA 11\nSE 12\nN 13\nI 14\nS 15\nA 16\n▁ 17\nR 18\nO 19\n";
        Vocab::parse(tokens, true)
    }

    #[test]
    fn key_words_become_the_models_tokens() {
        assert_eq!(
            vocab().encode("RSA, Omni; Long Châu\nBU"),
            "▁R SA/▁O M NI/▁LONG ▁CHÂU/▁B U"
        );
    }

    #[test]
    fn an_unspellable_word_is_skipped_and_the_others_kept() {
        assert_eq!(vocab().encode("Phase 2, B2B, 24/7, RSA"), "▁PHA SE/▁R SA");
    }

    #[test]
    fn sherpa_control_characters_never_reach_it() {
        assert_eq!(
            vocab().encode("RSA/Omni, :9 BU, #1 @RSA"),
            "▁R SA/▁O M NI/▁B U"
        );
        assert_eq!(vocab().encode("BU\0"), "▁B U");
    }

    #[test]
    fn prose_repeats_and_single_letters_are_ignored() {
        let v = vocab();
        assert_eq!(v.encode("long long long long long long"), "");
        assert_eq!(v.encode("rsa, RSA, , o"), "▁R SA");
        assert_eq!(v.encode(""), "");
    }

    #[test]
    fn the_list_is_bounded() {
        let letters = ['M', 'N', 'I', 'S', 'A', 'U', 'R', 'O'];
        let many: Vec<String> = (0..512)
            .map(|i| {
                [i / 64, i / 8 % 8, i % 8]
                    .map(|d| letters[d])
                    .iter()
                    .collect()
            })
            .collect();
        let encoded = vocab().encode(&many.join(","));
        assert_eq!(encoded.split('/').count(), MAX_PHRASES);
    }

    #[test]
    fn a_lower_case_vocabulary_is_left_alone() {
        let v = Vocab::parse("▁o 0\nmni 1\n", false);
        assert_eq!(v.encode("omni, OMNI"), "▁o mni");
    }
}
