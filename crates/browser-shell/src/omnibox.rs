//! Browser Omnibox state, URL vs search query normalization,
//! `http(s)://`/`qualia://`/`solid://`/`about:` scheme classification,
//! and history/bookmark frecency autocomplete.

use serde::{Deserialize, Serialize};
use url::Url;

/// Recognized browser navigation scheme classification.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum OmniboxScheme {
    Http,
    Https,
    Qualia,
    Solid,
    About,
    File,
    Unknown(String),
}

impl OmniboxScheme {
    pub fn classify(url_str: &str) -> Self {
        let lower = url_str.trim().to_ascii_lowercase();
        if lower.starts_with("https://") {
            Self::Https
        } else if lower.starts_with("http://") {
            Self::Http
        } else if lower.starts_with("qualia://") {
            Self::Qualia
        } else if lower.starts_with("solid://") {
            Self::Solid
        } else if lower.starts_with("about:") {
            Self::About
        } else if lower.starts_with("file://") {
            Self::File
        } else if let Some((scheme, _)) = lower.split_once(':') {
            Self::Unknown(scheme.to_string())
        } else {
            Self::Unknown(String::new())
        }
    }

    pub fn is_human_centric_protocol(&self) -> bool {
        matches!(self, Self::Qualia | Self::Solid)
    }
}

/// Classification of raw Omnibox user text.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum OmniboxInputKind {
    Url {
        normalized: String,
        scheme: OmniboxScheme,
    },
    Search {
        query: String,
        destination_url: String,
    },
}

/// Frecency autocomplete suggestion source category.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum OmniboxSuggestionKind {
    History,
    Bookmark,
    SearchQuery,
    SchemeShortcut,
}

/// Autocomplete suggestion item displayed in the Omnibox popup.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct OmniboxSuggestion {
    pub url: String,
    pub title: String,
    pub score: f64,
    pub kind: OmniboxSuggestionKind,
}

/// History entry input for frecency calculation.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct OmniboxHistorySource {
    pub url: String,
    pub title: String,
    pub visit_count: u32,
    pub typed_count: u32,
    pub last_visited_ms: u64,
}

/// Bookmark entry input for frecency calculation.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct OmniboxBookmarkSource {
    pub url: String,
    pub title: String,
}

/// Omnibox UI and input normalization state.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct OmniboxState {
    pub text: String,
    pub focused: bool,
    pub selected_all: bool,
    pub search_template: String,
    pub suggestions: Vec<OmniboxSuggestion>,
    pub selected_suggestion: Option<usize>,
}

impl Default for OmniboxState {
    fn default() -> Self {
        Self::new()
    }
}

impl OmniboxState {
    pub fn new() -> Self {
        Self {
            text: String::new(),
            focused: false,
            selected_all: false,
            search_template: "https://duckduckgo.com/?q={query}".to_string(),
            suggestions: Vec::new(),
            selected_suggestion: None,
        }
    }

    /// `Ctrl+L`: focuses omnibox and selects all text.
    pub fn focus_and_select_all(&mut self) {
        self.focused = true;
        self.selected_all = true;
    }

    pub fn blur(&mut self) {
        self.focused = false;
        self.selected_all = false;
        self.selected_suggestion = None;
    }

    pub fn sync_from_active_tab(&mut self, url: &str) {
        if !self.focused {
            self.text = url.to_string();
        }
    }

    /// Classifies raw omnibox input as a normalized URL or a search query URL.
    pub fn classify_input(&self, raw: &str) -> OmniboxInputKind {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return OmniboxInputKind::Url {
                normalized: "about:newtab".to_string(),
                scheme: OmniboxScheme::About,
            };
        }

        // Explicit scheme check (`http://`, `https://`, `qualia://`, `solid://`, `about:`, `file://`)
        let lower = trimmed.to_ascii_lowercase();
        if lower.starts_with("about:")
            || lower.starts_with("qualia://")
            || lower.starts_with("solid://")
            || lower.starts_with("file://")
        {
            return OmniboxInputKind::Url {
                normalized: trimmed.to_string(),
                scheme: OmniboxScheme::classify(trimmed),
            };
        }

        if (lower.starts_with("http://") || lower.starts_with("https://"))
            && let Ok(parsed) = Url::parse(trimmed)
        {
            return OmniboxInputKind::Url {
                normalized: parsed.to_string(),
                scheme: OmniboxScheme::classify(parsed.as_str()),
            };
        }

        // Bare host / localhost / IPv4 without scheme -> upgrade to http(s)
        if !trimmed.contains(char::is_whitespace) && looks_like_bare_host(trimmed) {
            let default_scheme = if trimmed.starts_with("localhost")
                || trimmed.starts_with("127.")
                || trimmed.starts_with("[::1]")
            {
                "http"
            } else {
                "https"
            };
            let candidate = format!("{default_scheme}://{trimmed}");
            if let Ok(parsed) = Url::parse(&candidate) {
                return OmniboxInputKind::Url {
                    normalized: parsed.to_string(),
                    scheme: OmniboxScheme::classify(parsed.as_str()),
                };
            }
        }

        let destination_url = self
            .search_template
            .replace("{query}", &percent_encode_query(trimmed));
        OmniboxInputKind::Search {
            query: trimmed.to_string(),
            destination_url,
        }
    }

    /// Updates omnibox input text and recomputes frecency-ranked autocomplete suggestions.
    pub fn update_input(
        &mut self,
        raw: &str,
        history: &[OmniboxHistorySource],
        bookmarks: &[OmniboxBookmarkSource],
        now_ms: u64,
    ) {
        self.text = raw.to_string();
        self.selected_all = false;
        self.suggestions =
            compute_frecency_suggestions(raw, history, bookmarks, now_ms, &self.search_template);
        self.selected_suggestion = if self.suggestions.is_empty() {
            None
        } else {
            Some(0)
        };
    }

    /// Accepts current input (or selected suggestion) and returns `(normalized_url, scheme)`.
    pub fn accept(&mut self) -> (String, OmniboxScheme) {
        let chosen = if let Some(idx) = self.selected_suggestion
            && let Some(sug) = self.suggestions.get(idx)
            && !matches!(sug.kind, OmniboxSuggestionKind::SearchQuery)
            && self.text.trim() == sug.url
        {
            sug.url.clone()
        } else {
            self.text.clone()
        };

        let (url, scheme) = match self.classify_input(&chosen) {
            OmniboxInputKind::Url { normalized, scheme } => (normalized, scheme),
            OmniboxInputKind::Search {
                destination_url, ..
            } => (destination_url, OmniboxScheme::Https),
        };
        self.text = url.clone();
        self.focused = false;
        self.selected_all = false;
        self.suggestions.clear();
        self.selected_suggestion = None;
        (url, scheme)
    }
}

/// Computes top frecency-ranked suggestions for `query` from non-private history and bookmarks.
pub fn compute_frecency_suggestions(
    query: &str,
    history: &[OmniboxHistorySource],
    bookmarks: &[OmniboxBookmarkSource],
    now_ms: u64,
    search_template: &str,
) -> Vec<OmniboxSuggestion> {
    let q = query.trim().to_ascii_lowercase();
    let mut results: Vec<OmniboxSuggestion> = Vec::new();

    for h in history {
        let url_l = h.url.to_ascii_lowercase();
        let title_l = h.title.to_ascii_lowercase();
        let match_bonus = if q.is_empty() {
            1.0
        } else if url_l.starts_with(&q) || url_l.contains(&format!("://{q}")) {
            3.0
        } else if url_l.contains(&q) || title_l.contains(&q) {
            1.5
        } else {
            continue;
        };

        let age_hours = now_ms.saturating_sub(h.last_visited_ms) as f64 / 3_600_000.0;
        let recency_weight = if age_hours <= 4.0 {
            100.0
        } else if age_hours <= 24.0 {
            70.0
        } else if age_hours <= 24.0 * 7.0 {
            50.0
        } else {
            20.0
        };
        let freq = f64::from(h.visit_count.max(1)) + f64::from(h.typed_count) * 2.5;
        let score = recency_weight * freq.ln_1p() * match_bonus;

        results.push(OmniboxSuggestion {
            url: h.url.clone(),
            title: h.title.clone(),
            score,
            kind: OmniboxSuggestionKind::History,
        });
    }

    for b in bookmarks {
        let url_l = b.url.to_ascii_lowercase();
        let title_l = b.title.to_ascii_lowercase();
        if !q.is_empty() && !url_l.contains(&q) && !title_l.contains(&q) {
            continue;
        }
        if let Some(existing) = results.iter_mut().find(|r| r.url == b.url) {
            existing.score += 120.0;
            existing.kind = OmniboxSuggestionKind::Bookmark;
        } else {
            results.push(OmniboxSuggestion {
                url: b.url.clone(),
                title: b.title.clone(),
                score: 140.0,
                kind: OmniboxSuggestionKind::Bookmark,
            });
        }
    }

    if !q.is_empty() {
        for (scheme_url, label) in [
            ("qualia://poet", "Qualia Poet Workspace"),
            ("solid://pod", "Solid Pod Explorer"),
            ("about:settings", "Browser Settings"),
        ] {
            if scheme_url.contains(&q) {
                results.push(OmniboxSuggestion {
                    url: scheme_url.to_string(),
                    title: label.to_string(),
                    score: 90.0,
                    kind: OmniboxSuggestionKind::SchemeShortcut,
                });
            }
        }
        let search_url = search_template.replace("{query}", &percent_encode_query(query.trim()));
        results.push(OmniboxSuggestion {
            url: search_url,
            title: format!("Search for \"{}\"", query.trim()),
            score: 10.0,
            kind: OmniboxSuggestionKind::SearchQuery,
        });
    }

    results.sort_by(|a, b| {
        b.score
            .partial_cmp(&a.score)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| a.url.cmp(&b.url))
    });
    results.truncate(8);
    results
}

fn looks_like_bare_host(s: &str) -> bool {
    let host_part = s.split(['/', '?', '#']).next().unwrap_or(s);
    let host_no_port = if let Some((h, port)) = host_part.rsplit_once(':') {
        if port.chars().all(|c| c.is_ascii_digit()) && !port.is_empty() {
            h
        } else {
            host_part
        }
    } else {
        host_part
    };
    if host_no_port.eq_ignore_ascii_case("localhost") {
        return true;
    }
    if host_no_port.starts_with('[') && host_no_port.ends_with(']') {
        return true;
    }
    if let Some((_, tld)) = host_no_port.rsplit_once('.') {
        !tld.is_empty()
            && host_no_port
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'-'))
    } else {
        false
    }
}

fn percent_encode_query(s: &str) -> String {
    const HEX: &[u8; 16] = b"0123456789ABCDEF";
    let mut out = String::with_capacity(s.len());
    for &b in s.as_bytes() {
        match b {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => {
                out.push(b as char);
            }
            b' ' => out.push('+'),
            _ => {
                out.push('%');
                out.push(HEX[(b >> 4) as usize] as char);
                out.push(HEX[(b & 0x0F) as usize] as char);
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn url_search_scheme_classification_and_frecency_ranking() {
        let mut omni = OmniboxState::new();
        assert_eq!(
            omni.classify_input("qualia://poet/doc/1"),
            OmniboxInputKind::Url {
                normalized: "qualia://poet/doc/1".to_string(),
                scheme: OmniboxScheme::Qualia,
            }
        );
        assert_eq!(
            omni.classify_input("solid://pod.example/profile#me"),
            OmniboxInputKind::Url {
                normalized: "solid://pod.example/profile#me".to_string(),
                scheme: OmniboxScheme::Solid,
            }
        );
        assert_eq!(
            omni.classify_input("about:blank"),
            OmniboxInputKind::Url {
                normalized: "about:blank".to_string(),
                scheme: OmniboxScheme::About,
            }
        );
        assert_eq!(
            omni.classify_input("localhost:8080/api"),
            OmniboxInputKind::Url {
                normalized: "http://localhost:8080/api".to_string(),
                scheme: OmniboxScheme::Http,
            }
        );
        assert_eq!(
            omni.classify_input("example.org"),
            OmniboxInputKind::Url {
                normalized: "https://example.org/".to_string(),
                scheme: OmniboxScheme::Https,
            }
        );
        match omni.classify_input("clean room browser rust") {
            OmniboxInputKind::Search {
                query,
                destination_url,
            } => {
                assert_eq!(query, "clean room browser rust");
                assert_eq!(
                    destination_url,
                    "https://duckduckgo.com/?q=clean+room+browser+rust"
                );
            }
            other => panic!("expected search, got {other:?}"),
        }

        let history = vec![
            OmniboxHistorySource {
                url: "https://rust-lang.org/".to_string(),
                title: "Rust Language".to_string(),
                visit_count: 15,
                typed_count: 8,
                last_visited_ms: 990_000,
            },
            OmniboxHistorySource {
                url: "https://old.example/rust".to_string(),
                title: "Old Rust".to_string(),
                visit_count: 1,
                typed_count: 0,
                last_visited_ms: 100,
            },
        ];
        let bookmarks = vec![OmniboxBookmarkSource {
            url: "https://rust-lang.org/".to_string(),
            title: "Rust Home".to_string(),
        }];

        omni.focus_and_select_all();
        omni.update_input("rust", &history, &bookmarks, 1_000_000);
        assert_eq!(omni.suggestions[0].url, "https://rust-lang.org/");
        assert_eq!(omni.suggestions[0].kind, OmniboxSuggestionKind::Bookmark);
    }
}
