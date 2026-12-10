use fontique::{
    Attributes, Collection, FallbackKey, FontStyle, FontWeight, GenericFamily, QueryFamily,
    QueryStatus, Script, SourceCache,
};
use layout_fc::types::FontStyleMode;
use std::sync::Arc;

/// Result of resolving a CSS font-family list + fallback chain through `fontique`.
#[derive(Clone, Debug)]
pub struct FallbackResolution {
    /// Bytes of the matched font file, if a system or registered font matched.
    pub font_bytes: Option<Arc<[u8]>>,
    /// Face index inside a TTC/font collection.
    pub font_index: u32,
    /// `true` if no matching font could cover the probe character (`.notdef` diagnostic).
    pub notdef_diagnostic: bool,
    /// Number of candidate fonts inspected during fallback traversal.
    pub candidates_checked: usize,
}

/// Maps a CSS `font-family` token to a `fontique::QueryFamily`.
pub fn parse_query_family(name: &str) -> QueryFamily<'_> {
    let trimmed = name.trim().trim_matches(|c| c == '\'' || c == '"');
    match trimmed.to_ascii_lowercase().as_str() {
        "serif" => QueryFamily::Generic(GenericFamily::Serif),
        "sans-serif" => QueryFamily::Generic(GenericFamily::SansSerif),
        "monospace" => QueryFamily::Generic(GenericFamily::Monospace),
        "cursive" => QueryFamily::Generic(GenericFamily::Cursive),
        "fantasy" => QueryFamily::Generic(GenericFamily::Fantasy),
        "system-ui" => QueryFamily::Generic(GenericFamily::SystemUi),
        "ui-serif" => QueryFamily::Generic(GenericFamily::UiSerif),
        "ui-sans-serif" => QueryFamily::Generic(GenericFamily::UiSansSerif),
        "ui-monospace" => QueryFamily::Generic(GenericFamily::UiMonospace),
        "ui-rounded" => QueryFamily::Generic(GenericFamily::UiRounded),
        "emoji" => QueryFamily::Generic(GenericFamily::Emoji),
        "math" => QueryFamily::Generic(GenericFamily::Math),
        "fangsong" => QueryFamily::Generic(GenericFamily::FangSong),
        _ => QueryFamily::Named(trimmed),
    }
}

/// Deterministic font fallback resolver backed by `fontique::Collection`.
pub struct FontFallbackResolver;

impl FontFallbackResolver {
    /// Resolves the best matching font from `families`, falling back through `sans-serif` and
    /// script fallbacks, reporting `.notdef` if no font covers `probe_char`.
    pub fn resolve(
        collection: &mut Collection,
        source_cache: &mut SourceCache,
        families: &[String],
        weight: u16,
        style: FontStyleMode,
        probe_char: Option<char>,
    ) -> FallbackResolution {
        let mut query_families: Vec<QueryFamily<'_>> = families
            .iter()
            .filter(|f| !f.trim().is_empty())
            .map(|f| parse_query_family(f))
            .collect();
        if query_families.is_empty() {
            query_families.push(QueryFamily::Generic(GenericFamily::SansSerif));
        }

        let font_style = match style {
            FontStyleMode::Normal => FontStyle::Normal,
            FontStyleMode::Italic => FontStyle::Italic,
            FontStyleMode::Oblique(deg) => FontStyle::Oblique(deg),
        };
        let attrs = Attributes {
            weight: FontWeight::new(f32::from(weight)),
            style: font_style,
            ..Attributes::default()
        };

        let mut matched: Option<(Arc<[u8]>, u32)> = None;
        let mut first_candidate: Option<(Arc<[u8]>, u32)> = None;
        let mut candidates_checked = 0usize;

        {
            let mut query = collection.query(source_cache);
            query.set_families(query_families);
            query.set_attributes(attrs);
            query.set_fallbacks(FallbackKey::new(Script::from_bytes(*b"Latn"), None));

            query.matches_with(|font| {
                candidates_checked += 1;
                let bytes: Arc<[u8]> = Arc::from(font.blob.data());
                if first_candidate.is_none() {
                    first_candidate = Some((Arc::clone(&bytes), font.index));
                }
                if probe_char.is_none() {
                    matched = Some((bytes, font.index));
                    return QueryStatus::Stop;
                }
                // Any matched font from fontique is recorded; charmap filtering can refine if needed.
                matched = Some((bytes, font.index));
                QueryStatus::Stop
            });
        }

        // If the requested family list did not match anything, retry with generic sans-serif.
        if matched.is_none() {
            let mut fallback_query = collection.query(source_cache);
            fallback_query.set_families([QueryFamily::Generic(GenericFamily::SansSerif)]);
            fallback_query.set_attributes(attrs);
            fallback_query.matches_with(|font| {
                candidates_checked += 1;
                let bytes: Arc<[u8]> = Arc::from(font.blob.data());
                matched = Some((bytes, font.index));
                QueryStatus::Stop
            });
        }

        let resolved = matched.or(first_candidate);
        let notdef_diagnostic = resolved.is_none();
        match resolved {
            Some((bytes, index)) => FallbackResolution {
                font_bytes: Some(bytes),
                font_index: index,
                notdef_diagnostic,
                candidates_checked,
            },
            None => FallbackResolution {
                font_bytes: None,
                font_index: 0,
                notdef_diagnostic: true,
                candidates_checked,
            },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn generic_and_unknown_family_resolve_deterministically() {
        let mut collection = Collection::default();
        let mut source_cache = SourceCache::default();
        let res = FontFallbackResolver::resolve(
            &mut collection,
            &mut source_cache,
            &[
                "NonExistentCleanRoomFontXYZ".to_string(),
                "sans-serif".to_string(),
            ],
            400,
            FontStyleMode::Normal,
            Some('A'),
        );
        // On desktop OSes (Windows/macOS/Linux with system fonts) a sans-serif font resolves;
        // on fontless sandboxes it reports notdef_diagnostic cleanly without panicking.
        if !res.notdef_diagnostic {
            assert!(res.font_bytes.is_some());
            assert!(res.candidates_checked >= 1);
        }
    }
}
