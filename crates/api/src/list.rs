use serde::{Deserialize, Serialize};

/// A list that may arrive as a JSON array or as one comma-separated string.
///
/// The array is the form to write; the string is what every documented `curl`
/// and every existing client sends. Accepting both costs ten lines and means
/// the list-shaped fields did not break a single caller on the day they
/// changed shape.
#[derive(Serialize, Deserialize, Debug, Clone)]
#[serde(untagged)]
pub enum ListOrCsv {
    List(Vec<String>),
    Csv(String),
}

impl ListOrCsv {
    pub fn into_vec(self) -> Vec<String> {
        match self {
            ListOrCsv::List(v) => v
                .into_iter()
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
                .collect(),
            ListOrCsv::Csv(s) => s
                .split(',')
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_string)
                .collect(),
        }
    }
}
