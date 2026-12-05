//! Read metrics from a benchmark run file.
//!
//! The files in `results/benchmarks/runs/` store Cornac's averaged metrics
//! already rounded to 4 decimals, plus the EASE `auto_lamb` used for that seed.

use crate::Error;

pub fn warm_mostpop_metric(json: &str, metric: &str) -> Result<f64, Error> {
    warm_metric(json, "MostPop", metric)
}

pub fn warm_metric(json: &str, model: &str, metric: &str) -> Result<f64, Error> {
    let warm = json
        .find("\"warm\"")
        .ok_or_else(|| Error::Format("benchmark json has no warm-start object".into()))?;
    let marker = format!("\"{model}\"");
    let model_at = json[warm..]
        .find(&marker)
        .map(|offset| warm + offset)
        .ok_or_else(|| Error::Format(format!("warm-start block has no {model} entry")))?;
    let key = format!("\"{metric}\"");
    let value_at = json[model_at..]
        .find(&key)
        .map(|offset| model_at + offset + key.len())
        .ok_or_else(|| Error::Format(format!("{model} has no {metric}")))?;
    parse_number(&json[value_at..], &format!("{model} {metric}"))
}

pub fn published_auto_lamb(json: &str) -> Result<f64, Error> {
    let key = "\"auto_lamb\"";
    let value_at = json
        .find(key)
        .map(|offset| offset + key.len())
        .ok_or_else(|| Error::Format("benchmark json has no auto_lamb".into()))?;
    parse_number(&json[value_at..], "auto_lamb")
}

fn parse_number(text: &str, label: &str) -> Result<f64, Error> {
    let rest = text.trim_start_matches(|ch: char| ch == ':' || ch.is_whitespace());
    let end = rest
        .find(|ch: char| !(ch.is_ascii_digit() || matches!(ch, '.' | '-' | '+' | 'e' | 'E')))
        .unwrap_or(rest.len());
    rest[..end].parse().map_err(|_| {
        Error::Format(format!(
            "{label} is not a number: {}",
            &rest[..end.min(rest.len())]
        ))
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reads_the_citeulike_seed42_run_file() {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../results/benchmarks/runs/citeulike_seed42.json");
        let json = std::fs::read_to_string(&path).unwrap_or_else(|err| {
            panic!("read {}: {err}", path.display());
        });
        let ndcg = warm_mostpop_metric(&json, "NDCG@10").unwrap();
        let recall = warm_mostpop_metric(&json, "Recall@10").unwrap();
        assert!((ndcg - 0.0398).abs() < 1e-9);
        assert!((recall - 0.0648).abs() < 1e-9);
        let ease = warm_metric(&json, "EASE(l=500)", "NDCG@10").unwrap();
        assert!((ease - 0.1952).abs() < 1e-9);
        let lambda = published_auto_lamb(&json).unwrap();
        assert!((lambda - 33.7).abs() < 1e-9);
    }
}
