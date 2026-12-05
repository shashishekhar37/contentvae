//! Read one metric from the warm-start block of a benchmark run file.
//!
//! The files in `results/benchmarks/runs/` store Cornac's averaged metrics
//! already rounded to 4 decimals. Only the `warm` / `MostPop` object is read.

use crate::Error;

pub fn warm_mostpop_metric(json: &str, metric: &str) -> Result<f64, Error> {
    let warm = json
        .find("\"warm\"")
        .ok_or_else(|| Error::Format("benchmark json has no warm-start object".into()))?;
    let most = json[warm..]
        .find("\"MostPop\"")
        .map(|offset| warm + offset)
        .ok_or_else(|| Error::Format("warm-start block has no MostPop entry".into()))?;
    let key = format!("\"{metric}\"");
    let value_at = json[most..]
        .find(&key)
        .map(|offset| most + offset + key.len())
        .ok_or_else(|| Error::Format(format!("MostPop has no {metric}")))?;
    let rest = json[value_at..].trim_start_matches(|ch: char| ch == ':' || ch.is_whitespace());
    let end = rest
        .find(|ch: char| !(ch.is_ascii_digit() || matches!(ch, '.' | '-' | '+' | 'e' | 'E')))
        .unwrap_or(rest.len());
    rest[..end].parse().map_err(|_| {
        Error::Format(format!(
            "MostPop {metric} is not a number: {}",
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
    }
}
