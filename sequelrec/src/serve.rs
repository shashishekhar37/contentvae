use std::sync::Arc;

use serde::Deserialize;
use tiny_http::{Header, Method, Request, Response, Server, StatusCode};

use crate::error::Error;
use crate::model::Index;

const PAGE: &str = include_str!("../assets/index.html");

/// Serve the Sequel page and `/api/recommend` until the process stops.
pub fn serve(index: Arc<Index>, bind: &str) -> Result<(), Error> {
    let server = Server::http(bind).map_err(|err| Error::Serve(err.to_string()))?;
    eprintln!("listening on http://{bind}");
    for request in server.incoming_requests() {
        if let Err(err) = handle(request, &index) {
            eprintln!("request error: {err}");
        }
    }
    Ok(())
}

#[derive(Debug, Deserialize)]
struct RecommendBody {
    #[serde(default)]
    items: Vec<String>,
    #[serde(default = "default_n")]
    n: usize,
    #[serde(default = "default_exclude")]
    exclude_seen: bool,
}

fn default_n() -> usize {
    10
}

fn default_exclude() -> bool {
    true
}

fn handle(mut request: Request, index: &Index) -> Result<(), Error> {
    let url = request.url().to_owned();
    let (path, query) = url.split_once('?').unwrap_or((url.as_str(), ""));
    if request.method() == &Method::Get && path == "/favicon.ico" {
        request
            .respond(Response::empty(StatusCode(204)))
            .map_err(|err| Error::Serve(err.to_string()))?;
        return Ok(());
    }
    let response = if request.method() == &Method::Get && path == "/" {
        html(PAGE)
    } else if path == "/api/recommend"
        && (request.method() == &Method::Get || request.method() == &Method::Post)
    {
        match recommend_response(index, &mut request, query) {
            Ok(body) => json(StatusCode(200), body),
            Err(err) => json(
                StatusCode(400),
                serde_json::json!({ "error": err.to_string() }).to_string(),
            ),
        }
    } else {
        json(
            StatusCode(404),
            serde_json::json!({ "error": "not found" }).to_string(),
        )
    };
    request
        .respond(response)
        .map_err(|err| Error::Serve(err.to_string()))?;
    Ok(())
}

fn recommend_response(index: &Index, request: &mut Request, query: &str) -> Result<String, Error> {
    let body = if request.method() == &Method::Post {
        let mut raw = String::new();
        request
            .as_reader()
            .read_to_string(&mut raw)
            .map_err(|err| Error::Serve(err.to_string()))?;
        if raw.trim().is_empty() {
            RecommendBody {
                items: query_items(query),
                n: query_n(query),
                exclude_seen: query_exclude(query),
            }
        } else {
            serde_json::from_str(&raw)
                .map_err(|err| Error::Serve(format!("invalid json: {err}")))?
        }
    } else {
        RecommendBody {
            items: query_items(query),
            n: query_n(query),
            exclude_seen: query_exclude(query),
        }
    };
    let n = body.n;
    let recs = index.recommend(body.items, n, body.exclude_seen);
    Ok(serde_json::json!({ "recommendations": recs }).to_string())
}

fn query_items(query: &str) -> Vec<String> {
    query_param(query, "items")
        .unwrap_or("")
        .split(',')
        .map(str::trim)
        .filter(|item| !item.is_empty())
        .map(ToOwned::to_owned)
        .collect()
}

fn query_n(query: &str) -> usize {
    query_param(query, "n")
        .and_then(|value| value.parse().ok())
        .unwrap_or(10)
}

fn query_exclude(query: &str) -> bool {
    !matches!(query_param(query, "exclude_seen"), Some("0" | "false"))
}

fn query_param<'a>(query: &'a str, key: &str) -> Option<&'a str> {
    query.split('&').find_map(|pair| {
        let (name, value) = pair.split_once('=')?;
        (name == key).then_some(value)
    })
}

fn html(body: &str) -> Response<std::io::Cursor<Vec<u8>>> {
    Response::from_string(body).with_header(header("Content-Type", "text/html; charset=utf-8"))
}

fn json(status: StatusCode, body: String) -> Response<std::io::Cursor<Vec<u8>>> {
    Response::from_string(body)
        .with_status_code(status)
        .with_header(header("Content-Type", "application/json"))
}

fn header(name: &str, value: &str) -> Header {
    Header::from_bytes(name.as_bytes(), value.as_bytes()).expect("header bytes are valid")
}
