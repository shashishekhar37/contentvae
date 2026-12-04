use std::fmt;
use std::io;

/// Failure from indexing, scoring, CSV parsing, or the local server.
#[derive(Debug)]
pub enum Error {
    /// No session events were provided.
    EmptyInput,
    /// A build setting is outside the range the model can represent.
    InvalidConfig(String),
    /// A session id or item id is empty.
    InvalidEvent(String),
    /// `recommend_session` was asked for a session that is not stored.
    UnknownSession(String),
    /// One CSV record is not a `session,item` pair.
    Csv { line: usize, message: String },
    /// The model file is truncated, corrupt, or from an unknown version.
    BadIndex(String),
    /// A table does not fit in the integer width stored on disk.
    Capacity(String),
    /// Filesystem failure while reading or writing.
    Io(io::Error),
    /// The local HTTP server could not bind or answer.
    Serve(String),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::EmptyInput => write!(f, "no session events to learn from"),
            Error::InvalidConfig(message) => write!(f, "invalid build config: {message}"),
            Error::InvalidEvent(message) => write!(f, "invalid event: {message}"),
            Error::UnknownSession(session) => write!(f, "unknown session {session}"),
            Error::Csv { line, message } => write!(f, "csv line {line}: {message}"),
            Error::BadIndex(message) => write!(f, "bad model file: {message}"),
            Error::Capacity(message) => write!(f, "catalog too large: {message}"),
            Error::Io(err) => write!(f, "io error: {err}"),
            Error::Serve(message) => write!(f, "server error: {message}"),
        }
    }
}

impl std::error::Error for Error {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Error::Io(err) => Some(err),
            _ => None,
        }
    }
}

impl From<io::Error> for Error {
    fn from(err: io::Error) -> Self {
        Error::Io(err)
    }
}
