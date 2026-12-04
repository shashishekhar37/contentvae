use std::fmt;
use std::io;

/// Failure from indexing, scoring, CSV parsing, or index IO.
#[derive(Debug)]
pub enum Error {
    /// The interaction list or CSV contained no user–item pairs.
    EmptyInput,
    /// A build setting is outside the range the index can represent.
    InvalidConfig(String),
    /// A user id or item id passed to the library API is empty.
    InvalidInteraction(String),
    /// `recommend_user` was asked for a user who is not in the index.
    UnknownUser(String),
    /// One CSV record is not a `user,item` pair.
    Csv { line: usize, message: String },
    /// The index file is truncated, corrupt, or from an unknown version.
    BadIndex(String),
    /// The catalog does not fit in the `u32` ids stored on disk.
    Capacity(String),
    /// Filesystem failure while reading or writing an index or CSV.
    Io(io::Error),
}

impl fmt::Display for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::EmptyInput => write!(f, "no interactions to index"),
            Error::InvalidConfig(message) => write!(f, "invalid build config: {message}"),
            Error::InvalidInteraction(message) => write!(f, "invalid interaction: {message}"),
            Error::UnknownUser(user) => write!(f, "unknown user {user}"),
            Error::Csv { line, message } => write!(f, "csv line {line}: {message}"),
            Error::BadIndex(message) => write!(f, "bad index file: {message}"),
            Error::Capacity(message) => write!(f, "catalog too large: {message}"),
            Error::Io(err) => write!(f, "io error: {err}"),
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
