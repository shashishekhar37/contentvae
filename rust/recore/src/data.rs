//! Interaction cache.
//!
//! `benchmarks/export_interactions.py` writes this file from the same filtered
//! triples as `prepare_datasets.py`, without the MiniLM embedding matrix.
//! Layout, little-endian:
//!
//! ```text
//! magic: b"RCR1"
//! u32    pair count
//! repeated: u32 user_id, u32 item_id
//! ```
//!
//! Ids are the dense labels assigned by sorting the raw ids, in filtered
//! feedback order. Cornac then reindexes by first appearance inside the split,
//! so any bijection of these labels produces the same MostPop ranking.

use std::fs::File;
use std::io::{self, Read, Write};
use std::path::Path;

use crate::Error;

const MAGIC: &[u8; 4] = b"RCR1";

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Interactions {
    pub users: Vec<u32>,
    pub items: Vec<u32>,
}

impl Interactions {
    pub fn len(&self) -> usize {
        self.users.len()
    }

    pub fn is_empty(&self) -> bool {
        self.users.is_empty()
    }

    pub fn pairs(&self) -> impl Iterator<Item = (u32, u32)> + '_ {
        self.users.iter().copied().zip(self.items.iter().copied())
    }
}

pub fn load_rcr(path: &Path) -> Result<Interactions, Error> {
    let mut file = File::open(path).map_err(|err| Error::Io {
        path: path.to_path_buf(),
        source: err,
    })?;
    let mut magic = [0u8; 4];
    file.read_exact(&mut magic).map_err(|err| Error::Io {
        path: path.to_path_buf(),
        source: err,
    })?;
    if &magic != MAGIC {
        return Err(Error::Format(format!(
            "{} does not start with RCR1",
            path.display()
        )));
    }
    let n = read_u32(&mut file).map_err(|err| Error::Io {
        path: path.to_path_buf(),
        source: err,
    })? as usize;
    let mut users = Vec::with_capacity(n);
    let mut items = Vec::with_capacity(n);
    for _ in 0..n {
        let user = read_u32(&mut file).map_err(|err| Error::Io {
            path: path.to_path_buf(),
            source: err,
        })?;
        let item = read_u32(&mut file).map_err(|err| Error::Io {
            path: path.to_path_buf(),
            source: err,
        })?;
        users.push(user);
        items.push(item);
    }
    let mut extra = [0u8; 1];
    match file.read(&mut extra) {
        Ok(0) => {}
        Ok(_) => {
            return Err(Error::Format(format!(
                "{} has trailing bytes after {n} pairs",
                path.display()
            )));
        }
        Err(err) => {
            return Err(Error::Io {
                path: path.to_path_buf(),
                source: err,
            });
        }
    }
    Ok(Interactions { users, items })
}

pub fn save_rcr(path: &Path, interactions: &Interactions) -> Result<(), Error> {
    if interactions.users.len() != interactions.items.len() {
        return Err(Error::Format(
            "user and item columns have different lengths".into(),
        ));
    }
    let mut file = File::create(path).map_err(|err| Error::Io {
        path: path.to_path_buf(),
        source: err,
    })?;
    file.write_all(MAGIC).map_err(io_at(path))?;
    file.write_all(&(interactions.len() as u32).to_le_bytes())
        .map_err(io_at(path))?;
    for (user, item) in interactions.pairs() {
        file.write_all(&user.to_le_bytes()).map_err(io_at(path))?;
        file.write_all(&item.to_le_bytes()).map_err(io_at(path))?;
    }
    Ok(())
}

fn io_at(path: &Path) -> impl Fn(io::Error) -> Error + '_ {
    move |source| Error::Io {
        path: path.to_path_buf(),
        source,
    }
}

fn read_u32(reader: &mut impl Read) -> io::Result<u32> {
    let mut buf = [0u8; 4];
    reader.read_exact(&mut buf)?;
    Ok(u32::from_le_bytes(buf))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    #[test]
    fn rcr_roundtrip() {
        let interactions = Interactions {
            users: vec![0, 1, 1],
            items: vec![4, 0, 2],
        };
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = std::env::temp_dir().join(format!("recore-{nanos}.rcr"));
        save_rcr(&path, &interactions).unwrap();
        let loaded = load_rcr(&path).unwrap();
        let _ = std::fs::remove_file(&path);
        assert_eq!(loaded, interactions);
    }
}
